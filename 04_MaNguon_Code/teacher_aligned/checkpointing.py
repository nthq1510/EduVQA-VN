"""Lưu trạng thái học ở ranh giới bước tối ưu. Kiểm mã băm trước khi khôi phục cả adapter, bộ tối ưu, trạng thái ngẫu nhiên và vị trí đọc dữ liệu."""
from __future__ import annotations
from contextlib import contextmanager, redirect_stdout, redirect_stderr
from datetime import datetime, timezone
from pathlib import Path
import fcntl
import hashlib
import json
import os
import random
import re
import shutil
import sys
import traceback
import uuid

FORMAT = 'eduvqa-recovery-v1'
NAME = re.compile(r'checkpoint-\d{8}')


def digest(path):
    """Đọc tệp theo khối và tính SHA-256."""
    h=hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda:stream.read(1024*1024),b''):h.update(block)
    return h.hexdigest()


def contract_digest(contract):
    """Băm cấu hình huấn luyện sau khi sắp xếp khóa để có thể đối chiếu lúc chạy tiếp."""
    return hashlib.sha256(json.dumps(contract,sort_keys=True,ensure_ascii=False,allow_nan=False).encode()).hexdigest()


def fsync_directory(path):
    """Yêu cầu hệ điều hành đồng bộ thay đổi của thư mục xuống thiết bị lưu trữ."""
    descriptor=os.open(path,os.O_RDONLY)
    try:os.fsync(descriptor)
    finally:os.close(descriptor)


def atomic_json(path,value):
    """Ghi JSON vào tệp tạm rồi thay tệp đích và đồng bộ thư mục chứa nó."""
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    tmp=path.with_name('.pending-'+path.name+'-'+uuid.uuid4().hex)
    with tmp.open('w',encoding='utf-8') as stream:
        json.dump(value,stream,ensure_ascii=False,indent=2,allow_nan=False)
        stream.write('\n');stream.flush();os.fsync(stream.fileno())
    os.replace(tmp,path);fsync_directory(path.parent)


@contextmanager
def run_lock(output,write_owner=True):
    """Giữ khóa thư mục trong lúc chạy để hai tiến trình không ghi chung một lượt huấn luyện."""
    output=Path(output);output.mkdir(parents=True,exist_ok=True)
    with (output/'.run.lock').open('a+') as stream:
        try:fcntl.flock(stream.fileno(),fcntl.LOCK_EX|fcntl.LOCK_NB)
        except BlockingIOError as error:raise ValueError('Another writer is using this run; stop it before resuming/backing up.') from error
        try:
            if write_owner:
                stream.seek(0);stream.truncate()
                json.dump({'pid':os.getpid(),'acquired_at':datetime.now(timezone.utc).isoformat()},stream)
                stream.flush();os.fsync(stream.fileno())
            yield
        finally:fcntl.flock(stream.fileno(),fcntl.LOCK_UN)


def append_event(output,event,**fields):
    """Ghi thêm một sự kiện vào nhật kí JSON từng dòng và đồng bộ xuống đĩa."""
    path=Path(output)/'events.jsonl'
    with path.open('a',encoding='utf-8') as stream:
        stream.write(json.dumps({'time':datetime.now(timezone.utc).isoformat(),'event':event,**fields},
                                ensure_ascii=False,allow_nan=False)+'\n')
        stream.flush();os.fsync(stream.fileno())


@contextmanager
def console_log(output):
    """Ghi đầu ra và lỗi của từng lần chạy vào thư mục kết quả để có thể tải về cùng nhau."""
    path=Path(output)/('console-'+uuid.uuid4().hex+'.log')
    class Tee:
        """Chuyển cùng một nội dung ra luồng ban đầu và tệp nhật kí."""
        def __init__(self,original,log):
            """Giữ hai luồng đích để ghi đồng thời."""
            self.original,self.log=original,log
        def write(self,text):
            """Ghi văn bản vào cả hai luồng và trả về số kí tự."""
            self.log.write(text);self.original.write(text);return len(text)
        def flush(self):
            """Đẩy dữ liệu đang đệm ra cả nhật kí và luồng gốc."""
            self.log.flush();self.original.flush()
        def isatty(self):
            """Trả về False để bên ghi biết đây là luồng ghi nhật kí."""
            return False
        @property
        def encoding(self):
            """Cho biết bảng mã của luồng là UTF-8."""
            return 'utf-8'
    with path.open('w',encoding='utf-8',buffering=1) as stream:
        try:
            with redirect_stdout(Tee(sys.stdout,stream)),redirect_stderr(Tee(sys.stderr,stream)):
                try:yield path
                except BaseException:
                    traceback.print_exc()
                    raise
        finally:stream.flush();os.fsync(stream.fileno())


def epoch_order(size,seed,epoch):
    """Xáo thứ tự các chỉ số mẫu bằng hạt giống kết hợp với số vòng học."""
    order=list(range(size));random.Random(seed+epoch).shuffle(order);return order


def capture_rng():
    """Lấy trạng thái bộ sinh số ngẫu nhiên của Python, PyTorch và các thư viện đang dùng."""
    import torch
    state={'python':random.getstate(),'torch':torch.get_rng_state(),
           'cuda':torch.cuda.get_rng_state_all() if torch.cuda.is_initialized() else []}
    try:
        import numpy as np
        kind,keys,pos,has_gauss,cached=np.random.get_state()
        state['numpy']=(kind,keys.tolist(),pos,has_gauss,cached)
    except ImportError:state['numpy']=None
    return state


def restore_rng(state):
    """Khôi phục các bộ sinh số ngẫu nhiên từ trạng thái đã lưu để tiếp tục huấn luyện."""
    import torch
    random.setstate(state['python']);torch.set_rng_state(state['torch'].cpu())
    if state['cuda']:
        if not torch.cuda.is_available() or len(state['cuda'])!=torch.cuda.device_count():
            raise ValueError('Saved CUDA RNG device count differs from this runtime.')
        torch.cuda.set_rng_state_all(state['cuda'])
    if state['numpy'] is not None:
        import numpy as np
        kind,keys,pos,has_gauss,cached=state['numpy']
        np.random.set_state((kind,np.array(keys,dtype=np.uint32),pos,has_gauss,cached))


def _verify_checkpoint(path,contract):
    """Kiểm tra tên, đường dẫn và mã băm các tệp của bản lưu rồi trả về danh mục."""
    path=Path(path)
    if path.is_symlink() or not NAME.fullmatch(path.name):raise ValueError('Invalid recovery checkpoint path.')
    path=path.resolve()
    manifest=json.loads((path/'manifest.json').read_text())
    if manifest.get('format')!=FORMAT:raise ValueError('Unknown recovery checkpoint format.')
    if manifest.get('contract_sha256')!=contract_digest(contract):raise ValueError('Recovery contract changed; use a new run.')
    actual={f.relative_to(path).as_posix() for f in path.rglob('*') if f.is_file() and f.name!='manifest.json'}
    if actual!=set(manifest['files']):raise ValueError('Recovery checkpoint file set changed.')
    if 'state.pt' not in actual or not any(n.startswith('adapter/') for n in actual):
        raise ValueError('Recovery checkpoint lacks training state or adapter.')
    for name,h in manifest['files'].items():
        f=path/name
        if f.is_symlink() or not f.resolve().is_relative_to(path) or digest(f)!=h:
            raise ValueError('Recovery checkpoint hash/path mismatch: '+name)
    return manifest


def save_checkpoint(output,contract,model,optimizer,scaler,progress,save_adapter=None,best_is_current=False,artifacts=None):
    """Lưu trọng số cùng trạng thái học tại ranh giới bước cập nhật rồi ghi con trỏ tới bản mới nhất."""
    import torch
    if any(p.grad is not None for p in model.parameters() if p.requires_grad):
        raise ValueError('Checkpoint requires cleared gradients at an optimizer boundary.')
    root=Path(output)/'recovery';root.mkdir(parents=True,exist_ok=True)
    sequence=max([int(p.name.split('-')[1]) for p in root.iterdir() if NAME.fullmatch(p.name)]+[-1])+1
    name=f'checkpoint-{sequence:08d}'
    pending=root/('.pending-'+uuid.uuid4().hex);pending.mkdir();(pending/'adapter').mkdir()
    current=dict(progress)
    if best_is_current:current['best_checkpoint']=name
    try:
        if save_adapter:save_adapter(pending/'adapter')
        else:model.t5.save_pretrained(str(pending/'adapter'),safe_serialization=True)
        for file_name,content in (artifacts or {}).items():
            if Path(file_name).name!=file_name:raise ValueError('Unsafe checkpoint artifact name.')
            atomic_json(pending/file_name,content)
        state={'format':FORMAT,'progress':current,'optimizer':optimizer.state_dict(),
               'scaler':scaler.state_dict(),'rng':capture_rng(),'scheduler':None}
        torch.save(state,pending/'state.pt')
        for file in pending.rglob('*'):
            if file.is_file():
                with file.open('rb') as stream:os.fsync(stream.fileno())
        manifest={'format':FORMAT,'sequence':sequence,'contract_sha256':contract_digest(contract),
                  'files':{f.relative_to(pending).as_posix():digest(f) for f in pending.rglob('*') if f.is_file()}}
        atomic_json(pending/'manifest.json',manifest)
        fsync_directory(pending/'adapter');fsync_directory(pending)
        target=root/name;os.replace(pending,target);fsync_directory(root)
    except BaseException:
        # Giữ bản ghi dở để chẩn đoán. Chỉ công bố checkpoint đã ghi đủ.
        raise
    progress.update(current)
    atomic_json(Path(output)/'latest_recovery.json',{'checkpoint':name,'contract_sha256':contract_digest(contract)})
    return target


def prune_recovery(output,keep,protected):
    """Giữ các mốc được bảo vệ và các mốc mới nhất. Đổi tên trước khi xóa để lần khôi phục không chọn thư mục đang xóa dở."""
    root=Path(output)/'recovery'
    names=sorted(p.name for p in root.iterdir() if NAME.fullmatch(p.name))
    removed=[]
    for name in names[:-keep] if keep else []:
        if name in protected:continue
        doomed=root/('.deleting-'+name+'-'+uuid.uuid4().hex)
        os.replace(root/name,doomed);shutil.rmtree(doomed);removed.append(name)
    if removed:fsync_directory(root)
    return removed


def latest_checkpoint(output,contract):
    """Tìm bản lưu gần nhất còn hợp lệ với cấu hình và báo lỗi nếu không thể phục hồi."""
    import torch
    root=Path(output)/'recovery';rejected=[]
    if not root.is_dir():raise ValueError('No committed recovery checkpoint; an adapter alone cannot resume training.')
    for path in sorted((p for p in root.iterdir() if NAME.fullmatch(p.name)),reverse=True):
        try:
            _verify_checkpoint(path,contract)
            state=torch.load(path/'state.pt',map_location='cpu',weights_only=True)
            if state.get('format')!=FORMAT:raise ValueError('Invalid training state format.')
            progress=state['progress']
            for key in ['epoch','next_batch','optimizer_steps']:
                if not isinstance(progress[key],int) or progress[key]<0:raise ValueError('Invalid recovery cursor.')
            best=progress.get('best_checkpoint')
            if best is not None:
                if not NAME.fullmatch(best):raise ValueError('Unsafe selected checkpoint.')
                _verify_checkpoint(root/best,contract)
            return {'path':path,'state':state,'rejected':rejected}
        except (OSError,ValueError,KeyError,RuntimeError,EOFError) as error:
            if 'contract changed' in str(error):raise
            rejected.append({'checkpoint':path.name,'error':str(error)})
    raise ValueError('No verified recovery checkpoint remains: '+json.dumps(rejected))


def restore_training_state(checkpoint,optimizer,scaler):
    """Nạp lại trạng thái tối ưu hóa và bộ sinh số ngẫu nhiên rồi trả về tiến độ đã lưu."""
    state=checkpoint['state'];optimizer.load_state_dict(state['optimizer']);scaler.load_state_dict(state['scaler'])
    restore_rng(state['rng']);return state['progress']


def export_best(output,contract,progress):
    """Xuất bộ trọng số từ bản lưu tốt nhất sang thư mục dành cho suy luận."""
    output=Path(output);source=output/'recovery'/progress['best_checkpoint']
    _verify_checkpoint(source,contract)
    pending=output/('.pending-best-'+uuid.uuid4().hex)
    shutil.copytree(source/'adapter',pending)
    atomic_json(pending/'selection.json',{'epoch':progress['selected_epoch'],'generation_score':progress['best_score'],
        'origin_checkpoint':progress['best_checkpoint'],'improved_over_initial':progress['best_score']>progress['baseline']['score']})
    previous=output/('.pending-old-best-'+uuid.uuid4().hex)
    if (output/'best').exists():os.replace(output/'best',previous)
    os.replace(pending,output/'best');fsync_directory(output)
    if previous.exists():shutil.rmtree(previous)
