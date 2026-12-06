"""Đóng gói dữ liệu EduVQA-VN đã duyệt, adapter S1 và bằng chứng đối chiếu để huấn luyện S2 và S3."""
from pathlib import Path
from datetime import datetime
from zoneinfo import ZoneInfo
from hashlib import sha256
import argparse
import json
import re
import shutil
import sys
import tarfile
ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT/'04_MaNguon_Code/teacher_aligned'))
sys.path.insert(0,str(ROOT/'04_MaNguon_Code/experiment_v4'))
from core import resolve_image_path
from vast.workflow import check_cpu_evidence

S1_ADAPTER_SHA256='4cb3980637d378d286fe4d300a7102150d9c9ce7789b16eb9319ffec76ebf549'  # Adapter S1 được chọn ở epoch 15.
EXPECTED_ROWS={'train':625,'validation':131}                                         # Mã băm nhận diện đúng bản dữ liệu 4.3.
REQUIRED_OPTIONS=['--seed','--early-stop-patience','--checkpoint-rule','--keep-recovery','--symbol-map',
                  '--eduvqa-selection','--adapter-init','--protocol-amendment-ref','--protocol-amendment-date']
FROM_R16=['preparation_evidence/reference_cpu.json','smoke_data/parity_image.txt','smoke_data/parity_prompt.txt']
EXTRA_CODE_FILES=['04_MaNguon_Code/teacher_aligned/symbol_map_t5_v1.json']
DECISION_NAME='QUYET_DINH_HUAN_LUYEN_LAI_2026-11-08.md'
SETTINGS={'max_epochs':20,'early_stop_patience':3,'selection':'type_aware accuracy on reviewed English Validation',
          'symbol_map':'t5-tags-v1','max_input':384,'max_target':512,'generation_max_new_tokens':192,'rank':8,'lr':1e-4,
          'accumulation':8,'save_every_steps':10,'keep_recovery':2,'seeds':[42,43,44],'s2_init':'s1_runs/s1/best',
          'protocol_amendment_date':'2026-11-08','source':'vast/run_s23.sh'}

def read(p):
    """Đọc tệp JSON và trả về dữ liệu đã giải mã."""
    return json.loads(Path(p).read_text(encoding='utf-8'))
def digest(p):
    """Tính SHA-256 trên toàn bộ nội dung tệp."""
    return sha256(Path(p).read_bytes()).hexdigest()
def write(p,x):
    """Tạo thư mục cha nếu cần rồi ghi dữ liệu dưới dạng JSON."""
    p.parent.mkdir(parents=True,exist_ok=True);p.write_text(json.dumps(x,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')

def copy_image(package,row):
    """Chép ảnh còn thiếu vào gói, báo lỗi nếu đường dẫn đích nằm ngoài gói."""
    target=(package/row['image_path']).resolve()
    if not target.is_relative_to(package.resolve()):raise ValueError('Unsafe image path.')
    source=resolve_image_path(row['image_path'],ROOT)
    if digest(source)!=row['image_sha256']:raise ValueError('Image changed: '+row['id'])
    target.parent.mkdir(parents=True,exist_ok=True)
    if not target.exists():shutil.copyfile(source,target)

def check_s1_adapter(s1_results):
    """Đối chiếu các tệp của bộ trọng số S1 đã chọn với mã băm đã xác minh rồi trả về thư mục chứa chúng."""
    best=s1_results/'best'
    for name in ('adapter_config.json','adapter_model.safetensors','selection.json'):
        if not (best/name).is_file():raise ValueError('S1 adapter file missing: '+name)
    if digest(best/'adapter_model.safetensors')!=S1_ADAPTER_SHA256:raise ValueError('S1 adapter differs from the verified r17_s1 epoch-15 adapter.')
    verification=read(s1_results/'verification.json')
    if verification['selected_checkpoint']['local_adapter_sha256']!=S1_ADAPTER_SHA256:raise ValueError('verification.json disagrees with the adapter hash.')
    return best

def main():
    """Dựng gói huấn luyện S2 và S3, kèm bộ trọng số S1 dùng làm điểm xuất phát cho S2."""
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--r16',type=Path,required=True,help='Sealed r16 folder: reuse its CPU evidence and single-sample parity input.')
    parser.add_argument('--s1-results',type=Path,required=True,help='Folder with the verified S1 r17_s1 results (best/ and verification.json).')
    parser.add_argument('--decision',type=Path,required=True,help='Locked retraining decision (its hash is stored).')
    parser.add_argument('--version',required=True)
    parser.add_argument('--parent',type=Path,required=True)
    args=parser.parse_args()
    if not re.fullmatch(r'eduvqa_r18_s23_[A-Za-z0-9_]+',args.version):parser.error('Unsafe version name.')
    if args.decision.name!=DECISION_NAME or 'ĐÃ KHOÁ' not in args.decision.read_text(encoding='utf-8').splitlines()[0]:
        parser.error('The decision must be the locked '+DECISION_NAME)
    old=read(args.r16/'gpu_smoke_manifest.json')
    parity_image=(args.r16/'smoke_data/parity_image.txt').read_text().strip()
    for name in FROM_R16+[parity_image]:
        if digest(args.r16/name)!=old['files'].get(name):raise ValueError('Sealed r16 file changed or missing: '+name)
    check_cpu_evidence(ROOT,args.r16/'preparation_evidence/reference_cpu.json')
    train_source=(ROOT/'04_MaNguon_Code/teacher_aligned/train.py').read_text(encoding='utf-8')
    missing=[o for o in REQUIRED_OPTIONS if "'"+o+"'" not in train_source]
    if missing:raise ValueError('train.py lacks options used by run_s23.sh: '+', '.join(missing))
    best=check_s1_adapter(args.s1_results)
    parent=args.parent.resolve();package=parent/args.version;archive=parent/(args.version+'.tar.gz')
    if package.exists() or archive.exists():parser.error('Version exists; never overwrite.')
    base=ROOT/'03_DuLieu/THUC_NGHIEM_CHINH'
    active=read(base/'active_experiment_release.json');release=read(ROOT/active['manifest'])
    if active['release']!='4.3-sgk-fix':raise ValueError('The active release must be 4.3-sgk-fix.')
    release_dir=(ROOT/active['manifest']).parent
    for name,h in release['files'].items():
        if digest(release_dir/name)!=h:raise ValueError('Frozen release changed: '+name)
    for name,h in release['external_dependencies'].items():
        if digest(ROOT/name.split(' (')[0])!=h:raise ValueError('Frozen dependency changed: '+name)
    data=ROOT/active['approved_train_validation_en']
    rows=read(data)
    if any(r['split'] not in {'train','validation'} for r in rows):raise ValueError('Only Train/Validation rows may enter this bundle.')
    if any(r.get('dataset')!='eduvqa' for r in rows):raise ValueError('S2/S3 bundle carries EduVQA rows only.')
    counts={s:sum(r['split']==s for r in rows) for s in ('train','validation')}
    if counts!=EXPECTED_ROWS:raise ValueError(f'Unexpected row counts {counts}; expected {EXPECTED_ROWS}.')
    package.mkdir(parents=True)
    for folder in ['04_MaNguon_Code/teacher_aligned','04_MaNguon_Code/experiment_v4']:
        for file in (ROOT/folder).rglob('*'):
            if not file.is_file() or '__pycache__' in file.parts or (file.suffix not in {'.py','.txt','.sh','.md'} and not file.name.startswith('Dockerfile.')):continue
            dest=package/file.relative_to(ROOT);dest.parent.mkdir(parents=True,exist_ok=True);shutil.copyfile(file,dest)
    for name in EXTRA_CODE_FILES:
        dest=package/name;dest.parent.mkdir(parents=True,exist_ok=True);shutil.copyfile(ROOT/name,dest)
    dest=package/data.relative_to(ROOT);dest.parent.mkdir(parents=True,exist_ok=True);shutil.copyfile(data,dest)
    for row in rows:copy_image(package,row)
    for name in FROM_R16+[parity_image]:
        dest=package/name;dest.parent.mkdir(parents=True,exist_ok=True);shutil.copyfile(args.r16/name,dest)
    for file in best.iterdir():
        if file.is_file():
            dest=package/'s1_runs/s1/best'/file.name;dest.parent.mkdir(parents=True,exist_ok=True);shutil.copyfile(file,dest)
    decision_dest=package/'07_BienBan_TraoDoi'/DECISION_NAME;decision_dest.parent.mkdir(parents=True,exist_ok=True)
    shutil.copyfile(args.decision,decision_dest)
    run_script=package/'04_MaNguon_Code/experiment_v4/vast/run_s23.sh'
    if not run_script.is_file():raise ValueError('run_s23.sh missing from the bundle.')
    manifest={'created_at':datetime.now(ZoneInfo('Asia/Ho_Chi_Minh')).isoformat(),
        'purpose':'S2 (ScienceQA then EduVQA-VN) and S3 (EduVQA-VN only) retraining, three seeds each; Validation selection only. No Test.',
        'version':args.version,'release':active['release'],'release_manifest_sha256':digest(ROOT/active['manifest']),
        'eduvqa_data':str(data.relative_to(ROOT)),'eduvqa_data_sha256':digest(data),
        'train_rows':counts['train'],'validation_rows':counts['validation'],'images':len({r['image_path'] for r in rows}),
        'settings':SETTINGS,'s1_adapter_sha256':S1_ADAPTER_SHA256,
        'decision_record':{'path':'07_BienBan_TraoDoi/'+DECISION_NAME,'sha256_at_build':digest(args.decision)},
        'single_parity_from':'r16 '+digest(args.r16/'gpu_smoke_manifest.json'),
        'reference_cpu_passed':True,'gpu_parity_passed':False,'test_rows':0,'base_model_weights_included':False,
        'files':{str(f.relative_to(package)):digest(f) for f in sorted(package.rglob('*')) if f.is_file()}}
    write(package/'gpu_smoke_manifest.json',manifest)
    with tarfile.open(archive,'w:gz') as tar:tar.add(package,arcname=package.name)
    (parent/(archive.name+'.sha256')).write_text(digest(archive)+'  '+archive.name+'\n')
    shown=archive.relative_to(ROOT) if archive.is_relative_to(ROOT) else archive
    write(parent/'bundle_report.json',{'archive':str(shown),'archive_sha256':digest(archive),
        'bytes':archive.stat().st_size,'manifest_sha256':digest(package/'gpu_smoke_manifest.json'),
        'files':len(manifest['files']),'train_rows':counts['train'],'validation_rows':counts['validation'],
        'images':manifest['images'],'test_rows':0,'cuda_executed':False,'source_release':active['release']})
    print(json.dumps({'archive':str(archive),'MiB':round(archive.stat().st_size/2**20,2),**counts,
                      'images':manifest['images'],'files':len(manifest['files'])},ensure_ascii=False))

if __name__=='__main__':main()
