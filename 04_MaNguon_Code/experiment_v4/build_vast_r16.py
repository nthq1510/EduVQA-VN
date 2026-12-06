"""Ghép adapter, ảnh Validation và đầu vào đối chiếu LAVIS thành gói đánh giá trên GPU."""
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
from core import build_prompt,resolve_image_path
from parity_multi import select_samples,SCHEMA,GREEDY_TOKENS
from vast.workflow import check_cpu_evidence

# Ánh xạ tên cấu hình trong luận văn sang thư mục kết quả và mã băm adapter.
ADAPTERS={'S2':('s23_runs/s3','19dfdb0998a94f6e8eb1259826677a83b8075196b9f77dc7f05f839a4755e229'),
          'S3':('s23_runs/s2','f8aa9cc17954e16f27a31c57f272a20aa64f75453eeb3a51f841af67d8ef8077')}
ADAPTER_FILES=['best/adapter_model.safetensors','best/adapter_config.json','best/selection.json',
               'run.json','history.json','complete.json']
TRAINED_DATA_SHA256='9963179900f020112faf7900a6cc58bcc2ea59a25bb8edbf6f0a9ec96c705100'

def read(p):
    """Đọc tệp JSON và trả về dữ liệu đã giải mã."""
    return json.loads(Path(p).read_text())
def digest(p):
    """Tính SHA-256 trên toàn bộ nội dung tệp."""
    return sha256(Path(p).read_bytes()).hexdigest()
def write(p,x):
    """Tạo thư mục cha nếu cần rồi ghi dữ liệu dưới dạng JSON."""
    p.parent.mkdir(parents=True,exist_ok=True);p.write_text(json.dumps(x,ensure_ascii=False,indent=2)+'\n')

def copy_image(package,row):
    """Chép ảnh vào đúng đường dẫn tương đối của mẫu và chặn đường dẫn vượt ra ngoài gói."""
    target=(package/row['image_path']).resolve()
    if not target.is_relative_to(package.resolve()):raise ValueError('Unsafe image path.')
    source=resolve_image_path(row['image_path'],ROOT)
    if digest(source)!=row['image_sha256']:raise ValueError('Image changed: '+row['id'])
    target.parent.mkdir(parents=True,exist_ok=True);shutil.copyfile(source,target)

def main():
    """Đóng gói dữ liệu và bằng chứng CPU để chạy trên GPU rồi ghi báo cáo về tệp nén."""
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--cpu-evidence',type=Path,required=True)
    parser.add_argument('--r15',type=Path,required=True,help='Sealed r15 folder: reuse its single-sample parity input.')
    parser.add_argument('--evidence',type=Path,required=True,help='evidence_s123.tar.gz from the S1-S3 GPU run.')
    parser.add_argument('--evidence-sha256',required=True)
    parser.add_argument('--parity-n',type=int,default=80)
    parser.add_argument('--version',required=True)
    parser.add_argument('--parent',type=Path,required=True)
    args=parser.parse_args()
    if not re.fullmatch(r'eduvqa_r16_[A-Za-z0-9_]+',args.version):parser.error('Unsafe version name.')
    if not 50<=args.parity_n<=100:parser.error('The supervisor asked for 50 to 100 parity samples.')
    check_cpu_evidence(ROOT,args.cpu_evidence)
    if digest(args.evidence)!=args.evidence_sha256:parser.error('Evidence archive hash differs.')
    parent=args.parent.resolve();package=parent/args.version;archive=parent/(args.version+'.tar.gz')
    if package.exists() or archive.exists():parser.error('Version exists; never overwrite.')
    base=ROOT/'03_DuLieu/THUC_NGHIEM_CHINH'
    active=read(base/'active_experiment_release.json');release=read(ROOT/active['manifest'])
    release_dir=(ROOT/active['manifest']).parent
    for name,h in release['files'].items():
        if digest(release_dir/name)!=h:raise ValueError('Frozen release changed: '+name)
    for name,h in release['external_dependencies'].items():
        if digest(ROOT/name)!=h:raise ValueError('Frozen dependency changed: '+name)
    trainer=ROOT/active['approved_train_validation_en']
    if digest(trainer)!=TRAINED_DATA_SHA256:raise ValueError('Trainer file differs from the one S2/S3 were trained on.')
    edu=read(trainer);sci=read(ROOT/active['scienceqa_train_validation'])
    if any(r['split']=='test' for r in edu+sci):raise ValueError('Test rows must never enter this bundle.')
    edu_val=[r for r in edu if r['split']=='validation']
    if len(edu_val)!=136:raise ValueError('Expected the frozen 136 Validation questions.')
    old=read(args.r15/'gpu_smoke_manifest.json')
    for name in ['smoke_data/parity_image.txt','smoke_data/parity_prompt.txt']:
        if digest(args.r15/name)!=old['files'][name]:raise ValueError('Sealed r15 file changed: '+name)
    parity_image=(args.r15/'smoke_data/parity_image.txt').read_text().strip()
    if digest(args.r15/parity_image)!=old['files'][parity_image]:raise ValueError('r15 parity image changed.')
    with tarfile.open(args.evidence) as tar:
        members={m.name:m for m in tar.getmembers() if m.isfile()}
        adapters={}
        for stage,(folder,expected) in ADAPTERS.items():
            for name in ADAPTER_FILES:
                if folder+'/'+name not in members:raise ValueError('Missing in evidence: '+folder+'/'+name)
            weights=tar.extractfile(members[folder+'/best/adapter_model.safetensors']).read()
            if sha256(weights).hexdigest()!=expected:raise ValueError(stage+' adapter hash differs.')
            run=json.loads(tar.extractfile(members[folder+'/run.json']).read())
            if run.get('data_sha256')!=TRAINED_DATA_SHA256:raise ValueError(stage+' trained on other data.')
            if (stage=='S2')!=(run.get('initial_adapter_sha256') is not None):
                raise ValueError(stage+' initialisation does not match the thesis definition.')
            adapters[stage]={name:tar.extractfile(members[folder+'/'+name]).read() for name in ADAPTER_FILES}
    package.mkdir(parents=True)
    for folder in ['04_MaNguon_Code/teacher_aligned','04_MaNguon_Code/experiment_v4']:
        for file in (ROOT/folder).rglob('*'):
            if not file.is_file() or '__pycache__' in file.parts or (file.suffix not in {'.py','.txt','.sh','.md'} and not file.name.startswith('Dockerfile.')):continue
            dest=package/file.relative_to(ROOT);dest.parent.mkdir(parents=True,exist_ok=True);shutil.copyfile(file,dest)
    for file in (ROOT/'09_UngDung_Web/server').glob('*.py'):
        dest=package/file.relative_to(ROOT);dest.parent.mkdir(parents=True,exist_ok=True);shutil.copyfile(file,dest)
    dest=package/trainer.relative_to(ROOT);dest.parent.mkdir(parents=True,exist_ok=True);shutil.copyfile(trainer,dest)
    for row in edu_val:copy_image(package,row)
    pool=[r for r in edu_val+sci if r['split']=='validation']
    write(package/'r16_data/parity_pool.json',pool)
    chosen=select_samples(pool,args.parity_n,seed=42)
    for row in chosen:copy_image(package,row)
    write(package/'r16_data/parity_samples.json',{'schema':SCHEMA,'seed':42,'greedy_tokens':GREEDY_TOKENS,
        'source_data_sha256':digest(package/'r16_data/parity_pool.json'),
        'samples':[{'id':r['id'],'dataset':r.get('dataset'),'image_path':r['image_path'],'prompt':build_prompt(r)} for r in chosen]})
    for name in ['smoke_data/parity_image.txt','smoke_data/parity_prompt.txt',parity_image]:
        dest=package/name;dest.parent.mkdir(parents=True,exist_ok=True);shutil.copyfile(args.r15/name,dest)
    for stage,files in adapters.items():
        for name,data in files.items():
            dest=package/'adapters'/stage/name;dest.parent.mkdir(parents=True,exist_ok=True);dest.write_bytes(data)
    write(package/'preparation_evidence/reference_cpu.json',read(args.cpu_evidence))
    by_dataset={}
    for r in chosen:by_dataset[r.get('dataset')]=by_dataset.get(r.get('dataset'),0)+1
    manifest={'created_at':datetime.now(ZoneInfo('Asia/Ho_Chi_Minh')).isoformat(),
        'purpose':'Validation-only evaluation: multi-sample parity, S0/S2/S3 at levels A/B/C, image-blind baseline, web latency. Not training, not Test.',
        'version':args.version,'release_manifest_sha256':digest(ROOT/active['manifest']),
        'trainer_data_sha256':TRAINED_DATA_SHA256,'validation_questions':len(edu_val),
        'parity_samples':len(chosen),'parity_samples_by_dataset':by_dataset,
        'adapters':{s:{'evidence_folder':ADAPTERS[s][0],'adapter_model_sha256':ADAPTERS[s][1]} for s in ADAPTERS},
        'evidence_archive_sha256':args.evidence_sha256,
        'single_parity_from':'r15 '+digest(args.r15/'gpu_smoke_manifest.json'),
        'reference_cpu_passed':True,'gpu_parity_passed':False,'test_rows':0,'base_model_weights_included':False,
        'files':{str(f.relative_to(package)):digest(f) for f in sorted(package.rglob('*')) if f.is_file()}}
    write(package/'gpu_smoke_manifest.json',manifest)
    with tarfile.open(archive,'w:gz') as tar:tar.add(package,arcname=package.name)
    (parent/(archive.name+'.sha256')).write_text(digest(archive)+'  '+archive.name+'\n')
    word=next((ROOT/'06_BaoCao/Main').glob('71*.docx'))
    shown=archive.relative_to(ROOT) if archive.is_relative_to(ROOT) else archive
    write(parent/'bundle_report.json',{'archive':str(shown),'archive_sha256':digest(archive),
        'bytes':archive.stat().st_size,'manifest_sha256':digest(package/'gpu_smoke_manifest.json'),
        'files':len(manifest['files']),'validation_questions':len(edu_val),'parity_samples':by_dataset,
        'test_rows':0,'cuda_executed':False,'source_release':active['release'],
        'source_word':str(word.relative_to(ROOT)),'source_word_sha256':digest(word)})
    print(json.dumps({'archive':str(archive),'MiB':round(archive.stat().st_size/2**20,2),
                      'validation':len(edu_val),'parity':by_dataset,'files':len(manifest['files'])},ensure_ascii=False))

if __name__=='__main__':main()
