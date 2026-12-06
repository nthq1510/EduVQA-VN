"""Đóng gói mã, adapter và ảnh Train/Validation đã duyệt để phân tích lỗi trên Validation."""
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

RESULTS_SHA256='2d760bebe5a4711b1babd2d546f3d7f7badad3233f4869231af976bab14cffd9'  # Mã băm của bản kết quả huấn luyện S2 và S3.
SEEDS=(42,43,44)
EXPECTED_ROWS={'train':625,'validation':131}                                         # Mã băm dùng để nhận diện bản dữ liệu 4.3.
REQUIRED_OPTIONS=['--prompt-style','--image-condition','--symbol-map','--adapter','--warmup']
FROM_R16=['preparation_evidence/reference_cpu.json','smoke_data/parity_image.txt','smoke_data/parity_prompt.txt']
EXTRA_CODE_FILES=['04_MaNguon_Code/teacher_aligned/symbol_map_t5_v1.json']
SETTINGS={'runs':['S0a','S0b','S3_seed42..44 original image','S3blank_seed42..44 white image'],
          'split':'validation','level':'A (reviewed English questions and references)','max_input':384,
          'max_new_tokens':192,'short_answer_new_tokens':32,'symbol_map':'t5-tags-v1 except S0b','source':'vast/run_diag.sh'}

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

def check_s3_adapters(runs_dir):
    """Kiểm tra bộ trọng số S3 đã chọn cho từng hạt giống và trả về đường dẫn, mã băm cùng vòng học tương ứng."""
    found={}
    for seed in SEEDS:
        best=runs_dir/f'S3_seed{seed}'/'best'
        for name in ('adapter_config.json','adapter_model.safetensors','selection.json'):
            if not (best/name).is_file():raise ValueError(f'S3 seed {seed} adapter file missing: {name}')
        complete=read(runs_dir/f'S3_seed{seed}'/'complete.json')
        if read(best/'selection.json')['epoch']!=complete['selected_epoch']:raise ValueError(f'S3 seed {seed}: selection differs from complete.json')
        found[seed]=dict(path=best,sha256=digest(best/'adapter_model.safetensors'),epoch=complete['selected_epoch'])
    return found

def main():
    """Dựng gói chẩn đoán từ bằng chứng CPU và trọng số đã chọn rồi ghi mã băm của gói nén."""
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--r16',type=Path,required=True,help='Sealed r16 folder: reuse its CPU evidence and single-sample parity input.')
    parser.add_argument('--s23-results',type=Path,required=True,help='Extracted r18 results folder (contains s23_runs/).')
    parser.add_argument('--results-archive',type=Path,required=True,help='s23_results.tar.gz, hash-checked before use.')
    parser.add_argument('--version',required=True)
    parser.add_argument('--parent',type=Path,required=True)
    args=parser.parse_args()
    if not re.fullmatch(r'eduvqa_r19_diag_[A-Za-z0-9_]+',args.version):parser.error('Unsafe version name.')
    if digest(args.results_archive)!=RESULTS_SHA256:raise ValueError('r18 results archive differs from the verified download.')
    old=read(args.r16/'gpu_smoke_manifest.json')
    parity_image=(args.r16/'smoke_data/parity_image.txt').read_text().strip()
    for name in FROM_R16+[parity_image]:
        if digest(args.r16/name)!=old['files'].get(name):raise ValueError('Sealed r16 file changed or missing: '+name)
    check_cpu_evidence(ROOT,args.r16/'preparation_evidence/reference_cpu.json')
    predict_source=(ROOT/'04_MaNguon_Code/teacher_aligned/predict.py').read_text(encoding='utf-8')
    missing=[o for o in REQUIRED_OPTIONS if "'"+o+"'" not in predict_source]
    if missing:raise ValueError('predict.py lacks options used by run_diag.sh: '+', '.join(missing))
    adapters=check_s3_adapters(args.s23_results/'s23_runs')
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
    for seed,info in adapters.items():
        for file in info['path'].iterdir():
            if file.is_file():
                dest=package/f's23_runs/S3_seed{seed}/best'/file.name;dest.parent.mkdir(parents=True,exist_ok=True);shutil.copyfile(file,dest)
    run_script=package/'04_MaNguon_Code/experiment_v4/vast/run_diag.sh'
    if not run_script.is_file():raise ValueError('run_diag.sh missing from the bundle.')
    manifest={'created_at':datetime.now(ZoneInfo('Asia/Ho_Chi_Minh')).isoformat(),
        'purpose':'Validation diagnostics: S0-a, S0-b, S3 and S3 with a blank image (seeds 42/43/44). No training, no Test.',
        'version':args.version,'release':active['release'],'release_manifest_sha256':digest(ROOT/active['manifest']),
        'eduvqa_data':str(data.relative_to(ROOT)),'eduvqa_data_sha256':digest(data),
        'train_rows':counts['train'],'validation_rows':counts['validation'],'images':len({r['image_path'] for r in rows}),
        'settings':SETTINGS,'r18_results_sha256':RESULTS_SHA256,
        's3_adapters':{str(s):{'sha256':i['sha256'],'selected_epoch':i['epoch']} for s,i in adapters.items()},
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
