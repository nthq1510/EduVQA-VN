"""Tạo gói chạy thử có số phiên bản từ mã nguồn và một tập mẫu nhỏ để kiểm tra máy GPU."""
from pathlib import Path
from collections import Counter
from datetime import datetime
from zoneinfo import ZoneInfo
from hashlib import sha256
import json
import shutil
import sys
import tarfile
import argparse
import re
ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT/'04_MaNguon_Code/teacher_aligned'))
from core import build_prompt,build_target,resolve_image_path
from recovery import training_row
from gpu_smoke import validate_rows
from vast.workflow import check_cpu_evidence

def read(p):
    """Đọc tệp JSON và trả về dữ liệu đã giải mã."""
    return json.loads(p.read_text())
def digest(p):
    """Tính SHA-256 trên toàn bộ nội dung tệp."""
    return sha256(p.read_bytes()).hexdigest()
def write(p,x):
    """Tạo thư mục cha nếu cần rồi ghi dữ liệu dưới dạng JSON."""
    p.parent.mkdir(parents=True,exist_ok=True);p.write_text(json.dumps(x,ensure_ascii=False,indent=2)+'\n')

def main():
    """Đóng gói các mẫu và bằng chứng CPU để chạy thử trên GPU rồi ghi số mẫu và mã băm."""
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--cpu-evidence',type=Path,required=True)
    parser.add_argument('--subset-source',type=Path,required=True,
        help='Previous sealed bundle: retain the exact 30 QA selection, never its old code.')
    parser.add_argument('--version',required=True,help='New explicit bundle version; never reuse an old run name.')
    parser.add_argument('--parent',type=Path,required=True,help='Directory for the new sealed bundle.')
    args=parser.parse_args()
    if not re.fullmatch(r'eduvqa_smoke_[A-Za-z0-9_]+',args.version):parser.error('Unsafe version name.')
    check_cpu_evidence(ROOT,args.cpu_evidence)
    parent=args.parent.resolve();package=parent/args.version
    archive=parent/(args.version+'.tar.gz')
    if package.exists() or archive.exists():parser.error('Version exists; never overwrite.')
    base=ROOT/'03_DuLieu/THUC_NGHIEM_CHINH'
    active=read(base/'active_experiment_release.json');release=read(ROOT/active['manifest'])
    release_dir=(ROOT/active['manifest']).parent
    for name,h in release['files'].items():
        if digest(release_dir/name)!=h:raise ValueError('Frozen release changed: '+name)
    for name,h in release['external_dependencies'].items():
        if digest(ROOT/name)!=h:raise ValueError('Frozen dependency changed: '+name)
    edu=read(ROOT/active['approved_train_validation_en']);sci=read(ROOT/active['scienceqa_train_validation'])
    old=read(args.subset_source/'gpu_smoke_manifest.json')
    for name,h in old['files'].items():
        source=(args.subset_source/name).resolve()
        if not source.is_relative_to(args.subset_source.resolve()) or digest(source)!=h:
            raise ValueError('Previous sealed bundle changed: '+name)
    edu_small=read(args.subset_source/'smoke_data/eduvqa.json')
    sci_small=read(args.subset_source/'smoke_data/scienceqa.json')
    if len(edu_small)!=24 or len(sci_small)!=6:raise ValueError('Expected original 24+6 QA.')
    for subset,full in [(edu_small,edu),(sci_small,sci)]:
        by_id={r['id']:r for r in full}
        if any(r!=by_id.get(r['id']) for r in subset):raise ValueError('Subset differs from frozen release.')
    for rows in [edu_small,sci_small]:validate_rows(rows)
    package.mkdir(parents=True)
    for folder in ['teacher_aligned','experiment_v4']:
        for file in (ROOT/'04_MaNguon_Code'/folder).rglob('*'):
            if not file.is_file() or '__pycache__' in file.parts or (file.suffix not in {'.py','.txt','.sh','.md'} and not file.name.startswith('Dockerfile.')):continue
            dest=package/file.relative_to(ROOT);dest.parent.mkdir(parents=True,exist_ok=True);shutil.copyfile(file,dest)
    for name,rows in [('eduvqa',edu_small),('scienceqa',sci_small)]:
        write(package/f'smoke_data/{name}.json',rows)
        for row in rows:
            target=(package/row['image_path']).resolve()
            if not target.is_relative_to(package.resolve()):raise ValueError('Unsafe image path.')
            source=resolve_image_path(row['image_path'],ROOT)
            if digest(source)!=row['image_sha256']:raise ValueError('Image changed: '+row['id'])
            target.parent.mkdir(parents=True,exist_ok=True);shutil.copyfile(source,target)
    (package/'smoke_data/parity_image.txt').write_text(edu_small[0]['image_path']+'\n')
    (package/'smoke_data/parity_prompt.txt').write_text(build_prompt(edu_small[0]))
    write(package/'preparation_evidence/reference_cpu.json',read(args.cpu_evidence))
    manifest={'created_at':datetime.now(ZoneInfo('Asia/Ho_Chi_Minh')).isoformat(),
        'purpose':'Technical smoke test only; not official training or benchmark.',
        'release_manifest_sha256':digest(ROOT/active['manifest']),
        'datasets':{'smoke_data/eduvqa.json':{'train':12,'validation':12},'smoke_data/scienceqa.json':{'train':4,'validation':2}},
        'selection':old['selection'],
        'version':args.version,'supersedes_manifest_sha256':digest(args.subset_source/'gpu_smoke_manifest.json'),
        'reference_cpu_passed':True,'gpu_parity_passed':False,'gpu_smoke_passed':False,
        'selected_ids':{n:[r['id'] for r in rows] for n,rows in [('eduvqa',edu_small),('scienceqa',sci_small)]},
        'test_rows':0,'model_weights_included':False,
        'files':{str(f.relative_to(package)):digest(f) for f in package.rglob('*') if f.is_file()}}
    write(package/'gpu_smoke_manifest.json',manifest)
    with tarfile.open(archive,'w:gz') as tar:tar.add(package,arcname=package.name)
    (parent/(archive.name+'.sha256')).write_text(digest(archive)+'  '+archive.name+'\n')
    write(parent/'bundle_report.json',{'archive':str(archive.relative_to(ROOT)),'archive_sha256':digest(archive),
         'bytes':archive.stat().st_size,'rows':30,'datasets':manifest['datasets'],'test_rows':0,'cuda_executed':False,
         'source_release':active['release'],'source_word':str(next((ROOT/'06_BaoCao/Main').glob('71*.docx')).relative_to(ROOT)),
         'source_word_sha256':digest(next((ROOT/'06_BaoCao/Main').glob('71*.docx')))})
    print(json.dumps({'archive':str(archive),'MiB':round(archive.stat().st_size/2**20,2),'EduVQA':24,'ScienceQA':6,'test':0},ensure_ascii=False))

if __name__=='__main__':main()
