"""Tạo gói suy luận từ câu hỏi đã tách nhãn, ảnh, sáu adapter và hồ sơ đối chiếu. Ảnh Validation phục vụ riêng cho phép đo độ trễ web."""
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
ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT/'04_MaNguon_Code/teacher_aligned'))
sys.path.insert(0, str(ROOT/'04_MaNguon_Code/experiment_v4'))
from core import resolve_image_path
from vast.workflow import check_cpu_evidence

RESULTS_SHA256 = '2d760bebe5a4711b1babd2d546f3d7f7badad3233f4869231af976bab14cffd9'  # Mã băm của gói kết quả huấn luyện chứa các adapter.
SEEDS = (42, 43, 44)
TEST_EXPECTED = {'rows': 137, 'groups': 35, 'images': 49}
INPUT_FIELDS = {'dataset', 'id', 'image_id', 'image_path', 'image_sha256', 'language', 'question', 'question_vi',
                'source_group_id', 'split'}
REQUIRED_OPTIONS = ['--prompt-style', '--image-condition', '--symbol-map', '--adapter', '--warmup', '--confirm-test',
                    '--machine-question-translation', '--to-vietnamese', '--translator', '--translator-revision']
# Loại mã sửa nhãn vì nội dung tham chiếu có thể nằm ngay trong tệp nguồn.
EXCLUDED_CODE = {'04_MaNguon_Code/experiment_v4/sgk_fix_4_3.py'}
FROM_R16 =['preparation_evidence/reference_cpu.json', 'smoke_data/parity_image.txt', 'smoke_data/parity_prompt.txt']
EXTRA_FILES = ['04_MaNguon_Code/teacher_aligned/symbol_map_t5_v1.json', '09_UngDung_Web/server/app.py',
               '09_UngDung_Web/server/measure_latency.py', '07_BienBan_TraoDoi/QUYET_DINH_CHAY_TEST_2026-11-26.md']
SETTINGS = {'runs': ['S0b', 'S2_seed42..44', 'S3_seed42..44', 'S3_seed42..44 blank image'], 'levels': ['A', 'C'],
            'split': 'test', 'max_input': 384, 'max_new_tokens': 192, 'short_answer_new_tokens': 32,
            'symbol_map': 't5-tags-v1 except S0b', 'translator_level_C': 'vinai vi2en ae7baa85da07dbe8e23ac26a9f5ef560c17e2138',
            'latency': 'web /api/ask, S3 seed 42, 30 Validation questions, seed 42, 2 warm-ups',
            'optional': 'Qwen2-VL-7B zero-shot, Vietnamese question (qwen_test.py)', 'source': 'vast/run_test.sh'}


def read(p):
    """Đọc tệp JSON và trả về dữ liệu đã giải mã."""
    return json.loads(Path(p).read_text(encoding='utf-8'))
def digest(p):
    """Tính SHA-256 trên toàn bộ nội dung tệp."""
    return sha256(Path(p).read_bytes()).hexdigest()
def write(p, x):
    """Tạo thư mục cha nếu cần rồi ghi dữ liệu dưới dạng JSON."""
    p.parent.mkdir(parents=True, exist_ok=True); p.write_text(json.dumps(x, ensure_ascii=False, indent=2)+'\n', encoding='utf-8')


def copy(package, relative, source=None):
    """Chép tệp còn thiếu đến đường dẫn tương đối đã kiểm tra trong gói."""
    target = (package/relative).resolve()
    if not target.is_relative_to(package.resolve()):
        raise ValueError('Unsafe path: '+str(relative))
    target.parent.mkdir(parents=True, exist_ok=True)
    if not target.exists():
        shutil.copyfile(source or ROOT/relative, target)


def check_adapters(runs_dir):
    """Thu thập bộ trọng số S2 và S3 cho từng hạt giống sau khi kiểm tra các tệp kết quả."""
    found = {}
    for stage in ('S2', 'S3'):
        for seed in SEEDS:
            name = f'{stage}_seed{seed}'
            best = runs_dir/name/'best'
            for f in ('adapter_config.json', 'adapter_model.safetensors', 'selection.json'):
                if not (best/f).is_file():
                    raise ValueError(f'{name} adapter file missing: {f}')
            complete = read(runs_dir/name/'complete.json')
            if read(best/'selection.json')['epoch'] != complete['selected_epoch']:
                raise ValueError(f'{name}: selection differs from complete.json')
            found[name] = dict(path=best, sha256=digest(best/'adapter_model.safetensors'), epoch=complete['selected_epoch'])
    return found


def main():
    """Tạo gói suy luận trên tập Test và ghi báo cáo để đối chiếu tệp nén."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--r16', type=Path, required=True, help='Sealed r16 folder (CPU evidence, parity input).')
    parser.add_argument('--s23-results', type=Path, required=True, help='Extracted r18 results folder (contains s23_runs/).')
    parser.add_argument('--results-archive', type=Path, required=True, help='r18 s23_results.tar.gz, hash-checked.')
    parser.add_argument('--test-inputs', type=Path, required=True, help='Folder written by prepare_test_eval_inputs.py.')
    parser.add_argument('--version', required=True)
    parser.add_argument('--parent', type=Path, required=True)
    args = parser.parse_args()
    if not re.fullmatch(r'eduvqa_r28_test_[A-Za-z0-9_]+', args.version):
        parser.error('Unsafe version name.')
    if digest(args.results_archive) != RESULTS_SHA256:
        raise ValueError('r18 results archive differs from the verified download.')
    old = read(args.r16/'gpu_smoke_manifest.json')
    parity_image = (args.r16/'smoke_data/parity_image.txt').read_text().strip()
    for name in FROM_R16+[parity_image]:
        if digest(args.r16/name) != old['files'].get(name):
            raise ValueError('Sealed r16 file changed or missing: '+name)
    check_cpu_evidence(ROOT, args.r16/'preparation_evidence/reference_cpu.json')
    predict_source = (ROOT/'04_MaNguon_Code/teacher_aligned/predict.py').read_text(encoding='utf-8')
    missing = [o for o in REQUIRED_OPTIONS if "'"+o+"'" not in predict_source]
    if missing:
        raise ValueError('predict.py lacks options used by run_test.sh: '+', '.join(missing))
    adapters = check_adapters(args.s23_results/'s23_runs')

    # Đối chiếu câu hỏi với hồ sơ tách nhãn trước khi chép.
    report = read(args.test_inputs/'preparation_report.json')
    test_file = args.test_inputs/'test_inputs_en.json'
    if digest(test_file) != report['output_sha256']['test_inputs_en.json'] or report['test_reference_files_read']:
        raise ValueError('Staged Test inputs differ from their preparation report.')
    test_rows = read(test_file)
    if sorted({k for r in test_rows for k in r} - INPUT_FIELDS):
        raise ValueError('Test inputs carry label fields.')
    counts = {'rows': len(test_rows), 'groups': len({r['source_group_id'] for r in test_rows}),
              'images': len({r['image_path'] for r in test_rows})}
    if counts != TEST_EXPECTED:
        raise ValueError(f'Unexpected Test inputs {counts}.')

    base = ROOT/'03_DuLieu/THUC_NGHIEM_CHINH'
    active = read(base/'active_experiment_release.json')
    if active['release'] != '4.3-sgk-fix':
        raise ValueError('The active release must be 4.3-sgk-fix.')
    release = read(ROOT/active['manifest']); release_dir = (ROOT/active['manifest']).parent
    for name, h in release['files'].items():
        if digest(release_dir/name) != h:
            raise ValueError('Frozen release changed: '+name)
    validation_file = ROOT/active['approved_train_validation_en']
    val_rows = read(validation_file)
    if any(r['split'] not in {'train', 'validation'} for r in val_rows):
        raise ValueError('The latency data file must not contain Test rows.')

    parent = args.parent.resolve(); package = parent/args.version; archive = parent/(args.version+'.tar.gz')
    if package.exists() or archive.exists():
        parser.error('Version exists; never overwrite.')
    package.mkdir(parents=True)
    for folder in ['04_MaNguon_Code/teacher_aligned', '04_MaNguon_Code/experiment_v4']:
        for file in (ROOT/folder).rglob('*'):
            if not file.is_file() or '__pycache__' in file.parts or (
                    file.suffix not in {'.py', '.txt', '.sh', '.md'} and not file.name.startswith('Dockerfile.')):
                continue
            if file.relative_to(ROOT).as_posix() in EXCLUDED_CODE:
                continue
            copy(package, file.relative_to(ROOT))
    for name in EXTRA_FILES:
        copy(package, name)
    copy(package, 'test_inputs/test_inputs_en.json', test_file)
    copy(package, 'test_inputs/preparation_report.json', args.test_inputs/'preparation_report.json')
    for row in test_rows:
        source = resolve_image_path(row['image_path'], ROOT)
        if digest(source) != row['image_sha256']:
            raise ValueError('Test image changed: '+row['id'])
        copy(package, row['image_path'], source)
    copy(package, validation_file.relative_to(ROOT))
    for row in val_rows:
        if row['split'] == 'validation':
            source = resolve_image_path(row['image_path'], ROOT)
            if digest(source) != row['image_sha256']:
                raise ValueError('Validation image changed: '+row['id'])
            copy(package, row['image_path'], source)
    for name in FROM_R16+[parity_image]:
        copy(package, name, args.r16/name)
    for name, info in adapters.items():
        for file in info['path'].iterdir():
            if file.is_file():
                copy(package, f's23_runs/{name}/best/{file.name}', file)
    for path in package.rglob('*'):
        lowered = str(path.relative_to(package)).lower()
        if any(x in lowered for x in ('test_references', 'giu_lai', 'key.json', 'tham_chieu', 'phieu')):
            raise ValueError('Label material must never enter the bundle: '+lowered)
    # Tìm mã câu hỏi trong các tệp còn lại để phát hiện nhãn ghi trực tiếp trong mã.
    test_ids = {r['id'] for r in test_rows}
    for path in package.rglob('*'):
        if path.is_file() and path.suffix in {'.py', '.md', '.txt', '.sh', '.json', '.jsonl'} and path.parent.name != 'test_inputs':
            text = path.read_text(encoding='utf-8', errors='ignore')
            leaked = sorted(i for i in test_ids if i in text)
            if leaked:
                raise ValueError(f'{path.relative_to(package)} mentions Test ids, e.g. {leaked[:3]}')
    if not (package/'04_MaNguon_Code/experiment_v4/vast/run_test.sh').is_file():
        raise ValueError('run_test.sh missing from the bundle.')
    manifest = {'created_at': datetime.now(ZoneInfo('Asia/Ho_Chi_Minh')).isoformat(),
        'purpose': 'Test evaluation, run once: S0-b, S2, S3, S3 blank at levels A and C; web latency; optional Qwen2-VL.',
        'version': args.version, 'release': active['release'], 'release_manifest_sha256': digest(ROOT/active['manifest']),
        'test_inputs': {**counts, 'sha256': digest(test_file), 'labels_included': False},
        'latency_data': str(validation_file.relative_to(ROOT)), 'latency_data_sha256': digest(validation_file),
        'settings': SETTINGS, 'r18_results_sha256': RESULTS_SHA256,
        'adapters': {n: {'sha256': i['sha256'], 'selected_epoch': i['epoch']} for n, i in adapters.items()},
        'single_parity_from': 'r16 '+digest(args.r16/'gpu_smoke_manifest.json'),
        'reference_cpu_passed': True, 'gpu_parity_passed': False, 'base_model_weights_included': False,
        'files': {str(f.relative_to(package)): digest(f) for f in sorted(package.rglob('*')) if f.is_file()}}
    write(package/'gpu_smoke_manifest.json', manifest)
    with tarfile.open(archive, 'w:gz') as tar:
        tar.add(package, arcname=package.name)
    (parent/(archive.name+'.sha256')).write_text(digest(archive)+'  '+archive.name+'\n')
    shown = archive.relative_to(ROOT) if archive.is_relative_to(ROOT) else archive
    write(parent/'bundle_report.json', {'archive': str(shown), 'archive_sha256': digest(archive),
        'bytes': archive.stat().st_size, 'manifest_sha256': digest(package/'gpu_smoke_manifest.json'),
        'files': len(manifest['files']), 'test_inputs': manifest['test_inputs'],
        'adapters': manifest['adapters'], 'cuda_executed': False, 'source_release': active['release']})
    print(json.dumps({'archive': str(shown), 'MiB': round(archive.stat().st_size/2**20, 2), **counts,
                      'files': len(manifest['files'])}, ensure_ascii=False))


if __name__ == '__main__':
    main()
