"""Tách câu hỏi Test khỏi tham chiếu và chuẩn bị các cặp Validation của ScienceQA dùng đối chiếu mô hình."""
import argparse
from pathlib import Path
import sys

from protocol_audit import ROOT, digest, read, release_file, write

sys.path.insert(0, str(ROOT / '04_MaNguon_Code/teacher_aligned'))
from core import audit_rows, build_prompt, resolve_image_path
from parity_multi import GREEDY_TOKENS, SCHEMA, select_samples

BASE = '03_DuLieu/THUC_NGHIEM_CHINH'
TRANSLATIONS = '08_ChuanBi_Mac_2026-11-01/03_Dich_Chuan_Test/test_questions_en_locked.json'
TRANSLATIONS_SHA = 'a9666fb4da95184f9ecbfb354d96125bf5680ac5ad9ee20de319e9794782e693'
RELEASE_SHA = '0140f5154af43dc975363050861f4f1c6774dc1b606e5e918a2619ebf3278f2e'


def require(condition, message):
    """Báo lỗi với thông điệp đã cho khi điều kiện kiểm tra không đạt."""
    if not condition:
        raise ValueError(message)


def main():
    """Xuất câu hỏi Test tách khỏi đáp án và các mẫu ScienceQA dùng để đối chiếu mô hình."""
    import json

    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--output', required=True, type=Path)
    out = p.parse_args().output
    if out.exists():
        p.error('Choose a new staging directory.')
    active = read(ROOT / BASE / 'active_experiment_release.json')
    manifest_path = ROOT / active['manifest']
    require(active['release'] == '4.3-sgk-fix' and digest(manifest_path) == RELEASE_SHA,
            'Expected the sealed release 4.3-sgk-fix.')
    manifest = read(manifest_path)
    inputs = release_file(ROOT / active['splits_directory'] / 'test_inputs.jsonl',
                          manifest_path, manifest)
    image_index = release_file(ROOT / active['images'], manifest_path, manifest)
    group_path = ROOT / BASE / 'split_groups.json'
    science_path = ROOT / active['scienceqa_train_validation']
    for path in (group_path, science_path):
        require(digest(path) == manifest['external_dependencies'][path.relative_to(ROOT).as_posix()],
                f'Frozen dependency differs: {path.name}')
    require(digest(ROOT / TRANSLATIONS) == TRANSLATIONS_SHA, 'Locked translations differ.')
    questions = [json.loads(line) for line in inputs.read_text().splitlines() if line.strip()]
    locked = read(ROOT / TRANSLATIONS)
    by_id = {r['id']: r for r in locked}
    require(len(questions) == len(locked) == len(by_id) == manifest['split_qa']['test']
            and set(by_id) == {r['id'] for r in questions}, 'Test translation IDs differ.')

    groups = {im: group for group, v in read(group_path).items() if v['split'] == 'test'
              for im in v['image_ids']}
    images = {r['image_path']: r for r in read(image_index)['images']}
    image_hashes = {}

    def check_image(path, expected):
        """Đối chiếu mã băm ảnh với bản đã khóa và dùng lại kết quả khi gặp cùng đường dẫn."""
        if path not in image_hashes:
            image_hashes[path] = digest(resolve_image_path(path, ROOT))
        require(image_hashes[path] == expected, f'Frozen image differs: {path}')

    rows = []
    for q in questions:
        require(set(q) == {'id', 'image', 'question'}, 'Unexpected Test input columns.')
        en, image = by_id[q['id']], images[q['image']]
        require(q['question'] == en['question_vi'] and bool(en['question_en'].strip()),
                f'Locked question text differs: {q["id"]}')
        check_image(q['image'], image['sha256'])
        rows.append(dict(id=q['id'], image_id=image['image_id'],
                         source_group_id=groups[image['image_id']], split='test',
                         dataset='eduvqa', language='en', image_path=q['image'],
                         image_sha256=image['sha256'], question=en['question_en'],
                         question_vi=en['question_vi']))
    row_audit = audit_rows(rows)

    science = read(science_path)
    require(all(r['dataset'] == 'scienceqa' and r['split'] in {'train', 'validation'}
                for r in science), 'Unexpected ScienceQA parity source.')
    chosen = select_samples(science, 80, seed=42)
    require(len({r['id'] for r in chosen}) == 80, 'Duplicate parity IDs.')
    for r in chosen:
        check_image(r['image_path'], r['image_sha256'])

    out.mkdir(parents=True)
    write(out / 'test_inputs_en.json', rows)
    write(out / 'parity_samples.json', {
        'schema': SCHEMA, 'seed': 42, 'greedy_tokens': GREEDY_TOKENS,
        'source_data_sha256': digest(science_path),
        'samples': [dict(id=r['id'], dataset=r['dataset'], image_path=r['image_path'],
                         image_sha256=r['image_sha256'], prompt=build_prompt(r)) for r in chosen],
    })
    write(out / 'preparation_report.json', {
        'release': manifest['release'], 'test_rows': row_audit['n'],
        'test_source_groups': len({r['source_group_id'] for r in rows}),
        'test_images': len({r['image_path'] for r in rows}),
        'parity_pairs_scienceqa_validation': len(chosen),
        'parity_images': len({r['image_path'] for r in chosen}),
        'input_sha256': {p.relative_to(ROOT).as_posix(): digest(p)
                         for p in (manifest_path, inputs, image_index, group_path,
                                   science_path, ROOT / TRANSLATIONS)},
        'output_sha256': {p.name: digest(p) for p in sorted(out.glob('*.json'))},
        'test_reference_files_read': False, 'test_inference_executed': False,
        'cuda_executed': False, 'gpu_bundle_built': False,
    })


if __name__ == '__main__':
    main()
