"""Chuyển dữ liệu cục bộ sang định dạng huấn luyện hoặc đánh giá, giữ ảnh và nhãn nguồn tại chỗ."""
from __future__ import annotations
import argparse
import random
from pathlib import Path
from core import ROOT, read_json, write_json, sha256, audit_rows, resolve_image_path


def eduvqa(source: Path, root: Path, manifest: Path | None = None) -> list[dict]:
    """Chuẩn hóa các mẫu EduVQA, bổ sung thông tin ảnh từ danh mục nếu có và đặt ngôn ngữ tiếng Việt."""
    rows = read_json(source)
    images = {r['image_id']: r for r in read_json(manifest)} if manifest else {}
    hashes = {}
    for row in rows:
        path = resolve_image_path(row['image_path'], root=root)
        if not path.is_relative_to(root.resolve()) or not path.is_file():
            raise ValueError(f'Invalid image path: {path}')
        if path not in hashes:
            hashes[path] = sha256(path)
        if hashes[path] != row['image_sha256']:
            recorded = images.get(row['image_id'], {})
            consistent = (recorded.get('sha256') == hashes[path]
                and all(recorded.get(k) == row.get(k) for k in
                        ['image_path', 'source_group_id', 'split', 'reference_facts', 'reference_context']))
            if not consistent:
                raise ValueError(f'Image changed after splitting: {path}; inspect labels, do not overwrite hashes blindly.')
            row['previous_record_image_sha256'] = row['image_sha256']
            row['image_sha256'] = hashes[path]
            row['hash_reconciliation'] = 'matched explicit manifest, source group and reference facts after expert verification'
        row['dataset'] = 'eduvqa'
        row['language'] = 'vi'
    return rows


def scienceqa(folder: Path) -> list[dict]:
    """Đọc câu hỏi, ảnh và cách chia tập ScienceQA rồi chuyển về dạng bản ghi dùng chung."""
    problems = read_json(folder / 'problems.json')
    splits = read_json(folder / 'pid_splits.json')
    rows = []
    for split, ids in splits.items():
        if split not in {'train', 'val', 'test'}:
            continue
        for pid in ids:
            r = problems[str(pid)]
            if not r.get('image'):
                continue  # Chỉ đánh giá phần ScienceQA có ảnh để phù hợp với đầu vào của mô hình.
            path = folder / 'images' / split / str(pid) / r['image']
            if not path.is_file():
                raise FileNotFoundError(path)
            rows.append({'id': f'scienceqa_{pid}', 'dataset': 'scienceqa', 'language': 'en',
                'split': 'validation' if split == 'val' else split,
                'source_group_id': f'scienceqa_{pid}', 'image_path': str(path.resolve()),
                'image_sha256': sha256(path), 'question': r['question'], 'choices': r['choices'],
                'hint': r.get('hint', ''), 'answer': chr(65 + r['answer']),
                'explanation': r.get('solution', ''), 'answer_type': 'choice',
                'human_reviewed': True, 'reviewer_count': 1, 'reviewers': ['ScienceQA source annotations']})
    return rows


def vqav2(questions: Path, annotations: Path, images: Path, split: str, limit: int) -> list[dict]:
    """Ghép câu hỏi VQAv2 với nhãn theo mã câu hỏi và tạo bản ghi tiếng Anh theo tập."""
    qs = {q['question_id']: q for q in read_json(questions)['questions']}
    anns = read_json(annotations)['annotations']
    if limit:
        anns = random.Random(42).sample(anns, min(limit, len(anns)))
    rows = []
    for a in sorted(anns, key=lambda x: x['question_id']):
        q = qs[a['question_id']]
        prefix = 'train2014' if split == 'train' else 'val2014'
        path = images / f'COCO_{prefix}_{a["image_id"]:012d}.jpg'
        if not path.is_file():
            raise FileNotFoundError(path)
        rows.append({'id': str(a['question_id']), 'question_id': a['question_id'],
            'dataset': 'vqav2', 'language': 'en', 'split': split,
            'source_group_id': f'coco_{a["image_id"]}', 'image_path': str(path.resolve()),
            'image_sha256': sha256(path), 'question': q['question'],
            'answer': a['multiple_choice_answer'], 'explanation': '',
            'answers': [x['answer'] for x in a['answers']], 'annotation': a})
    return rows


def main() -> None:
    """Chuyển bộ dữ liệu được chọn sang định dạng chung và ghi báo cáo kiểm tra nguồn."""
    p = argparse.ArgumentParser()
    p.add_argument('dataset', choices=['eduvqa', 'scienceqa', 'vqav2'])
    p.add_argument('--source', type=Path, help='EduVQA JSON file or ScienceQA folder; required for those datasets.')
    p.add_argument('--root', type=Path, default=ROOT)
    p.add_argument('--manifest', type=Path, help='Explicit authority for stale record hashes; facts/group must also match.')
    p.add_argument('--questions', type=Path)
    p.add_argument('--annotations', type=Path)
    p.add_argument('--images', type=Path)
    p.add_argument('--split', choices=['train', 'validation'], default='validation')
    p.add_argument('--limit', type=int, default=50000)
    p.add_argument('--output', type=Path, required=True)
    a = p.parse_args()
    if a.output.exists():
        p.error('Output already exists; choose a new versioned filename.')
    if a.dataset in {'eduvqa', 'scienceqa'} and a.source is None:
        p.error('--source is required; the frozen release is chosen via active_experiment_release.json.')
    if a.dataset == 'eduvqa':
        rows = eduvqa(a.source, a.root, a.manifest)
    elif a.dataset == 'scienceqa':
        rows = scienceqa(a.source)
    else:
        if not all([a.questions, a.annotations, a.images]):
            p.error('VQAv2 requires --questions --annotations --images.')
        rows = vqav2(a.questions, a.annotations, a.images, a.split, a.limit)
    audit = audit_rows(rows)
    write_json(a.output, rows)
    write_json(a.output.with_suffix('.audit.json'), {'audit': audit, 'source_sha256':
               sha256(a.source) if a.source and a.source.is_file() else None,
               'manifest_sha256': sha256(a.manifest) if a.manifest else None,
               'reconciled_record_ids': [r['id'] for r in rows if r.get('hash_reconciliation')],
               'subset': 'image-bearing only' if a.dataset == 'scienceqa' else 'seed42 subset' if a.dataset == 'vqav2' else 'existing grouped splits'})
    print(audit)


if __name__ == '__main__':
    main()
