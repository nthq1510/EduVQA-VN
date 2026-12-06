"""Xuất phiếu duyệt bản dịch Train và Validation, kiểm quyết định rồi nhập các bản dịch đã duyệt."""
from __future__ import annotations
import argparse
import csv
import hashlib
import json
from pathlib import Path
from core import read_json, write_json, sha256
from recovery import check_translation, translation_digest, translation_review_valid

COLUMNS = ['id', 'split', 'source_sha256', 'image_path', 'question_vi', 'answer_vi', 'explanation_vi',
           'question_en', 'answer_en', 'explanation_en', 'status', 'reviewer', 'reviewed_at', 'notes']


def source_digest(row):
    """Băm các trường nguồn của mẫu để phát hiện thay đổi sau khi lập phiếu duyệt."""
    fields = ['id', 'split', 'image_path', 'image_sha256', 'source_group_id', 'question', 'answer',
              'explanation', 'choices', 'hint']
    return hashlib.sha256(json.dumps({k: row.get(k) for k in fields}, ensure_ascii=False,
                                     sort_keys=True).encode()).hexdigest()


def prepare_sheet(rows, path: Path, drafts=None):
    """Tạo phiếu duyệt mới và kiểm tra bản nháp khớp với nội dung nguồn tiếng Việt."""
    if path.exists():
        raise ValueError('Review sheet exists; use a new version.')
    drafts = {r['id']: r for r in (drafts or [])}
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open('w', encoding='utf-8-sig', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=COLUMNS, delimiter='\t')
        writer.writeheader()
        for row in rows:
            if row['split'] not in {'train', 'validation'}:
                continue
            draft = drafts.get(row['id'], {})
            if draft and any(draft.get(f + '_vi') != row.get(f, '') for f in ['question', 'answer', 'explanation']):
                raise ValueError(f'{row["id"]}: draft does not match Vietnamese source.')
            writer.writerow({'id': row['id'], 'split': row['split'], 'source_sha256': source_digest(row),
                'image_path': row['image_path'], 'question_vi': row['question'], 'answer_vi': row['answer'],
                'explanation_vi': row.get('explanation', ''), 'question_en': draft.get('question', ''),
                'answer_en': draft.get('answer', ''), 'explanation_en': draft.get('explanation', ''),
                'status': 'pending', 'reviewer': '', 'reviewed_at': '', 'notes': 'Needs human semantic review. ' +
                '; '.join(f'{e["field"]}: {e["error"]}' for e in draft.get('translation_errors', []))})


def apply_sheet(rows, path: Path):
    """Đối chiếu phiếu với các mẫu Train và Validation rồi trả về dữ liệu đã áp dụng bản dịch được duyệt."""
    expected = {r['id']: r for r in rows if r['split'] in {'train', 'validation'}}
    with path.open(encoding='utf-8-sig', newline='') as stream:
        records = list(csv.DictReader(stream, delimiter='\t'))
    if len(records) != len(expected) or {r['id'] for r in records} != set(expected):
        raise ValueError('Review must cover exactly Train/Validation IDs once; Test cannot be imported.')
    output = []
    for record in records:
        row = expected[record['id']]
        if record['split'] != row['split'] or record['source_sha256'] != source_digest(row):
            raise ValueError(f'{row["id"]}: source/split changed after export.')
        if any(record[f + '_vi'] != row.get(f, '') for f in ['question', 'answer', 'explanation']):
            raise ValueError(f'{row["id"]}: original Vietnamese fields were edited.')
        if record['status'] != 'approved' or not record['reviewer'].strip() or not record['reviewed_at'].strip():
            raise ValueError(f'{row["id"]}: translation has not been explicitly approved by a named reviewer.')
        result = dict(row)
        for field in ['question', 'answer', 'explanation']:
            result[field + '_vi'] = row.get(field, '')
            result[field] = record[field + '_en'].strip()
            check_translation(row.get(field, ''), result[field], 'English', field)
        if row.get('choices') or row.get('hint'):
            raise ValueError('This review sheet supports open EduVQA rows only; review choices/hint separately.')
        result.update(language='en', translation_reviewed=True,
            translation_review={'status': 'approved', 'reviewer': record['reviewer'].strip(),
                'reviewed_at': record['reviewed_at'].strip(), 'content_sha256': translation_digest(result),
                'source_row_sha256': source_digest(row), 'review_sheet_sha256': sha256(path)})
        if not translation_review_valid(result):
            raise ValueError(f'{row["id"]}: invalid review timestamp; include timezone, e.g. +07:00.')
        output.append(result)
    return output


def main():
    """Lập phiếu duyệt hoặc xuất dữ liệu theo phiếu cùng thông tin xác minh nguồn."""
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('mode', choices=['prepare', 'apply'])
    p.add_argument('--data', type=Path, required=True)
    p.add_argument('--sheet', type=Path, required=True)
    p.add_argument('--draft', type=Path)
    p.add_argument('--output', type=Path)
    a = p.parse_args()
    rows = read_json(a.data)
    if a.mode == 'prepare':
        prepare_sheet(rows, a.sheet, read_json(a.draft) if a.draft else None)
        print('Train/Validation sheet exported; all rows remain pending.')
    else:
        if a.output is None or a.output.exists():
            p.error('Supply a new --output path; no overwrites.')
        output = apply_sheet(rows, a.sheet)
        write_json(a.output, output)
        write_json(a.output.with_suffix('.review.json'), {'source_sha256': sha256(a.data),
            'sheet_sha256': sha256(a.sheet), 'n': len(output), 'test_included': False,
            'status': 'named_approval_recorded; semantic review relies on the actual reviewer'})
        print(f'Wrote {len(output)} Train/Validation rows; no Test rows.')


if __name__ == '__main__':
    main()
