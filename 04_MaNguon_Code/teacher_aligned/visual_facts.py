"""Đọc dữ kiện thị giác đã duyệt riêng cho Train và Validation rồi ghép vào đúng bản ghi."""
from datetime import date
from hashlib import sha256
import json
import re

def apply_reviewed_facts(rows, data_path, fact_path):
    """Ghép các chi tiết ảnh đã duyệt vào câu hỏi và trả về mã băm của tệp chứa các chi tiết đó."""
    raw = fact_path.read_bytes()
    payload = json.loads(raw)
    if payload.get('format') != 's3-fact-reviewed-v1':
        raise ValueError('Supply a frozen, named-reviewed S3-fact overlay.')
    if payload.get('data_sha256') != sha256(data_path.read_bytes()).hexdigest():
        raise ValueError('Visual facts overlay is bound to different training data.')
    mapping, approved = payload['mapping'], payload['approved']
    if any(row.get('split') not in {'train','validation'} for row in rows) or set(mapping) != {r['id'] for r in rows}:
        raise ValueError('Visual facts overlay must cover exactly Train and Validation.')
    if set(approved) != {key for keys in mapping.values() for key in keys}:
        raise ValueError('Visual facts approval does not cover the exact mapping.')
    facts = {}
    for key, record in approved.items():
        text, reviewer, day = (record.get(k,'').strip() for k in ('final_en','reviewer','review_date'))
        if (not re.fullmatch('[0-9a-f]{64}',key) or not text or not reviewer
                or re.search(r'[\r\n]|(?:Answer|Explanation|Instruction|Question|Visual facts):',text,re.I)):
            raise ValueError(f'Invalid reviewed visual fact: {key}')
        date.fromisoformat(day)
        facts[key] = text
    result = []
    for row in rows:
        keys = mapping[row['id']]
        if not keys or len(set(keys))!=len(keys):
            raise ValueError(f'Invalid fact mapping: {row["id"]}')
        context = ' '.join(facts[key] for key in keys)
        result.append(dict(row,question=row['question']+'\nVisual facts: '+context))
    return result, sha256(raw).hexdigest()
