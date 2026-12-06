"""Tạo trọng số theo token cho phần đáp án trong chuỗi đích dùng để huấn luyện Flan-T5."""
import torch
from core import build_target

def answer_token_weights(row, tokenizer, label_ids, symbol_map, multiplier):
    """Gán trọng số cho từng token của chuỗi đích và báo lỗi nếu không nhận diện được phần đáp án."""
    target = build_target(row, symbol_map=symbol_map)
    start = len('Answer: ')
    end = target.index('\nExplanation:')
    encoded = tokenizer(target, truncation=False, return_offsets_mapping=True)
    if list(label_ids) != encoded.input_ids:
        raise ValueError(f'{row["id"]}: answer mask tokenization differs from labels.')
    weights = torch.ones(len(label_ids), dtype=torch.float32)
    for index, (left, right) in enumerate(encoded.offset_mapping):
        if right <= start or left >= end or right <= left:
            continue
        if target[left:start].strip() or target[end:right].strip():
            raise ValueError(f'{row["id"]}: token crosses the answer field boundary.')
        weights[index] = multiplier
    if not weights.ne(1).any():
        raise ValueError(f'{row["id"]}: no answer tokens identified.')
    return weights
