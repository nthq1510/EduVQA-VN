"""Tính độ lệch tensor và mức nhiễu số từ các cặp đầu ra. Tổng hợp kết quả theo mẫu và ngưỡng đối chiếu."""
from __future__ import annotations
import torch

RATIO_GRID = (0.1, 0.25, 0.5, 1.0)


def tensor_metrics(actual, reference):
    """Tính chênh lệch hai tensor cùng kích thước bằng số thực FP32."""
    a, r = actual.float().flatten(), reference.float().flatten()
    diff = a - r
    norm = r.norm().item()
    denominator = a.norm().item() * norm
    return {'max_abs': diff.abs().max().item(), 'mean_abs': diff.abs().mean().item(),
            'relative_l2': diff.norm().item() / norm if norm > 0 else None,
            'cosine': (a @ r).item() / denominator if denominator > 0 else None}


def sample_record(sample_id, prefix, reference_prefix, exact_prefix, logits, reference_logits,
                  tokens, reference_tokens):
    """Ghi độ lệch và so dãy token từ hai lần giải mã tham lam trên cùng một mẫu."""
    if not (tuple(prefix.shape) == tuple(reference_prefix.shape) == tuple(exact_prefix.shape)
            and tuple(logits.shape) == tuple(reference_logits.shape)):
        raise ValueError(f'{sample_id}: shape mismatch.')
    floor = (exact_prefix.float() - reference_prefix.float()).abs()
    error = (prefix.float() - reference_prefix.float()).abs()
    floor_max, floor_mean = floor.max().item(), floor.mean().item()
    measurable = floor_max > 0 and floor_mean > 0
    n = min(len(tokens), len(reference_tokens))
    return {'id': sample_id, 'prefix': tensor_metrics(prefix, reference_prefix),
            'logits': tensor_metrics(logits, reference_logits),
            'noise_floor_max_abs': floor_max, 'noise_floor_mean_abs': floor_mean,
            'max_ratio': error.max().item() / floor_max if measurable else None,
            'mean_ratio': error.mean().item() / floor_mean if measurable else None,
            'top1_match': int(logits.float().argmax(-1).flatten()[0]) == int(reference_logits.float().argmax(-1).flatten()[0]),
            'greedy_sequence_match': len(tokens) == len(reference_tokens) and list(tokens) == list(reference_tokens),
            'greedy_prefix_length': next((i for i in range(n) if tokens[i] != reference_tokens[i]), n)}


def passes(record, ratio):
    """Chỉ chấp nhận khi đo được cả hai tỉ số và chúng đều nằm trong ngưỡng."""
    return record['max_ratio'] is not None and record['max_ratio'] <= ratio \
        and record['mean_ratio'] <= ratio


def wilson(k, n, z=1.96):
    """Tính khoảng Wilson cho tỉ lệ và trả về hai giá trị trống khi không có quan sát."""
    if n == 0:
        return [None, None]
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * ((p * (1 - p) / n + z * z / (4 * n * n)) ** .5) / d
    return [round(max(0.0, c - h), 4), round(min(1.0, c + h), 4)]


def summarize(records, grid=RATIO_GRID):
    """Tính cả mẫu không đo được nền nhiễu là không đạt để tránh làm đẹp kết quả."""
    n = len(records)
    if n == 0:
        raise ValueError('No samples.')
    def column(key, sub=None):
        """Lấy các giá trị có dữ liệu của một trường hoặc trường con trong danh sách bản ghi."""
        values = [(r[key][sub] if sub else r[key]) for r in records]
        return [v for v in values if v is not None]
    def spread(values):
        """Tóm tắt phân bố bằng số mẫu, cực trị, phần tử giữa và trung bình."""
        values = sorted(values)
        return {'n': len(values), 'min': values[0], 'median': values[len(values) // 2], 'max': values[-1],
                'mean': sum(values) / len(values)} if values else None
    sensitivity = []
    for ratio in grid:
        k = sum(passes(r, ratio) for r in records)
        sensitivity.append({'ratio_limit': ratio, 'passed': k, 'n': n, 'rate': round(k / n, 4),
                            'wilson_95ci': wilson(k, n)})
    top1 = sum(r['top1_match'] for r in records)
    seq = sum(r['greedy_sequence_match'] for r in records)
    return {'n': n, 'sensitivity': sensitivity,
            'max_ratio': spread(column('max_ratio')), 'mean_ratio': spread(column('mean_ratio')),
            'prefix_relative_l2': spread(column('prefix', 'relative_l2')),
            'prefix_cosine': spread(column('prefix', 'cosine')),
            'logits_max_abs': spread(column('logits', 'max_abs')),
            'logits_relative_l2': spread(column('logits', 'relative_l2')),
            'logits_cosine': spread(column('logits', 'cosine')),
            'top1_match': {'k': top1, 'n': n, 'rate': round(top1 / n, 4), 'wilson_95ci': wilson(top1, n)},
            'greedy_sequence_match': {'k': seq, 'n': n, 'rate': round(seq / n, 4), 'wilson_95ci': wilson(seq, n)},
            'unmeasurable_noise_floor': [r['id'] for r in records if r['max_ratio'] is None],
            'worst_by_max_ratio': [r['id'] for r in sorted(
                (r for r in records if r['max_ratio'] is not None), key=lambda r: -r['max_ratio'])[:5]]}


def verdict(summary, ratio=0.25, minimum_rate=1.0):
    """Áp ngưỡng đã định cho mọi mẫu và báo độ nhạy với các ngưỡng khác."""
    row = next(s for s in summary['sensitivity'] if s['ratio_limit'] == ratio)
    return {'ratio_limit': ratio, 'required_rate': minimum_rate, 'observed_rate': row['rate'],
            'passed': row['rate'] >= minimum_rate}


GATE_RULE = ('2026-11-13: the run passes only if (1) every requested sample was compared with no reference identity '
             'mismatch, (2) every pixel tensor matches, (3) every tokenization matches, (4) every first-step top-1 '
             'token matches, and (5) the predeclared prefix ratio verdict passes. Full greedy-sequence agreement is '
             'reported with its Wilson interval but is not a gate, because the reference is computed on a separate '
             'implementation and later decoding steps can diverge after equal first steps.')


def gate(summary, records, requested, reference_mismatches, ratio=0.25):
    """Chỉ công nhận kết quả chung khi mọi phép đối chiếu bắt buộc đều đạt."""
    checks = {
        'all_samples_compared': requested > 0 and len(records) == requested and not reference_mismatches,
        'pixels_match': bool(records) and all(r.get('pixel_check_passed') is True for r in records),
        'tokenizer_match': bool(records) and all(r.get('tokenizer_match') is True for r in records),
        'first_token_match': bool(records) and all(r.get('top1_match') is True for r in records),
        'prefix_ratio_verdict': bool(summary) and verdict(summary, ratio)['passed'],
    }
    return {'passed': all(checks.values()), 'checks': checks, 'rule': GATE_RULE,
            'greedy_sequence_match_reported': summary['greedy_sequence_match'] if summary else None}

