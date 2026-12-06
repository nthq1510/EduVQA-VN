"""Đối chiếu điều kiện của bốn lượt Validation trước khi tổng hợp điểm thành báo cáo."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

CONFIGS = ('S0', 'S1', 'S2', 'S3')


def summarize(root: Path) -> dict:
    """Tổng hợp chỉ số Validation trên cùng các mã câu hỏi và đánh dấu đầu ra cần xem lại."""
    metrics = {}
    quality = {}
    common_ids = None
    common_data_hash = None
    for name in CONFIGS:
        prediction_path = root / f'{name}_predictions_en.json'
        predictions = json.loads(prediction_path.read_text(encoding='utf-8'))
        metric = json.loads((root / f'{name}_metrics_en.json').read_text(encoding='utf-8'))
        ids = [str(p['id']) for p in predictions]
        if not ids or len(ids) != len(set(ids)) or any(p.get('split') != 'validation' for p in predictions):
            raise ValueError(f'{name}: missing/duplicate IDs or non-Validation predictions.')
        if common_ids is None:
            common_ids = set(ids)
        elif set(ids) != common_ids:
            raise ValueError(f'{name}: prediction IDs differ across configurations.')
        if metric.get('prediction_sha256') != hashlib.sha256(prediction_path.read_bytes()).hexdigest():
            raise ValueError(f'{name}: prediction hash differs from the scored artifact.')
        if (metric.get('n') != len(ids) or metric.get('split') != 'validation'
                or metric.get('reference_language') != 'en'):
            raise ValueError(f'{name}: metric scope differs from the predictions.')
        data_hash = metric.get('dataset_sha256')
        if not data_hash or (common_data_hash is not None and data_hash != common_data_hash):
            raise ValueError(f'{name}: dataset hashes differ across configurations.')
        common_data_hash = data_hash
        errors = sum(bool(p.get('error')) for p in predictions)
        if metric.get('failed_n') != errors:
            raise ValueError(f'{name}: metric failed_n disagrees with prediction errors.')
        quality[name] = {
            'n': len(ids),
            'runtime_error_n': errors,
            'blank_answer_n': sum(not str(p.get('parsed_answer') or '').strip() for p in predictions),
            'potentially_truncated_n': sum(bool(p.get('potentially_truncated')) for p in predictions),
            'unparsed_structure_n': sum('Explanation:' in str(p.get('parsed_answer') or '')
                                        or 'Answer:' in str(p.get('parsed_answer') or '') for p in predictions),
        }
        metrics[name] = metric
    needs_review = any(any(value for key, value in item.items() if key != 'n')
                       for item in quality.values())
    return {
        'scope': 'Validation only; original English outputs; same question IDs and dataset hash',
        'status': 'needs_review' if needs_review else 'machine_checks_passed',
        'quality': quality,
        'metrics': metrics,
        'test_used': False,
        'interpretation': ('Scores are descriptive until failed, blank or truncated outputs are reviewed.'
                           if needs_review else 'Structural checks passed; answer correctness still requires review.'),
    }


def main() -> None:
    """Đọc thư mục kết quả, xuất tổng hợp và trả mã thoát 2 khi có mục cần xem lại."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('directory', type=Path)
    args = parser.parse_args()
    output = args.directory / 'validation_summary.json'
    if output.exists():
        parser.error('Summary exists; use a new run directory.')
    summary = summarize(args.directory)
    output.write_text(json.dumps(summary, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')
    for name in CONFIGS:
        metric, quality = summary['metrics'][name], summary['quality'][name]
        print(name, 'EM', round(metric['strict_em_pct'], 2), 'F1',
              round(metric['token_f1_pct'], 2), 'quality', quality)
    print('Comparison status:', summary['status'])
    if summary['status'] == 'needs_review':
        raise SystemExit(2)


if __name__ == '__main__':
    main()
