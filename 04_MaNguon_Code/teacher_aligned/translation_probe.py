"""Chạy bộ dịch trên các ca Train và Validation cố định rồi ghi lỗi và các trường cần người duyệt xem lại."""
from __future__ import annotations
import argparse
import re
from pathlib import Path
from core import read_json, write_json, sha256
from recovery import check_translation


def audit_suite(suite):
    """Kiểm tra mã và cấu trúc các ca thử dịch rồi thống kê số ca và số mẫu nguồn."""
    cases = suite.get('cases', [])
    if not cases or len({c['id'] for c in cases}) != len(cases):
        raise ValueError('Empty suite or duplicate case IDs.')
    for c in cases:
        if c.get('split') not in {'train', 'validation'}:
            raise ValueError('Probe accepts Train/Validation only; never Test.')
        if (c.get('target') not in {'English', 'Vietnamese'} or
                c.get('kind') not in {'question', 'answer', 'explanation'} or
                not isinstance(c.get('source'), str) or not c['source'].strip() or
                not isinstance(c.get('reference'), str) or not c['reference'].strip()):
            raise ValueError('Invalid translation probe case.')
    return {'cases': len(cases), 'source_rows': len({c['row_id'] for c in cases}),
            'test_used': False, 'semantic_approval': False}


def run_probe(suite, translator):
    """Chạy bộ dịch trên từng ca đã kiểm tra và thu kết quả để người đọc đối chiếu."""
    audit_suite(suite)
    outputs = []
    for c in suite['cases']:
        output = dict(id=c['id'], row_id=c['row_id'], split=c['split'],
                      source=c['source'], target=c['target'], kind=c['kind'],
                      reference=c['reference'], risks=c['risks'],
                      semantic_review_status='pending', reviewer=None, error=None)
        try:
            # Giữ ảnh và đáp án tham chiếu ngoài đầu vào của bộ dịch.
            text = translator.translate(c['source'], c['target'], kind=c['kind'])
            check_translation(c['source'], text, c['target'], c['kind'])
            output.update(translated=text, automatic_checks='passed_not_semantic_certification')
        except (RuntimeError, ValueError, OSError) as error:
            output.update(translated='', error=f'{type(error).__name__}: {error}', automatic_checks='failed')
        outputs.append(output)
    return outputs


def main():
    """Kiểm cấu trúc bộ ca thử hoặc chạy bộ dịch theo lựa chọn rồi ghi báo cáo."""
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--suite', type=Path, required=True)
    p.add_argument('--output', type=Path, required=True)
    p.add_argument('--preflight-only', action='store_true')
    p.add_argument('--revision', help='Exact model commit; required to execute on GPU.')
    p.add_argument('--translator', choices=['qwen', 'qwen7b', 'qwen7b-bf16', 'vinai', 'vinai-tuned', 'nllb'], default='qwen')
    a = p.parse_args()
    if a.output.exists(): p.error('Choose a new output file.')
    suite = read_json(a.suite)
    report = audit_suite(suite)
    report['suite_sha256'] = sha256(a.suite)
    if not a.preflight_only:
        if not a.revision or not re.fullmatch('[0-9a-f]{40}', a.revision):
            p.error('A fixed 40-character translator commit is required.')
        from translate import load_translator
        translator = load_translator(a.translator, a.revision)
        profile = translator.execution_profile()
        if profile['resolved_revision'] != a.revision:
            raise ValueError('Translator revision mismatch.')
        report.update(execution_profile=profile, predictions=run_probe(suite, translator),
                      status='runtime_probe_requires_human_semantic_review')
    else:
        report['status'] = 'structure_checked_no_model_executed'
    write_json(a.output, report)

if __name__ == '__main__': main()
