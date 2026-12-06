"""Đọc phiếu duyệt của người chấm rồi kiểm và tổng hợp các nhận xét mà vẫn giữ nhãn nguồn."""
from datetime import datetime
import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from experiment_v4.scoring import fact_retention


def validate_label_submission(entries,template):
    """Đối chiếu phiếu duyệt với danh sách mã cần kiểm và thống kê số mục hoàn tất hoặc còn chờ."""
    expected={r['audit_id']:r for r in template}
    if len(expected)!=len(template) or len({r['audit_id'] for r in entries})!=len(entries) or {r['audit_id'] for r in entries}!=set(expected):
        raise ValueError('Review must retain every planned audit ID, including pending cases.')
    completed=0
    for r in entries:
        original=expected[r['audit_id']]
        for key in ['qa_id','question','image_sha256','image_path','split']:
            if key in original and r.get(key)!=original[key]:raise ValueError('Blind review identity changed: '+key)
        if r.get('status')=='pending':continue
        if r.get('status')!='submitted':raise ValueError('Unknown review submission status.')
        if any(not isinstance(r.get(k),str) or not r[k].strip() for k in ['independent_answer','independent_reasoning','reviewer','reviewed_at']):
            raise ValueError('A submitted human review requires answer, reasoning, reviewer and time.')
        for key in ['prior_involvement_disclosed', 'source_consulted']:
            if not isinstance(r.get(key), str) or not r[key].strip():
                raise ValueError('A submitted human review requires an explicit disclosure: '+key)
        try:when=datetime.fromisoformat(r['reviewed_at'].replace('Z','+00:00'))
        except (TypeError,ValueError) as error:raise ValueError('Invalid review timestamp.') from error
        if when.tzinfo is None:raise ValueError('Review time must specify timezone.')
        completed+=1
    return {'n':len(entries),'completed':completed,'pending':len(entries)-completed,
            'approved_dataset':False,'reviewer_independence_verified_by_software':False,
            'next_step':'expert comparison/adjudication; never auto-overwrite frozen labels'}


def frr_record(reference,judgments,alternative_valid=None,empty_or_failed=False):
    """Tổng hợp mức giữ lại chi tiết ảnh, kiểm tra nhãn cho đầu ra lỗi và cách giải thay thế."""
    report=fact_retention(reference,judgments)
    if empty_or_failed and any(v!='omitted' for v in judgments.values()):
        raise ValueError('Empty/failed explanation has no retained/misread expressed facts; mark required facts omitted.')
    if alternative_valid not in {None,True,False}:raise ValueError('Alternative-method judgment must be explicit or pending.')
    return dict(report,alternative_valid=alternative_valid,empty_or_failed=empty_or_failed,
                interpretation='fact-expression coverage only; alternative validity is graded separately by rubric')
