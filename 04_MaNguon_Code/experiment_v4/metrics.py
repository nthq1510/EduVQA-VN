"""Áp dụng cùng quy tắc chấm cho dự đoán khi chọn checkpoint và khi đánh giá cuối."""
from .scoring import score_answer, LEGACY_SCORER


def score_rows(rows, predictions, *, scorer_revision=LEGACY_SCORER, reference_language=None):
    """Chấm dự đoán theo mã câu hỏi và tổng hợp các chỉ số, báo lỗi nếu tập tham chiếu rỗng hoặc trùng mã."""
    if not rows or len({r['id'] for r in rows}) != len(rows):
        raise ValueError('References must be nonempty and IDs unique')
    ids = [r['id'] for r in predictions]
    if len(ids) != len(set(ids)) or set(ids) != {r['id'] for r in rows}:
        raise ValueError('Missing, extra or duplicate prediction IDs')
    by_id = {r['id']:r for r in predictions}
    scores=[]
    for row in rows:
        prediction=by_id[row['id']]
        if not isinstance(prediction.get('parsed_answer'),str):
            raise ValueError('Prediction requires explicit parsed_answer string')
        score=score_answer(prediction['parsed_answer'],row,row.get('scoring_policy',{}),
                           scorer_revision=scorer_revision, reference_language=reference_language)
        if prediction.get('error'):
            score.update(exact_match=0,token_f1=0.,canonical_exact_match=0,primary_correct=False)
            if score['numeric'] is not None:
                score['numeric'] = dict(correct=False, reason='prediction_error')
        scores.append(dict(id=row['id'],**score))
    numeric=[s for s,r in zip(scores,rows) if r['answer_type']=='numeric']
    return {'scoring_contract':'eduvqa-v4','n':len(rows),
        'scorer_revision':scorer_revision,
        'exact_match':sum(s['exact_match'] for s in scores)/len(rows),
        'token_f1':sum(s['token_f1'] for s in scores)/len(rows),
        'canonical_accuracy':sum(s['primary_correct'] for s in scores)/len(rows),
        'canonical_accuracy_legacy_alias_for':'type_aware_accuracy',
        'canonical_exact_match':sum(s['canonical_exact_match'] for s in scores)/len(rows),
        'type_aware_accuracy':sum(s['primary_correct'] for s in scores)/len(rows),
        'numeric_n':len(numeric),
        'numeric_accuracy':sum(s['primary_correct'] for s in numeric)/len(numeric) if numeric else None,
        'failed_n':sum(bool(by_id[r['id']].get('error')) for r in rows),'scores':scores}
