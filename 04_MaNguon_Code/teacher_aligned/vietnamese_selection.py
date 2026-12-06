"""Chấm khớp chính xác sau dịch trên Validation từ dự đoán và bộ câu hỏi đã cố định. Tham chiếu chỉ dùng ở bước chấm."""
from __future__ import annotations
import hashlib
import json
from core import align_predictions
from recovery import translate_generated


def profile_digest(profile: dict) -> str:
    """Tính mã băm của cấu hình bộ dịch để đối chiếu giữa các lần đánh giá."""
    return hashlib.sha256(json.dumps(profile, ensure_ascii=False, sort_keys=True).encode()).hexdigest()


def score_translated_validation(rows, predictions, translator):
    """Dịch đầu ra sang tiếng Việt để chấm trên Validation của EduVQA và trả về dự đoán cùng báo cáo."""
    if not rows or any(r.get('split') != 'validation' or r.get('dataset') != 'eduvqa'
                       or r.get('scoring_contract') != 'eduvqa-v4' for r in rows):
        raise ValueError('Vietnamese selection requires nonempty EduVQA v4 Validation only; never Test.')
    if any(not isinstance(r.get('answer_vi'), str) or not r['answer_vi'].strip() for r in rows):
        raise ValueError('Missing Vietnamese reference answer; English fallback is forbidden.')
    if translator is None:
        raise ValueError('An explicit output translator is required.')
    predictions = align_predictions(rows, predictions)
    modes={r.get('_selection_input_mode','reviewed_en_diagnostic') for r in rows}
    if len(modes)!=1 or not modes<={'reviewed_en_diagnostic','frozen_auto_vi'}:
        raise ValueError('Mixed/unknown Validation input translation conditions.')
    automatic=modes=={'frozen_auto_vi'}
    caches={r.get('_question_cache_sha256') for r in rows}
    if automatic and (len(caches)!=1 or not isinstance(next(iter(caches)),str) or len(next(iter(caches)))!=64):
        raise ValueError('Automatic input selection requires one fixed question-cache hash.')
    translated = []
    for prediction in predictions:
        result = dict(prediction)
        if prediction.get('error'):
            result.update(error_kind=prediction.get('error_kind') or 'runtime',
                          parsed_answer='', parsed_explanation='')
            translated.append(result)
            continue
        try:
            if prediction.get('potentially_truncated'):
                raise ValueError('Generation may be truncated; this output receives zero.')
            result.update(translate_generated(prediction.get('restored_output', prediction.get('raw_output', '')), translator))
            result['error'] = None
            result.pop('error_kind', None)
        except ValueError as error:
            # Ghi lỗi tách trường, nội dung hoặc hết giới hạn token là lỗi đầu ra.
            result.update(error=f'{type(error).__name__}: {error}', error_kind='output',
                          parsed_answer='', parsed_explanation='')
        except (RuntimeError, OSError) as error:
            result.update(error=f'{type(error).__name__}: {error}', error_kind='runtime',
                          parsed_answer='', parsed_explanation='')
        translated.append(result)
    # Chỉ đọc tham chiếu sau khi bộ dịch đã hoàn tất.
    references = [dict(r, answer=r['answer_vi']) for r in rows]
    from recovery import generation_score
    report = generation_score(references, translated)
    report.update(metric='strict_em_vi_frozen_auto_questions_v2' if automatic else 'strict_em_vi_after_output_translation_v1', language='vi',
                  scope=('EduVQA Validation; frozen automatic Vietnamese-to-English questions; translated Vietnamese answers; no Test' if automatic
                         else 'EduVQA Validation; approved English question inputs; translated Vietnamese answers; diagnostic; no Test'),
                  input_translation_scope='frozen_automatic_vietnamese_questions' if automatic else 'approved_human_reviewed_english_questions',
                  translator_quality_certified=False)
    if automatic:report['question_cache_sha256']=next(iter(caches))
    return translated, report
