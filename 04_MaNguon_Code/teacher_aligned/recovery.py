"""Kiểm bản dịch, chuẩn bị bản ghi học và xác định điều kiện chọn hay phục hồi checkpoint."""
from __future__ import annotations
import hashlib
import json
import re
from collections import Counter
from datetime import datetime
from pathlib import Path
import unicodedata
from core import build_prompt, build_target, parse_output, align_predictions


def check_translation(source: str, translated: str, target: str, kind: str = 'text') -> None:
    """Phát hiện hư hỏng quan sát được như mất số hoặc sai kí hiệu. Nghĩa của bản dịch vẫn cần được duyệt."""
    if source.strip() and not translated.strip():
        raise ValueError('Empty translation; human review required.')
    if re.search('[\u3400-\u9fff]', translated):
        raise ValueError('CJK characters in English/Vietnamese translation; human review required.')
    language_text = translated
    for label in re.findall(r'"([^"]+)"', translated):
        if label in source:
            language_text = language_text.replace(f'"{label}"', '')
    if target == 'English' and re.search('[àáâãèéêìíòóôõùúýăđĩũơưÀÁÂÃÈÉÊÌÍÒÓÔÕÙÚÝĂĐĨŨƠƯ\u1ea0-\u1ef9]', language_text):
        raise ValueError('Vietnamese text remains in English translation; human review required.')
    if kind == 'question' and '?' not in translated:
        # Câu yêu cầu ở hai ngôn ngữ có thể đều dùng thể mệnh lệnh.
        # Kiểm dạng câu trả lời để tránh bác nhầm chỉ vì thiếu dấu hỏi.
        imperative_source = re.search(r'(?:^|[,;:]\s*)(?:đọc|đếm|viết|sắp xếp)\b', source, re.I)
        imperative_target = re.search(r'(?:^|[,;:]\s*)(?:read|count|write|rank|order|arrange)\b', translated, re.I)
        if not (imperative_source and imperative_target):
            raise ValueError('Translation lost question form; it may have answered the question.')
    def numbers(text):
        # So cả dấu và số mũ vì chỉ so dãy chữ số
        # sẽ bỏ lọt trường hợp mất dấu âm của số hoặc số mũ.
        """Đếm số lần xuất hiện của từng số sau khi chuẩn hóa dấu âm và dấu thập phân."""
        scalar = r'(?:\d+(?:[.,]\d+)?|[.,]\d+)(?:[eE][+-]?\d+)?'
        # Dấu nối trong từ ghép không biểu thị số âm.
        # Giữ dấu của số mũ trong cùng biểu diễn số.
        pattern = r'[−–]'+scalar+r'|(?<![A-Za-z0-9_])[+-]'+scalar+r'|'+scalar
        return Counter(s.replace(',', '.').replace('−', '-').replace('–', '-')
                       for s in re.findall(pattern, text))
    if numbers(source) != numbers(translated):
        raise ValueError('Translation changed numbers; human review required.')
    for sign in ['>', '<', '=', '%', '±', 'α', 'β', 'γ', 'λ', 'θ']:
        if source.count(sign) != translated.count(sign):
            raise ValueError(f'Translation changed protected sign {sign}; human review required.')
    if Counter(re.findall('[\u0370-\u03ff]', source)) != Counter(re.findall('[\u0370-\u03ff]', translated)):
        raise ValueError('Translation changed a Greek scientific symbol or its case; human review required.')
    # Tách chữ cuối từ tiếng Việt khỏi kí hiệu đồng vị đi ngay sau.
    # Vẫn nhận kí hiệu viết hoa có chỉ số khi người viết quên khoảng trắng.
    indexed = re.findall(r'(?<!\w)[A-Za-zΑ-Ωα-ω][₀-₉⁰-⁹]+|[A-ZΑ-Ω][₀-₉⁰-⁹]+', source)
    if any(translated.count(symbol) < source.count(symbol) for symbol in indexed):
        raise ValueError('Translation changed an indexed scientific symbol; human review required.')
    nuclear = re.findall(r'[⁰¹²³⁴⁵⁶⁷⁸⁹]+[₀₁₂₃₄₅₆₇₈₉]*[A-Z][a-z]?', source)
    signed = re.findall(r'[A-Za-zΑ-Ωα-ω][⁺⁻][⁰¹²³⁴⁵⁶⁷⁸⁹]*', source)
    if any(translated.count(symbol) < source.count(symbol) for symbol in nuclear + signed):
        raise ValueError('Translation changed nuclear notation or a superscript sign; human review required.')
    units = r'(?<![A-Za-z])(?:MeV|keV|mW|MW|mA|mV|kHz|Hz|kPa|MPa|Pa|mT|mL|eV)(?![A-Za-z])'
    for unit in set(re.findall(units,source)):
        if len(re.findall(r'(?<![A-Za-z])'+re.escape(unit)+r'(?![A-Za-z])',translated)) < len(
                re.findall(r'(?<![A-Za-z])'+re.escape(unit)+r'(?![A-Za-z])',source)):
            raise ValueError('Translation changed unit/prefix '+unit+'; human review required.')
    if target == 'English':
        for vi,en in [(r'(?:sang|bên|phía|tay|về) trái',r'\bleft(?:most|wards?)?\b'),
                      (r'(?:sang|bên|phía|tay|về) phải',r'\bright(?:most|wards?)?\b')]:
            if re.search(vi,source,re.I) and not re.search(en,translated,re.I):
                raise ValueError('Translation may have changed a left/right relation; human review required.')
    if re.search(r'(?:provide more context|label for the answer is missing|as an ai)', translated, re.I):
        raise ValueError('Translator returned commentary instead of a translation.')


def translate_generated(raw: str, translator=None, mode='answer_explanation') -> dict:
    """Tách đáp án và lời giải thích do mô hình sinh, dịch từng phần rồi ghép lại theo định dạng đầu ra."""
    from core import parse_output_fields
    fields = parse_output_fields(raw, mode)
    answer, explanation = fields['answer'], fields['explanation']
    result = {'raw_answer': answer, 'raw_explanation': explanation,
              'parse_status':fields['parse_status']}
    if translator is None:
        translated_answer, translated_explanation = answer, explanation
    else:
        # Chỉ dịch đầu ra đã sinh để tránh đưa câu hỏi, ảnh hoặc nhãn vào bộ dịch đáp án.
        translated_answer = translator.translate(answer, 'Vietnamese', kind='answer') if answer else ''
        translated_explanation = translator.translate(explanation, 'Vietnamese', kind='explanation') if explanation else ''
    result.update(parsed_answer=translated_answer, parsed_explanation=translated_explanation,
                  translated_output=f'Answer: {translated_answer}\nExplanation: {translated_explanation}')
    return result


def translation_digest(row: dict) -> str:
    """Tính mã băm của nội dung song ngữ và thông tin nhận diện mẫu để ràng buộc quyết định duyệt."""
    fields = ['id', 'split', 'image_sha256', 'source_group_id', 'question', 'answer', 'explanation',
              'question_vi', 'answer_vi', 'explanation_vi', 'choices', 'choices_vi', 'hint', 'hint_vi']
    payload = {k: row.get(k) for k in fields}
    return hashlib.sha256(json.dumps(payload, ensure_ascii=False, sort_keys=True).encode()).hexdigest()


def translation_review_valid(row: dict) -> bool:
    """Kiểm tra người duyệt, thời điểm có múi giờ và mã băm nội dung còn khớp với bản đã duyệt."""
    review = row.get('translation_review', {})
    try:
        when = datetime.fromisoformat(review.get('reviewed_at', '').replace('Z', '+00:00'))
    except (ValueError, TypeError):
        return False
    return bool(row.get('translation_reviewed') and review.get('status') == 'approved'
                and str(review.get('reviewer', '')).strip() and when.tzinfo is not None
                and review.get('content_sha256') == translation_digest(row))


def training_row(row: dict, scienceqa_answer_format: str = 'text') -> dict:
    """Sao chép mẫu và đổi chữ cái đáp án ScienceQA thành nội dung phương án nếu cấu hình yêu cầu."""
    result = dict(row)
    if result.get('dataset') == 'scienceqa' and scienceqa_answer_format == 'text':
        answer = result['answer'].strip()
        options = result.get('choices', [])
        if result.get('answer_choice_label'):
            return result
        if re.fullmatch('[A-Z]', answer) and ord(answer) - 65 < len(options):
            # Giữ nhãn gốc vì nội dung phương án có thể chính là một chữ cái.
            # Nhờ vậy chuẩn bị lại dữ liệu không làm đổi đáp án đúng.
            result['answer_choice_label'] = answer
            result['answer'] = options[ord(answer) - 65]
    return result


def encode_training_row(row: dict, tokenizer, max_input: int, max_target: int, symbol_map: str | None = None, **kwargs):
    """Mã hóa câu hỏi và chuỗi đích, báo lỗi nếu vượt giới hạn token để tránh mất nội dung."""
    inputs = tokenizer(build_prompt(row, symbol_map=symbol_map), truncation=False, **kwargs)
    labels = tokenizer(build_target(row, symbol_map=symbol_map), truncation=False, **kwargs).input_ids
    input_size = inputs.input_ids.shape[-1] if hasattr(inputs.input_ids, 'shape') else len(inputs.input_ids)
    target_size = labels.shape[-1] if hasattr(labels, 'shape') else len(labels)
    if input_size > max_input:
        raise ValueError(f'{row["id"]}: input {input_size} tokens exceeds {max_input}; no silent truncation.')
    if target_size > max_target:
        raise ValueError(f'{row["id"]}: target {target_size} tokens exceeds {max_target}; review or increase budget.')
    return inputs, labels


def normalized(text: str) -> str:
    """Chuẩn hóa Unicode, chữ hoa thường và khoảng trắng trước khi so chuỗi."""
    return ' '.join(unicodedata.normalize('NFKC', text).casefold().split())


CHOICE_MATCH_VERSION = 'scienceqa-choice-nfc-case-preserving-v2'


def choice_letter(answer: str, choices: list[str]) -> str:
    """Ghép dự đoán với một phương án duy nhất. Ưu tiên nội dung khớp chính xác, giữ phân biệt hoa thường và chỉ số, từ chối phương án trùng."""
    value = ' '.join(unicodedata.normalize('NFC', answer).split())
    options = [' '.join(unicodedata.normalize('NFC', x).split()) for x in choices]
    matches = [i for i, option in enumerate(options) if value == option]
    if len(matches) > 1:
        return ''
    if len(matches) == 1:
        return chr(65 + matches[0])
    label = re.fullmatch(r'(?:([A-Z])|\(([A-Z])\))[.]?', value)
    if label:
        index = ord(label[1] or label[2]) - 65
        if index < len(choices):
            return chr(65 + index)
    return ''


def reference_choice_letter(row: dict) -> str:
    """Đọc chữ cái của nhãn nguồn riêng với văn bản sinh để tránh gán lại đáp án đúng."""
    label = row.get('answer_choice_label', row['answer'])
    if re.fullmatch('[A-Z]', label) and ord(label) - 65 < len(row['choices']):
        return label
    return choice_letter(row['answer'], row['choices'])


def validation_failure_counts(predictions: list[dict]) -> dict:
    """Tạm coi lỗi cũ chưa phân loại là lỗi thực thi cho đến khi xác định được nguyên nhân."""
    failed = [p for p in predictions if p.get('error')]
    output_n = sum(p.get('error_kind') == 'output' for p in failed)
    return {'failed_n': len(failed), 'output_failed_n': output_n,
            'runtime_failed_n': len(failed) - output_n,
            'selection_eligible': len(failed) == output_n,
            'selection_failure_policy': 'output_zero_runtime_ineligible_v1'}


def generation_score(rows: list[dict], predictions: list[dict], selection_metric: str = 'strict_em',
                     *, scorer_revision: str = 'answer-contract-2026-11-02-r4',
                     reference_language: str | None = None) -> dict:
    """Tổng hợp điểm từ đáp án sinh trên các mẫu tham chiếu theo quy tắc chấm đã chọn."""
    if scorer_revision != 'answer-contract-2026-11-02-r4':
        if reference_language != 'en' or not rows or any(
                r.get('scoring_contract') != 'eduvqa-v4' for r in rows):
            raise ValueError('Candidate selection analysis requires EduVQA v4 English targets.')
    if selection_metric not in {'strict_em', 'type_aware'}:
        raise ValueError('Unknown selection metric.')
    predictions = align_predictions(rows, predictions)
    if rows and all(r.get('scoring_contract') == 'eduvqa-v4' for r in rows):
        import sys
        sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
        from experiment_v4.metrics import score_rows
        report = score_rows(rows, predictions, scorer_revision=scorer_revision,
                            reference_language=reference_language)
        common = {'exact_match': report['exact_match'], 'canonical_accuracy': report['canonical_accuracy'],
                  'canonical_exact_match': report['canonical_exact_match'], 'token_f1': report['token_f1'],
                  'type_aware_accuracy': report['type_aware_accuracy'], 'n': report['n'],
                  **validation_failure_counts(predictions)}
        if scorer_revision != 'answer-contract-2026-11-02-r4':
            common.update(scorer_revision=report['scorer_revision'], reference_language=reference_language)
        if selection_metric == 'type_aware':
            # Chọn checkpoint theo độ đúng của từng loại đáp án.
            # Dùng F1 theo token khi hai checkpoint có cùng điểm chính.
            return {'score': report['type_aware_accuracy'], **common, 'metric': 'type_aware_accuracy_v4',
                    'language': 'original_model_output_vs_approved_english_targets',
                    'scope': 'English reviewed-reference selection (level A); no translator; no Test input'}
        return {'score': report['exact_match'], **common, 'metric': 'strict_em_v4',
                'language': 'original_model_output_vs_approved_english_targets',
                'scope': 'English-target diagnostic EM; not Vietnamese end-to-end checkpoint selection; no Test input'}
    scores, exact = [], []
    for row, prediction in zip(rows, predictions):
        if prediction.get('error'):
            scores.append(0.)
            exact.append(0.)
            continue
        answer, gold = prediction.get('parsed_answer', ''), row['answer']
        if row['dataset'] == 'scienceqa':
            predicted_choice = choice_letter(answer, row['choices'])
            match = bool(predicted_choice) and predicted_choice == reference_choice_letter(row)
            scores.append(float(match))
            exact.append(float(match))
        else:
            a, b = normalized(answer).split(), normalized(gold).split()
            overlap = sum((Counter(a) & Counter(b)).values())
            score = 2 * overlap / (len(a) + len(b)) if a and b else 0.
            scores.append(score)
            exact.append(float(bool(a) and normalized(answer) == normalized(gold)))
    return {'score': sum(scores) / len(rows), 'exact_match': sum(exact) / len(rows),
            'n': len(rows), **validation_failure_counts(predictions),
            'metric': 'choice_accuracy' if {r['dataset'] for r in rows} == {'scienceqa'} else 'answer_token_f1',
            'choice_match_revision': CHOICE_MATCH_VERSION if {r['dataset'] for r in rows} == {'scienceqa'} else None,
            'language': 'original_model_output_vs_english_targets',
            'scope': 'generated answers; not an explanation or physics-correctness metric'}


def require_official_selection(rows: list[dict], max_steps: int, amendment: dict | None = None) -> None:
    """Kiểm điều kiện chọn chính thức và hồ sơ điều chỉnh có ngày trước khi dùng tiêu chí đánh giá thay thế."""
    if not max_steps and any(r.get('dataset') == 'eduvqa' and
                            r.get('scoring_contract') == 'eduvqa-v4' for r in rows):
        if amendment is not None:
            import re
            if (re.fullmatch(r'\d{4}-\d{2}-\d{2}', str(amendment.get('date', '')))
                    and amendment.get('selection_metric') == 'type_aware'
                    and amendment.get('selection_input_mode') == 'reviewed_en_diagnostic'
                    and amendment.get('reference_sha256')):
                return
            raise ValueError('Protocol amendment is incomplete: it needs a date, type-aware selection on reviewed '
                             'English references and a hash of the supervisor feedback.')
        raise ValueError('Official EduVQA training is gated: checkpoint selection must use Vietnamese '
                         'EM after a frozen, runtime-validated output translator. '
                         'Use the bounded GPU smoke runner; complete the runtime translation review first.')


def checkpoint_improves(candidate: dict, best_score: float, loss: float, best_loss: float, selected_epoch: int,
                        best_f1: float | None = None) -> bool:
    # Lỗi đầu ra đã nhận điểm 0. Lỗi thực thi làm phép đo chọn checkpoint không hợp lệ.
    # Từ chối báo cáo cũ nếu chưa có phân loại lỗi để ra quyết định.
    """Quyết định có thay bản tốt nhất hay không dựa trên lỗi thực thi, điểm Validation và các tiêu chí phân xử khi hòa."""
    if candidate.get('runtime_failed_n', candidate['failed_n']):
        return False
    if candidate['score'] > best_score:
        return True
    if candidate['score'] == best_score and selected_epoch > 0:
        f1 = candidate.get('token_f1')
        if f1 is not None and best_f1 is not None and f1 != best_f1:
            return f1 > best_f1          # Nếu bằng điểm chính, xét F1 rồi xét loss.
        return loss < best_loss          # Nếu vẫn bằng nhau, giữ checkpoint sớm hơn.
    return False
