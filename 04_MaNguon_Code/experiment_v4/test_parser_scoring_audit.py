"""Dùng câu tổng hợp để kiểm tra tách đáp án, chấm điểm và bảo vệ kí hiệu."""
from decimal import Decimal
from pathlib import Path
import json
import subprocess
import sys
import tempfile
import unittest

CODE = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(CODE), str(CODE / 'teacher_aligned')]
from core import parse_output_fields
from experiment_v4.scoring import parse_numeric, score_answer
from recovery import choice_letter, generation_score, check_translation, training_row
from shielding import shield, restore


def numeric_ref(value, unit='s'):
    """Tạo đáp án số có đơn vị và sai số cho phép bằng 0."""
    return {'answer': f'{value} {unit}', 'answer_type': 'numeric',
            'numeric': {'value': value, 'unit': unit, 'absolute_tolerance': 0}}


class NumericAudit(unittest.TestCase):
    """Kiểm tra độ chính xác khi đọc số và tính biểu thức trong đáp án."""
    def test_nonzero_scientific_literal_cannot_become_zero(self):
        """Giá trị có số mũ âm rất lớn vẫn phải khác 0 với cả hai dấu."""
        for text in ['1e-999 s', '-1e-999 s']:
            with self.subTest(text=text):
                self.assertFalse(score_answer(text, numeric_ref(0))['primary_correct'])
                self.assertNotEqual(parse_numeric(text)[0], Decimal(0))

    def test_large_decimal_literal_is_read_without_binary_float_rounding(self):
        """Số thập phân lớn phải giữ đủ chữ số để phân biệt hai số nguyên liền nhau."""
        self.assertEqual(parse_numeric('9007199254740993.0 s')[0], Decimal('9007199254740993.0'))
        self.assertTrue(score_answer('9007199254740993.0 s', numeric_ref(9007199254740993))['primary_correct'])
        self.assertFalse(score_answer('9007199254740993.0 s', numeric_ref(9007199254740992))['primary_correct'])

    def test_cancellation_uses_original_decimal_literals(self):
        """Hiệu của hai số lớn liền nhau phải bằng 1 khi chúng được viết dưới dạng thập phân."""
        text = '(9007199254740993.0-9007199254740992.0) s'
        self.assertEqual(parse_numeric(text)[0], Decimal(1))
        self.assertFalse(score_answer(text, numeric_ref(0))['primary_correct'])

    def test_zero_tolerance_does_not_round_away_a_small_difference(self):
        """Khi sai số cho phép bằng 0, chênh lệch dù rất nhỏ vẫn phải bị phát hiện."""
        for text in ['2.0000000000000000000000000001 s', '(2+1e-999) s']:
            with self.subTest(text=text):
                self.assertFalse(score_answer(text, numeric_ref(2))['primary_correct'])

    def test_parenthesized_e_notation_is_not_split_at_the_e(self):
        """Biểu thức trong ngoặc phải giữ nguyên phần số mũ viết bằng e hoặc E."""
        for text in ['(1e-3) s', '(2E+3/1000) s']:
            with self.subTest(text=text):
                expected = .001 if '1e' in text else 2
                self.assertTrue(score_answer(text, numeric_ref(expected))['primary_correct'])

    def test_multiplication_dot_notation_matches_other_scientific_forms(self):
        """Các dấu nhân và cách viết số mũ khác nhau đều phải cho kết quả 0,002 giây."""
        for text in ['2 ⋅ 10⁻³ s', '2 · 10^-3 s', '2 × 10^-3 s', '2e-3 s']:
            with self.subTest(text=text):
                self.assertTrue(score_answer(text, numeric_ref(.002))['primary_correct'])

    def test_invalid_numeric_candidates_still_fail_closed(self):
        """Giá trị không hữu hạn, biểu thức lỗi, đáp án mơ hồ hoặc sai đơn vị đều phải bị tính sai."""
        for text in ['', 'NaN s', 'inf s', '2 s or 3 s', '2 s because 1+1=2',
                     '__import__("os") s', '2 S', '2', 'sqrt(-1) s', '1/0 s']:
            with self.subTest(text=text):
                self.assertFalse(score_answer(text, numeric_ref(2))['primary_correct'])


class ParserAudit(unittest.TestCase):
    """Kiểm tra cấu trúc các trường đáp án và lời giải."""
    def test_malformed_structured_output_is_rejected(self):
        """Đầu ra rỗng, thiếu đáp án, thừa văn bản hoặc lặp hay đảo trường đều phải báo lỗi."""
        for text in ['', 'Answer:', 'Answer: \nExplanation: x',
                     'Explanation: x\nAnswer: 2 s',
                     'Answer: 2 s\nAnswer: 3 s',
                     'Answer: 2 s\nExplanation: x\nExplanation: y',
                     'Preface\nAnswer: 2 s\nExplanation: x']:
            with self.subTest(text=text):
                with self.assertRaises(ValueError): parse_output_fields(text)

    def test_answer_only_mode_is_explicit_and_rejects_explanation_field(self):
        """Văn bản trần chỉ hợp lệ ở chế độ chỉ đáp án và chế độ này phải bác trường lời giải."""
        self.assertEqual(parse_output_fields('two people', mode='answer_only')['answer'], 'two people')
        with self.assertRaises(ValueError): parse_output_fields('two people')
        with self.assertRaises(ValueError):
            parse_output_fields('Answer: 2\nExplanation: visible', mode='answer_only')

    def test_missing_explanation_keeps_the_answer_and_marks_status(self):
        """Thiếu lời giải vẫn phải giữ đáp án có dấu và ghi trạng thái thiếu lời giải."""
        for text in ['Answer: −2e-3 A', 'Answer: −2e-3 A\nExplanation:']:
            parsed = parse_output_fields(text)
            self.assertEqual(parsed['answer'], '−2e-3 A')
            self.assertEqual(parsed['explanation'], '')
            self.assertEqual(parsed['parse_status'], 'missing_explanation')


class ShieldAudit(unittest.TestCase):
    """Kiểm tra cách bảo vệ số, dấu và đơn vị khi dịch."""
    def test_leading_decimal_sign_and_unit_are_one_protected_span(self):
        """Số thập phân thiếu số 0 đầu cùng dấu và đơn vị phải được che và khôi phục nguyên vẹn."""
        for text in ['−.5 mT', '-.5 mT', '+.5 mT', '−,5 mT', '.5e-3 T']:
            with self.subTest(text=text):
                masked, spans = shield(text)
                self.assertIn(text, spans.values())
                self.assertEqual(restore(masked, spans), text)

    def test_bad_translation_cannot_drop_leading_decimal_minus(self):
        """Phép dịch làm mất dấu trừ trên phần văn bản nhìn thấy vẫn phải giữ nguyên đại lượng đã che."""
        from translate import Translator
        tr = Translator.__new__(Translator)
        def lose_minus(masked, target, kind):
            """Giả lập bản dịch xóa cả hai dạng dấu trừ khỏi văn bản đã che."""
            return masked.replace('−', '').replace('-', '')
        tr._generate_translation = lose_minus
        # Che trọn giá trị để bộ dịch không thể bỏ dấu âm
        # trong khi vẫn trả đầy đủ các thẻ giữ chỗ.
        self.assertEqual(tr.translate('B = −.5 mT', 'Vietnamese'), 'B = −.5 mT')

    def test_unshielded_guard_rejects_a_changed_numeric_sign(self):
        """Bản dịch bỏ dấu âm ở hệ số hoặc số mũ phải bị từ chối."""
        for source, bad in [('−2 mT', '2 mT'), ('B = −.5 mT', 'B = .5 mT'),
                            ('2e-3 s', '2e3 s')]:
            with self.subTest(source=source):
                with self.assertRaises(ValueError): check_translation(source, bad, 'Vietnamese')

    def test_english_word_hyphens_are_not_numeric_minus_signs(self):
        """Dấu nối trong từ tiếng Anh phải được chấp nhận khi các giá trị số vẫn đúng."""
        for source, translated in [('Điểm sắt 56.', 'The iron-56 point.'),
                                   ('Đồ thị p theo 1/V.', 'The p-versus-1/V graph.')]:
            with self.subTest(source=source):
                check_translation(source, translated, 'English')

    def test_unicode_minus_stays_signed_when_fused_to_a_word(self):
        """Dấu trừ Unicode sát chữ vẫn phải được bảo toàn khi dịch."""
        check_translation('từ−50ms đến gần0ms', 'Between −50ms and nearly 0ms', 'English')
        with self.assertRaises(ValueError):
            check_translation('B−2', 'B2', 'Vietnamese')

    def test_malformed_and_reordered_placeholder_are_rejected(self):
        """Kí hiệu giữ chỗ sai dạng hoặc sai thứ tự phải làm bước khôi phục báo lỗi."""
        masked, spans = shield('−.5 mT then 2 mT')
        tokens = list(spans)
        corruptions = [masked.replace(tokens[0], tokens[0].lower()),
                       masked.replace(tokens[0], ''), masked + tokens[0],
                       masked.replace(tokens[0], 'TMP').replace(tokens[1], tokens[0]).replace('TMP', tokens[1])]
        for text in corruptions:
            with self.subTest(text=text):
                with self.assertRaises(ValueError): restore(text, spans)


class ScienceQaAudit(unittest.TestCase):
    """Kiểm tra cách ghép dự đoán ScienceQA với các lựa chọn."""
    def test_exact_option_preserves_scientific_case(self):
        """Lựa chọn chứa đơn vị hay chữ Hy Lạp phải khớp đúng chữ hoa và chữ thường."""
        self.assertEqual(choice_letter('2 mW', ['2 MW', '2 mW']), 'B')
        self.assertEqual(choice_letter('V₀', ['v₀', 'V₀']), 'B')
        self.assertEqual(choice_letter('ω', ['Ω', 'ω']), 'B')
        self.assertEqual(choice_letter('2 mw', ['2 MW', '2 mW']), '')

    def test_exact_option_content_has_priority_as_required_by_prompt(self):
        """Khi nội dung lựa chọn là một chữ cái, nội dung khớp chính xác được ưu tiên trước cách hiểu là nhãn."""
        self.assertEqual(choice_letter('B', ['B', 'C']), 'A')
        self.assertEqual(choice_letter('B', ['A', 'B']), 'B')

    def test_training_keeps_source_label_for_single_letter_option_text(self):
        """Nhãn gốc phải được giữ khi đáp án là lựa chọn một chữ cái để chấm đúng cả nhãn lẫn nội dung."""
        raw = {'id':'s','split':'validation','dataset':'scienceqa',
               'answer':'A','choices':['B','C']}
        row = training_row(raw)
        self.assertEqual(row['answer'], 'B')
        self.assertEqual(row['answer_choice_label'], 'A')
        self.assertEqual(training_row(row), row)
        # Chữ A trong ngoặc là nhãn, còn B đứng riêng là nội dung phương án.
        self.assertEqual(generation_score([row], [{'id':'s','parsed_answer':'(A)'}])['score'], 1)
        self.assertEqual(generation_score([row], [{'id':'s','parsed_answer':'B'}])['score'], 1)

    def test_duplicate_options_are_ambiguous(self):
        """Hai lựa chọn trùng nội dung phải cho kết quả không xác định."""
        self.assertEqual(choice_letter('blue', ['blue', 'blue']), '')

    def test_training_choice_text_stays_consistent_with_validation(self):
        """Nội dung phương án dùng để huấn luyện phải nhận đủ điểm khi chấm trên tập xác thực."""
        raw = {'id':'s', 'split':'validation', 'dataset':'scienceqa',
               'question':'Which unit?', 'answer':'B', 'choices':['2 MW','2 mW']}
        row = training_row(raw)
        self.assertEqual(row['answer'], '2 mW')
        self.assertEqual(generation_score([row], [{'id':'s','parsed_answer':'2 mW'}])['score'], 1)

    def test_cli_evaluator_matches_validation_for_letter_and_text_targets(self):
        """Lệnh chấm phải đạt 100% cho cùng lựa chọn dù đáp án tham chiếu viết bằng nhãn hay nội dung."""
        for gold in ['B', 'blue']:
            with self.subTest(gold=gold), tempfile.TemporaryDirectory() as tmp:
                p = Path(tmp)
                row = {'id':'s','dataset':'scienceqa','split':'validation',
                       'question':'Which?', 'choices':['red','blue'],
                       'answer':gold,'explanation':'It is blue.'}
                predictions = [{'id':'s','parsed_answer':'blue','parsed_explanation':''}]
                (p/'rows.json').write_text(json.dumps([row]))
                (p/'pred.json').write_text(json.dumps(predictions))
                result = subprocess.run([sys.executable, '-B', str(CODE/'teacher_aligned/evaluate.py'),
                    '--data', str(p/'rows.json'), '--predictions', str(p/'pred.json'),
                    '--split', 'validation', '--output', str(p/'score.json')], capture_output=True, text=True)
                self.assertEqual(result.returncode, 0, result.stderr)
                self.assertEqual(json.loads((p/'score.json').read_text())[
                    'scienceqa_image_subset_choice_accuracy_pct'], 100)


if __name__ == '__main__':
    unittest.main()
