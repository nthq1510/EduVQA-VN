"""Kiểm tra bộ chấm bản 4 trên các chuỗi tiếng Anh có dấu, số mũ và kí hiệu."""
import unittest

from experiment_v4 import en_canonical_v3 as v3
from experiment_v4 import en_canonical_v4 as v4
from experiment_v4.scoring import CANDIDATE_V3_SCORER, CANDIDATE_V4_SCORER, score_answer


def ref(question, answer, answer_type='text'):
    """Tạo câu hỏi và đáp án tham chiếu với loại đáp án chỉ định."""
    return {'question': question, 'answer': answer, 'answer_type': answer_type, 'numeric': None,
            'scoring_policy': {}}


def v4_ok(prediction, reference):
    """Trả về kết quả chấm đúng hoặc sai theo phiên bản bốn cho đáp án tiếng Anh."""
    return score_answer(prediction, reference, scorer_revision=CANDIDATE_V4_SCORER,
                        reference_language='en')['primary_correct']


class SignFix(unittest.TestCase):
    """Kiểm tra cách tách dấu khỏi chữ và số ở hai phiên bản bộ chấm."""
    def test_v3_bug_reproduced(self):
        """Bộ tách cũ phải tái hiện lỗi làm mất dấu âm của hạt beta và của số âm."""
        self.assertEqual(v3.tokens('β⁻'), v3.tokens('β'))
        self.assertEqual(v3.tokens('-5'), v3.tokens('5'))

    def test_v4_keeps_signs(self):
        """Bộ tách mới phải giữ dấu gắn với hạt hoặc số nhưng bỏ dấu nối đứng riêng giữa hai chữ."""
        self.assertNotEqual(v4.tokens('β⁻'), v4.tokens('β'))
        self.assertNotEqual(v4.tokens('β⁻'), v4.tokens('β⁺'))
        self.assertNotEqual(v4.tokens('-5'), v4.tokens('5'))
        self.assertEqual(v4.tokens('β⁻'), v4.tokens('β-'))  # Dạng số mũ viết cùng dòng.
        self.assertEqual(v4.tokens('a - b'), v4.tokens('a b'))  # Dấu gạch nối đứng riêng chỉ dùng để phân cách.

    def test_v4_rejects_wrong_particle(self):
        """Với đáp án hạt beta âm, bỏ điện tích phải bị tính sai và giữ điện tích phải được tính đúng."""
        r = ref('Which radiation is deflected towards the positive plate?', 'β⁻.', 'symbolic')
        self.assertFalse(v4_ok('β.', r))
        self.assertTrue(v4_ok('β⁻.', r))


class ChoiceRuleUnchanged(unittest.TestCase):
    """Kiểm tra tính nhất quán của quy tắc chọn phương án giữa hai phiên bản."""
    def test_option_rule_same_as_v3(self):
        """Các đáp án rút gọn đúng phải được chấp nhận và cho kết quả đối sánh như phiên bản ba."""
        for q, a, p in [('Does the field-line pattern represent a uniform or non-uniform magnetic field?',
                         'A uniform magnetic field.', 'Uniform.'),
                        ('As MN moves along v in the depicted field, which end has the higher potential: M or N?',
                         'N has a higher potential than M.', 'N.')]:
            r = ref(q, a)
            self.assertTrue(v4_ok(p, r))
            self.assertEqual(v3.choice_match(p, r), v4.choice_match(p, r))


if __name__ == '__main__':
    unittest.main()
