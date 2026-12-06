"""Kiểm tra từng quy tắc chấm tiếng Anh bản 3 với cả đáp án đúng và sai do nhóm tạo."""
import unittest
from experiment_v4.scoring import (score_answer, LEGACY_SCORER, CANDIDATE_SCORER, R5_SCORER, CANDIDATE_V2_SCORER,
                                   CANDIDATE_V3_SCORER)
from experiment_v4 import en_canonical_v3 as v3


def text_ref(answer, question='What is it?', kind='text'):
    """Tạo đáp án tham chiếu dạng văn bản cùng câu hỏi và loại đáp án."""
    return {'answer': answer, 'answer_type': kind, 'numeric': None, 'question': question}


def ok(pred, ref, revision=CANDIDATE_V3_SCORER, lang='en'):
    """Chấm dự đoán với ngôn ngữ và phiên bản bộ chấm được chọn."""
    return score_answer(pred, ref, scorer_revision=revision, reference_language=lang)


class Canonical(unittest.TestCase):
    """Kiểm tra quy tắc chuẩn hóa đáp án tiếng Anh."""
    def test_articles_case_plural_subscripts(self):
        """Các biến thể về mạo từ, chữ hoa, số nhiều và chỉ số dưới trong ví dụ phải khớp qua chuẩn hóa."""
        for pred, gold in [('The stator.', 'Stator.'), ('Kelvin (K).', 'Kelvins (K).'), ('B1.', 'B₁.'),
                           ('62Ni', '⁶²Ni.'), ('A thermometer.', 'Thermometer.'), ('α and β+ radiation.', 'α and β⁺ radiation.'),
                           ('two', '2.')]:
            r = ok(pred, text_ref(gold))
            self.assertTrue(r['primary_correct'], (pred, gold)); self.assertEqual(r['primary_method'], 'en_canonical_match')

    def test_wrong_answers_stay_wrong(self):
        """Chuẩn hóa vẫn phải phân biệt vật thể, dụng cụ và chiều bất đẳng thức khác nhau."""
        for pred, gold in [('The rotor.', 'Stator.'), ('B2.', 'B₁.'), ('n.', 'N.'), ('S.', 'N.'), ('Kelvin.', 'Kelvins (K).'),
                           ('A voltmeter.', 'An ammeter.'), ('Q < 0.', 'Q > 0.')]:
            self.assertFalse(ok(pred, text_ref(gold))['primary_correct'], (pred, gold))

    def test_single_letter_label_A_is_not_an_article(self):
        """Chữ A đứng riêng phải khớp chính nó và không được bỏ như một mạo từ."""
        self.assertFalse(ok('A.', text_ref('V.'))['primary_correct'])
        self.assertTrue(ok('A.', text_ref('A.'))['primary_correct'])


class Choice(unittest.TestCase):
    """Kiểm tra cách nhận đáp án rút gọn trong câu hỏi có phương án thay thế."""
    def test_short_answer_to_alternative_question(self):
        """Đáp án ngắn nêu đúng phương án phải được chấp nhận theo quy tắc lựa chọn tiếng Anh."""
        cases = [('Which emf pulse occurs first in time: negative or positive?', 'The negative pulse occurs first.', 'Negative.'),
                 ('Is arrow F drawn along the thumb or along the four fingers?', 'Along the thumb.', 'The thumb.'),
                 ('Which end has the higher potential: M or N?', 'N has a higher potential than M.', 'N.'),
                 ('Does the field-line pattern represent a uniform or non-uniform magnetic field?', 'A uniform magnetic field.', 'A uniform field.')]
        for q, gold, pred in cases:
            r = ok(pred, text_ref(gold, q))
            self.assertTrue(r['primary_correct'], (q, pred)); self.assertEqual(r['primary_method'], 'en_choice_option')

    def test_wrong_option_or_no_option_stays_wrong(self):
        """Đáp án chỉ sai phương án hoặc không nêu được phương án nào phải bị tính sai."""
        cases = [('Which emf pulse occurs first in time: negative or positive?', 'The negative pulse occurs first.', 'Positive.'),
                 ('Which end has the higher potential: M or N?', 'N has a higher potential than M.', 'M.'),
                 ('Does the symbol represent current into or out of the image plane?', 'Out of the image plane.', 'Into the image plane.'),
                 ('Does the field-line pattern represent a uniform or non-uniform magnetic field?', 'A uniform magnetic field.', 'Non-uniform.'),
                 ('Which emf pulse occurs first in time: negative or positive?', 'The negative pulse occurs first.', 'Positive, then negative.'),
                 ('Which emf pulse occurs first in time: negative or positive?', 'The negative pulse occurs first.', 'The pulse.')]
        for q, gold, pred in cases:
            self.assertFalse(ok(pred, text_ref(gold, q))['primary_correct'], (q, pred))

    def test_no_rule_without_alternative_question(self):
        """Câu hỏi không nêu hai phương án rõ ràng không được hưởng quy tắc chấm lựa chọn."""
        self.assertFalse(ok('Negative.', text_ref('The negative pulse occurs first.', 'Which pulse occurs first?'))['primary_correct'])
        self.assertIsNone(v3.choice_options('Name the colour or shade shown'))


class BareCount(unittest.TestCase):
    """Kiểm tra cách chấm câu trả lời về số lượng vật."""
    ref = {'answer': '2.', 'answer_type': 'numeric', 'question': 'How many dots?',
           'numeric': {'value': 2, 'unit': '1', 'absolute_tolerance': 0}}

    def test_count_noun_accepted_wrong_number_or_unit_rejected(self):
        """Số lượng kèm đúng danh từ đếm được chấp nhận, còn sai số lượng hoặc dùng đơn vị vật lí phải bị bác."""
        self.assertEqual(ok('2 dots.', self.ref)['primary_method'], 'en_bare_count_noun')
        self.assertTrue(ok('2 dots.', self.ref)['primary_correct'])
        self.assertFalse(ok('3 dots.', self.ref)['primary_correct'])
        self.assertFalse(ok('2 seconds.', self.ref)['primary_correct'])
        self.assertFalse(ok('2 kelvins.', self.ref)['primary_correct'])


class Isolation(unittest.TestCase):
    """Kiểm tra phạm vi áp dụng của các quy tắc mới theo ngôn ngữ và phiên bản."""
    def test_vietnamese_references_score_as_v2(self):
        """Đáp án tiếng Việt phải giữ cách chấm của phiên bản trước dù có thêm mạo từ tiếng Anh."""
        ref = text_ref('Stato.')
        self.assertEqual(ok('Cái stato.', ref, lang='vi')['primary_correct'], ok('Cái stato.', ref, CANDIDATE_V2_SCORER, 'vi')['primary_correct'])
        self.assertFalse(ok('the Stato', ref, lang='vi')['primary_correct'])

    def test_older_revisions_unchanged(self):
        """Các phiên bản cũ vẫn phải tính sai biến thể có thêm mạo từ trong ví dụ."""
        ref = text_ref('Stator.')
        self.assertFalse(score_answer('The stator.', ref, scorer_revision=LEGACY_SCORER)['primary_correct'])
        self.assertFalse(score_answer('The stator.', ref, scorer_revision=R5_SCORER)['primary_correct'])
        for rev in (CANDIDATE_SCORER, CANDIDATE_V2_SCORER):
            self.assertFalse(score_answer('The stator.', ref, scorer_revision=rev, reference_language='en')['primary_correct'])


if __name__ == '__main__':
    unittest.main()
