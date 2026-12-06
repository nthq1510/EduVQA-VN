"""Kiểm tra cách chấm đáp án và đơn vị bằng các cặp dự đoán, tham chiếu có kết quả biết trước."""
import unittest
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from experiment_v4.scoring import score_answer, normalize_text, boolean_value

class ScientificScoringRegressionTests(unittest.TestCase):
    """Kiểm tra phép chấm đáp án vật lí theo kí hiệu, kiểu dữ liệu và quy tắc khớp chính xác."""
    def test_scientific_case_is_never_folded(self):
        """Đổi hoa thường của một kí hiệu khoa học phải làm đáp án sai."""
        for good,bad in [('ω.','Ω.'),('V₀.','v₀.'),('T₁.','t₁.'),('He','HE'),('B','b')]:
            r={'answer':good,'answer_type':'symbolic','numeric':None}
            self.assertFalse(score_answer(bad,r)['primary_correct'])

    def test_strict_em_keeps_punctuation_and_unicode_minus(self):
        """So khớp chính xác phải giữ dấu câu và dấu trừ Unicode, chỉ dung thứ khoảng trắng ngoài cùng."""
        r={'answer':'−2.','answer_type':'text','numeric':None}
        self.assertEqual(score_answer('-2',r)['exact_match'],0)
        self.assertEqual(score_answer('  −2.  ',r)['exact_match'],1)

    def test_boolean_contradictions_are_rejected(self):
        """Đáp án mâu thuẫn hoặc báo thiếu dữ kiện không được tính đúng cho câu hỏi có đáp án phủ định thông thường."""
        r={'answer':'Không.','answer_type':'boolean','numeric':None}
        for s in ['Không chắc','Không đủ dữ kiện sai; thực ra có đủ dữ kiện.',
                  'Không đủ dữ kiện để tính, nhưng có đủ dữ kiện.','Có, không']:
            self.assertFalse(score_answer(s,r,{'boolean_target':False})['primary_correct'])

    def test_long_reference_requires_explicit_boolean_policy(self):
        """Đáp án tham chiếu dài cần quy tắc đúng sai tường minh để chấm câu trả lời phủ định ngắn."""
        r={'answer':'Không đủ dữ kiện để tính.','answer_type':'boolean','numeric':None}
        self.assertTrue(score_answer('No.',r,{'boolean_target':False})['primary_correct'])
        self.assertTrue(score_answer(r['answer'],r,{'boolean_target':False})['primary_correct'])
        self.assertFalse(score_answer('Yes.',r,{'boolean_target':False})['primary_correct'])

    def test_numeric_unit_and_empty_text(self):
        """Đáp án số phải có đơn vị tương thích và đáp án văn bản rỗng phải bị tính sai."""
        r={'answer':'2 s','answer_type':'numeric','numeric':{'value':2,'unit':'s','absolute_tolerance':0}}
        self.assertTrue(score_answer('2000 ms',r)['primary_correct'])
        self.assertFalse(score_answer('2 S',r)['primary_correct'])
        self.assertFalse(score_answer('',{'answer':'x','answer_type':'text'})['primary_correct'])

if __name__=='__main__':unittest.main()


class AnswerabilityClassTests(unittest.TestCase):
    """Kiểm tra lớp đáp án dành cho câu hỏi thiếu dữ kiện."""
    ref = {'answer': 'There is insufficient information to determine bond length.', 'answer_type': 'boolean'}
    policy = {'boolean_target': False}

    def test_any_declared_wording_of_insufficiency_counts(self):
        """Các cách diễn đạt thiếu dữ kiện đã khai báo và câu phủ định ngắn đều phải được chấp nhận."""
        from experiment_v4.scoring import score_answer
        for pred in ['Insufficient information.', 'There is insufficient information.', 'Not enough information to determine it.',
                     'Chưa đủ dữ kiện.', 'Không đủ dữ kiện', 'No.', 'Không.']:
            self.assertTrue(score_answer(pred, self.ref, self.policy)['primary_correct'], pred)

    def test_other_answers_do_not_count(self):
        """Khẳng định đủ dữ kiện, đoán giá trị và để trống đều phải bị tính sai."""
        from experiment_v4.scoring import score_answer
        for pred in ['Yes.', 'North.', 'It is 0.5 nm.', '']:
            self.assertFalse(score_answer(pred, self.ref, self.policy)['primary_correct'], pred)

    def test_plain_yes_no_reference_is_unaffected(self):
        """Với đáp án phủ định thông thường, chỉ câu phủ định phù hợp được điểm trong hai trường hợp đã cho."""
        from experiment_v4.scoring import score_answer
        ref = {'answer': 'No.', 'answer_type': 'boolean'}
        self.assertFalse(score_answer('Insufficient information.', ref, {})['primary_correct'])
        self.assertTrue(score_answer('No.', ref, {})['primary_correct'])
