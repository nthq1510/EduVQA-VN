"""Đối chiếu các câu trả lời số tiếng Anh với kết quả mong đợi khi bật quy tắc khớp đơn vị và tên vật."""
import json
import sys
import unittest
from pathlib import Path

sys.path[:0] = [str(Path(__file__).resolve().parents[1]),
               str(Path(__file__).resolve().parents[1]/'teacher_aligned')]
from experiment_v4.metrics import score_rows
from experiment_v4.scoring import score_answer, CANDIDATE_SCORER
from recovery import generation_score

class EnglishNumericCandidateTests(unittest.TestCase):
    """Kiểm tra quy tắc chấm thử nghiệm cho đáp án số tiếng Anh."""
    def reference(self, gold='2 weights.', value=2, unit='1', tolerance=0):
        """Tạo đáp án tham chiếu kèm giá trị số, đơn vị và sai số tuyệt đối."""
        return dict(id='q', answer=gold, answer_type='numeric', scoring_contract='eduvqa-v4',
                    numeric=dict(value=value, unit=unit, absolute_tolerance=tolerance))

    def candidate(self, text, ref, language='en'):
        """Trả về kết quả đúng hoặc sai của bộ chấm thử nghiệm cho ngôn ngữ đã chọn."""
        return score_answer(text, ref, scorer_revision=CANDIDATE_SCORER,
                            reference_language=language)['primary_correct']

    def test_astra_cases(self):
        """Các cách ghi số kèm từ tiếng Anh phải đạt hoặc trượt theo giá trị, đơn vị và sai số của từng ví dụ."""
        cases = [['2 meters.', '2 meters.', 2, '1', 0, True],
         ['3 meters.', '2 meters.', 2, '1', 0, False],
         ['2 meters.', '2 weights.', 2, '1', 0, False],
         ['Approximately 2 neutron.', '2 weights.', 2, '1', 0, False],
         ['2 weights and 3 coils.', '2 weights.', 2, '1', 0, False],
         ['2 meters.', '2 V.', 2, 'V', 0, False],
         ['2 coils.', '2.', 2, '1', 0, False],
         ['Approximately -2 V.', '-2 V.', -2, 'V', 0, True],
         ['Approximately 2 V.', '-2 V.', -2, 'V', 0, False],
         ['Approximately 8,8MeV/nucleon.', '8.8MeV/nucleon', 8.8, 'MeV/nucleon', 0, True],
         ['Approximately 8.9MeV/nucleon.', '8.8MeV/nucleon', 8.8, 'MeV/nucleon', 0, False],
         ['Approximately 2 v.', '2 V.', 2, 'V', 0, False],
         ['Approximately 2 V or 3 V.', '2 V.', 2, 'V', 0, False]]
        for pred,gold,value,unit,tolerance,expected in cases:
            with self.subTest(pred=pred,gold=gold):
                self.assertEqual(self.candidate(pred,self.reference(gold,value,unit,tolerance)),expected)

    def test_language_is_explicit_and_vi_uses_r4(self):
        """Bộ chấm thử nghiệm đòi khai báo ngôn ngữ và vẫn bác cách ghi “2 weights.” ở chế độ tiếng Việt."""
        ref=self.reference()
        self.assertFalse(score_answer('2 weights.',ref)['primary_correct'])
        self.assertFalse(self.candidate('2 weights.',ref,'vi'))
        with self.assertRaises(ValueError):
            score_answer('2 weights.',ref,scorer_revision=CANDIDATE_SCORER)

    def test_one_prefix_and_whole_answer_only(self):
        """Đáp án rỗng, lặp từ chỉ xấp xỉ, dùng tiền tố ngoài quy ước hoặc nêu hai giá trị đều phải bị bác."""
        ref=self.reference('2 V.',2,'V')
        for text in ['', 'Approximately Approximately 2 V.', 'About 2 V.',
                     'Approximately 2 V and 3 V.', 'Approximately 2 V, but 3 V.']:
            with self.subTest(text=text):
                self.assertFalse(self.candidate(text,ref))

    def test_tolerance_sign_and_unit_case(self):
        """Giá trị xấp xỉ trong sai số được chấp nhận nếu giữ đúng dấu và chữ hoa của đơn vị."""
        ref=self.reference('8.8 V.',8.8,'V',.2)
        self.assertTrue(self.candidate('Approximately 8.9 V.',ref))
        for text in ['Approximately 9.1 V.', 'Approximately -8.8 V.', 'Approximately 8.8 v.']:
            self.assertFalse(self.candidate(text,ref))

    def test_error_overrides_new_credit(self):
        """Dự đoán có cờ lỗi vẫn phải bị tính sai dù nội dung đủ điều kiện nhận điểm."""
        ref=self.reference()
        pred=dict(id='q',parsed_answer='2 weights.',error='failed')
        result=score_rows([ref],[pred],scorer_revision=CANDIDATE_SCORER,reference_language='en')
        self.assertFalse(result['scores'][0]['primary_correct'])
        self.assertEqual(result['failed_n'],1)
        self.assertEqual(result['scorer_revision'],CANDIDATE_SCORER)

    def test_checkpoint_path_uses_same_judgment(self):
        """Điểm chọn mô hình phải dùng đúng phiên bản bộ chấm đã yêu cầu cho đáp án tiếng Anh."""
        ref=self.reference()
        preds=[dict(id='q',parsed_answer='2 weights.',error=None)]
        result=generation_score([ref],preds,'type_aware',scorer_revision=CANDIDATE_SCORER,reference_language='en')
        self.assertEqual(result['score'],1)
        self.assertEqual(result['scorer_revision'],CANDIDATE_SCORER)
        self.assertEqual(generation_score([ref],preds,'type_aware')['score'],0)

    def test_unknown_version_rejected(self):
        """Tên phiên bản bộ chấm lạ phải làm phát sinh lỗi."""
        with self.assertRaises(ValueError):
            score_answer('2',self.reference(),scorer_revision='unknown')

if __name__=='__main__':
    unittest.main()
