"""Kiểm tra lại các lỗi về dữ liệu và quy tắc chấm bằng ca hồi quy. Mỗi ca đối chiếu kết quả với giá trị mong đợi."""
import sys,unittest
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'teacher_aligned'))
from core import parse_output,build_prompt
from experiment_v4.scoring import score_answer

class ContractRepairs(unittest.TestCase):
    """Kiểm tra quy ước đặt câu hỏi, đọc đầu ra và chấm đáp án."""
    def test_abstention_is_not_boolean_false(self):
        """Câu trả lời thiếu dữ kiện phải bị chấm sai khi đáp án là “Không”, còn “No” được chấp nhận."""
        gold={'answer':'Không','answer_type':'boolean'}
        for pred in ['Chưa đủ dữ kiện','Insufficient information']:
            self.assertFalse(score_answer(pred,gold)['primary_correct'])
        self.assertTrue(score_answer('No',gold)['primary_correct'])
    def test_relative_tolerance_and_units(self):
        """Sau khi đổi kPa sang Pa, chỉ giá trị nằm trong sai số cho phép mới được tính đúng."""
        gold={'answer':'100 Pa','answer_type':'numeric','numeric':{'value':100,'unit':'Pa','absolute_tolerance':0}}
        self.assertTrue(score_answer('0.101 kPa',gold,{'relative_tolerance':.02})['primary_correct'])
        self.assertFalse(score_answer('103 Pa',gold,{'relative_tolerance':.02})['primary_correct'])
        self.assertFalse(score_answer('101 Pa',gold)['primary_correct'])
    def test_parser_requires_unique_answer_in_structured_mode(self):
        """Chế độ có cấu trúc đòi một trường đáp án đứng trước lời giải, còn chế độ chỉ đáp án nhận cả văn bản trần."""
        for text in ['North','Answer: North\nAnswer: South\nExplanation: x','Explanation: x\nAnswer: North']:
            with self.assertRaises(ValueError):parse_output(text)
        self.assertEqual(parse_output('North',mode='answer_only'),('North',''))
        self.assertEqual(parse_output('Answer: North'),('North',''))
        self.assertEqual(parse_output('Answer: 2 V Explanation: Shown.'),('2 V','Shown.'))
    def test_prompt_matches_thesis_and_does_not_contain_gold(self):
        """Lời nhắc phải chứa ngữ cảnh, gợi ý và yêu cầu ghi nội dung lựa chọn, đồng thời giấu dữ liệu đáp án."""
        p=build_prompt({'question':'Which?','choices':['x','y'],'hint':'Given context','answer':'SECRET_GOLD','explanation':'SECRET_REASON','knowledge_facts':['SECRET_FACT']})
        self.assertIn('Context: Answer the question using the provided image',p)
        self.assertIn('write the content of the chosen option',p)
        self.assertIn('Hint: Given context',p)
        self.assertNotIn('SECRET',p)
    def test_canonical_string_em_is_separate_from_type_accuracy(self):
        """Hai cách viết 2 s và 2000 ms đạt điểm theo loại nhưng không khớp chuỗi đáp án."""
        from experiment_v4.metrics import score_rows
        r=[{'id':'n','answer':'2 s','answer_type':'numeric','numeric':{'value':2,'unit':'s','absolute_tolerance':0}}]
        report=score_rows(r,[{'id':'n','parsed_answer':'2000 ms'}])
        self.assertEqual(report['canonical_exact_match'],0)
        self.assertEqual(report['type_aware_accuracy'],1)

if __name__=='__main__':unittest.main()
