"""Kiểm tra các thành phần chuẩn bị dữ liệu và chấm khi dùng cùng nhau. Kết quả từng ca do unittest báo."""
import unittest
from pathlib import Path
import sys

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'teacher_aligned'))
from experiment_v4.metrics import score_rows
from recovery import generation_score


class MetricIntegrationTests(unittest.TestCase):
    """Kiểm tra cách chấm dự đoán khi chọn điểm lưu mô hình."""
    def rows(self):
        """Tạo mẫu EduVQA có đáp án là kí hiệu omega thường."""
        return [{'id':'x','dataset':'eduvqa','answer':'ω.','answer_type':'symbolic',
                 'scoring_contract':'eduvqa-v4','scoring_policy':{}}]

    def test_selection_uses_strict_em_and_preserves_greek_case(self):
        """Điểm khớp chính xác phải phân biệt omega hoa và thường khi chọn điểm lưu."""
        rows=self.rows()
        wrong=[{'id':'x','parsed_answer':'Ω.'}]
        good=[{'id':'x','parsed_answer':'ω.'}]
        self.assertEqual(generation_score(rows,wrong)['score'],0.)
        self.assertEqual(generation_score(rows,good)['score'],1.)
        self.assertEqual(generation_score(rows,good)['metric'],'strict_em_v4')

    def test_exact_id_alignment_and_failures(self):
        """Thiếu hoặc sai mã mẫu phải báo lỗi, còn dự đoán đã ghi nhận lỗi phải nhận điểm 0."""
        with self.assertRaises(ValueError):score_rows(self.rows(),[])
        with self.assertRaises(ValueError):score_rows(self.rows(),[{'id':'other','parsed_answer':'ω.'}])
        report=score_rows(self.rows(),[{'id':'x','parsed_answer':'ω.','error':'failed'}])
        self.assertEqual(report['exact_match'],0.)

if __name__=='__main__':unittest.main()
