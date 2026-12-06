"""Đối chiếu BLEU, ROUGE và điểm đáp án trên các trường hợp từng làm lộ lỗi chuẩn hóa khi chấm."""
from pathlib import Path
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from experiment_v4 import text_metrics as metrics


class TextMetricsRegressionTests(unittest.TestCase):
    """Kiểm tra chấm khớp văn bản, nhãn phân loại và đại lượng có đơn vị."""
    def test_em_preserves_unit_prefix_case(self):
        """So khớp phải phân biệt hoa thường trong đơn vị nhưng chấp nhận đổi hoa thường ở cụm từ thông thường."""
        self.assertEqual(metrics.compute_exact_match("1 mW", "1 MW"), 0)
        self.assertEqual(metrics.compute_exact_match("1 A", "1 a"), 0)
        self.assertEqual(metrics.compute_exact_match("Sang trái", "sang trái"), 1)

    def test_tokenization_is_whitespace_only(self):
        """Tách token theo khoảng trắng phải giữ dấu câu gắn với từ đứng trước."""
        self.assertEqual(metrics.tokenize_ws("A; B"), ["A;", "B"])

    def test_labels_are_not_substrings(self):
        """Nhãn xuất hiện bên trong câu khác nghĩa không được tính là khớp phân loại."""
        self.assertEqual(metrics.compute_canonical_match("10", "1", {"answer_type": "categorical"}), 0)
        self.assertEqual(metrics.compute_canonical_match("Không phải O", "O", {"answer_type": "categorical"}), 0)

    def test_boolean_requires_an_unambiguous_answer(self):
        """Câu chứa cả phủ định và khẳng định phải bị tính sai ở kiểu đáp án đúng sai."""
        self.assertEqual(metrics.compute_canonical_match("Không, có", "Không", {"answer_type": "boolean"}), 0)

    def test_numeric_signed_scientific_notation(self):
        """Số dạng khoa học phải giữ đúng dấu, số mũ và đơn vị để được tính đúng."""
        record = dict(numeric_value=-0.003, canonical_unit="A", unit_required=True,
                      absolute_tolerance=1e-9, relative_tolerance=0)
        self.assertTrue(metrics.score_numeric_sample("−3 × 10⁻³ A", record)["correct"])
        self.assertFalse(metrics.score_numeric_sample("3 × 10⁻³ A", record)["correct"])
        self.assertFalse(metrics.score_numeric_sample("-0.003 mA", record)["correct"])

    def test_numeric_does_not_accept_one_of_several_values(self):
        """Đáp án nêu hai giá trị thay thế không được nhận điểm dù một giá trị đúng."""
        record = dict(numeric_value=1, canonical_unit="A", unit_required=True,
                      absolute_tolerance=0, relative_tolerance=0)
        self.assertFalse(metrics.score_numeric_sample("1 A hoặc 2 A", record)["correct"])

    def test_numeric_unit_conversions(self):
        """Các đại lượng tương đương sau khi đổi đơn vị phải được chấm đúng."""
        for pred,value,unit in [("300 mN",.3,"N"),("0 °C",273.15,"K"),("1 min",60,"s"),("2 cm³",2,"mL")]:
            record=dict(numeric_value=value,canonical_unit=unit,unit_required=True,
                        absolute_tolerance=1e-8,relative_tolerance=0)
            self.assertTrue(metrics.score_numeric_sample(pred, record)["correct"],pred)

    def test_missing_unit_does_not_bypass_numeric_validation(self):
        """Số trùng giá trị tham chiếu nhưng thiếu đơn vị bắt buộc phải bị tính sai."""
        record = dict(answer_type="numeric",numeric_scoring_supported=True,numeric_value=1,
                      canonical_unit="A",unit_required=True,absolute_tolerance=0,relative_tolerance=0)
        self.assertEqual(metrics.compute_canonical_match("1", "1", record), 0)




if __name__ == "__main__":
    unittest.main()
