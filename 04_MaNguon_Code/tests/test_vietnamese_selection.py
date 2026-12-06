"""Kiểm cách chọn checkpoint bằng điểm tiếng Việt sau dịch với dữ liệu Validation giả trên CPU."""
import sys
import unittest
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'teacher_aligned'))

class FakeTranslator:
    """Bộ dịch giả theo dõi lời gọi và có thể dịch sai hướng để thử cách chấm."""
    def __init__(self, bad=False):
        """Tạo danh sách lời gọi và ghi nhận có cần mô phỏng bản dịch sai hay không."""
        self.calls = []
        self.bad = bad
    def translate(self, text, target, kind='text'):
        """Ghi lại trường được dịch rồi trả bản tiếng Việt định trước hoặc báo lỗi với đầu vào gây lỗi."""
        self.calls.append((text, target, kind))
        if text == 'FAIL':
            raise ValueError('translation failed')
        return {'North': 'Nam' if self.bad else 'Bắc', 'Points north.': 'Hướng bắc.'}[text]

class VietnameseSelectionTests(unittest.TestCase):
    """Kiểm tra việc dùng đáp án tiếng Việt để chấm và chọn mô hình."""
    def rows(self):
        """Tạo mẫu xác thực có đáp án song ngữ và các trường bí mật dùng để phát hiện rò rỉ."""
        return [{'id':'v1', 'dataset':'eduvqa', 'split':'validation',
                 'scoring_contract':'eduvqa-v4', 'answer_type':'text', 'answer':'North', 'answer_vi':'Bắc',
                 'question':'SECRET QUESTION', 'explanation':'SECRET GOLD'}]
    def predictions(self):
        """Tạo một dự đoán tiếng Anh có đáp án và lời giải tách bằng nhãn trường."""
        return [{'id':'v1', 'raw_output':'Answer: North\nExplanation: Points north.'}]
    def run_score(self, rows=None, predictions=None, translator=None):
        """Chấm dữ liệu cung cấp hoặc dữ liệu mẫu qua bộ dịch thử."""
        from vietnamese_selection import score_translated_validation
        return score_translated_validation(rows or self.rows(), predictions or self.predictions(), translator or FakeTranslator())
    def test_uses_vietnamese_gold_and_does_not_send_gold_to_translator(self):
        """Phép chấm phải dùng đáp án chuẩn tiếng Việt và chỉ gửi đáp án sinh cùng lời giải sinh đến bộ dịch."""
        t = FakeTranslator()
        p, report = self.run_score(translator=t)
        self.assertEqual(report['score'], 1.)
        self.assertEqual(p[0]['raw_answer'], 'North')
        self.assertEqual(p[0]['parsed_answer'], 'Bắc')
        self.assertEqual(t.calls, [('North','Vietnamese','answer'),('Points north.','Vietnamese','explanation')])
    def test_correct_english_but_wrong_translation_is_not_correct(self):
        """Dù đáp án tiếng Anh đúng, dịch sai hướng sang tiếng Việt phải cho điểm 0."""
        _, report = self.run_score(translator=FakeTranslator(bad=True))
        self.assertEqual(report['score'], 0.)
    def test_missing_vietnamese_gold_is_rejected(self):
        """Thiếu đáp án chuẩn tiếng Việt phải làm bước chấm báo lỗi."""
        rows = self.rows(); del rows[0]['answer_vi']
        with self.assertRaises(ValueError): self.run_score(rows=rows)
    def test_test_rows_rejected_before_translation(self):
        """Mẫu Test phải bị từ chối trước lần gọi dịch đầu tiên."""
        rows = self.rows(); rows[0]['split'] = 'test'; t = FakeTranslator()
        with self.assertRaises(ValueError): self.run_score(rows=rows, translator=t)
        self.assertFalse(t.calls)
    def test_error_keeps_denominator_and_clears_stale_answer(self):
        """Lỗi trên một mẫu phải xóa đáp án cũ và giữ mẫu đó trong mẫu số."""
        rows = self.rows() + [dict(self.rows()[0], id='v2')]
        preds = self.predictions() + [{'id':'v2', 'raw_output':'Answer: FAIL', 'parsed_answer':'Bắc'}]
        p, report = self.run_score(rows, preds)
        self.assertEqual(report['n'], 2)
        self.assertEqual(report['failed_n'], 1)
        self.assertEqual(report['score'], .5)
        self.assertEqual(p[1]['parsed_answer'], '')
    def test_generation_failure_does_not_call_translator(self):
        """Dự đoán đã lỗi khi sinh phải nhận điểm 0 mà không gọi bộ dịch."""
        t = FakeTranslator()
        _, report = self.run_score(predictions=[{'id':'v1','error':'OOM','parsed_answer':'Bắc'}], translator=t)
        self.assertEqual(report['score'], 0.)
        self.assertFalse(t.calls)
    def test_duplicate_ids_rejected(self):
        """Trùng mã dự đoán phải làm bước ghép và chấm báo lỗi."""
        with self.assertRaises(ValueError): self.run_score(predictions=self.predictions()*2)
    def test_official_training_stays_blocked(self):
        """Chọn điểm lưu chính thức trên dữ liệu mẫu phải bị chặn khi thiếu điều kiện phê duyệt."""
        from recovery import require_official_selection
        with self.assertRaises(ValueError): require_official_selection(self.rows(), 0)

if __name__ == '__main__': unittest.main()
