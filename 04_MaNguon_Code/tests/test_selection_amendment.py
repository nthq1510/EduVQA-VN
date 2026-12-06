"""Dùng điểm Validation giả và hồ sơ giao thức để kiểm cách chọn checkpoint theo loại đáp án và phá hòa."""
import sys
import unittest
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'teacher_aligned'))
import recovery as r


def row(i, answer, policy=None):
    """Tạo mẫu EduVQA có đáp án văn bản và quy tắc chấm tùy chọn."""
    return {'id': i, 'dataset': 'eduvqa', 'split': 'validation', 'scoring_contract': 'eduvqa-v4',
            'answer_type': 'text', 'answer': answer, 'question': 'Q', 'scoring_policy': policy or {}}


def pred(i, answer):
    """Tạo dự đoán có cùng đáp án ở trường đã tách và đầu ra thô."""
    return {'id': i, 'parsed_answer': answer, 'raw_output': f'Answer: {answer}'}


class SelectionMetricTests(unittest.TestCase):
    """Kiểm tra việc chọn thước đo cho đáp án sinh trên tập xác thực."""
    def test_default_is_strict_em_and_type_aware_reports_its_own_score(self):
        """Mặc định phải dùng điểm khớp chính xác, còn chế độ chấm theo loại phải báo điểm riêng và F1."""
        rows = [row('a', 'Not enough information', {'boolean_target': False}), row('b', 'North')]
        preds = [pred('a', 'Insufficient information'), pred('b', 'North')]
        strict = r.generation_score(rows, preds)
        aware = r.generation_score(rows, preds, 'type_aware')
        self.assertEqual(strict['metric'], 'strict_em_v4')
        self.assertEqual(aware['metric'], 'type_aware_accuracy_v4')
        self.assertEqual(aware['score'], aware['type_aware_accuracy'])
        self.assertIn('token_f1', aware)
        self.assertGreaterEqual(aware['score'], strict['score'])

    def test_unknown_selection_metric_is_rejected(self):
        """Tên thước đo chọn mô hình ngoài danh sách hỗ trợ phải gây lỗi."""
        with self.assertRaises(ValueError):
            r.generation_score([row('a', 'North')], [pred('a', 'North')], 'bleu')


class TieBreakTests(unittest.TestCase):
    """Kiểm tra thứ tự ưu tiên khi so sánh hai điểm lưu."""
    base = {'failed_n': 0, 'runtime_failed_n': 0}

    def test_higher_score_wins_regardless_of_loss_or_f1(self):
        """Điểm đáp án cao hơn phải được ưu tiên kể cả khi F1 thấp hơn và hàm mất mát cao hơn."""
        self.assertTrue(r.checkpoint_improves(dict(self.base, score=.6, token_f1=.1), .5, 9., 1., 1, .9))

    def test_tie_on_score_goes_to_higher_f1_then_lower_loss(self):
        """Khi hòa điểm phải so F1 trước, rồi ưu tiên hàm mất mát thấp hơn nếu F1 cũng bằng nhau."""
        tie = dict(self.base, score=.5, token_f1=.7)
        self.assertTrue(r.checkpoint_improves(tie, .5, 5., 1., 1, .6))     # F1 cao hơn được ưu tiên dù loss xấu hơn.
        self.assertFalse(r.checkpoint_improves(tie, .5, .1, 1., 1, .8))    # F1 thấp hơn không được bù bằng loss tốt hơn.
        same_f1 = dict(self.base, score=.5, token_f1=.7)
        self.assertTrue(r.checkpoint_improves(same_f1, .5, .5, 1., 1, .7))
        self.assertFalse(r.checkpoint_improves(same_f1, .5, 1., 1., 1, .7))  # Giữ checkpoint sớm hơn nếu mọi tiêu chí bằng nhau.

    def test_runtime_failure_never_wins(self):
        """Điểm lưu có lỗi thực thi phải bị loại dù điểm đáp án cao hơn."""
        self.assertFalse(r.checkpoint_improves(dict(score=.9, failed_n=1, runtime_failed_n=1), .1, .1, 1., 1, .1))


class GateTests(unittest.TestCase):
    """Kiểm tra điều kiện cho phép đổi quy tắc chọn điểm lưu chính thức."""
    rows = [row('a', 'North')]
    ok = {'date': '2026-11-02', 'selection_metric': 'type_aware', 'selection_input_mode': 'reviewed_en_diagnostic',
          'reference_sha256': 'a' * 64}

    def test_gate_stays_closed_without_amendment(self):
        """Thiếu văn bản sửa đổi phải khiến việc chọn mô hình chính thức bị từ chối."""
        with self.assertRaises(ValueError):
            r.require_official_selection(self.rows, 0)

    def test_complete_amendment_opens_the_gate(self):
        """Văn bản đủ thông tin và đúng cấu hình phải cho phép chọn mô hình chính thức."""
        r.require_official_selection(self.rows, 0, self.ok)

    def test_incomplete_or_wrong_amendment_does_not(self):
        """Sai ngày, thiếu thông tin hoặc dùng giá trị ngoài quy ước phải khiến văn bản sửa đổi bị bác."""
        for bad in [dict(self.ok, date='02/11/2026'), dict(self.ok, selection_metric='strict_em'),
                    dict(self.ok, selection_input_mode='frozen_auto_vi'), dict(self.ok, reference_sha256='')]:
            with self.assertRaises(ValueError):
                r.require_official_selection(self.rows, 0, bad)

    def test_bounded_smoke_is_unaffected(self):
        """Chạy thử với giới hạn hai bước phải được phép dù thiếu văn bản sửa đổi."""
        r.require_official_selection(self.rows, 2)


if __name__ == '__main__':
    unittest.main()
