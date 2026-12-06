"""Tạo các cặp đầu ra kiểm soát để đối chiếu thống kê nhiều mẫu và quyết định đạt hay trượt."""
import sys
import unittest
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'teacher_aligned'))
import parity_stats as ps


def record(sample_id, error_scale, token_flip=False, seed=0):
    """Tạo bản ghi đối chiếu theo hạt giống, mức sai lệch và tùy chọn đổi token."""
    g = torch.Generator().manual_seed(seed)
    reference = torch.randn(1, 32, 8, generator=g) * 10
    exact = reference + torch.randn(1, 32, 8, generator=g)           # Tạo mức nhiễu tham chiếu FP16 xấp xỉ 1.
    prefix = reference + torch.randn(1, 32, 8, generator=g) * error_scale
    logits_ref = torch.randn(1, 1, 50, generator=g)
    logits = logits_ref + torch.randn(1, 1, 50, generator=g) * 0.001
    tokens = [3, 4, 5, 6]
    reference_tokens = [3, 4, 9, 6] if token_flip else list(tokens)
    return ps.sample_record(sample_id, prefix, reference, exact, logits, logits_ref, tokens, reference_tokens)


class SampleTests(unittest.TestCase):
    """Kiểm tra các chỉ số đối chiếu tính riêng cho từng mẫu."""
    def test_small_error_has_small_ratios_and_matches(self):
        """Sai lệch nhỏ phải cho tỉ số thấp, độ tương đồng cao và chuỗi sinh trùng khớp."""
        r = record('a', 0.02)
        self.assertLess(r['max_ratio'], 0.25)
        self.assertLess(r['mean_ratio'], 0.25)
        self.assertTrue(r['top1_match'])
        self.assertTrue(r['greedy_sequence_match'])
        self.assertEqual(r['greedy_prefix_length'], 4)
        self.assertGreater(r['prefix']['cosine'], 0.999)

    def test_token_difference_is_located(self):
        """Đổi token thứ ba phải làm hai chuỗi khác nhau với tiền tố chung dài hai token."""
        r = record('b', 0.02, token_flip=True)
        self.assertFalse(r['greedy_sequence_match'])
        self.assertEqual(r['greedy_prefix_length'], 2)

    def test_shape_mismatch_is_an_error_not_a_pass(self):
        """Tensor khác kích thước phải làm bước lập bản ghi báo lỗi."""
        with self.assertRaises(ValueError):
            ps.sample_record('c', torch.zeros(1, 4, 8), torch.zeros(1, 4, 8), torch.zeros(1, 5, 8),
                             torch.zeros(1, 1, 5), torch.zeros(1, 1, 5), [1], [1])

    def test_zero_noise_floor_never_passes(self):
        """Mức nhiễu bằng 0 phải cho tỉ số không xác định và mẫu bị tính trượt."""
        x = torch.ones(1, 4, 8)
        r = ps.sample_record('d', x, x, x, torch.zeros(1, 1, 5), torch.zeros(1, 1, 5), [1], [1])
        self.assertIsNone(r['max_ratio'])
        self.assertFalse(ps.passes(r, 1.0))


class SummaryTests(unittest.TestCase):
    """Kiểm tra cách tổng hợp độ nhạy, khoảng tin cậy và kết luận đối chiếu."""
    def test_sensitivity_is_monotone_in_the_limit(self):
        """Nới ngưỡng phải cho số mẫu đạt không giảm trên cùng 12 bản ghi."""
        records = [record(f's{i}', 0.02 + 0.08 * i, seed=i) for i in range(12)]
        summary = ps.summarize(records)
        rates = [row['passed'] for row in summary['sensitivity']]
        self.assertEqual(rates, sorted(rates))
        self.assertEqual(summary['n'], 12)

    def test_verdict_requires_every_sample(self):
        """Một mẫu xấu phải khiến kết luận chung trượt và xuất hiện ở đầu danh sách sai số lớn nhất."""
        good = [record(f'g{i}', 0.02, seed=i) for i in range(9)]
        bad = record('bad', 1.0, seed=99)                    # Đặt sai số bằng mức nhiễu để thử ranh giới quyết định.
        summary = ps.summarize(good + [bad])
        self.assertFalse(ps.verdict(summary)['passed'])
        self.assertEqual(summary['worst_by_max_ratio'][0], 'bad')
        self.assertTrue(ps.verdict(ps.summarize(good))['passed'])

    def test_unmeasurable_samples_count_as_failures(self):
        """Mẫu không đo được mức nhiễu phải được liệt kê và làm kết luận chung trượt."""
        x = torch.ones(1, 4, 8)
        broken = ps.sample_record('flat', x, x, x, torch.zeros(1, 1, 5), torch.zeros(1, 1, 5), [1], [1])
        summary = ps.summarize([record('ok', 0.02), broken])
        self.assertEqual(summary['unmeasurable_noise_floor'], ['flat'])
        self.assertFalse(ps.verdict(summary)['passed'])

    def test_empty_input_is_rejected(self):
        """Danh sách bản ghi rỗng phải làm bước tổng hợp báo lỗi."""
        with self.assertRaises(ValueError):
            ps.summarize([])

    def test_wilson_interval_brackets_the_rate(self):
        """Khoảng tin cậy Wilson cho 8 trên 10 lần đạt phải chứa tỉ lệ 0,8."""
        lo, hi = ps.wilson(8, 10)
        self.assertLess(lo, 0.8)
        self.assertGreater(hi, 0.8)


class SelectionTests(unittest.TestCase):
    """Kiểm tra cách lấy mẫu xác thực để so sánh hai mô hình."""
    def rows(self, test=False):
        """Tạo các dòng xác thực từ hai bộ dữ liệu và tùy chọn thêm một dòng Test."""
        rows = [{'id': f'{d}-{i}', 'dataset': d, 'split': 'validation', 'question': 'q', 'image_path': 'x.png'}
                for d in ('scienceqa', 'eduvqa') for i in range(60)]
        if test:
            rows.append({'id': 't', 'dataset': 'eduvqa', 'split': 'test', 'question': 'q', 'image_path': 'x.png'})
        return rows

    def test_deterministic_balanced_and_validation_only(self):
        """Cùng hạt giống phải chọn cùng mẫu xác thực cân bằng giữa hai nguồn, còn đổi hạt giống phải thay đổi danh sách."""
        import parity_multi as pm
        a = pm.select_samples(self.rows(), 50, seed=42)
        b = pm.select_samples(self.rows(), 50, seed=42)
        self.assertEqual([r['id'] for r in a], [r['id'] for r in b])
        self.assertEqual(len({r['id'] for r in a}), 50)
        self.assertEqual(sum(r['dataset'] == 'eduvqa' for r in a), 25)
        self.assertNotEqual([r['id'] for r in a], [r['id'] for r in pm.select_samples(self.rows(), 50, seed=7)])

    def test_test_rows_are_refused(self):
        """Có dòng Test trong đầu vào phải khiến bước chọn mẫu báo lỗi."""
        import parity_multi as pm
        with self.assertRaises(ValueError):
            pm.select_samples(self.rows(test=True), 50)

    def test_not_enough_rows_is_an_error(self):
        """Yêu cầu lấy nhiều mẫu hơn số dòng hiện có phải bị từ chối."""
        import parity_multi as pm
        with self.assertRaises(ValueError):
            pm.select_samples(self.rows()[:10], 50)

    def test_rows_without_english_question_are_skipped(self):
        """Sau khi bỏ câu hỏi tiếng Anh bị trống, các mẫu đã chọn phải đến từ nguồn còn câu hỏi hợp lệ."""
        import parity_multi as pm
        rows = self.rows()
        for r in rows[:60]:
            r['question'] = ''
        chosen = pm.select_samples(rows, 50)
        self.assertTrue(all(r['dataset'] == 'eduvqa' for r in chosen))


if __name__ == '__main__':
    unittest.main()
