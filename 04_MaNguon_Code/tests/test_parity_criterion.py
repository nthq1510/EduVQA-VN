"""Dùng tensor giả để kiểm tiêu chí so prefix FP16 với nền nhiễu của bản tham chiếu và giữ cố định hành vi ở sát ngưỡng."""
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'teacher_aligned'))


class PrefixNoiseFloorTests(unittest.TestCase):
    """Kiểm tra sai số tiền tố so với mức nhiễu của phép tính tham chiếu."""
    def setUp(self):
        """Tạo tensor tham chiếu và bản có nhiễu với hạt giống cố định."""
        import torch
        torch.manual_seed(7)
        self.reference = torch.randn(1, 32, 8) * 10
        self.exact = self.reference + torch.randn(1, 32, 8) * 1.0     # Tạo độ lệch FP16 của bản tham chiếu xấp xỉ 1.

    def check(self, actual, **kw):
        """So tiền tố đầu vào với hai tensor tham chiếu theo các tùy chọn đã cho."""
        from validate_backbone import prefix_noise_floor_check
        return prefix_noise_floor_check(actual, self.reference, self.exact, **kw)

    def test_error_far_below_noise_floor_passes(self):
        """Sai số nhỏ hơn nhiều so với nhiễu nền phải cho cả hai tỉ số trong ngưỡng 0,25."""
        import torch
        actual = self.reference + torch.randn_like(self.reference) * 0.02
        result = self.check(actual)
        self.assertTrue(result['passed'])
        self.assertLessEqual(result['max_ratio'], 0.25)
        self.assertLessEqual(result['mean_ratio'], 0.25)

    def test_error_as_large_as_noise_floor_fails(self):
        """Sai số lớn bằng mức nhiễu nền phải làm phép đối chiếu trượt."""
        result = self.check(self.exact)          # Tạo sai số cùng cỡ với độ lệch của chính tham chiếu.
        self.assertFalse(result['passed'])

    def test_mean_ratio_alone_can_fail(self):
        """Riêng tỉ số sai số trung bình vượt ngưỡng cũng đủ để phép đối chiếu trượt."""
        import torch
        actual = self.reference.clone()
        actual += torch.randn_like(actual) * 0.6   # Sai số trải đều nên chỉ kiểm tỉ số lớn nhất sẽ bỏ lọt lỗi.
        self.assertFalse(self.check(actual)['passed'])

    def test_shape_mismatch_nonfinite_and_zero_floor_never_pass(self):
        """Sai kích thước, giá trị không hữu hạn hoặc mức nhiễu bằng 0 đều phải khiến đối chiếu trượt."""
        import torch
        from validate_backbone import prefix_noise_floor_check
        self.assertFalse(self.check(self.reference[:, :16])['passed'])
        bad = self.reference.clone(); bad[0, 0, 0] = float('nan')
        self.assertFalse(self.check(bad)['passed'])
        self.assertFalse(prefix_noise_floor_check(self.reference + 0.001, self.reference, self.reference)['passed'])

    def test_limit_is_not_loosened_beyond_the_documented_value(self):
        """Hằng số giới hạn tỉ số nhiễu phải giữ ở mức 0,25."""
        import validate_backbone
        self.assertEqual(validate_backbone.PREFIX_NOISE_RATIO, 0.25)


class VitPrecisionPathTests(unittest.TestCase):
    """Kiểm tra kiểu số dùng trên nhánh bộ mã hóa ảnh."""
    def test_vit_weights_are_not_cast_to_fp16(self):
        """Mã nạp trọng số thị giác phải giữ đường tính toán tham chiếu và tránh ép trọng số ViT sang float16."""
        root = Path(__file__).resolve().parents[1] / 'teacher_aligned'
        for name in ('model.py', 'validate_backbone.py'):
            text = (root / name).read_text(encoding='utf-8')
            self.assertNotIn("visual_encoder.to('cuda', dtype=torch.float16)", text, name)
            self.assertIn("'visual_encoder', 'ln_vision', 'Qformer', 't5_proj']", text, name)


if __name__ == '__main__':
    unittest.main()
