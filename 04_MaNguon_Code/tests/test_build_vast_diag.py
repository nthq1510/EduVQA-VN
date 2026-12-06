"""Đọc lệnh phân tích Validation và đối chiếu các tham số với thiết kế so sánh giữa mô hình nền, S3 và ảnh trắng."""
import subprocess
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
SCRIPT = ROOT / '04_MaNguon_Code/experiment_v4/vast/run_diag.sh'


def runs():
    """Chạy lệnh liệt kê cấu hình rồi ghép mỗi tên với chuỗi đối số tương ứng."""
    out = subprocess.run(['bash', str(SCRIPT), 'show'], capture_output=True, text=True, check=True, cwd=ROOT).stdout
    return dict(line.split('\t', 1) for line in out.strip().split('\n'))


class DiagBundleTests(unittest.TestCase):
    """Kiểm tra các lệnh dự đoán dùng để chẩn đoán ảnh và lời nhắc."""
    def test_eight_runs_s0_and_three_s3_seeds_with_and_without_image(self):
        """Danh sách phải có tám cấu hình, trong đó mỗi hạt giống S3 có cả trường hợp ảnh thật và ảnh trống."""
        r = runs()
        self.assertEqual(set(r), {'S0a', 'S0b'} | {f'S3_seed{s}' for s in (42, 43, 44)} | {f'S3blank_seed{s}' for s in (42, 43, 44)})
        for s in (42, 43, 44):
            self.assertIn(f'--adapter s23_runs/S3_seed{s}/best', r[f'S3_seed{s}'])
            self.assertIn('--image-condition blank', r[f'S3blank_seed{s}'])
            self.assertNotIn('--image-condition', r[f'S3_seed{s}'])

    def test_s0_runs_have_no_adapter_and_s0b_uses_the_blip2_prompt_without_tags(self):
        """Hai cấu hình nền phải bỏ bộ điều hợp và cấu hình dùng lời nhắc BLIP-2 ngắn chỉ được đặt kiểu lời nhắc."""
        r = runs()
        self.assertNotIn('--adapter', r['S0a'] + r['S0b'])
        self.assertIn('--symbol-map t5-tags-v1', r['S0a'])
        self.assertEqual(r['S0b'], '--prompt-style blip2-short')

    def test_every_option_exists_in_predict_and_no_test_access(self):
        """Mỗi tùy chọn phải có trong lệnh dự đoán và kịch bản chỉ được yêu cầu tập xác thực."""
        predict = (ROOT / '04_MaNguon_Code/teacher_aligned/predict.py').read_text(encoding='utf-8')
        text = SCRIPT.read_text(encoding='utf-8')
        for flag in {w for line in runs().values() for w in line.split() if w.startswith('--')} | {'--warmup', '--max-new-tokens'}:
            self.assertIn("'" + flag + "'", predict, flag)
        self.assertIn('--split validation', text)
        self.assertNotIn('--confirm-test', text); self.assertNotIn('split test', text)


if __name__ == '__main__':
    unittest.main()
