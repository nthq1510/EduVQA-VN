"""Đọc lệnh suy luận và danh sách cấu hình để kiểm gói Test trên CPU bằng phép kiểm tĩnh."""
import re
import subprocess
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
SCRIPT = ROOT / '04_MaNguon_Code/experiment_v4/vast/run_test.sh'
sys.path.insert(0, str(ROOT / '04_MaNguon_Code/experiment_v4'))
from score_levels import NAME  # noqa: E402


def runs():
    """Đọc danh sách lệnh từ chế độ hiển thị của kịch bản và tra đối số theo tên cấu hình."""
    out = subprocess.run(['bash', str(SCRIPT), 'show'], capture_output=True, text=True, check=True, cwd=ROOT).stdout
    return dict(line.split('\t', 1) for line in out.strip().split('\n'))


class TestBundleRunScript(unittest.TestCase):
    """Kiểm tra cấu hình và dữ liệu mà gói dự đoán Test đưa lên máy chạy."""
    def test_twenty_runs_named_for_the_scorer(self):
        """Hai mức A và C phải tạo đủ hai mươi tên cấu hình theo mẫu bộ chấm nhận được."""
        r = runs()
        expected = set()
        for level in 'AC':
            expected |= {f'S0b_{level}'} | {f'{st}_seed{s}_{level}' for st in ('S2', 'S3') for s in (42, 43, 44)}
            expected |= {f'S3_seed{s}_{level}_blank' for s in (42, 43, 44)}
        self.assertEqual(set(r), expected)
        for name in r:
            self.assertTrue(NAME.match(name), name)

    def test_adapters_blank_and_s0b(self):
        """Các cấu hình phải chọn đúng bộ điều hợp, kiểu lời nhắc nền và tùy chọn ảnh trống."""
        r = runs()
        for level in 'AC':
            self.assertEqual(r[f'S0b_{level}'], '--prompt-style blip2-short')
            for s in (42, 43, 44):
                for st in ('S2', 'S3'):
                    self.assertIn(f'--adapter s23_runs/{st}_seed{s}/best --symbol-map t5-tags-v1', r[f'{st}_seed{s}_{level}'])
                    self.assertNotIn('--image-condition', r[f'{st}_seed{s}_{level}'])
                self.assertIn('--adapter s23_runs/S3_seed%d/best' % s, r[f'S3_seed{s}_{level}_blank'])
                self.assertIn('--image-condition blank', r[f'S3_seed{s}_{level}_blank'])

    def test_level_c_flags_only_on_level_c_runs(self):
        """Cờ dịch riêng phải chỉ áp dụng ở mức C và kịch bản phải chỉ rõ phiên bản dịch cùng xác nhận tập Test."""
        text = SCRIPT.read_text(encoding='utf-8')
        self.assertIn('--machine-question-translation --to-vietnamese --translator vinai --translator-revision', text)
        self.assertIn('[[ "$1" == *_C || "$1" == *_C_blank ]]', text)
        self.assertTrue(re.search(r'VI2EN_REVISION=[0-9a-f]{40}\b', text))
        self.assertIn('--split test --confirm-test', text)

    def test_every_option_exists_in_predict(self):
        """Tất cả tùy chọn dự đoán mà kịch bản tạo phải được chương trình dự đoán khai báo."""
        predict = (ROOT / '04_MaNguon_Code/teacher_aligned/predict.py').read_text(encoding='utf-8')
        text = SCRIPT.read_text(encoding='utf-8')
        flags = {w for line in runs().values() for w in line.split() if w.startswith('--')}
        flags |= set(re.findall(r'(--[a-z-]+)', text.split('predict.py', 1)[1].split('\n', 2)[0] +
                                text.split('LEVEL_C=(', 1)[1].split(')', 1)[0]))
        for flag in flags:
            self.assertIn("'" + flag + "'", predict, flag)

    def test_bundle_never_ships_labels(self):
        """Trình dựng gói phải kiểm tra các trường nhãn bị cấm và bỏ tệp đáp án tham chiếu Test."""
        builder = (ROOT / '04_MaNguon_Code/experiment_v4/build_vast_test.py').read_text(encoding='utf-8')
        self.assertIn("'test_references'", builder)
        self.assertIn('Test inputs carry label fields', builder)
        self.assertNotIn('test_references.jsonl', builder)


if __name__ == '__main__':
    unittest.main()
