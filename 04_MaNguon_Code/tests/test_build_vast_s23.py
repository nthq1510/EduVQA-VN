"""Đối chiếu mã tạo gói, lệnh huấn luyện S2/S3 và biên bản đã khóa. Một số ca cần hồ sơ bản dữ liệu gốc."""
from pathlib import Path
import json
import re
import subprocess
import sys
import unittest

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / '04_MaNguon_Code/experiment_v4'))
sys.path.insert(0, str(ROOT / '04_MaNguon_Code/teacher_aligned'))
SCRIPT = ROOT / '04_MaNguon_Code/experiment_v4/vast/run_s23.sh'
DECISION = ROOT / '07_BienBan_TraoDoi/QUYET_DINH_HUAN_LUYEN_LAI_2026-11-08.md'


def show(cfg, seed):
    """Lấy danh sách đối số huấn luyện mà kịch bản in ra cho cấu hình và hạt giống đã chọn."""
    out = subprocess.run(['bash', str(SCRIPT), 'show', cfg, str(seed)], capture_output=True, text=True, check=True, cwd=ROOT)
    return out.stdout.split('\n')[:-1]


class S23BundleTests(unittest.TestCase):
    """Kiểm tra cách gói huấn luyện dựng lệnh cho hai cấu hình S2 và S3."""
    def test_common_settings_follow_the_locked_decision(self):
        """Lệnh huấn luyện phải dùng các tham số chung, dữ liệu đã duyệt và văn bản quyết định đã chốt."""
        args = show('S3', 43)
        joined = ' '.join(args)
        for part in ['--epochs 20', '--early-stop-patience 3', '--eduvqa-selection type_aware', '--symbol-map t5-tags-v1',
                     '--max-input 384', '--max-target 512', '--generation-max-new-tokens 192', '--rank 8', '--lr 0.0001',
                     '--accumulation 8', '--keep-recovery 2', '--seed 43', '--protocol-amendment-date 2026-11-08',
                     '--output s23_runs/S3_seed43']:
            self.assertIn(part, joined)
        self.assertNotIn('--adapter-init', joined)
        self.assertIn('releases/4.3_sgk_fix/trainer/train_validation_en_reviewed.json', joined)
        self.assertIn('QUYET_DINH_HUAN_LUYEN_LAI_2026-11-08.md', joined)

    def test_s2_starts_from_s1_and_s3_does_not(self):
        """S2 phải khởi tạo từ bộ điều hợp S1, còn S3 dùng cùng tham số chung mà bỏ bước khởi tạo đó."""
        s2, s3 = ' '.join(show('S2', 42)), ' '.join(show('S3', 42))
        self.assertIn('--adapter-init s1_runs/s1/best', s2)
        self.assertNotIn('--adapter-init', s3)
        self.assertEqual(s2.replace(' --adapter-init s1_runs/s1/best', '').replace('S2_seed', 'S3_seed'), s3)

    def test_three_seeds_for_both_configurations(self):
        """Cả hai cấu hình phải được gọi trong vòng lặp qua ba hạt giống 42, 43 và 44."""
        text = SCRIPT.read_text(encoding='utf-8')
        self.assertIn('SEEDS=(42 43 44)', text)
        self.assertEqual(len(re.findall(r'train_one S[23] "\$seed"', text)), 2)

    def test_every_option_in_the_script_exists_in_train_py(self):
        """Mọi cờ sinh ra cho S2 phải được khai báo trong chương trình huấn luyện."""
        train = (ROOT / '04_MaNguon_Code/teacher_aligned/train.py').read_text(encoding='utf-8')
        for flag in {a for a in show('S2', 42) if a.startswith('--')}:
            self.assertIn("'" + flag + "'", train, flag)

    def test_decision_is_locked_and_matches_the_script(self):
        """Văn bản quyết định phải có xác nhận và ghi đúng tùy chọn ánh xạ kí hiệu của kịch bản."""
        text = DECISION.read_text(encoding='utf-8')
        self.assertIn('ĐÃ KHOÁ NGÀY 08/11/2026', text.splitlines()[0])
        self.assertIn('Ngày khoá: 2026-11-08', text)
        self.assertIn('--symbol-map t5-tags-v1', text)
        self.assertIn('xác nhận hết đống này nghe', text)

    def test_builder_expectations_match_the_active_release(self):
        """Yêu cầu của trình dựng gói phải khớp với bản phát hành đang dùng và tùy chọn huấn luyện hiện có."""
        import build_vast_s23 as b
        active = json.loads((ROOT / '03_DuLieu/THUC_NGHIEM_CHINH/active_experiment_release.json').read_text(encoding='utf-8'))
        rows = json.loads((ROOT / active['approved_train_validation_en']).read_text(encoding='utf-8'))
        counts = {s: sum(r['split'] == s for r in rows) for s in ('train', 'validation')}
        self.assertEqual(counts, b.EXPECTED_ROWS)
        self.assertFalse(any(r['split'] == 'test' for r in rows))
        self.assertTrue(all(r['dataset'] == 'eduvqa' for r in rows))
        train = (ROOT / '04_MaNguon_Code/teacher_aligned/train.py').read_text(encoding='utf-8')
        for option in b.REQUIRED_OPTIONS:
            self.assertIn("'" + option + "'", train)

    def test_gate_opens_only_with_the_amendment(self):
        """Việc chọn điểm lưu chỉ được phép khi có văn bản sửa đổi phù hợp."""
        import hashlib
        from recovery import require_official_selection
        active = json.loads((ROOT / '03_DuLieu/THUC_NGHIEM_CHINH/active_experiment_release.json').read_text(encoding='utf-8'))
        rows = json.loads((ROOT / active['approved_train_validation_en']).read_text(encoding='utf-8'))
        amendment = {'date': '2026-11-08', 'selection_metric': 'type_aware', 'selection_input_mode': 'reviewed_en_diagnostic',
                     'reference_sha256': hashlib.sha256(DECISION.read_bytes()).hexdigest()}
        self.assertIsNone(require_official_selection(rows, 0, amendment))
        with self.assertRaises(ValueError):
            require_official_selection(rows, 0, None)


if __name__ == '__main__':
    unittest.main()
