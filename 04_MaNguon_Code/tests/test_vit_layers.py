"""Kiểm độ sâu ViT lưu cạnh adapter và cách đọc lại adapter cũ khi thiếu thông tin này."""
import json
import sys
import tempfile
import unittest
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT/'04_MaNguon_Code/teacher_aligned'))

import backbone  # noqa: E402
import model  # noqa: E402


def fake_clip(blocks=24):
    """Tạo bộ trọng số CLIP giả với số khối biến đổi tùy chọn."""
    state = {'conv1.weight': torch.zeros(1), 'class_embedding': torch.zeros(1),
             'positional_embedding': torch.zeros(1), 'ln_pre.weight': torch.zeros(1), 'ln_pre.bias': torch.zeros(1)}
    for i in range(blocks):
        state[f'transformer.resblocks.{i}.ln_1.weight'] = torch.zeros(1)
    return state


def kept_blocks(converted):
    """Lấy danh sách chỉ số các tầng bộ mã hóa còn lại sau khi chuyển trọng số."""
    return sorted({int(k.split('.')[3]) for k in converted if k.startswith('vision_model.encoder.layers.')})


class VitLayersTest(unittest.TestCase):
    """Kiểm tra độ sâu ViT khi chuyển trọng số, lưu cấu hình và dựng lệnh huấn luyện."""
    def test_default_is_pinned_21(self):
        """Chuyển đổi mặc định phải giữ đúng 21 khối đầu tiên."""
        self.assertEqual(backbone.LAVIS_VIT_L_LAYERS, 21)
        self.assertEqual(kept_blocks(backbone.convert_clip(fake_clip())), list(range(21)))

    def test_23_keeps_second_last_layer(self):
        """Chọn độ sâu 23 phải giữ đủ các khối có chỉ số từ 0 đến 22."""
        self.assertEqual(kept_blocks(backbone.convert_clip(fake_clip(), layers=23)), list(range(23)))

    def test_backbone_rejects_other_depths(self):
        """Yêu cầu dựng mô hình với 22 tầng phải bị từ chối."""
        with self.assertRaises(ValueError):
            backbone.OfficialBackbone(Path('/nonexistent'), vit_layers=22)

    def test_saved_depth_round_trip_and_legacy_default(self):
        """Độ sâu đã lưu phải đọc lại được và bộ điều hợp cũ phải dùng độ sâu mặc định."""
        with tempfile.TemporaryDirectory() as d:
            self.assertEqual(model.saved_vit_layers(d), 21)  # Adapter của các lượt cũ chưa có tệp ghi số khối ViT.
            model.save_vit_layers(d, 23)
            self.assertEqual(json.loads((Path(d)/model.VIT_LAYERS_FILE).read_text()), {'vit_layers': 23})
            self.assertEqual(model.saved_vit_layers(d), 23)

    def test_train_cli_exposes_choice(self):
        """Lệnh huấn luyện phải khai báo hai lựa chọn 21 và 23 tầng, mặc định 21, rồi truyền lựa chọn khi dựng mô hình."""
        source = (ROOT/'04_MaNguon_Code/teacher_aligned/train.py').read_text()
        self.assertIn("'--vit-layers', type=int, choices=[21, 23], default=21", source)
        self.assertIn('vit_layers=vit_layers)', source)


if __name__ == '__main__':
    unittest.main()
