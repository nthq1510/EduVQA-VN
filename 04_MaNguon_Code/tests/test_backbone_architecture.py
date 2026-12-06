"""Kiểm độ sâu thực thi của ViT bằng cấu hình LAVIS đã khóa và đối chiếu với số khối mà mã chuyển đổi dựng ra."""
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'teacher_aligned'))


class ReferenceDepthTests(unittest.TestCase):
    """Kiểm tra số tầng thị giác được chuyển đổi và khởi tạo theo mô hình tham chiếu."""
    def test_conversion_excludes_blocks_the_reference_does_not_execute(self):
        """Trọng số ở các khối ngoài phạm vi mô hình tham chiếu thực thi phải bị loại khi chuyển đổi."""
        import torch
        from backbone import convert_clip
        state = {
            f'transformer.resblocks.{i}.ln_1.weight': torch.full((4,), float(i))
            for i in [0, 20, 21, 22, 23]
        }
        converted = convert_clip(state)
        self.assertIn('vision_model.encoder.layers.20.layer_norm1.weight', converted)
        self.assertNotIn('vision_model.encoder.layers.21.layer_norm1.weight', converted)
        self.assertNotIn('vision_model.encoder.layers.22.layer_norm1.weight', converted)

    def test_backbone_constructs_the_reference_depth(self):
        """Cấu hình truyền vào bộ mã hóa thị giác phải có đúng 21 tầng ẩn."""
        from backbone import OfficialBackbone
        from transformers import CLIPVisionConfig
        observed = []

        class ConfigurationCaptured(Exception):
            """Ngoại lệ nội bộ dùng để dừng dựng mô hình sau khi đọc cấu hình."""
            pass

        def capture(config):
            """Ghi lại số tầng ẩn rồi ngắt quá trình khởi tạo."""
            observed.append(config.num_hidden_layers)
            raise ConfigurationCaptured

        # Cô lập cách Transformers nạp lớp ở từng phiên bản
        # để có thể dừng ở bước dựng cấu hình trước khi cấp phát mô hình lớn.
        imports = SimpleNamespace(CLIPVisionModel=capture, CLIPVisionConfig=CLIPVisionConfig,
            Blip2QFormerModel=None, Blip2QFormerConfig=None, AutoTokenizer=None,
            BlipImageProcessor=None)
        with tempfile.TemporaryDirectory() as directory, \
             patch('backbone.download_weight', return_value=Path(directory)/'fixture.pth'), \
             patch('backbone.torch.load', return_value={'model': {}}), \
             patch.dict(sys.modules, {'transformers': imports}):
            with self.assertRaises(ConfigurationCaptured):
                OfficialBackbone(Path(directory))
        self.assertEqual(observed, [21])


if __name__ == '__main__':
    unittest.main()
