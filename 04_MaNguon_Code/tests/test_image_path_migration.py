"""Dùng ảnh đổi tên và biên bản di chuyển để kiểm tra cách đọc lại nhãn đã khóa từ đường dẫn cũ."""
import hashlib
import json
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'teacher_aligned'))
import core
from prepare import eduvqa


class ImageMigrationTests(unittest.TestCase):
    """Kiểm tra cách tìm ảnh sau khi đổi đường dẫn trong bộ dữ liệu."""
    def setUp(self):
        """Tạo ảnh mẫu, tính mã băm và ghi bảng ánh xạ từ đường dẫn cũ sang đường dẫn mới."""
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.old = '03_DuLieu/raw_images/physic_2_h2.2.png'
        self.new = '03_DuLieu/raw_images/physic_2_kntt_h2.2.png'
        self.target = self.root / self.new
        self.target.parent.mkdir(parents=True)
        self.target.write_bytes(b'unchanged original image bytes')
        self.digest = hashlib.sha256(self.target.read_bytes()).hexdigest()
        self.alias = dict(old_path=self.old, image_path=self.new, sha256=self.digest)
        self.mapfile = self.root / '03_DuLieu/image_path_aliases.json'
        self.write_map()

    def write_map(self):
        """Ghi ánh xạ đường dẫn hiện tại vào tệp dùng để thử tra cứu."""
        self.mapfile.write_text(json.dumps({'aliases': [self.alias]}))

    def test_frozen_review_image_opens_without_mutating_candidate(self):
        """Ảnh trong phiếu duyệt đã chốt phải mở được từ vị trí mới mà nội dung phiếu vẫn nguyên vẹn."""
        base = {'source': {'image_path': self.old, 'image_sha256': self.digest}}
        frozen = json.dumps(base, sort_keys=True)
        self.assertEqual(core.resolve_image_path(base['source']['image_path'], root=self.root), self.target.resolve())
        self.assertEqual(json.dumps(base, sort_keys=True), frozen)

    def test_prepare_accepts_historical_path_with_same_original_bytes(self):
        """Đường dẫn cũ phải dùng được khi ảnh vẫn đúng mã băm, giữ mã ảnh và dữ liệu nguồn ban đầu."""
        rows = [dict(id='q1', image_id='old_stable_id', image_path=self.old,
                     image_sha256=self.digest, split='train')]
        source = self.root / 'source.json'
        source.write_text(json.dumps(rows))
        result = eduvqa(source, self.root)
        self.assertEqual(result[0]['image_sha256'], self.digest)
        self.assertEqual(result[0]['image_id'], 'old_stable_id')
        self.assertEqual(json.loads(source.read_text()), rows)

    def test_changed_replacement_is_rejected(self):
        """Tệp thay thế có nội dung khác phải bị từ chối dù đúng đường dẫn mới."""
        self.target.write_bytes(b'different content must never inherit approval')
        base = {'source': {'image_path': self.old, 'image_sha256': self.digest}}
        with self.assertRaises(ValueError):
            core.resolve_image_path(base['source']['image_path'], root=self.root)

    def test_alias_cannot_escape_dataset_directory(self):
        """Ánh xạ dẫn ra ngoài thư mục dữ liệu phải làm bước tìm ảnh báo lỗi."""
        resolver = getattr(core, 'resolve_image_path', None)
        self.assertTrue(callable(resolver), 'Image migration resolver is missing')
        self.alias['image_path'] = '../outside.png'
        self.write_map()
        with self.assertRaises(ValueError):
            resolver(self.old, root=self.root)

    def test_missing_unmapped_path_is_not_guessed(self):
        """Đường dẫn thiếu và không có trong bảng ánh xạ phải tiếp tục được nhận biết là thiếu."""
        resolver = getattr(core, 'resolve_image_path', None)
        self.assertTrue(callable(resolver), 'Image migration resolver is missing')
        path = resolver('03_DuLieu/raw_images/physic_999_h1.1.png', root=self.root)
        self.assertFalse(path.exists())

    def test_external_scienceqa_paths_are_unchanged(self):
        """Đường dẫn tuyệt đối của ảnh ScienceQA bên ngoài phải tiếp tục trỏ tới cùng tệp."""
        resolver = getattr(core, 'resolve_image_path', None)
        self.assertTrue(callable(resolver), 'Image migration resolver is missing')
        external = self.root / 'scienceqa/image.png'
        external.parent.mkdir()
        external.write_bytes(b'scienceqa')
        self.assertEqual(resolver(external, root=self.root), external.resolve())


if __name__ == '__main__':
    unittest.main()
