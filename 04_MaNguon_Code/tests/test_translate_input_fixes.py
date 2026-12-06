"""Đưa văn bản có số dính liền và câu không có thẻ vào bộ dịch giả để kiểm cách sửa khoảng trắng và dựng lời nhắc."""
import json
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'teacher_aligned'))
import translate

ROOT = Path(__file__).resolve().parents[2]
RELEASE = ROOT / '03_DuLieu/THUC_NGHIEM_CHINH/releases/4.1_metadata_approved/qa_reviewed.json'


class PromptTests(unittest.TestCase):
    """Kiểm tra chỉ dẫn và nội dung gửi đến bộ dịch câu hỏi."""
    def system(self, text):
        """Lấy phần chỉ dẫn hệ thống khi dịch một câu hỏi sang tiếng Anh."""
        return translate.Translator._translation_messages(text, 'English', 'question')[0]['content']

    def test_placeholder_instruction_only_when_placeholders_exist(self):
        """Chỉ dẫn về kí hiệu giữ chỗ chỉ được thêm khi văn bản nguồn có kí hiệu đó."""
        self.assertNotIn('ZXQPHYS', self.system('Nhiệt độ cao hơn hay thấp hơn?'))
        self.assertIn('ZXQPHYS', self.system('Nhiệt độ là ZXQPHYS000000QXZ.'))

    def test_user_message_is_the_source_text_unchanged(self):
        """Thông điệp người dùng gửi đến bộ dịch phải giữ nguyên chuỗi nguồn."""
        msgs = translate.Translator._translation_messages('abc', 'English', 'question')
        self.assertEqual(msgs[1], {'role': 'user', 'content': 'abc'})


class SpacingTests(unittest.TestCase):
    """Kiểm tra cách thêm khoảng trắng cho câu tiếng Việt có chữ và số viết dính."""
    def test_known_glued_cases(self):
        """Các ví dụ thiếu khoảng trắng giữa từ và số phải được sửa đúng vị trí."""
        for glued, fixed in [('từ0,10A lên0,20A', 'từ 0,10A lên 0,20A'), ('bằng0 hay', 'bằng 0 hay'),
                             ('số2', 'số 2'), ('Khoảng2 lần.', 'Khoảng 2 lần.'), ('điểm3,', 'điểm 3,')]:
            self.assertEqual(translate.normalize_vietnamese_spacing(glued), fixed)

    def test_units_formulas_and_correct_text_are_untouched(self):
        """Các công thức, đơn vị, mã hình và câu đã có khoảng trắng đúng phải giữ nguyên."""
        for text in ['3 cm3', '2 m2', 'CO2, H2O', 'sin2α', 'T1 và T2', 'Thể tích 5 mL', 'Hình H2.5', '10⁵ Pa']:
            self.assertEqual(translate.normalize_vietnamese_spacing(text), text)

    def test_idempotent(self):
        """Chuẩn hóa khoảng trắng lần thứ hai phải cho đúng chuỗi sau lần đầu."""
        once = translate.normalize_vietnamese_spacing('từ0,10A lên0,20A')
        self.assertEqual(translate.normalize_vietnamese_spacing(once), once)

    @unittest.skipUnless(RELEASE.is_file(), 'release not present')
    def test_on_the_real_release_only_spaces_are_added(self):
        """Trên dữ liệu phát hành, phép sửa phải tác động hơn ba mươi trường hợp và giữ nguyên mọi kí tự ngoài khoảng trắng."""
        changed = 0
        for row in json.loads(RELEASE.read_text(encoding='utf-8')):
            for field in ('question', 'answer', 'explanation'):
                before = row[field]
                after = translate.normalize_vietnamese_spacing(before)
                self.assertEqual(after.replace(' ', ''), before.replace(' ', ''), row['id'])
                changed += after != before
        self.assertGreater(changed, 30)


if __name__ == '__main__':
    unittest.main()
