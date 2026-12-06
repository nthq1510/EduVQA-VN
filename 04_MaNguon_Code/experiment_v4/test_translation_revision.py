"""Dùng bản dịch khoa học hợp lệ để kiểm các trường hợp bộ lọc từng từ chối nhầm."""
import sys
import unittest
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'teacher_aligned'))
from recovery import check_translation


class TranslationRevisionTests(unittest.TestCase):
    """Kiểm tra các cách diễn đạt chỉ hướng, câu yêu cầu và kí hiệu khoa học khi dịch."""
    def test_direction_word_variants(self):
        """Các biến thể tiếng Anh chỉ cùng một hướng với bản gốc phải vượt qua bước kiểm tra."""
        for vi,en in [('bên phải','rightmost'),('bên trái','leftmost'),
                      ('sang phải','rightwards'),('sang trái','leftward')]:
            with self.subTest(en=en):check_translation(vi,en,'English')

    def test_imperative_question_remains_a_task(self):
        """Câu mệnh lệnh dịch sang tiếng Anh vẫn được chấp nhận là đề bài khi giữ yêu cầu thực hiện."""
        for vi,en in [('Đếm các cực N.','Count the N poles.'),
                      ('Viết kí hiệu bên phải.','Write the symbol on the right.'),
                      ('Đọc giá trị.','Read the value.'),
                      ('Sắp xếp các hạt.','Rank the particles.')]:
            with self.subTest(en=en):check_translation(vi,en,'English','question')

    def test_answer_cannot_replace_question(self):
        """Thay câu hỏi bằng câu trả lời phải làm bước kiểm tra bản dịch báo lỗi."""
        for vi,en in [('Giá trị là gì?','The value is unknown.'),
                      ('Đếm các cực N.','There are several N poles.')]:
            with self.subTest(en=en), self.assertRaises(ValueError):
                check_translation(vi,en,'English','question')

    def test_vietnamese_word_next_to_nuclear_notation(self):
        """Chữ tiếng Việt đứng sát kí hiệu hạt nhân vẫn cho phép dịch đúng tên hạt."""
        check_translation('Hạt tới⁴₂He.','Incident particle ⁴₂He.','English')

    def test_real_indexed_symbols_still_protected(self):
        """Thay chữ hoa, chỉ số hoặc biến trong kí hiệu có chỉ số phải bị phát hiện."""
        for vi,en in [('V₀ = 3','v₀ = 3'),('n₁','n₂'),('T₁','T₂')]:
            with self.subTest(vi=vi), self.assertRaises(ValueError):check_translation(vi,en,'English')

    def test_direction_flip_still_rejected_for_compounds(self):
        """Từ ghép tiếng Anh mang nghĩa ngoài cùng bên phải phải bị bác khi nguồn chỉ bên trái."""
        with self.assertRaises(ValueError):check_translation('bên trái','rightmost','English')

    def test_nuclear_notation_and_superscript_signs_are_protected(self):
        """Đổi vị trí chỉ số hạt nhân, dấu điện tích hoặc số mũ đơn vị phải bị từ chối."""
        for vi,en in [('⁴₂He','²₄He'),('β⁻','β⁺'),('m⁻³','m³')]:
            with self.subTest(vi=vi), self.assertRaises(ValueError):
                check_translation(vi,en,'English')


if __name__=='__main__':unittest.main()
