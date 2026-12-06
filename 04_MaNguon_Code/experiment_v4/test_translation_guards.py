"""Kiểm tra điều kiện chấp nhận hoặc từ chối bản dịch bằng các cặp văn bản mẫu."""
import unittest
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'teacher_aligned'))
from recovery import check_translation


class TranslationGuards(unittest.TestCase):
    """Kiểm tra việc bảo toàn kí hiệu và hướng trong bản dịch."""
    def test_greek_case_and_unit_prefix_are_protected(self):
        """Bản dịch đổi hoa thường của chữ Hy Lạp, biến số hoặc tiền tố đơn vị phải bị từ chối."""
        for original,bad in [('ω = 2','Ω = 2'),('2 mW','2 MW'),('V₀ = 3','v₀ = 3')]:
            with self.assertRaises(ValueError):check_translation(original,bad,'English','answer')

    def test_explicit_left_right_flip_flagged(self):
        """Đổi hướng mũi tên từ trái sang phải phải làm bước kiểm tra báo lỗi."""
        with self.assertRaises(ValueError):
            check_translation('Mũi tên hướng sang trái.','The arrow points to the right.','English')

    def test_faithful_translation_passes(self):
        """Bản dịch giữ đúng chiều mũi tên và giá trị của omega phải được chấp nhận."""
        check_translation('Mũi tên hướng sang trái, ω = 2.','The arrow points to the left, ω = 2.','English')


if __name__=='__main__':unittest.main()
