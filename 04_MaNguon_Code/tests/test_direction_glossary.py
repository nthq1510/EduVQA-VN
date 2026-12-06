"""So các cặp cụm từ chỉ hướng để kiểm tra cảnh báo khi bản dịch đảo chiều và khi dịch đúng."""
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'teacher_aligned'))
from direction_glossary import count_terms, direction_flags


class CountTests(unittest.TestCase):
    """Kiểm tra cách đếm cụm từ chỉ hướng trong tiếng Việt và tiếng Anh."""
    def test_longer_phrase_wins_over_its_part(self):
        """Cụm chỉ chiều quay phải được đếm một lần theo nghĩa của toàn cụm."""
        c = count_terms('Dòng điện chạy ngược chiều kim đồng hồ.', 'vi')
        self.assertEqual(c, {'counterclockwise': 1})
        self.assertEqual(count_terms('Cùng chiều kim đồng hồ', 'vi'), {'clockwise': 1})

    def test_english_counterclockwise_is_not_clockwise(self):
        """Hai từ tiếng Anh chỉ chiều quay ngược nhau phải được đếm riêng."""
        self.assertEqual(count_terms('It flows counterclockwise.', 'en'), {'counterclockwise': 1})
        self.assertEqual(count_terms('It flows clockwise.', 'en'), {'clockwise': 1})

    def test_earth_is_not_left(self):
        """Từ “Trái” trong “Trái Đất” phải được bỏ qua khi đếm hướng."""
        self.assertEqual(count_terms('Lực hút của Trái Đất.', 'vi'), {})

    def test_right_hand_rule_is_not_a_direction(self):
        """Cụm chỉ quy tắc bàn tay phải không được tính là một hướng chuyển động."""
        self.assertEqual(count_terms('Use the right-hand rule.', 'en'), {})


class FlagTests(unittest.TestCase):
    """Kiểm tra cảnh báo khi ý nghĩa chỉ hướng thay đổi giữa hai ngôn ngữ."""
    def test_swapped_left_right_is_flagged(self):
        """Đổi vị trí nam châm từ bên trái sang bên phải phải sinh cảnh báo đảo hướng."""
        flags = direction_flags('Nam châm ở bên trái cuộn dây.', 'The magnet is on the right of the coil.', 'English')
        self.assertIn('flipped:left->right', flags)

    def test_swapped_same_opposite_is_flagged(self):
        """Dịch hai dòng điện cùng chiều thành ngược chiều phải sinh cảnh báo tương ứng."""
        flags = direction_flags('The two currents flow in the same direction.',
                                'Hai dòng điện chạy ngược chiều nhau.', 'Vietnamese')
        self.assertIn('flipped:same_direction->opposite_direction', flags)

    def test_faithful_translation_is_not_flagged(self):
        """Bản dịch giữ nguyên hướng hoặc chiều quay phải có danh sách cảnh báo rỗng."""
        self.assertEqual(direction_flags('Nam châm ở bên trái cuộn dây.', 'The magnet is to the left of the coil.',
                                         'English'), [])
        self.assertEqual(direction_flags('Increases.', 'Tăng.', 'Vietnamese'), [])
        self.assertEqual(direction_flags('Cùng chiều kim đồng hồ.', 'Clockwise.', 'English'), [])

    def test_lost_term_is_flagged(self):
        """Bỏ mất hướng sang phải của mũi tên phải được ghi nhận là thiếu thông tin hướng."""
        self.assertIn('lost:left/right', direction_flags('Mũi tên chỉ sang phải.', 'The arrow points.', 'English'))

    def test_text_without_direction_terms_is_quiet(self):
        """Câu không có từ chỉ hướng phải không sinh cảnh báo."""
        self.assertEqual(direction_flags('Đèn cồn.', 'Alcohol lamp.', 'English'), [])

    def test_both_terms_in_source_do_not_trigger_a_flip(self):
        """Câu hỏi nêu cả trái lẫn phải phải được chấp nhận khi bản dịch giữ đủ hai phía."""
        self.assertEqual(direction_flags('Bên trái hay bên phải?', 'Left or right?', 'English'), [])


if __name__ == '__main__':
    unittest.main()
