"""Đối chiếu mẫu hỏi ngắn của S0-b và mẫu hỏi mặc định của mô hình đã tinh chỉnh với chuỗi mong đợi."""
import sys
import unittest
from argparse import Namespace
from pathlib import Path
ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / '04_MaNguon_Code/teacher_aligned'))
from core import build_prompt, INSTRUCTION

ROW = {'question': 'What is the instrument numbered (3) in the figure?'}


class PromptStyleTests(unittest.TestCase):
    """Kiểm tra cách dựng lời nhắc và đọc đáp án theo từng kiểu lời nhắc."""
    def test_default_prompt_is_unchanged(self):
        """Kiểu mặc định và kiểu luận văn phải tạo cùng chuỗi ngữ cảnh, câu hỏi và chỉ dẫn."""
        expected = ('Context: Answer the question using the provided image and question information.\n'
                    'Question: What is the instrument numbered (3) in the figure?\nInstruction: ' + INSTRUCTION)
        self.assertEqual(build_prompt(ROW), expected)
        self.assertEqual(build_prompt(ROW, style='thesis'), expected)

    def test_blip2_short_is_the_original_zero_shot_prompt(self):
        """Kiểu BLIP-2 ngắn phải đặt câu hỏi trước cụm yêu cầu trả lời ngắn."""
        self.assertEqual(build_prompt(ROW, style='blip2_short'),
                         'Question: What is the instrument numbered (3) in the figure? Short answer:')

    def test_blip2_short_applies_the_symbol_map_like_the_trained_runs(self):
        """Bật ánh xạ kí hiệu trong lời nhắc ngắn phải đổi chữ alpha thành thẻ tương ứng."""
        self.assertEqual(build_prompt({'question': 'Which ray is α?'}, style='blip2_short', symbol_map='t5-tags-v1'),
                         'Question: Which ray is [alpha]? Short answer:')

    def test_blip2_short_rejects_ambiguous_inputs(self):
        """Kiểu lời nhắc lạ hoặc phối hợp tùy chọn không tương thích phải bị từ chối."""
        with self.assertRaises(ValueError): build_prompt(dict(ROW, choices=['a', 'b']), style='blip2_short')
        with self.assertRaises(ValueError): build_prompt(ROW, answer_only=True, style='blip2_short')
        with self.assertRaises(ValueError): build_prompt(ROW, style='other')

    def test_predict_parses_blip2_short_as_answer_only(self):
        """Lệnh dự đoán phải đọc đầu ra BLIP-2 ngắn ở chế độ chỉ đáp án và vẫn dùng kiểu luận văn mặc định."""
        import predict
        self.assertEqual(predict.prompt_style_of(Namespace(prompt_style='blip2-short')), 'blip2_short')
        self.assertTrue(predict.short_answer_mode(Namespace(answer_only=False, prompt_style='blip2-short')))
        self.assertFalse(predict.short_answer_mode(Namespace(answer_only=False, prompt_style='thesis')))
        self.assertEqual(predict.prompt_style_of(Namespace()), 'thesis')       # Đối số của các lượt cũ phải tạo lại cùng mẫu hỏi.
        src = (ROOT / '04_MaNguon_Code/teacher_aligned/predict.py').read_text(encoding='utf-8')
        self.assertIn("'--prompt-style', choices=['thesis', 'blip2-short'], default='thesis'", src)


if __name__ == '__main__':
    unittest.main()
