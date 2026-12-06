"""Đưa kí hiệu qua bảng thẻ và bộ tách từ để kiểm khả năng phục hồi. Ca trên dữ liệu thật cần bộ tách từ và tập Train/Validation tương ứng."""
import json
import sys
import unicodedata
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / '04_MaNguon_Code' / 'teacher_aligned'))
import symbol_map as sm
from core import build_prompt, build_target, INSTRUCTION
from recovery import encode_training_row

DATA = ROOT / '03_DuLieu/THUC_NGHIEM_CHINH/releases/4.2_review_complete/trainer/train_validation_en_reviewed.json'


def load_tokenizer():
    """Nạp bộ mã hóa FLAN-T5 từ bộ nhớ cục bộ và trả giá trị rỗng nếu không nạp được."""
    try:
        from transformers import AutoTokenizer
        return AutoTokenizer.from_pretrained('google/flan-t5-xl', local_files_only=True)
    except Exception:
        return None


TOKENIZER = load_tokenizer()
ROW = {'id': 'x', 'question': 'If Q < 0 and α = 30°, is 10⁻³ ≈ 2 × 5 − 9 → β⁺?', 'answer': 'β radiation.',
       'explanation': 'N = μSvΔt, so N = A − Z; √2 ≥ 1.', 'choices': ['α', 'γ'], 'hint': 'Δp₂ ~ 0'}


class PureMappingTests(unittest.TestCase):
    """Kiểm tra phép đổi kí hiệu sang thẻ văn bản và khôi phục kí hiệu."""
    def test_off_by_default_keeps_earlier_prompt_and_target(self):
        """Tắt ánh xạ theo mặc định phải giữ nguyên nội dung lời nhắc và văn bản đích."""
        expected = ('Context: Answer the question using the provided image and question information.\n'
                    f'Question: {ROW["question"]}\nOptions: (A) α (B) γ\nHint: {ROW["hint"]}\nInstruction: {INSTRUCTION}')
        self.assertEqual(build_prompt(ROW), expected)
        self.assertEqual(build_prompt(ROW, symbol_map=None), expected)
        self.assertEqual(build_target(ROW), f'Answer: {ROW["answer"]}\nExplanation: {ROW["explanation"]}')

    def test_round_trip_is_exact(self):
        """Đổi sang thẻ rồi khôi phục phải trả lại chuỗi nguồn đã chuẩn hóa Unicode NFC."""
        samples = [ROW['question'], ROW['explanation'], ''.join(sm.TO_TAG), 'plain ASCII text 1.5 m/s',
                   'Vietnamese leftover: lực từ tăng', 'ℏω and Å, ∞ and ∠ABC', 'x^2 {a} `b` \\c ~d']
        for text in samples:
            self.assertEqual(sm.from_t5(sm.to_t5(text)), unicodedata.normalize('NFC', text), text)

    def test_output_uses_only_tokenizer_safe_characters(self):
        """Sau khi ánh xạ, mọi kí tự trong chuỗi mẫu phải thuộc danh sách bộ mã hóa hỗ trợ."""
        mapped = sm.to_t5(''.join(sm.TO_TAG) + ROW['question'] + 'lực')
        self.assertTrue(all(sm._safe(ch) for ch in mapped), [ch for ch in mapped if not sm._safe(ch)])

    def test_mapping_touches_row_fields_not_the_instruction(self):
        """Ánh xạ phải xử lí các trường dữ liệu trong lời nhắc và đáp án nhưng giữ nguyên phần chỉ dẫn."""
        prompt = build_prompt(ROW, symbol_map=sm.VERSION)
        self.assertTrue(prompt.endswith('\nInstruction: ' + INSTRUCTION))
        self.assertIn('Q [lt] 0', prompt)
        self.assertIn('(A) [alpha] (B) [gamma]', prompt)
        self.assertEqual(build_target(ROW, symbol_map=sm.VERSION),
                         'Answer: [beta] radiation.\nExplanation: N = [mu]Sv[Delta]t, so N = A [minus] Z; [sqrt]2 [geq] 1.')

    def test_text_already_containing_a_tag_is_refused(self):
        """Văn bản nguồn đã chứa thẻ dành riêng phải bị từ chối để tránh khôi phục nhầm."""
        with self.assertRaises(ValueError):
            sm.to_t5('labelled [alpha] already')

    def test_unknown_version_is_refused(self):
        """Cả chiều ánh xạ lẫn chiều khôi phục phải từ chối phiên bản bảng kí hiệu lạ."""
        with self.assertRaises(ValueError):
            sm.apply('x', 't5-tags-v0')
        with self.assertRaises(ValueError):
            sm.restore('x', 't5-tags-v0')

    def test_restore_leaves_unknown_brackets(self):
        """Khôi phục phải giữ nguyên cụm trong ngoặc vuông chưa biết và giải mã các thẻ hợp lệ."""
        self.assertEqual(sm.from_t5('[short answer] [alpha] [notatag] [U+1EBF]'), '[short answer] α [notatag] ế')

    def test_model_output_with_tags_parses_after_restore(self):
        """Khôi phục kí hiệu trước khi tách trường phải cho đúng nội dung đáp án và lời giải."""
        from core import parse_output_fields
        raw = 'Answer: [beta] radiation.\nExplanation: The curve bends toward [alpha] with N [lt] 0.'
        fields = parse_output_fields(sm.from_t5(raw))
        self.assertEqual(fields['answer'], 'β radiation.')
        self.assertEqual(fields['explanation'], 'The curve bends toward α with N < 0.')

    def test_core_works_without_importing_symbol_map_when_off(self):
        """Khi tắt ánh xạ, dựng lời nhắc và văn bản đích phải hoạt động mà không nạp mô-đun kí hiệu."""
        import importlib
        sys.modules.pop('symbol_map', None)
        core = importlib.reload(sys.modules['core'])
        core.build_prompt(ROW)
        core.build_target(ROW)
        self.assertNotIn('symbol_map', sys.modules)

    def test_tag_names_are_unique(self):
        """Mỗi kí hiệu phải có tên thẻ riêng để ánh xạ ngược không mất mục."""
        self.assertEqual(len(sm.FROM_TAG), len(sm.TO_TAG))


@unittest.skipIf(TOKENIZER is None, 'cached google/flan-t5-xl tokenizer not available')
class TokenizerTests(unittest.TestCase):
    """Kiểm tra bảng kí hiệu với bộ mã hóa thực của mô hình."""
    def test_frozen_safe_list_matches_tokenizer(self):
        """Danh sách kí tự an toàn phải khớp với những kí tự bộ mã hóa nhận diện được."""
        unk = TOKENIZER.unk_token_id
        for ch in sorted(sm.NON_ASCII_SAFE)[:400]:
            self.assertNotIn(unk, TOKENIZER(ch, add_special_tokens=False).input_ids, repr(ch))
        for ch in sm.ASCII_UNSAFE:
            self.assertIn(unk, TOKENIZER(ch, add_special_tokens=False).input_ids, repr(ch))

    def test_all_tags_encode_without_unk(self):
        """Mọi tên thẻ phải mã hóa được mà không sinh mã chưa biết."""
        unk = TOKENIZER.unk_token_id
        for name in sm.FROM_TAG:
            self.assertNotIn(unk, TOKENIZER(f'[{name}]', add_special_tokens=False).input_ids, name)

    @unittest.skipIf(not DATA.is_file(), '4.2 Train/Validation file not present')
    def test_train_validation_has_no_unk_after_mapping(self):
        """Ánh xạ trên dữ liệu huấn luyện và xác thực phải loại hết mã chưa biết và vẫn khôi phục được văn bản."""
        rows = json.loads(DATA.read_text(encoding='utf-8'))
        unk = TOKENIZER.unk_token_id
        before = after = 0
        for row in rows:
            for mapping in (None, sm.VERSION):
                inputs, labels = encode_training_row(row, TOKENIZER, 768, 768, symbol_map=mapping)
                hit = unk in inputs.input_ids or unk in labels
                if mapping:
                    after += hit
                else:
                    before += hit
            for field in ('question', 'answer', 'explanation'):
                text = row.get(field) or ''
                self.assertEqual(sm.from_t5(sm.to_t5(text)), unicodedata.normalize('NFC', text), row['id'])
        self.assertGreater(before, 0)
        self.assertEqual(after, 0)


if __name__ == '__main__':
    unittest.main()
