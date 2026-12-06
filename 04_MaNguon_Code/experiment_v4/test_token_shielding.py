"""Đưa chuỗi có kí hiệu qua bước che và khôi phục rồi đối chiếu với chuỗi ban đầu."""
import sys
from pathlib import Path
import unittest
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'teacher_aligned'))

class ShieldTests(unittest.TestCase):
    """Kiểm tra cách che và khôi phục kí hiệu vật lí trước và sau khi dịch."""
    def test_unicode_scientific_exponent_and_simple_equation_are_whole_spans(self):
        """Công thức, phương trình ngắn và số mũ Unicode phải được che thành từng cụm nguyên vẹn."""
        from shielding import shield
        _,spans=shield('Áp suất p = 2 Pa; E=mc^2; số 2,5 × 10⁻³.')
        self.assertIn('p = 2 Pa',spans.values())
        self.assertIn('E=mc^2',spans.values())
        self.assertIn('2,5 × 10⁻³',spans.values())
    def test_english_pronoun_and_article_are_not_physics_variables(self):
        """Đại từ I và mạo từ A phải còn trong câu tiếng Anh trong khi đại lượng 2 A được che."""
        from shielding import shield
        masked,_=shield('I am reading a diagram. A wire has 2 A.')
        self.assertTrue(masked.startswith('I am'))
        self.assertIn('A wire',masked)
        self.assertNotIn('2 A',masked)
    def test_roundtrip_preserves_math_units_and_repeated_numbers(self):
        """Sau khi che rồi khôi phục, công thức, đơn vị và các số lặp phải giống hệt bản gốc."""
        from shielding import shield, restore
        text='Với U₀ = −2,5 mV và $E=mc^2$, nhãn "A" có giá trị 2,5 mV.'
        masked, spans=shield(text)
        self.assertNotIn('−2,5',masked);self.assertNotIn('E=mc^2',masked)
        self.assertEqual(restore(masked,spans),text)
    def test_missing_duplicate_and_unknown_placeholder_fail(self):
        """Thiếu, lặp hoặc thêm kí hiệu giữ chỗ lạ phải làm bước khôi phục báo lỗi."""
        from shielding import shield, restore
        masked,spans=shield('Có 2 mV và 3 mV.')
        token=next(iter(spans))
        for bad in [masked.replace(token,''),masked+token,masked+' ZXQPHYS999999QXZ']:
            with self.assertRaises(ValueError):restore(bad,spans)
    def test_source_cannot_inject_reserved_placeholder(self):
        """Văn bản nguồn có sẵn kí hiệu dành riêng cho bước che phải bị từ chối."""
        from shielding import shield
        with self.assertRaises(ValueError):shield('ZXQPHYS000000QXZ')
    def test_plain_symbol_and_minus_cannot_change(self):
        """Các biến vật lí đơn lẻ phải được che và khôi phục đúng cùng dấu trừ."""
        from shielding import shield,restore
        text='B tăng khi I = -2 A; hướng của F là gì?'
        masked,spans=shield(text)
        self.assertNotRegex(masked,r'\b[BIF]\b')
        self.assertEqual(restore(masked,spans),text)
    def test_reordered_values_are_rejected(self):
        """Đảo vị trí hai kí hiệu giữ chỗ phải bị phát hiện khi khôi phục."""
        from shielding import shield,restore
        masked,spans=shield('2 mV rồi 3 mV')
        tokens=list(spans)
        bad=masked.replace(tokens[0],'TEMP').replace(tokens[1],tokens[0]).replace('TEMP',tokens[1])
        with self.assertRaises(ValueError):restore(bad,spans)
    def test_translator_uses_masked_payload_and_checks_restored_text(self):
        """Bộ dịch phải nhận văn bản đã che và trả lại đúng đại lượng sau khi dịch."""
        from translate import Translator
        tr=Translator.__new__(Translator)
        seen=[]
        def backend(text,target,kind):
            """Ghi lại văn bản được chuyển đến bộ dịch giả rồi thay cụm từ tiếng Việt bằng tiếng Anh."""
            seen.append(text);return text.replace('Giá trị','The value')
        tr._generate_translation=backend
        self.assertEqual(tr.translate('Giá trị 2 mV.','English'),'The value 2 mV.')
        self.assertNotIn('2 mV',seen[0])

if __name__=='__main__':unittest.main()
