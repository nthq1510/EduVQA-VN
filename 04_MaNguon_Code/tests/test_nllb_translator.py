"""Dùng đầu vào dịch mẫu để kiểm tra NLLB áp dụng cùng quy tắc che và khôi phục kí hiệu như Qwen."""
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'teacher_aligned'))
import translate
import shielding


class SplitSentenceTests(unittest.TestCase):
    """Kiểm tra cách tách câu trước khi dịch bằng NLLB."""
    def test_splits_only_at_sentence_boundaries(self):
        """Hai câu độc lập phải được tách riêng còn số thập phân kèm đơn vị phải nguyên vẹn."""
        self.assertEqual(translate.split_sentences('Nhiệt độ tăng. Áp suất giảm.'),
                         ['Nhiệt độ tăng.', 'Áp suất giảm.'])
        self.assertEqual(translate.split_sentences('Giá trị là 3,5 m/s.'), ['Giá trị là 3,5 m/s.'])

    def test_empty_text_has_no_segments(self):
        """Chuỗi toàn khoảng trắng phải cho danh sách đoạn rỗng."""
        self.assertEqual(translate.split_sentences('   '), [])


class FakeNLLB(translate.NLLBTranslator):
    """Bộ dịch NLLB giả ghi nhận đầu vào và dùng hàm thay thế để tạo bản dịch."""
    def __init__(self, output):
        """Lưu hàm tạo bản dịch và chuẩn bị danh sách đầu vào đã nhận."""
        self.output = output
        self.seen = []

    def _generate_translation(self, text, target, kind):
        """Ghi lại văn bản rồi trả kết quả từ hàm dịch giả."""
        self.seen.append(text)
        return self.output(text)


class NLLBShieldingTests(unittest.TestCase):
    """Kiểm tra lớp bảo vệ số liệu quanh lời gọi đến mô hình NLLB."""
    def test_numbers_are_masked_before_the_model_and_restored_after(self):
        """Mô hình phải thấy kí hiệu giữ chỗ thay cho số 25 và đầu ra cuối phải khôi phục số này."""
        t = FakeNLLB(lambda masked: 'The temperature is ' + shielding.TOKEN.findall(masked)[0] + '.')
        result = t.translate('Nhiệt độ là 25 °C.', 'English', kind='answer')
        self.assertIn('ZXQPHYS', t.seen[0])
        self.assertNotIn('25', t.seen[0])
        self.assertIn('25', result)

    def test_dropped_placeholder_is_rejected_not_repaired(self):
        """Mất kí hiệu giữ chỗ trong bản dịch phải làm phát sinh lỗi."""
        t = FakeNLLB(lambda masked: 'The temperature is high.')
        with self.assertRaises(ValueError):
            t.translate('Nhiệt độ là 25 °C.', 'English', kind='answer')


class ProfileAndFactoryTests(unittest.TestCase):
    """Kiểm tra cách chọn bộ dịch và mô tả cấu hình sinh văn bản."""
    def test_factory_rejects_unknown_translator(self):
        """Tên bộ dịch chưa đăng kí phải làm bước khởi tạo báo lỗi."""
        with self.assertRaises(ValueError):
            translate.load_translator('marian', 'a' * 40)

    def test_registry_keeps_qwen_as_default_backend(self):
        """Tên qwen phải trỏ tới lớp dịch mặc định và NLLB phải dùng chung lớp cơ sở."""
        self.assertEqual(translate.TRANSLATORS['qwen'], 'Translator')
        self.assertTrue(issubclass(getattr(translate, translate.TRANSLATORS['nllb']), translate.Translator))

    def test_qwen7b_uses_same_class_with_larger_model_default(self):
        """Biến thể Qwen lớn phải kế thừa lớp dịch và có mã mô hình mặc định đúng bản 7B."""
        self.assertTrue(issubclass(getattr(translate, translate.TRANSLATORS['qwen7b']), translate.Translator))
        import inspect
        self.assertEqual(inspect.signature(translate.Qwen7BTranslator.__init__).parameters['model_id'].default,
                         'Qwen/Qwen2.5-7B-Instruct')

    def test_qwen7b_bf16_is_unquantized_and_profile_says_so(self):
        """Cấu hình Qwen 7B dùng bfloat16 phải mô tả đúng trạng thái lượng tử hóa."""
        from types import SimpleNamespace
        cls = getattr(translate, translate.TRANSLATORS['qwen7b-bf16'])
        self.assertTrue(issubclass(cls, translate.Qwen7BTranslator))
        for c, expected in [(translate.Translator, 'bnb-4bit'), (translate.Qwen7BTranslator, 'bnb-4bit'), (cls, 'bf16')]:
            t = c.__new__(c)
            t.model_id, t.requested_revision = 'm', 'c' * 40
            t.model = SimpleNamespace(config=SimpleNamespace(_commit_hash='c' * 40))
            self.assertEqual(t.execution_profile()['quantization'], expected)

    def test_vinai_uses_two_pinned_models_and_inherits_guards(self):
        """Bộ dịch VinAI phải ghi đúng hai phiên bản theo chiều dịch và tắt lấy mẫu cùng sửa theo bảng thuật ngữ."""
        from types import SimpleNamespace
        cls = getattr(translate, translate.TRANSLATORS['vinai'])
        self.assertTrue(issubclass(cls, translate.Translator))
        self.assertRegex(cls.EN2VI_REVISION, '^[0-9a-f]{40}$')
        t = cls.__new__(cls)
        t.model_id, t.requested_revision = cls.VI2EN_ID + '+' + cls.EN2VI_ID, 'a' * 40
        t.model = SimpleNamespace(config=SimpleNamespace(_commit_hash='a' * 40))
        t.model_en2vi = SimpleNamespace(config=SimpleNamespace(_commit_hash=cls.EN2VI_REVISION))
        profile = t.execution_profile()
        self.assertEqual(profile['resolved_revision'], 'a' * 40)
        self.assertEqual(profile['en2vi_resolved_revision'], cls.EN2VI_REVISION)
        self.assertIs(profile['glossary_patches'], False)
        self.assertIs(profile['do_sample'], False)

    def test_profile_declares_deterministic_unpatched_generation(self):
        """Thông tin thực thi NLLB phải ghi đúng mô hình, phiên bản và chế độ sinh xác định."""
        from types import SimpleNamespace
        t = translate.NLLBTranslator.__new__(translate.NLLBTranslator)
        t.model_id, t.requested_revision = translate.NLLB_MODEL_ID, 'f' * 40
        t.model = SimpleNamespace(config=SimpleNamespace(_commit_hash='f' * 40))
        profile = t.execution_profile()
        self.assertIs(profile['do_sample'], False)
        self.assertIs(profile['glossary_patches'], False)
        self.assertEqual(profile['resolved_revision'], 'f' * 40)
        self.assertEqual(profile['model_id'], 'facebook/nllb-200-distilled-600M')



class CallTimeLookupTests(unittest.TestCase):
    """Kiểm tra thời điểm tra cứu lớp dịch được đăng kí."""
    def test_patched_class_is_used_and_revision_is_passed(self):
        """Thay lớp NLLB trước khi gọi hàm tạo phải cho đối tượng lớp mới với đúng phiên bản được truyền."""
        from unittest.mock import patch
        class Fake:
            """Lớp giả lưu phiên bản để kiểm tra đối số khởi tạo bộ dịch."""
            def __init__(self, revision=None):
                """Ghi nhớ phiên bản nhận được từ hàm tạo."""
                self.revision = revision
        with patch.object(translate, 'NLLBTranslator', Fake):
            made = translate.load_translator('nllb', 'b' * 40)
        self.assertIsInstance(made, Fake)
        self.assertEqual(made.revision, 'b' * 40)


if __name__ == '__main__':
    unittest.main()
