"""Kiểm danh sách lớp LoRA của Flan-T5 ở chế độ mặc định và chế độ mở rộng cho mọi lớp tuyến tính."""
import sys
import unittest
import warnings
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'teacher_aligned'))
warnings.filterwarnings('ignore')


def tiny_t5():
    """Dựng T5 hai tầng thu nhỏ để thử gắn bộ điều hợp."""
    import torch
    from transformers import T5Config, T5ForConditionalGeneration
    torch.manual_seed(0)
    return T5ForConditionalGeneration(T5Config(vocab_size=40, d_model=16, d_ff=32, d_kv=8, num_heads=2,
        num_layers=2, num_decoder_layers=2, feed_forward_proj='gated-gelu', decoder_start_token_id=0))


def wrapped_kinds(model):
    """Liệt kê các tên lớp đã gắn LoRA, bỏ tên trùng và sắp xếp để đối chiếu."""
    return sorted({n.split('.lora_')[0].split('.')[-1] for n, _ in model.named_parameters() if 'lora_' in n})


class T5AllLinear(unittest.TestCase):
    """Kiểm tra cách chọn lớp tuyến tính để gắn và huấn luyện LoRA trên T5."""
    def test_default_targets_unchanged(self):
        """Mặc định bộ điều hợp chỉ được gắn vào hai phép chiếu q và v."""
        from model import attach_lora
        from core import T5_TARGET_MODULES
        self.assertEqual(T5_TARGET_MODULES, ['q', 'v'])
        self.assertEqual(wrapped_kinds(attach_lora(tiny_t5(), rank=2, quantized=False)), ['q', 'v'])

    def test_all_linear_targets(self):
        """Cấu hình mở rộng phải gắn đúng các lớp tuyến tính và chỉ cho tham số LoRA học."""
        from model import attach_lora
        model = attach_lora(tiny_t5(), rank=2, quantized=False, targets='all-linear')
        self.assertEqual(wrapped_kinds(model), ['k', 'o', 'q', 'v', 'wi_0', 'wi_1', 'wo'])
        self.assertFalse(any('lm_head' in n and 'lora_' in n for n, _ in model.named_parameters()))
        self.assertTrue(all(('lora_' in n) == p.requires_grad for n, p in model.named_parameters()))

    def test_all_linear_trains_and_starts_as_identity(self):
        """LoRA mở rộng phải giữ đầu ra ban đầu và tạo gradient ở các lớp đích khi huấn luyện."""
        import torch
        from model import attach_lora
        base = tiny_t5().eval()
        ids = torch.tensor([[3, 4, 5, 1]]); labels = torch.tensor([[6, 7, 1]])
        with torch.no_grad():
            want = base(input_ids=ids, labels=labels).logits
        model = attach_lora(tiny_t5(), rank=2, quantized=False, targets='all-linear').eval()
        with torch.no_grad():
            got = model(input_ids=ids, labels=labels).logits
        self.assertTrue(torch.allclose(want, got, atol=1e-6))
        model.train()
        model(input_ids=ids, labels=labels).loss.backward()
        grads = [n for n, p in model.named_parameters() if p.grad is not None]
        self.assertTrue(grads and all('lora_' in n for n in grads))
        self.assertTrue({'wi_0', 'wo', 'k', 'o'} <= {n.split('.lora_')[0].split('.')[-1] for n in grads})

    def test_unknown_preset_rejected(self):
        """Tên cấu hình lớp đích chưa được định nghĩa phải làm bước gắn LoRA báo lỗi."""
        from model import attach_lora
        with self.assertRaises(ValueError):
            attach_lora(tiny_t5(), rank=2, quantized=False, targets='everything')


if __name__ == '__main__':
    unittest.main()
