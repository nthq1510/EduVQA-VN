"""Dùng Q-Former nhỏ trên CPU để kiểm vị trí LoRA, gradient và đầu ra khi nhánh tùy chọn tắt."""
import sys, tempfile, warnings, unittest
from pathlib import Path
import torch
from torch import nn
warnings.filterwarnings('ignore')
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'teacher_aligned'))
import model as M


def r18_prefix(b, images):
    """Tính tiền tố theo nhánh truy vấn ban đầu để đối chiếu đầu ra."""
    with torch.no_grad():
        with torch.autocast('cuda', dtype=torch.float16):
            features = b.visual_encoder(images)
        with torch.autocast('cuda', enabled=False):
            features = b.ln_vision(features.float())
            queries = b.query_tokens.expand(images.shape[0], -1, -1)
            out = b.Qformer(query_embeds=queries, encoder_hidden_states=features,
                encoder_attention_mask=torch.ones(features.shape[:2], dtype=torch.long,
                    device=features.device), return_dict=True)
            return b.t5_proj(out.last_hidden_state)
from transformers import Blip2QFormerModel, Blip2QFormerConfig

def tiny_backbone(seed=0):
    """Dựng mô hình thị giác thu nhỏ với hạt giống cố định và đóng băng mọi tham số."""
    torch.manual_seed(seed)
    cfg = Blip2QFormerConfig(hidden_size=32, num_hidden_layers=4, num_attention_heads=4, intermediate_size=64,
                             encoder_hidden_size=16, cross_attention_frequency=2)
    b = nn.Module()
    b.visual_encoder = nn.Linear(12, 16); b.ln_vision = nn.LayerNorm(16)
    b.Qformer = Blip2QFormerModel(cfg).eval()
    b.query_tokens = nn.Parameter(torch.randn(1, 5, 32), requires_grad=False)
    b.t5_proj = nn.Linear(32, 24)
    for p in b.parameters(): p.requires_grad = False
    return b

def visual(b, cls=M.VisualT5):
    """Gắn mô hình nền vào lớp thị giác cần thử mà không nạp trọng số từ đĩa."""
    v = cls.__new__(cls); nn.Module.__init__(v); v.backbone = b; return v

class T(unittest.TestCase):
    """Kiểm tra cách gắn, huấn luyện và lưu bộ điều hợp LoRA cho Q-Former."""
    def test_targets(self):
        """LoRA phải gắn vào đúng các lớp đích và chỉ tham số LoRA được phép học."""
        q = M.attach_qformer_lora(tiny_backbone().Qformer, 4)
        wrapped = sorted({n.split('.lora_')[0] for n, _ in q.named_parameters() if 'lora_' in n})
        # Đếm các phép chiếu tự chú ý trong bốn lớp
        # cùng các phép chiếu chú ý chéo và hai lớp truyền thẳng của nhánh truy vấn.
        self.assertEqual(len(wrapped), 24)
        self_attn = [n for n in wrapped if '.attention.attention.' in n and 'crossattention' not in n]
        cross = [n for n in wrapped if 'crossattention' in n]
        ffn = [n for n in wrapped if 'intermediate_query' in n or 'output_query' in n]
        self.assertEqual(sorted({n.rsplit('.', 1)[1] for n in self_attn}), ['query', 'value'])
        self.assertEqual(sorted({n.rsplit('.', 1)[1] for n in cross}), ['dense', 'key', 'query', 'value'])
        self.assertEqual((len(self_attn), len(cross), len(ffn)), (8, 8, 8))
        self.assertFalse(any(n.endswith('attention.attention.key') and 'crossattention' not in n for n in wrapped))
        self.assertFalse(any(n.endswith('.attention.output.dense') and 'crossattention' not in n for n in wrapped))
        self.assertTrue(all(('lora_' in n) == p.requires_grad for n, p in q.named_parameters()))

    def test_frozen_path_unchanged(self):
        """Nhánh đã đóng băng phải cho tiền tố giống hệt phép tính ban đầu và không tạo gradient."""
        x = torch.randn(2, 7, 12)
        new = visual(tiny_backbone(1)).prefix(x)
        old = r18_prefix(tiny_backbone(1), x)
        self.assertTrue(torch.equal(new, old)); self.assertFalse(new.requires_grad)

    def test_lora_starts_as_identity_and_trains(self):
        """Gắn LoRA ban đầu phải giữ đầu ra cũ, sau đó cho phép học mà vẫn đóng băng lớp chiếu."""
        x = torch.randn(2, 7, 12)
        base = visual(tiny_backbone(2)).prefix(x)
        b = tiny_backbone(2); b.Qformer = M.attach_qformer_lora(b.Qformer, 4); v = visual(b)
        self.assertTrue(v.qformer_lora)
        out = v.prefix(x)
        self.assertTrue(torch.allclose(out, base, atol=1e-6))  # Ma trận lora_B ban đầu bằng 0 nên adapter mới chưa làm đổi đầu ra.
        self.assertTrue(out.requires_grad)
        embeds = torch.randn(2, 3, 24)
        inputs = torch.cat([out, embeds], 1); inputs.requires_grad_(True)  # Dùng cùng cách gọi với hàm tính loss T5.
        inputs.pow(2).sum().backward()
        grads = {n: p.grad for n, p in b.named_parameters() if p.grad is not None}
        self.assertTrue(grads and all('lora_' in n for n in grads))
        self.assertTrue(any(g.abs().sum() > 0 for g in grads.values()))
        self.assertIsNone(b.visual_encoder.weight.grad); self.assertIsNone(b.t5_proj.weight.grad)
        with torch.no_grad():
            self.assertFalse(v.prefix(x).requires_grad)

    def test_save_load_roundtrip(self):
        """Lưu rồi nạp lại phải giữ kết quả của bộ điều hợp và bật đúng tham số khi tiếp tục học."""
        b = tiny_backbone(3); b.Qformer = M.attach_qformer_lora(b.Qformer, 4)
        with torch.no_grad():
            for n, p in b.Qformer.named_parameters():
                if 'lora_' in n: p.normal_()
        x = torch.randn(2, 7, 12)
        with torch.no_grad(): want = visual(b).prefix(x)
        with tempfile.TemporaryDirectory() as d:
            M.save_qformer_lora(b.Qformer, d, 4)
            c = tiny_backbone(3); c.Qformer = M.load_qformer_lora(c.Qformer, d, trainable=False)
            with torch.no_grad(): got = visual(c).prefix(x)
            self.assertTrue(torch.equal(want, got))
            self.assertFalse(any(p.requires_grad for p in c.parameters()))
            e = tiny_backbone(3); e.Qformer = M.load_qformer_lora(e.Qformer, d, trainable=True)
            self.assertTrue(all(('lora_' in n) == p.requires_grad for n, p in e.Qformer.named_parameters()))

    def test_load_rejects_other_pattern(self):
        """Sửa mẫu tên lớp đích trong cấu hình đã lưu phải khiến bộ nạp báo lỗi."""
        import json
        b = tiny_backbone(4); b.Qformer = M.attach_qformer_lora(b.Qformer, 4)
        with tempfile.TemporaryDirectory() as d:
            M.save_qformer_lora(b.Qformer, d, 4)
            cfg = Path(d)/M.QFORMER_LORA_CONFIG_FILE; c = json.loads(cfg.read_text()); c['target_pattern'] = 'x'; cfg.write_text(json.dumps(c))
            with self.assertRaises(ValueError): M.load_qformer_lora(tiny_backbone(4).Qformer, d, False)

if __name__ == '__main__':
    unittest.main()
