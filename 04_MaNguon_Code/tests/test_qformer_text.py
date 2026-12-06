"""Dùng mô hình nhỏ khởi tạo ngẫu nhiên để kiểm Q-Former đọc câu hỏi và cách ghép trọng số giữa hai giai đoạn."""
import sys, tempfile, warnings, unittest
from pathlib import Path
import torch
from torch import nn
warnings.filterwarnings('ignore')
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'teacher_aligned'))
import model as M
import backbone as BB
from train import collate
from transformers import (Blip2QFormerModel, Blip2QFormerConfig, InstructBlipQFormerModel,
                          InstructBlipQFormerConfig)

SIZES = dict(hidden_size=32, num_hidden_layers=4, num_attention_heads=4, intermediate_size=64,
             encoder_hidden_size=16, cross_attention_frequency=2)
VOCAB = 40


def lavis_name(hf_name):
    """Đổi tên tham số Transformers sang tên LAVIS tương ứng để dựng dữ liệu thử."""
    if hf_name.startswith('embeddings.layernorm.'):
        return 'Qformer.bert.embeddings.LayerNorm.' + hf_name.rsplit('.', 1)[-1]
    return 'Qformer.bert.' + hf_name.replace('.attention.attention.', '.attention.self.') \
        .replace('.crossattention.attention.', '.crossattention.self.')


def is_text_path(hf_name):
    """Nhận biết trọng số nhúng và lớp xử lí chữ thuộc nhánh văn bản."""
    import re
    return bool(re.match(r'(embeddings\.(word|position)_embeddings\.weight|'
                         r'encoder\.layer\.\d+\.(intermediate|output)\.(dense|LayerNorm)\.(weight|bias))$', hf_name))


def fake_checkpoints(seed=0):
    """Tạo hai bộ trọng số giả cho hai giai đoạn và trả kèm trạng thái đích để đối chiếu."""
    torch.manual_seed(seed)
    donor = InstructBlipQFormerModel(InstructBlipQFormerConfig(vocab_size=VOCAB, **SIZES))
    other = InstructBlipQFormerModel(InstructBlipQFormerConfig(vocab_size=VOCAB, **SIZES))
    state = donor.state_dict()
    bridge = {lavis_name(k): v.clone() for k, v in state.items() if not is_text_path(k)}
    stage1 = {lavis_name(k): v.clone() for k, v in other.state_dict().items()}
    for k, v in state.items():
        if is_text_path(k):
            stage1[lavis_name(k)] = v.clone()
    return bridge, stage1, state


def backbone_with(qformer, seed=0):
    """Gắn Q-Former vào mô hình thu nhỏ rồi đóng băng các tham số."""
    torch.manual_seed(100 + seed)
    b = nn.Module()
    b.visual_encoder = nn.Linear(12, 16); b.ln_vision = nn.LayerNorm(16)
    b.Qformer = qformer.eval()
    b.query_tokens = nn.Parameter(torch.randn(1, 5, 32), requires_grad=False)
    b.t5_proj = nn.Linear(32, 24)
    for p in b.parameters(): p.requires_grad = False
    return b


def text_backbone(seed=0):
    """Nạp trọng số từ hai giai đoạn và bật nhánh nhận câu hỏi của Q-Former."""
    bridge, stage1, _ = fake_checkpoints(seed)
    q = InstructBlipQFormerModel(InstructBlipQFormerConfig(vocab_size=VOCAB, **SIZES))
    q.load_state_dict(BB.convert_qformer_text(bridge, stage1), strict=True)
    b = backbone_with(q, seed); b.qformer_text = True
    return b


def old_backbone(seed=0):
    """Dựng mô hình đối chứng chỉ dùng truy vấn từ bộ trọng số cầu nối."""
    bridge, _, _ = fake_checkpoints(seed)
    q = Blip2QFormerModel(Blip2QFormerConfig(**SIZES))
    q.load_state_dict(BB.convert_qformer(bridge), strict=True)
    return backbone_with(q, seed)


def query_only(b, images):
    """Tính tiền tố chỉ từ truy vấn và đặc trưng ảnh để làm mốc so sánh."""
    with torch.no_grad():
        features = b.ln_vision(b.visual_encoder(images).float())
        queries = b.query_tokens.expand(images.shape[0], -1, -1)
        out = b.Qformer(input_ids=None, query_embeds=queries, encoder_hidden_states=features,
                        encoder_attention_mask=torch.ones(features.shape[:2], dtype=torch.long), return_dict=True)
        return b.t5_proj(out.last_hidden_state)


def visual(b):
    """Bọc mô hình nền trong lớp VisualT5 để gọi trực tiếp phép tính tiền tố."""
    v = M.VisualT5.__new__(M.VisualT5); nn.Module.__init__(v); v.backbone = b; return v


def question(batch=2, length=6, pad_last=2):
    """Tạo mã token và mặt nạ câu hỏi, có thể thêm phần đệm ở cuối mẫu cuối."""
    torch.manual_seed(7)
    ids = torch.randint(1, VOCAB, (batch, length))
    mask = torch.ones_like(ids)
    if pad_last:
        ids[-1, -pad_last:] = 0; mask[-1, -pad_last:] = 0
    return ids, mask


class Conversion(unittest.TestCase):
    """Kiểm tra quy tắc ghép trọng số hai giai đoạn cho Q-Former có nhánh chữ."""
    def test_text_path_from_stage1_rest_from_stage2(self):
        """Nhánh chữ từ giai đoạn một và phần còn lại từ giai đoạn hai phải khớp từng tensor đích."""
        bridge, stage1, want = fake_checkpoints(1)
        got = BB.convert_qformer_text(bridge, stage1)
        self.assertEqual(set(got), set(want))
        for k, v in want.items():
            self.assertTrue(torch.equal(got[k], v), k)

    def test_stage1_never_overwrites_stage2(self):
        """Xung đột trọng số giữa hai giai đoạn phải bị từ chối khi ghép."""
        bridge, stage1, _ = fake_checkpoints(2)
        bridge['Qformer.bert.encoder.layer.0.intermediate.dense.weight'] = torch.zeros(64, 32)
        with self.assertRaises(ValueError):
            BB.convert_qformer_text(bridge, stage1)

    def test_query_ffn_and_attention_output_are_not_text_path(self):
        """Lớp truyền thẳng của truy vấn và đầu ra của lớp chú ý phải nằm ngoài nhánh chữ."""
        for name in ['encoder.layer.0.intermediate_query.dense.weight', 'encoder.layer.0.output_query.dense.bias',
                     'encoder.layer.0.attention.output.dense.weight', 'encoder.layer.0.crossattention.output.dense.weight']:
            self.assertFalse(is_text_path(name), name)


class Prefix(unittest.TestCase):
    """Kiểm tra ảnh hưởng của câu hỏi, mặt nạ và bộ điều hợp lên tiền tố thị giác."""
    def test_without_question_matches_old_qformer(self):
        """Khi chỉ chạy truy vấn, mô hình có nhánh chữ phải cho tiền tố gần bằng Q-Former cũ."""
        x = torch.randn(2, 7, 12)
        new = query_only(text_backbone(3), x)
        old = visual(old_backbone(3)).prefix(x)
        self.assertTrue(torch.allclose(new, old, atol=1e-5), (new - old).abs().max())

    def test_question_changes_queries_and_keeps_32_slot_shape(self):
        """Thêm câu hỏi phải làm đổi tiền tố nhưng vẫn giữ kích thước hai mẫu, năm truy vấn và 24 chiều."""
        x = torch.randn(2, 7, 12); ids, mask = question()
        v = visual(text_backbone(4))
        with_q = v.prefix(x, ids, mask)
        self.assertEqual(with_q.shape, (2, 5, 24))
        self.assertFalse(torch.allclose(with_q, query_only(v.backbone, x), atol=1e-4))

    def test_padding_is_masked(self):
        """Thêm token đệm đã bị che phải giữ nguyên tiền tố trong giới hạn sai số."""
        x = torch.randn(1, 7, 12); ids, mask = question(batch=1, pad_last=0)
        v = visual(text_backbone(5))
        short = v.prefix(x, ids[:, :4], mask[:, :4])
        padded_ids = torch.cat([ids[:, :4], torch.zeros(1, 3, dtype=torch.long)], 1)
        padded_mask = torch.cat([mask[:, :4], torch.zeros(1, 3, dtype=torch.long)], 1)
        self.assertTrue(torch.allclose(short, v.prefix(x, padded_ids, padded_mask), atol=1e-5))

    def test_question_required_and_refused_correctly(self):
        """Mô hình có nhánh chữ đòi đầu vào câu hỏi, còn mô hình cũ phải từ chối cặp mã và mặt nạ này."""
        x = torch.randn(1, 7, 12); ids, mask = question(batch=1)
        with self.assertRaises(ValueError): visual(text_backbone(6)).prefix(x)
        with self.assertRaises(ValueError): visual(old_backbone(6)).prefix(x, ids, mask)
        self.assertEqual(M.qformer_generate_kwargs(visual(old_backbone(6)), 'Q?'), {})

    def test_lora_gradients_only(self):
        """Lan truyền ngược phải tạo gradient cho LoRA và giữ trọng số nhúng từ ở trạng thái đóng băng."""
        x = torch.randn(2, 7, 12); ids, mask = question()
        b = text_backbone(7)
        base = visual(b).prefix(x, ids, mask)
        b.Qformer = M.attach_qformer_lora(b.Qformer, 4); v = visual(b)
        out = v.prefix(x, ids, mask)
        self.assertTrue(torch.allclose(out, base, atol=1e-6))
        out.pow(2).sum().backward()
        grads = {n: p.grad for n, p in b.named_parameters() if p.grad is not None}
        self.assertTrue(grads and all('lora_' in n for n in grads))
        self.assertTrue(any(g.abs().sum() > 0 for g in grads.values()))
        self.assertIsNone(b.Qformer.embeddings.word_embeddings.weight.grad)

    def test_save_load_keeps_text_flag(self):
        """Lưu rồi nạp lại phải giữ cờ nhánh chữ, còn bộ điều hợp cũ hoặc đường dẫn thiếu phải cho cờ tắt."""
        x = torch.randn(2, 7, 12); ids, mask = question()
        b = text_backbone(8); b.Qformer = M.attach_qformer_lora(b.Qformer, 4)
        with torch.no_grad():
            for n, p in b.Qformer.named_parameters():
                if 'lora_' in n: p.normal_()
            want = visual(b).prefix(x, ids, mask)
        with tempfile.TemporaryDirectory() as d:
            M.save_qformer_lora(b.Qformer, d, 4, text_input=True)
            self.assertTrue(M.saved_qformer_text(d))
            c = text_backbone(8); c.Qformer = M.load_qformer_lora(c.Qformer, d, trainable=False)
            with torch.no_grad():
                self.assertTrue(torch.allclose(want, visual(c).prefix(x, ids, mask), atol=1e-5))
            self.assertTrue(all(torch.equal(v, c.Qformer.state_dict()[k]) for k, v in b.Qformer.state_dict().items()))
            M.save_qformer_lora(b.Qformer, d, 4)
            self.assertFalse(M.saved_qformer_text(d))
        self.assertFalse(M.saved_qformer_text('/nonexistent'))


class Batch(unittest.TestCase):
    """Kiểm tra cách ghép các câu hỏi có độ dài khác nhau thành lô."""
    def test_collate_pads_question_with_bert_pad(self):
        """Câu hỏi ngắn phải được đệm bằng mã BERT đúng và mặt nạ phải che đúng các vị trí thêm vào."""
        items = [{'images': torch.zeros(3, 4, 4), 'input_ids': torch.tensor([5, 6, 1]), 'labels': torch.tensor([2, 1]),
                  'qformer_input_ids': torch.tensor([101, 7, 8, 102])},
                 {'images': torch.zeros(3, 4, 4), 'input_ids': torch.tensor([5, 1]), 'labels': torch.tensor([1]),
                  'qformer_input_ids': torch.tensor([101, 102])}]
        batch = collate(items, pad_id=0)
        self.assertEqual(batch['qformer_input_ids'].tolist(), [[101, 7, 8, 102], [101, 102, 0, 0]])
        self.assertEqual(batch['qformer_attention_mask'].tolist(), [[1, 1, 1, 1], [1, 1, 0, 0]])

    def test_collate_without_question_is_unchanged(self):
        """Lô không có câu hỏi cho Q-Former phải giữ nguyên bốn trường đầu vào ban đầu."""
        items = [{'images': torch.zeros(3, 4, 4), 'input_ids': torch.tensor([5, 1]), 'labels': torch.tensor([1])}]
        self.assertEqual(set(collate(items, pad_id=0)), {'images', 'input_ids', 'attention_mask', 'labels'})


if __name__ == '__main__':
    unittest.main()
