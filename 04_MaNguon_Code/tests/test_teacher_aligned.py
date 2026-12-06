"""Dùng dữ liệu thử để kiểm cách tách nhãn khỏi đầu vào và phần tham số được phép học trong mô hình đa phương thức."""
import importlib.util
import sys
import unittest
import tempfile
from pathlib import Path

PACKAGE = Path(__file__).resolve().parents[1] / 'teacher_aligned'
sys.path.insert(0, str(PACKAGE))


class AlignmentTests(unittest.TestCase):
    """Kiểm tra dữ liệu, lời nhắc và quy tắc chấm dùng trong luồng huấn luyện."""
    def core(self):
        """Xác nhận có tệp lõi rồi nạp các hàm xử lí dữ liệu để kiểm tra."""
        self.assertTrue((PACKAGE / 'core.py').exists(), 'Missing teacher-aligned data/training contract')
        import core
        return core

    def test_train_rejects_validation(self):
        """Đưa mẫu xác thực vào đầu vào huấn luyện phải gây lỗi."""
        with self.assertRaises(ValueError):
            self.core().assert_train_only([{'id': 'x', 'split': 'validation'}])

    def test_train_rejects_empty(self):
        """Danh sách huấn luyện rỗng phải bị từ chối."""
        with self.assertRaises(ValueError):
            self.core().assert_train_only([])

    def test_source_group_overlap_rejected(self):
        """Hai mẫu khác tập nhưng cùng nhóm nguồn phải bị phát hiện."""
        with self.assertRaises(ValueError):
            self.core().audit_rows([
                {'id': 'a', 'split': 'train', 'source_group_id': 'g', 'image_sha256': '1'},
                {'id': 'b', 'split': 'test', 'source_group_id': 'g', 'image_sha256': '2'}])

    def test_identical_image_different_group_rejected(self):
        """Ảnh giống hệt nhau ở hai tập phải bị phát hiện dù mang tên nhóm khác nhau."""
        with self.assertRaises(ValueError):
            self.core().audit_rows([
                {'id': 'a', 'split': 'train', 'source_group_id': 'g', 'image_sha256': 'same'},
                {'id': 'b', 'split': 'test', 'source_group_id': 'h', 'image_sha256': 'same'}])

    def test_duplicate_id_rejected(self):
        """Hai dòng có cùng mã câu hỏi phải khiến bước rà soát báo lỗi."""
        with self.assertRaises(ValueError):
            self.core().audit_rows([{'id': 'x'}, {'id': 'x'}])

    def test_prompt_cannot_receive_reference_answer(self):
        """Lời nhắc EduVQA phải giấu toàn bộ thông tin tham chiếu dùng để chấm."""
        c = self.core()
        r = {'dataset': 'eduvqa', 'question': 'What remains?', 'answer': 'SECRET',
             'explanation': 'GOLD', 'reference_context': 'HIDDEN', 'choices': []}
        prompt = c.build_prompt(r)
        self.assertNotIn('SECRET', prompt)
        self.assertNotIn('GOLD', prompt)
        self.assertNotIn('HIDDEN', prompt)

    def test_scienceqa_choices_no_lecture_leak(self):
        """Lời nhắc ScienceQA phải hiện lựa chọn nhưng không để lộ bài giảng tham chiếu."""
        prompt = self.core().build_prompt({'dataset': 'scienceqa', 'question': 'Which?',
                'choices': ['red', 'blue'], 'hint': 'Two samples.', 'lecture': 'SECRET'})
        self.assertIn('(A) red', prompt)
        self.assertNotIn('SECRET', prompt)

    def test_parse_output_preserves_units(self):
        """Tách đáp án phần trăm và lời giải phải giữ dấu phần trăm cùng nguyên văn lời giải."""
        a, e = self.core().parse_output('Answer: 87.5%\nExplanation: One eighth remains.')
        self.assertEqual(a, '87.5%')
        self.assertEqual(e, 'One eighth remains.')

    def test_invalid_review_metadata_not_accepted(self):
        """Cờ đã duyệt với số người duyệt bằng 0 phải bị coi là chưa hợp lệ."""
        self.assertFalse(self.core().reviewed({'human_reviewed': True, 'reviewer_count': 0}))

    def test_vqa_results_require_complete_predictions(self):
        """Thiếu dự đoán cho một mã tham chiếu phải làm bước ghép kết quả báo lỗi."""
        with self.assertRaises(ValueError):
            self.core().align_predictions([{'id': 'a'}, {'id': 'b'}], [{'id': 'a'}])

    def test_vqa_consensus_leave_one_out(self):
        """Điểm đồng thuận bỏ lần lượt một người trả lời phải là 0,9 hoặc 0,3 với các tần suất đã cho."""
        c = self.core()
        self.assertAlmostEqual(c.consensus_score('yes', ['yes'] * 3 + ['no'] * 7), .9)
        self.assertAlmostEqual(c.consensus_score('yes', ['yes'] + ['no'] * 9), .3)

    def test_target_modules_are_t5_attention(self):
        """Danh sách lớp đích mặc định của T5 phải gồm hai phép chiếu q và v."""
        self.assertEqual(self.core().T5_TARGET_MODULES, ['q', 'v'])

    def test_stale_hash_requires_matching_manifest_and_facts(self):
        """Mã băm ảnh cũ chỉ được chấp nhận khi thông tin trong danh mục và dữ kiện liên quan khớp nhau."""
        c = self.core()
        from prepare import eduvqa
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            (root/'x.png').write_bytes(b'image-bytes')
            row = {'id': 'x', 'image_id': 'im', 'image_path': 'x.png', 'image_sha256': 'stale',
                   'source_group_id': 'g', 'split': 'train', 'reference_facts': [{'text': 'new'}],
                   'reference_context': 'new'}
            c.write_json(root/'data.json', [row])
            with self.assertRaises(ValueError):
                eduvqa(root/'data.json', root)
            manifest = dict(row, sha256=c.sha256(root/'x.png'))
            c.write_json(root/'manifest.json', [manifest])
            result = eduvqa(root/'data.json', root, root/'manifest.json')
            self.assertEqual(result[0]['previous_record_image_sha256'], 'stale')
            manifest['reference_context'] = 'different'
            c.write_json(root/'manifest.json', [manifest])
            with self.assertRaises(ValueError):
                eduvqa(root/'data.json', root, root/'manifest.json')

    def test_scienceqa_filters_text_only_and_excludes_solution_from_prompt(self):
        """Chuẩn bị ScienceQA phải loại câu không có ảnh, giữ nhãn đúng và giấu lời giải khỏi lời nhắc."""
        c = self.core()
        from prepare import scienceqa
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            image = root/'images/train/1/image.png'
            image.parent.mkdir(parents=True)
            image.write_bytes(b'fixture')
            r = {'question': 'Which?', 'choices': ['x', 'y'], 'answer': 1,
                 'image': 'image.png', 'solution': 'SECRET', 'hint': ''}
            c.write_json(root/'problems.json', {'1': r, '2': dict(r, image=None)})
            c.write_json(root/'pid_splits.json', {'train': ['1', '2'], 'val': [], 'test': []})
            rows = scienceqa(root)
            self.assertEqual(len(rows), 1)
            self.assertEqual(rows[0]['answer'], 'B')
            self.assertNotIn('SECRET', c.build_prompt(rows[0]))


class TinyModelTests(unittest.TestCase):
    """Kiểm tra chuyển trọng số và cập nhật bộ điều hợp bằng các mô hình nhỏ."""
    def test_clip_qkv_conversion(self):
        """Trọng số QKV ghép chung của CLIP phải được tách đúng thứ tự vào ba phép chiếu."""
        import torch
        from backbone import convert_clip
        source = torch.arange(24.).reshape(12, 2)
        result = convert_clip({'transformer.resblocks.0.attn.in_proj_weight': source}, layers=1)
        for i, tag in enumerate(['q', 'k', 'v']):
            self.assertTrue(torch.equal(result[f'vision_model.encoder.layers.0.self_attn.{tag}_proj.weight'], source[i*4:(i+1)*4]))

    def test_qformer_key_conversion(self):
        """Khóa trọng số Q-Former phải đổi đúng tên lớp chú ý chéo và lớp chuẩn hóa."""
        import torch
        from backbone import convert_qformer
        result = convert_qformer({'Qformer.bert.encoder.layer.0.crossattention.self.key.weight': torch.ones(2, 2),
            'Qformer.bert.embeddings.LayerNorm.weight': torch.ones(2)})
        self.assertIn('encoder.layer.0.crossattention.attention.key.weight', result)
        self.assertIn('layernorm.weight', result)

    def test_real_t5_lora_forward_backward_updates_only_adapters(self):
        """Một bước học T5 phải cập nhật bộ điều hợp và giữ nguyên trọng số nhúng đã đóng băng."""
        import torch
        from transformers import T5Config, T5ForConditionalGeneration
        from model import attach_lora, t5_loss
        torch.manual_seed(42)
        cfg = T5Config(vocab_size=32, d_model=16, d_ff=32, num_layers=1,
                       num_decoder_layers=1, num_heads=2, decoder_start_token_id=0, pad_token_id=0, eos_token_id=1)
        base = T5ForConditionalGeneration(cfg)
        frozen_before = {n: x.detach().clone() for n, x in base.named_parameters()}
        model = attach_lora(base, rank=2, quantized=False)
        params = [(n, x) for n, x in model.named_parameters() if x.requires_grad]
        self.assertTrue(params)
        self.assertTrue(all('lora_' in n for n, _ in params))
        before = {n: x.detach().clone() for n, x in params}
        opt = torch.optim.AdamW([x for _, x in params], lr=.01)
        loss = t5_loss(model, torch.zeros(1, 2, 16), torch.tensor([[3, 4, 1]]),
                       torch.ones(1, 3, dtype=torch.long), torch.tensor([[5, 1, -100]]))
        self.assertTrue(torch.isfinite(loss))
        loss.backward()
        self.assertTrue(any(x.grad is not None and x.grad.abs().sum() > 0 for _, x in params))
        opt.step()
        self.assertTrue(any(not torch.equal(before[n], x) for n, x in params))
        # So embedding trước và sau để xác nhận trọng số dùng chung vẫn cố định.
        self.assertTrue(torch.equal(model.get_input_embeddings().weight, frozen_before['shared.weight']))


if __name__ == '__main__':
    unittest.main()
