"""Kiểm cấu hình học S3 từ adapter mới bằng các trường hợp đối chứng với cách khởi tạo từ S1."""
import hashlib
import json
from pathlib import Path
import sys
import tempfile
import unittest

import torch
from transformers import T5Config, T5ForConditionalGeneration

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'teacher_aligned'))
from answer_weighting import answer_token_weights
from model import t5_loss, weighted_token_loss
from visual_facts import apply_reviewed_facts

class S3AblationTests(unittest.TestCase):
    """Kiểm tra trọng số token trong hàm mất mát và việc bổ sung sự kiện đã duyệt."""
    def test_t5_weight_one_matches_default_loss_and_gradient(self):
        """Dùng trọng số bằng một phải cho cùng hàm mất mát và gradient với phép tính T5 mặc định."""
        torch.manual_seed(12)
        t5 = T5ForConditionalGeneration(T5Config(vocab_size=11, d_model=8, d_kv=4,
              d_ff=16, num_layers=1, num_heads=2, decoder_start_token_id=0, pad_token_id=0,
              dropout_rate=0.0, use_cache=False)).eval()
        prefix = torch.zeros(1, 1, 8)
        ids, mask = torch.tensor([[3,4]]), torch.ones(1,2,dtype=torch.long)
        labels = torch.tensor([[5,6,1,-100]])
        first = t5_loss(t5, prefix, ids, mask, labels)
        second = t5_loss(t5, prefix, ids, mask, labels, torch.ones_like(labels))
        torch.testing.assert_close(first, second)
        first_grad, = torch.autograd.grad(first, t5.shared.weight)
        second_grad, = torch.autograd.grad(second, t5.shared.weight)
        torch.testing.assert_close(first_grad, second_grad)

    def test_only_first_valid_token_is_doubled(self):
        """Chỉ token hợp lệ đầu tiên được nhân đôi và vị trí nhãn bỏ qua phải không đóng góp vào trung bình."""
        logits = torch.tensor([[[0., 2.], [0., 3.], [0., 4.]]])
        labels = torch.tensor([[1, 0, -100]])
        tokens = torch.nn.functional.cross_entropy(logits[0,:2], labels[0,:2], reduction='none')
        actual = weighted_token_loss(logits, labels, torch.tensor([[2.,1.,999.]]))
        torch.testing.assert_close(actual,(2*tokens[0]+tokens[1])/3)

    def test_mask_excludes_prefix_explanation_and_eos(self):
        """Trọng số tăng chỉ áp dụng cho nội dung đáp án, còn nhãn trường, lời giải và token kết thúc giữ trọng số một."""
        from types import SimpleNamespace
        class Stub:
            """Bộ mã hóa giả trả vị trí kí tự để xác định token thuộc nội dung đáp án."""
            def __call__(self, text, **kwargs):
                """Lưu văn bản đích và trả các mã token cùng khoảng kí tự cố định."""
                self.text = text
                return SimpleNamespace(input_ids=[4,5,6,7,1],
                    offset_mapping=[(0,7),(8,11),(12,24),(25,30),(0,0)])
        tokenizer=Stub()
        row=dict(id='fixture',answer='5 N',explanation='Force')
        actual=answer_token_weights(row,tokenizer,[4,5,6,7,1],None,2)
        self.assertEqual(tokenizer.text,'Answer: 5 N\nExplanation: Force')
        self.assertEqual(actual.tolist(),[1,2,1,1,1])

    def test_fact_overlay_preserves_target_and_rejects_changed_data(self):
        """Ghép sự kiện đã duyệt phải giữ văn bản đích và từ chối dữ liệu nguồn có nội dung thay đổi."""
        with tempfile.TemporaryDirectory() as tmp:
            data = Path(tmp)/'data.json'
            overlay = Path(tmp)/'facts.json'
            rows = [{'id':'fixture','split':'validation','question':'What is the unit?',
                     'answer':'Volt.','explanation':'It is written on the axis.'}]
            data.write_text(json.dumps(rows))
            key='a'*64
            payload=dict(format='s3-fact-reviewed-v1',
                data_sha256=hashlib.sha256(data.read_bytes()).hexdigest(),
                mapping={'fixture':[key]},approved={key:dict(final_en='The axis shows V.',
                reviewer='Synthetic fixture',review_date='2026-11-10')})
            overlay.write_text(json.dumps(payload))
            modified,_=apply_reviewed_facts(rows,data,overlay)
            self.assertEqual(modified[0]['question'],'What is the unit?\nVisual facts: The axis shows V.')
            self.assertEqual(modified[0]['answer'],rows[0]['answer'])
            self.assertEqual(modified[0]['explanation'],rows[0]['explanation'])
            payload['approved'][key]['reviewer']=''
            overlay.write_text(json.dumps(payload))
            with self.assertRaisesRegex(ValueError,'Invalid reviewed visual fact'):
                apply_reviewed_facts(rows,data,overlay)
            data.write_text('[]')
            with self.assertRaisesRegex(ValueError,'bound to different'):
                apply_reviewed_facts(rows,data,overlay)
