"""So logits của bộ giải mã trên đầu vào kiểm soát để phát hiện sai khác ở phép chiếu hoặc kiểu số."""
import sys
import unittest
from pathlib import Path
from types import SimpleNamespace
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'teacher_aligned'))

class BackboneLogitTests(unittest.TestCase):
    """Kiểm tra luồng gradient và điểm dự đoán của bộ giải mã."""
    def test_checkpointed_t5_keeps_adapter_gradients(self):
        """Khi tính lại các kích hoạt T5 để tiết kiệm bộ nhớ, chỉ tham số LoRA được nhận gradient."""
        import torch
        from transformers import T5Config,T5ForConditionalGeneration
        from model import attach_lora,t5_loss
        model=attach_lora(T5ForConditionalGeneration(T5Config(vocab_size=32,d_model=16,d_ff=32,
            num_layers=1,num_decoder_layers=1,num_heads=2,d_kv=8,
            decoder_start_token_id=0,pad_token_id=0)),rank=2,quantized=False)
        model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={'use_reentrant':False})
        model.train()
        loss=t5_loss(model,torch.zeros(1,2,16),torch.tensor([[2,3]]),torch.ones(1,2,dtype=torch.long),torch.tensor([[4,1]]))
        loss.backward()
        self.assertTrue(model.is_gradient_checkpointing)
        self.assertTrue(any(p.grad is not None and bool(p.grad.abs().sum()) for n,p in model.named_parameters() if 'lora_' in n))
        self.assertTrue(all(p.grad is None for n,p in model.named_parameters() if 'lora_' not in n))

    def test_quantized_base_preparation_is_idempotent_and_frozen(self):
        """Chuẩn bị mô hình nền lượng tử hóa hai lần phải giữ nguyên trọng số và trạng thái đóng băng."""
        import torch
        from transformers import T5Config,T5ForConditionalGeneration
        from model import prepare_quantized_base
        model=T5ForConditionalGeneration(T5Config(vocab_size=32,d_model=16,d_ff=32,
            num_layers=1,num_decoder_layers=1,num_heads=2,d_kv=8)).to(torch.bfloat16)
        prepared=prepare_quantized_base(model)
        before={n:(p.dtype,p.requires_grad,p.detach().clone()) for n,p in prepared.named_parameters()}
        again=prepare_quantized_base(prepared)
        self.assertTrue(all(p.dtype==torch.float32 and not p.requires_grad for p in again.parameters()))
        self.assertTrue(all(torch.equal(p,before[n][2]) for n,p in again.named_parameters()))

    def test_prefix_and_prompt_only_first_decoder_step(self):
        """Với tiền tố và lời nhắc, điểm ở bước giải mã đầu tiên phải khớp tham chiếu và không lưu gradient."""
        import torch
        from transformers import T5Config,T5ForConditionalGeneration
        from validate_backbone import first_logits
        torch.manual_seed(42)
        model=T5ForConditionalGeneration(T5Config(vocab_size=32,d_model=16,d_ff=32,
            num_layers=1,num_decoder_layers=1,num_heads=2,d_kv=8,
            decoder_start_token_id=0,pad_token_id=0,dropout_rate=0.)).eval()
        tokens=SimpleNamespace(input_ids=torch.tensor([[2,3]]),attention_mask=torch.tensor([[1,1]]))
        prefix=torch.randn(1,2,16)
        result=first_logits(model,prefix,tokens)
        with torch.no_grad():
            expected=model(inputs_embeds=torch.cat([prefix,model.get_input_embeddings()(tokens.input_ids)],dim=1),
                attention_mask=torch.ones(1,4,dtype=torch.long),decoder_input_ids=torch.zeros(1,1,dtype=torch.long)).logits
        self.assertEqual(tuple(result.shape),(1,1,32))
        self.assertTrue(torch.equal(result,expected))
        self.assertFalse(result.requires_grad)

if __name__=='__main__':unittest.main()
