"""Huấn luyện T5 nhỏ trên CPU với dữ liệu ScienceQA giả, ngắt ở checkpoint rồi so kết quả tiếp tục với lượt chạy liền mạch."""
from contextlib import ExitStack, nullcontext
from pathlib import Path
from types import SimpleNamespace
import hashlib
import json
import shutil
import sys
import tempfile
import unittest
from unittest.mock import patch
import torch
from PIL import Image

PACKAGE=Path(__file__).resolve().parents[1]/'teacher_aligned'
sys.path.insert(0,str(PACKAGE))


class TrainingResumeEndToEnd(unittest.TestCase):
    """So sánh kết quả huấn luyện liên tục với kết quả sau khi ngắt và khôi phục."""
    @classmethod
    def setUpClass(cls):
        """Lưu số luồng PyTorch ban đầu rồi giới hạn còn một luồng cho cả nhóm kiểm thử."""
        cls.previous_threads=torch.get_num_threads();torch.set_num_threads(1)

    @classmethod
    def tearDownClass(cls):
        """Khôi phục số luồng PyTorch sau khi chạy hết nhóm."""
        torch.set_num_threads(cls.previous_threads)

    def data(self,root):
        """Tạo bảy ảnh mẫu cùng dữ liệu huấn luyện, xác thực và trả đường dẫn tệp dữ liệu."""
        rows=[]
        for i in range(7):
            p=root/f'image-{i}.png';Image.new('RGB',(8,8),(i*31,20,50)).save(p)
            rows.append({'id':f's{i}','dataset':'scienceqa','language':'en',
                'split':'train' if i<5 else 'validation','question':f'Question {i}?',
                'choices':['two','three'],'answer':'A','explanation':'There are two.',
                'source_group_id':f'g{i}','image_path':str(p),'image_sha256':hashlib.sha256(p.read_bytes()).hexdigest()})
        p=root/'data.json';p.write_text(json.dumps(rows));return p

    def execute(self,data,output,resume=False,interrupt_step=None,interrupt_forward=None,lr='.01',terminate_step=None,base_revision='a'*40):
        """Chạy lệnh huấn luyện với mô hình nhỏ và tùy chọn ngắt tại một bước để thử khôi phục."""
        import train
        from model import attach_lora,t5_loss
        from transformers import T5Config,T5ForConditionalGeneration
        from peft import set_peft_model_state_dict
        from safetensors.torch import load_file
        import checkpointing
        class Tokenizer:
            """Bộ mã hóa tạo chuỗi số xác định từ văn bản mà không cần nạp từ điển."""
            pad_token_id=0;eos_token_id=1
            def __call__(self,text,return_tensors=None,**kwargs):
                """Mã hóa chuỗi thành ba mã và trả dạng tensor khi được yêu cầu."""
                values=[2+sum(map(ord,text))%20,3,1]
                return SimpleNamespace(input_ids=torch.tensor([values]) if return_tensors else values)
        class TinyVisual(torch.nn.Module):
            """Mô hình thị giác giả dùng T5 thu nhỏ để thử vòng huấn luyện và nạp bộ điều hợp."""
            def __init__(self,adapter):
                """Dựng T5 và bộ điều hợp, gắn bộ mã hóa giả rồi khởi tạo bộ đếm lần học."""
                super().__init__()
                base=T5ForConditionalGeneration(T5Config(vocab_size=32,d_model=8,d_ff=16,
                    num_layers=1,num_decoder_layers=1,num_heads=2,
                    decoder_start_token_id=0,pad_token_id=0,eos_token_id=1))
                self.t5=attach_lora(base,rank=2,quantized=False)
                self.t5.config._commit_hash=base_revision
                if adapter:set_peft_model_state_dict(self.t5,load_file(str(Path(adapter)/'adapter_model.safetensors')))
                self.compute_dtype=torch.float32
                self.backbone=SimpleNamespace(t5_tokenizer=Tokenizer(),weights_manifest={'fixture':'fixed-base'})
                self.train_calls=0
            def processor(self,image):
                """Chuyển mọi ảnh thành tensor ba kênh 8 × 8 có giá trị bằng 0."""
                return torch.zeros(3,8,8)
            def forward(self,images,input_ids,attention_mask,labels):
                """Tính hàm mất mát T5 và có thể ngắt giữa các lần tích lũy gradient."""
                if self.training:
                    self.train_calls+=1
                    if interrupt_forward and self.train_calls==interrupt_forward:
                        raise KeyboardInterrupt('synthetic mid-accumulation stop')
                return t5_loss(self.t5,torch.zeros(input_ids.shape[0],2,8),input_ids,attention_mask,labels)
        def loader(**kwargs):
            """Tạo mô hình thu nhỏ với bộ điều hợp được chỉ định khi nạp."""
            return TinyVisual(kwargs.get('adapter'))
        def validation(model,rows,*args):
            """Tạo báo cáo xác thực giả có điểm phụ thuộc vào việc trọng số bộ điều hợp đã thay đổi."""
            changed=any(p.detach().abs().sum()>0 for n,p in model.named_parameters() if 'lora_B' in n)
            return ([{'id':r['id'],'parsed_answer':'two','error':None} for r in rows],
                    {'score':.75 if changed else .25,'failed_n':0,'n':len(rows),'metric':'synthetic_only'})
        real_save=checkpointing.save_checkpoint
        def save(*args,**kwargs):
            """Lưu trạng thái thật rồi mô phỏng ngắt kết nối hoặc tín hiệu dừng ở bước đã chọn."""
            path=real_save(*args,**kwargs)
            if terminate_step is not None and args[5]['optimizer_steps']==terminate_step:
                import signal
                signal.raise_signal(signal.SIGTERM)
            if interrupt_step is not None and args[5]['optimizer_steps']==interrupt_step:
                raise KeyboardInterrupt('synthetic disconnect after committed update')
            return path
        argv=['train.py','--data',str(data),'--output',str(output),'--epochs','2',
              '--rank','2','--lr',lr,'--accumulation','2','--save-every-steps','1',
              '--max-input','128','--max-target','128']+(['--resume'] if resume else [])
        with ExitStack() as stack:
            stack.enter_context(patch.object(sys,'argv',argv))
            stack.enter_context(patch.object(train,'load_model',side_effect=loader))
            stack.enter_context(patch.object(train,'environment',return_value={'fixture':'CPU only'}))
            stack.enter_context(patch.object(train,'move',side_effect=lambda b:b))
            stack.enter_context(patch.object(train,'generated_validation',side_effect=validation))
            stack.enter_context(patch.object(train,'save_checkpoint',side_effect=save))
            stack.enter_context(patch('transformers.AutoTokenizer.from_pretrained',return_value=Tokenizer()))
            stack.enter_context(patch.object(train.torch,'autocast',side_effect=lambda *a,**k:nullcontext()))
            stack.enter_context(patch.object(train.torch.cuda,'reset_peak_memory_stats',return_value=None))
            stack.enter_context(patch.object(train.torch.cuda,'max_memory_allocated',return_value=0))
            train.main()

    def state(self,output):
        """Đọc điều kiện khôi phục của lượt chạy và lấy điểm lưu mới nhất phù hợp."""
        import checkpointing
        metadata=json.loads((output/'run.json').read_text())
        return checkpointing.latest_checkpoint(output,metadata['recovery_contract'])

    def assert_equal(self,left,right):
        """Đối chiếu trọng số, thông tin huấn luyện và trạng thái bộ tối ưu giữa hai thư mục kết quả."""
        from safetensors.torch import load_file
        a,b=self.state(left),self.state(right)
        x=load_file(str(a['path']/'adapter/adapter_model.safetensors'))
        y=load_file(str(b['path']/'adapter/adapter_model.safetensors'))
        self.assertEqual(set(x),set(y))
        self.assertTrue(all(torch.equal(x[k],y[k]) for k in x))
        pa,pb=a['state']['progress'],b['state']['progress']
        for key in ['optimizer_steps','epoch','next_batch','selected_epoch','best_score','history']:
            self.assertEqual(pa[key],pb[key],key)
        self.assertEqual(pa['optimizer_steps'],6)
        for name,state in a['state']['optimizer']['state'].items():
            for key,val in state.items():
                other=b['state']['optimizer']['state'][name][key]
                self.assertTrue(torch.equal(val,other) if torch.is_tensor(val) else val==other)

    def test_resumed_main_matches_uninterrupted_with_partial_final_window(self):
        """Khôi phục ở các điểm ngắt phải cho cùng kết quả với chạy liên tục dù nhóm tích lũy cuối chưa đủ."""
        with tempfile.TemporaryDirectory() as td:
            root=Path(td);data=self.data(root);self.execute(data,root/'full')
            for step in [1,3,4]:
                with self.subTest(interrupt_at_optimizer_step=step):
                    output=root/f'stop-{step}'
                    with self.assertRaises(KeyboardInterrupt):self.execute(data,output,interrupt_step=step)
                    self.assertFalse((output/'complete.json').exists())
                    self.execute(data,output,resume=True)
                    self.assert_equal(root/'full',output)

    def test_mid_accumulation_rolls_back_and_replays_from_checkpoint(self):
        """Ngắt giữa lúc tích lũy phải quay về bước đã lưu và chạy lại để thu đúng kết quả cuối."""
        with tempfile.TemporaryDirectory() as td:
            root=Path(td);data=self.data(root);self.execute(data,root/'full')
            with self.assertRaises(KeyboardInterrupt):self.execute(data,root/'stop',interrupt_forward=4)
            self.assertEqual(self.state(root/'stop')['state']['progress']['optimizer_steps'],1)
            self.execute(data,root/'stop',resume=True);self.assert_equal(root/'full',root/'stop')

    def test_sigterm_pauses_at_boundary_and_resumes_without_complete_marker(self):
        """Nhận SIGTERM phải tạm dừng ở ranh giới cập nhật, chưa đánh dấu hoàn tất và tiếp tục được."""
        with tempfile.TemporaryDirectory() as td:
            root=Path(td);data=self.data(root);self.execute(data,root/'full')
            self.execute(data,root/'stop',terminate_step=1)
            self.assertFalse((root/'stop/complete.json').exists())
            self.assertEqual(json.loads((root/'stop/run_status.json').read_text())['status'],'paused_at_optimizer_boundary')
            self.execute(data,root/'stop',resume=True);self.assert_equal(root/'full',root/'stop')

    def test_interruption_traceback_is_in_the_result_directory(self):
        """Ngắt sau khi lưu phải để lại dấu vết ngoại lệ trong nhật kí của thư mục kết quả."""
        with tempfile.TemporaryDirectory() as td:
            root=Path(td);data=self.data(root)
            with self.assertRaises(KeyboardInterrupt):self.execute(data,root/'run',interrupt_step=1)
            logs=list((root/'run').glob('console-*.log'))
            self.assertTrue(logs)
            self.assertIn('synthetic disconnect',logs[0].read_text())

    def test_changed_learning_rate_cannot_resume(self):
        """Tiếp tục với tốc độ học khác lần chạy gốc phải bị từ chối."""
        with tempfile.TemporaryDirectory() as td:
            root=Path(td);data=self.data(root)
            with self.assertRaises(KeyboardInterrupt):self.execute(data,root/'run',interrupt_step=1)
            with self.assertRaises(SystemExit):self.execute(data,root/'run',resume=True,lr='.02')

    def test_changed_base_t5_revision_cannot_resume(self):
        """Đổi phiên bản mô hình nền T5 phải khiến việc nạp lại trạng thái huấn luyện báo lỗi."""
        with tempfile.TemporaryDirectory() as td:
            root=Path(td);data=self.data(root)
            with self.assertRaises(KeyboardInterrupt):self.execute(data,root/'run',interrupt_step=1)
            with self.assertRaisesRegex(ValueError,'Runtime/base'):
                self.execute(data,root/'run',resume=True,base_revision='b'*40)

    def test_verified_download_copy_can_resume_in_a_new_directory(self):
        """Bản sao đã xác minh phải khôi phục được ở thư mục mới và cho cùng kết quả với chạy liên tục."""
        import run_backup
        with tempfile.TemporaryDirectory() as td:
            root=Path(td);data=self.data(root);self.execute(data,root/'full')
            with self.assertRaises(KeyboardInterrupt):self.execute(data,root/'stop',interrupt_step=1)
            run_backup.snapshot(root/'stop',root/'download');run_backup.verify(root/'download')
            shutil.copytree(root/'download',root/'restored_working_copy')
            self.execute(data,root/'restored_working_copy',resume=True)
            self.assert_equal(root/'full',root/'restored_working_copy')
            run_backup.verify(root/'download')


if __name__=='__main__':unittest.main()
