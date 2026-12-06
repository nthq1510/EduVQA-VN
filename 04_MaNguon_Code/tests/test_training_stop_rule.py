"""Dùng T5 nhỏ và chuỗi điểm Validation định sẵn để kiểm dừng sớm, chọn checkpoint và tác dụng của seed."""
from contextlib import ExitStack, nullcontext
from pathlib import Path
from types import SimpleNamespace
import hashlib
import json
import sys
import tempfile
import unittest
from unittest.mock import patch
import torch
from PIL import Image

PACKAGE=Path(__file__).resolve().parents[1]/'teacher_aligned'
sys.path.insert(0,str(PACKAGE))
VAL_N=2


class TrainingStopRule(unittest.TestCase):
    """Kiểm tra dừng sớm, chọn điểm lưu và dọn các bản khôi phục trong vòng huấn luyện."""
    @classmethod
    def setUpClass(cls):
        """Lưu cấu hình luồng hiện tại rồi dùng một luồng PyTorch cho các ca thử."""
        cls.previous_threads=torch.get_num_threads();torch.set_num_threads(1)

    @classmethod
    def tearDownClass(cls):
        """Đặt lại số luồng PyTorch như trước khi chạy nhóm."""
        torch.set_num_threads(cls.previous_threads)

    def data(self,root):
        """Tạo ảnh và dữ liệu mẫu với năm câu huấn luyện cùng các câu xác thực."""
        rows=[]
        for i in range(5+VAL_N):
            p=root/f'image-{i}.png';Image.new('RGB',(8,8),(i*31,20,50)).save(p)
            rows.append({'id':f's{i}','dataset':'scienceqa','language':'en',
                'split':'train' if i<5 else 'validation','question':f'Question {i}?',
                'choices':['two','three'],'answer':'A','explanation':'There are two.',
                'source_group_id':f'g{i}','image_path':str(p),'image_sha256':hashlib.sha256(p.read_bytes()).hexdigest()})
        p=root/'data.json';p.write_text(json.dumps(rows));return p

    def execute(self,data,output,losses,scores,extra=(),stop_at_step=None):
        """Chạy thử với dãy điểm và giá trị hàm mất mát định trước rồi trả bản tổng kết và lịch sử."""
        import train
        import checkpointing
        real_save=checkpointing.save_checkpoint
        def save(*args,**kwargs):
            """Lưu điểm khôi phục trước khi mô phỏng ngắt kết nối ở bước được chọn."""
            path=real_save(*args,**kwargs)
            if stop_at_step is not None and args[5]['optimizer_steps']==stop_at_step:
                raise KeyboardInterrupt('synthetic disconnect after committed update')
            return path
        from model import attach_lora,t5_loss
        from transformers import T5Config,T5ForConditionalGeneration
        class Tokenizer:
            """Bộ mã hóa giả ánh xạ văn bản sang ba mã xác định."""
            pad_token_id=0;eos_token_id=1
            def __call__(self,text,return_tensors=None,**kwargs):
                """Trả về các mã dưới dạng danh sách hoặc tensor tùy cách gọi."""
                values=[2+sum(map(ord,text))%20,3,1]
                return SimpleNamespace(input_ids=torch.tensor([values]) if return_tensors else values)
        eval_calls=[0];generation_calls=[0]
        class TinyVisual(torch.nn.Module):
            """Mô hình T5 nhỏ cho phép điều khiển hàm mất mát xác thực theo vòng học."""
            def __init__(self):
                """Dựng mô hình và bộ điều hợp thu nhỏ cùng thông tin trọng số cố định."""
                super().__init__()
                base=T5ForConditionalGeneration(T5Config(vocab_size=32,d_model=8,d_ff=16,
                    num_layers=1,num_decoder_layers=1,num_heads=2,
                    decoder_start_token_id=0,pad_token_id=0,eos_token_id=1))
                self.t5=attach_lora(base,rank=2,quantized=False)
                self.t5.config._commit_hash='a'*40
                self.compute_dtype=torch.float32
                self.backbone=SimpleNamespace(t5_tokenizer=Tokenizer(),weights_manifest={'fixture':'fixed-base'})
            def processor(self,image):
                """Trả tensor ảnh ba kênh toàn số 0 cho mọi ảnh thử."""
                return torch.zeros(3,8,8)
            def forward(self,images,input_ids,attention_mask,labels):
                """Tính hàm mất mát khi học và cấp giá trị đã định cho từng vòng xác thực."""
                loss=t5_loss(self.t5,torch.zeros(input_ids.shape[0],2,8),input_ids,attention_mask,labels)
                if self.training:return loss
                epoch=eval_calls[0]//VAL_N;eval_calls[0]+=1
                return loss*0+losses[epoch]
        def validation(model,rows,*args):
            """Trả dự đoán mẫu cùng điểm trong dãy đã định cho lần xác thực hiện tại."""
            k=generation_calls[0];generation_calls[0]+=1
            return ([{'id':r['id'],'parsed_answer':'two','error':None} for r in rows],
                    {'score':scores[k],'failed_n':0,'runtime_failed_n':0,'n':len(rows),'token_f1':.5,'metric':'synthetic_only'})
        argv=['train.py','--data',str(data),'--output',str(output),'--rank','2','--lr','.01',
              '--accumulation','2','--save-every-steps','1','--max-input','128','--max-target','128',*extra]
        with ExitStack() as stack:
            stack.enter_context(patch.object(sys,'argv',argv))
            stack.enter_context(patch.object(train,'load_model',side_effect=lambda **k:TinyVisual()))
            stack.enter_context(patch.object(train,'environment',return_value={'fixture':'CPU only'}))
            stack.enter_context(patch.object(train,'move',side_effect=lambda b:b))
            stack.enter_context(patch.object(train,'generated_validation',side_effect=validation))
            stack.enter_context(patch.object(train,'save_checkpoint',side_effect=save))
            stack.enter_context(patch('transformers.AutoTokenizer.from_pretrained',return_value=Tokenizer()))
            stack.enter_context(patch.object(train.torch,'autocast',side_effect=lambda *a,**k:nullcontext()))
            stack.enter_context(patch.object(train.torch.cuda,'reset_peak_memory_stats',return_value=None))
            stack.enter_context(patch.object(train.torch.cuda,'max_memory_allocated',return_value=0))
            train.main()
        complete=json.loads((output/'complete.json').read_text())
        history=json.loads((output/'history.json').read_text())
        return complete,history

    def test_patience_stops_after_consecutive_epochs_without_lower_loss(self):
        """Sau hai vòng liên tiếp không giảm hàm mất mát xác thực, huấn luyện phải dừng theo cấu hình đã ghi."""
        with tempfile.TemporaryDirectory() as td:
            root=Path(td)
            complete,history=self.execute(self.data(root),root/'run',
                losses=[3.,2.,2.,2.5,1.,1.],scores=[0,.1,.2,.9,.9,.9,.9],
                extra=['--epochs','6','--early-stop-patience','2','--checkpoint-rule','validation_loss'])
            # Loss bằng nhau không tính là cải thiện nên phải dừng khi đủ số epoch chờ.
            self.assertEqual([r['epochs_since_validation_loss_improved'] for r in history],[0,0,1,2])
            self.assertEqual((complete['epochs_run'],complete['stopped_early'],complete['max_epochs']),(4,True,6))
            self.assertEqual(complete['selected_epoch'],2)       # Chọn loss nhỏ nhất dù epoch khác có điểm sinh cao hơn.
            self.assertEqual(complete['checkpoint_rule'],'validation_loss')
            selection=json.loads((root/'run/best/selection.json').read_text())
            self.assertEqual(selection['epoch'],2)
            run=json.loads((root/'run/run.json').read_text())
            self.assertEqual(run['stopping_rule'],{'max_epochs':6,'early_stop_patience':2,'monitor':'validation_token_loss'})

    def test_score_rule_is_unchanged_and_stopping_still_watches_loss(self):
        """Điểm đáp án phải quyết định vòng được chọn và hàm mất mát vẫn quyết định thời điểm dừng."""
        with tempfile.TemporaryDirectory() as td:
            root=Path(td)
            complete,history=self.execute(self.data(root),root/'run',
                losses=[3.,2.,2.5,2.6,1.],scores=[0,.1,.2,.9,.3,.3],
                extra=['--epochs','5','--early-stop-patience','2'])
            self.assertEqual(complete['checkpoint_rule'],'score')
            self.assertEqual(complete['selected_epoch'],3)       # Chọn điểm sinh cao nhất.
            self.assertEqual((complete['epochs_run'],complete['stopped_early']),(4,True))

    def test_defaults_run_every_epoch_with_seed_42(self):
        """Thiết lập mặc định phải học đủ số vòng với hạt giống 42 và không theo dõi chỉ số dừng sớm."""
        with tempfile.TemporaryDirectory() as td:
            root=Path(td)
            complete,history=self.execute(self.data(root),root/'run',
                losses=[1.,2.,3.],scores=[0,.5,.4,.3],extra=['--epochs','3'])
            self.assertEqual((complete['epochs_run'],complete['stopped_early'],complete['seed']),(3,False,42))
            self.assertEqual(complete['selected_epoch'],1)
            run=json.loads((root/'run/run.json').read_text())
            self.assertEqual(run['recovery_contract']['run']['seed'],42)
            self.assertIsNone(run['stopping_rule']['monitor'])

    def test_seed_changes_the_trained_adapter(self):
        """Hai hạt giống 42 và 43 phải cho ít nhất một tensor trọng số bộ điều hợp khác nhau sau huấn luyện."""
        from safetensors.torch import load_file
        with tempfile.TemporaryDirectory() as td:
            root=Path(td);data=self.data(root);weights={}
            for seed in ['42','43']:
                complete,_=self.execute(data,root/seed,losses=[2.,1.],scores=[0,.1,.2],
                                        extra=['--epochs','2','--seed',seed])
                self.assertEqual(complete['seed'],int(seed))
                weights[seed]=load_file(str(root/seed/'best/adapter_model.safetensors'))
            self.assertTrue(any(not torch.equal(weights['42'][k],weights['43'][k]) for k in weights['42']))

    def test_keep_recovery_prunes_but_keeps_epoch_ends_selected_and_newest(self):
        """Dọn bản khôi phục phải giữ các điểm cuối vòng, điểm được chọn và điểm mới nhất, đồng thời ghi sự kiện dọn."""
        with tempfile.TemporaryDirectory() as td:
            root=Path(td);out=root/'run'
            complete,history=self.execute(self.data(root),out,losses=[3.,1.,2.],scores=[0,.1,.9,.2],
                                          extra=['--epochs','3','--keep-recovery','2'])
            left=sorted(p.name for p in (out/'recovery').iterdir())
            self.assertTrue(all(n.startswith('checkpoint-') for n in left))   # Kiểm các thư mục phục hồi đã được dọn trọn vẹn.
            epoch_ends={json.loads((out/f'epochs/epoch-00{k}.json').read_text())['checkpoint'] for k in (1,2,3)}
            run=json.loads((out/'run.json').read_text())
            import checkpointing
            best=checkpointing.latest_checkpoint(out,run['recovery_contract'])['state']['progress']['best_checkpoint']
            self.assertTrue(epoch_ends<=set(left) and best in left)
            self.assertTrue(set(left)<=epoch_ends|{best}|set(left[-2:]))
            self.assertEqual(complete['selected_epoch'],2)
            for k in (1,2,3):
                predictions=json.loads((out/f'epochs/epoch-00{k}.validation_predictions.json').read_text())
                self.assertEqual(len(predictions),VAL_N)
            events=[json.loads(l) for l in (out/'events.jsonl').read_text().splitlines()]
            self.assertTrue(any(e['event']=='recovery_pruned' for e in events))

    def test_pruned_run_resumes_to_the_same_adapter(self):
        """Tiếp tục sau khi dọn điểm lưu phải cho cùng bộ điều hợp và lịch sử bước tối ưu như chạy liên tục."""
        from safetensors.torch import load_file
        with tempfile.TemporaryDirectory() as td:
            root=Path(td);data=self.data(root)
            args=dict(losses=[2.]*3,scores=[0,.5,.5,.5],extra=['--epochs','3','--keep-recovery','2'])
            self.execute(data,root/'full',**args)
            with self.assertRaises(KeyboardInterrupt):self.execute(data,root/'stop',stop_at_step=5,**args)
            self.assertFalse((root/'stop/complete.json').exists())
            self.execute(data,root/'stop',**{**args,'extra':args['extra']+['--resume']})
            a=load_file(str(root/'full/best/adapter_model.safetensors'))
            b=load_file(str(root/'stop/best/adapter_model.safetensors'))
            self.assertTrue(all(torch.equal(a[k],b[k]) for k in a))
            ha=json.loads((root/'full/history.json').read_text());hb=json.loads((root/'stop/history.json').read_text())
            self.assertEqual([r['optimizer_steps'] for r in ha],[r['optimizer_steps'] for r in hb])

    def test_negative_patience_or_seed_is_rejected(self):
        """Giá trị âm cho số vòng chờ hoặc hạt giống phải bị lệnh huấn luyện từ chối."""
        with tempfile.TemporaryDirectory() as td:
            root=Path(td);data=self.data(root)
            for bad in (['--early-stop-patience','-1'],['--seed','-1'],['--keep-recovery','1']):
                with self.assertRaises(SystemExit):
                    self.execute(data,root/('bad'+bad[0]),losses=[1.],scores=[0,.1],extra=['--epochs','1',*bad])


if __name__=='__main__':unittest.main()
