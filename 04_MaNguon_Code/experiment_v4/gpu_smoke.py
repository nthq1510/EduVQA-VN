"""Chạy một số bước học giới hạn trên CUDA để kiểm tra gradient, bộ nhớ và đường lưu mô hình."""
from __future__ import annotations
import argparse
import gc
import math
from pathlib import Path
import random
import sys
import time
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'teacher_aligned'))
from core import ROOT, read_json, write_json, sha256, audit_rows, reviewed
from recovery import translation_review_valid, training_row, encode_training_row


def validate_rows(rows):
    """Kiểm tra các mẫu chạy thử thuộc Train hoặc Validation và đáp ứng yêu cầu về bản dịch."""
    if not rows or any(r.get('split') not in {'train','validation'} for r in rows):
        raise ValueError('Smoke inputs require Train/Validation only; never Test.')
    if {r['split'] for r in rows}!={'train','validation'}:
        raise ValueError('Both Train and Validation are required.')
    if len({r['dataset'] for r in rows})!=1 or rows[0]['dataset'] not in {'eduvqa','scienceqa'}:
        raise ValueError('Run one declared dataset per smoke stage.')
    audit_rows(rows)
    for r in rows:
        if r['dataset']=='eduvqa' and (r.get('language')!='en' or not reviewed(r)
            or not translation_review_valid(r) or r.get('metadata_reapproval_pending')):
            raise ValueError('EduVQA requires real content/translation approvals and cleared metadata.')


def compare_tensor(actual, expected, atol, rtol):
    """So hai tensor theo kích thước, tính hữu hạn và sai số cho phép rồi trả về kết quả từng phép kiểm."""
    import torch
    same_shape=tuple(actual.shape)==tuple(expected.shape)
    finite=bool(torch.isfinite(actual).all() and torch.isfinite(expected).all())
    return {'passed':bool(same_shape and finite and torch.allclose(actual,expected,atol=atol,rtol=rtol)),
            'same_shape':same_shape,'finite':finite,
            'max_absolute_error':float((actual.float()-expected.float()).abs().max()) if same_shape and finite else None,
            'atol':atol,'rtol':rtol}


def verify_bundle(path):
    """Đối chiếu mã băm của từng tệp với danh mục và dừng nếu tệp thiếu hoặc đã thay đổi."""
    manifest=read_json(path)
    for name,expected in manifest['files'].items():
        file=(ROOT/name).resolve()
        if not file.is_relative_to(ROOT.resolve()) or not file.is_file() or sha256(file)!=expected:
            raise ValueError('Bundle content changed or missing: '+name)
    return manifest


def main():
    """Chạy thử một số bước học trên GPU và ghi kết quả kiểm tra gradient, bộ nhớ và việc lưu mô hình."""
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--data',type=Path,required=True);p.add_argument('--output',type=Path,required=True)
    p.add_argument('--manifest',type=Path,default=ROOT/'gpu_smoke_manifest.json')
    p.add_argument('--adapter-init',type=Path);p.add_argument('--steps',type=int,default=2)
    p.add_argument('--accumulation',type=int,default=2);p.add_argument('--max-input',type=int,default=384)
    p.add_argument('--max-target',type=int,default=512);p.add_argument('--generation-tokens',type=int,default=64)
    p.add_argument('--preflight-only',action='store_true');p.add_argument('--local-only',action='store_true')
    a=p.parse_args()
    if min(a.steps,a.accumulation,a.max_input,a.max_target,a.generation_tokens)<1 or a.steps>4:
        p.error('Smoke test permits 1–4 optimizer steps; all limits must be positive.')
    if a.output.exists():p.error('Choose a new output directory; never overwrite runs.')
    manifest=verify_bundle(a.manifest)
    data_key=a.data.resolve().relative_to(ROOT.resolve()).as_posix()
    if data_key not in manifest['datasets']:p.error('Data must be an explicitly packaged smoke subset.')
    rows=read_json(a.data);validate_rows(rows)
    rows=[training_row(r) for r in rows]
    from transformers import AutoTokenizer, BlipImageProcessor
    from PIL import Image
    import torch
    tok=AutoTokenizer.from_pretrained('google/flan-t5-xl',local_files_only=a.local_only)
    processor=BlipImageProcessor(size={'height':224,'width':224},
        image_mean=[.48145466,.4578275,.40821073],image_std=[.26862954,.26130258,.27577711])
    limits=[]
    for r in rows:
        file=ROOT/r['image_path']
        if not file.is_file() or sha256(file)!=r['image_sha256']:raise ValueError('Image changed: '+r['id'])
        with Image.open(file) as image:
            pixels=processor(images=image.convert('RGB'),return_tensors='pt').pixel_values
        if tuple(pixels.shape)!=(1,3,224,224) or not torch.isfinite(pixels).all():
            raise ValueError('Invalid processed image: '+r['id'])
        inputs,labels=encode_training_row(r,tok,a.max_input,a.max_target)
        limits.append((len(inputs.input_ids),len(labels)))
    a.output.mkdir(parents=True)
    report={'status':'cpu_preflight_passed','dataset':rows[0]['dataset'],'data_sha256':sha256(a.data),
        'manifest_sha256':sha256(a.manifest),'train_ids':[r['id'] for r in rows if r['split']=='train'],
        'validation_ids':[r['id'] for r in rows if r['split']=='validation'],
        'token_lengths':{'max_input':max(x for x,y in limits),'max_target':max(y for x,y in limits)},
        'image_tensor_rows_checked':len(rows),'image_text_readability_certified':False,
        'gpu_run':False,'benchmark':False,'test_accessed':False,'main_training_authorized_by_this_report':False}
    write_json(a.output/'report.json',report)
    if a.preflight_only:print(report);return
    from experiment_v4.vast.workflow import check_cpu_evidence, check_parity
    check_cpu_evidence(ROOT)
    check_parity(ROOT)
    from model import load_model,environment
    if not torch.cuda.is_available():raise RuntimeError('CUDA unavailable; no CPU/MPS QLoRA fallback.')
    if not torch.cuda.is_bf16_supported():raise RuntimeError('This prepared smoke profile requires BF16 support.')
    random.seed(42);torch.manual_seed(42);torch.cuda.manual_seed_all(42)
    from train import VqaDataset,collate,move
    from peft import get_peft_model_state_dict
    report.update(status='gpu_started',gpu_run=True,environment=environment())
    write_json(a.output/'report.json',report)
    start=time.perf_counter();model=load_model(train=True,adapter=str(a.adapter_init) if a.adapter_init else None)
    parameters={n:v for n,v in model.named_parameters() if v.requires_grad}
    if not parameters or any('lora_' not in n for n in parameters):raise RuntimeError('Only LoRA may be trainable.')
    initial={n:v.detach().cpu().clone() for n,v in parameters.items()}
    report.update(seed=42,arguments={k:str(v) if isinstance(v,Path) else v for k,v in vars(a).items()},
        weights_manifest=model.backbone.weights_manifest,
        gradient_checkpointing=bool(model.t5.is_gradient_checkpointing),
        base_t5_revision=getattr(model.t5.config,'_commit_hash',None),
        initial_adapter_sha256=sha256(a.adapter_init/'adapter_model.safetensors') if a.adapter_init else None,
        trainable_parameters=list(parameters),trainable_parameter_count=sum(v.numel() for v in parameters.values()))
    write_json(a.output/'report.json',report)
    frozen_names=['visual_encoder','ln_vision','Qformer','t5_proj']
    if any(v.requires_grad for n in frozen_names for v in getattr(model.backbone,n).parameters()):
        raise RuntimeError('Visual/Q-Former/projection parameters must be frozen.')
    if model.backbone.query_tokens.requires_grad:raise RuntimeError('Query tokens must be frozen.')
    train_rows=[r for r in rows if r['split']=='train'];val=[r for r in rows if r['split']=='validation']
    train_data=VqaDataset(train_rows,model,a.max_input,a.max_target)
    val_data=VqaDataset(val,model,a.max_input,a.max_target)
    optimizer=torch.optim.AdamW(list(parameters.values()),lr=1e-4)
    torch.cuda.reset_peak_memory_stats();losses=[];gradient_checks=[]
    for step in range(a.steps):
        model.train();optimizer.zero_grad(set_to_none=True)
        for micro in range(a.accumulation):
            item=train_data[(step*a.accumulation+micro)%len(train_data)]
            batch=move(collate([item],tok.pad_token_id))
            with torch.autocast('cuda',dtype=model.compute_dtype):loss=model(**batch)
            if not torch.isfinite(loss):raise RuntimeError('Nonfinite train loss.')
            (loss/a.accumulation).backward();losses.append(float(loss))
        grads=[v.grad for v in parameters.values() if v.grad is not None]
        if not grads or not all(torch.isfinite(g).all() for g in grads) or not any(torch.count_nonzero(g) for g in grads):
            raise RuntimeError('Adapters need finite, nonzero gradients.')
        if any(v.grad is not None for n in frozen_names for v in getattr(model.backbone,n).parameters()):
            raise RuntimeError('Frozen branch received a gradient.')
        gradient_checks.append(True);torch.nn.utils.clip_grad_norm_(list(parameters.values()),1.)
        optimizer.step()
    changed=any(not torch.equal(initial[n],v.detach().cpu()) for n,v in parameters.items())
    if not changed:raise RuntimeError('No adapter parameter changed after optimization.')
    model.eval()
    batch=move(collate([val_data[0]],tok.pad_token_id))
    with torch.no_grad(),torch.autocast('cuda',dtype=model.compute_dtype):
        validation_loss=float(model(**batch))
        tokens=model.generate(batch['images'],batch['input_ids'],batch['attention_mask'],max_new_tokens=a.generation_tokens)
    if not math.isfinite(validation_loss) or not tokens.numel():raise RuntimeError('Invalid validation forward/generation.')
    raw=tok.decode(tokens[0],skip_special_tokens=True)
    expected={n:v.detach().cpu().clone() for n,v in get_peft_model_state_dict(model.t5).items()}
    checkpoint=a.output/'adapter';model.t5.save_pretrained(checkpoint)
    peak=torch.cuda.max_memory_allocated()/2**30
    del batch,model,optimizer,parameters,train_data,val_data,item,grads,loss,initial
    gc.collect();torch.cuda.empty_cache()
    reloaded=load_model(train=False,adapter=str(checkpoint))
    actual=get_peft_model_state_dict(reloaded.t5)
    if set(actual)!=set(expected) or any(not torch.equal(actual[n].detach().cpu(),expected[n]) for n in actual):
        raise RuntimeError('Reloaded adapter weights differ.')
    reload_data=VqaDataset(val,reloaded,a.max_input,a.max_target)
    batch=move(collate([reload_data[0]],tok.pad_token_id))
    with torch.no_grad(),torch.autocast('cuda',dtype=reloaded.compute_dtype):
        reload_loss=float(reloaded(**batch))
        reload_tokens=reloaded.generate(batch['images'],batch['input_ids'],batch['attention_mask'],max_new_tokens=a.generation_tokens)
    loss_match=math.isclose(validation_loss,reload_loss,rel_tol=5e-3,abs_tol=5e-3)
    tokens_match=torch.equal(tokens.cpu(),reload_tokens.cpu())
    if not loss_match or not tokens_match:raise RuntimeError('Reloaded loss/generation differs; inspect before proceeding.')
    report.update(status='gpu_smoke_passed',train_losses=losses,optimizer_steps=a.steps,
        finite_nonzero_adapter_gradients=all(gradient_checks),adapter_parameters_changed=changed,
        frozen_branch_gradients_absent=True,validation_loss=validation_loss,reload_loss=reload_loss,
        adapter_reload_exact=True,reload_generation_match=tokens_match,
        generated_validation_sample={'id':val[0]['id'],'raw_output':raw,'nonempty_text':bool(raw.strip()),
          'may_be_truncated':int(tokens[0,-1])!=tok.eos_token_id,'max_new_tokens':a.generation_tokens},
        peak_allocated_vram_gib=max(peak,torch.cuda.max_memory_allocated()/2**30),elapsed_seconds=time.perf_counter()-start)
    if not raw.strip():raise RuntimeError('Empty decoded output; inspect smoke artifacts.')
    write_json(a.output/'report.json',report)
    print(report)

if __name__=='__main__':main()
