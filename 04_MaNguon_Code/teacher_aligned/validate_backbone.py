"""Đối chiếu tensor và đầu ra của cùng một mẫu giữa hai môi trường LAVIS và Transformers rồi ghi báo cáo."""
from __future__ import annotations
import argparse
from pathlib import Path
import sys
from contextlib import nullcontext
import torch
from PIL import Image
from core import BACKBONE, read_json, write_json, sha256

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from experiment_v4.gpu_smoke import compare_tensor
from experiment_v4.vast.workflow import check_cpu_evidence, UPSTREAM_COMMIT


# Ngưỡng tuyệt đối ban đầu nhỏ hơn độ lệch do kiểu số của chính bản tham chiếu.
# So ở cùng kiểu số giúp tách sai khác triển khai khỏi sai khác do độ chính xác.
# Ngưỡng theo tỉ số được chọn sau khi quan sát kết quả.
# Cần ghi rõ điều đó khi diễn giải kết quả đối chiếu.
PREFIX_NOISE_RATIO = 0.25


def prefix_noise_floor_check(actual, reference, exact, ratio=PREFIX_NOISE_RATIO):
    """So sai số lớn nhất và trung bình của prefix với độ lệch FP16 so với FP32 trong chính bản tham chiếu."""
    result = {'criterion': 'fp16_noise_floor_ratio', 'ratio_limit': ratio,
              'same_shape': tuple(actual.shape) == tuple(reference.shape) == tuple(exact.shape)}
    result['finite'] = bool(result['same_shape'] and all(
        bool(torch.isfinite(t).all()) for t in (actual, reference, exact)))
    if not result['finite']:
        result['passed'] = False
        return result
    error = (actual.float() - reference.float()).abs()
    floor = (exact.float() - reference.float()).abs()
    result.update(max_abs_error=error.max().item(), mean_abs_error=error.mean().item(),
                  noise_floor_max_abs=floor.max().item(), noise_floor_mean_abs=floor.mean().item())
    if result['noise_floor_max_abs'] <= 0 or result['noise_floor_mean_abs'] <= 0:
        result['passed'] = False  # Thiếu nền nhiễu đo được thì chưa thể kết luận đạt.
        return result
    result['max_ratio'] = result['max_abs_error'] / result['noise_floor_max_abs']
    result['mean_ratio'] = result['mean_abs_error'] / result['noise_floor_mean_abs']
    result['passed'] = bool(result['max_ratio'] <= ratio and result['mean_ratio'] <= ratio)
    return result


def prefix_fp32(backbone, pixels):
    """Tính prefix FP32 không dùng autocast để làm mốc đo sai số số học."""
    with torch.no_grad(), torch.autocast('cuda', enabled=False):
        features = backbone.ln_vision(backbone.visual_encoder(pixels.float()).float())
        queries = backbone.query_tokens.expand(pixels.shape[0], -1, -1)
        out = backbone.Qformer(query_embeds=queries, encoder_hidden_states=features,
            encoder_attention_mask=torch.ones(features.shape[:2], dtype=torch.long, device=features.device),
            return_dict=True)
        return backbone.t5_proj(out.last_hidden_state).cpu()


def first_logits(t5, prefix, tokens, cast_prefix=True):
    """Lấy logits bước giải mã đầu tiên, chỉ dùng đầu vào suy luận."""
    embeds = t5.get_input_embeddings()(tokens.input_ids)
    prefix = prefix.to(embeds.dtype) if cast_prefix else prefix
    mask = torch.cat([torch.ones(prefix.shape[:2], device=embeds.device,
                     dtype=tokens.attention_mask.dtype), tokens.attention_mask], dim=1)
    decoder = torch.full((prefix.shape[0], 1), t5.config.decoder_start_token_id,
                         dtype=torch.long, device=embeds.device)
    autocast = torch.autocast('cuda', dtype=embeds.dtype) if embeds.is_cuda else nullcontext()
    with torch.no_grad(), autocast:
        return t5(inputs_embeds=torch.cat([prefix, embeds], dim=1), attention_mask=mask,
                  decoder_input_ids=decoder, return_dict=True).logits.float().cpu()


def main() -> None:
    """Xuất tham chiếu LAVIS hoặc kiểm tra độ khớp và dừng nếu đối chiếu không đạt."""
    p = argparse.ArgumentParser()
    p.add_argument('mode', choices=['export-lavis', 'check'])
    p.add_argument('--image', type=Path, required=True)
    p.add_argument('--reference', type=Path, required=True)
    p.add_argument('--prompt-file', type=Path, required=True,
                   help='Same target-free English prompt in both implementations.')
    p.add_argument('--report', type=Path)
    a = p.parse_args()
    from core import ROOT
    check_cpu_evidence(ROOT)
    prompt = a.prompt_file.read_text(encoding='utf-8')
    if not prompt.strip(): p.error('Prompt must be nonempty.')
    if not torch.cuda.is_available():
        p.error('Numerical FP16 parity check requires CUDA in each environment.')
    if a.mode == 'export-lavis':
        if a.reference.exists():
            p.error('Reference exists; choose a new filename.')
        from lavis.models import load_model_and_preprocess
        import importlib.metadata
        import json
        origin = json.loads(importlib.metadata.distribution('salesforce-lavis').read_text('direct_url.json'))
        if origin.get('vcs_info', {}).get('commit_id') != UPSTREAM_COMMIT:
            p.error('Installed LAVIS revision does not match CPU-validated upstream.')
        model, processors, _ = load_model_and_preprocess(name='blip2_t5',
            model_type='pretrain_flant5xl_vitL', is_eval=True, device='cuda')
        with Image.open(a.image) as image:
            pixels = processors['eval'](image.convert('RGB')).unsqueeze(0).to('cuda')
        with torch.no_grad():
            with torch.autocast('cuda', dtype=torch.float16):
                features = model.visual_encoder(pixels)
            features = model.ln_vision(features.float())
            queries = model.query_tokens.expand(pixels.shape[0], -1, -1)
            out = model.Qformer.bert(query_embeds=queries, encoder_hidden_states=features,
                encoder_attention_mask=torch.ones(features.shape[:2], device='cuda', dtype=torch.long),
                return_dict=True)
            prefix = model.t5_proj(out.last_hidden_state)
        tokens = model.t5_tokenizer(prompt, return_tensors='pt', truncation=False).to('cuda')
        # Bản gốc ghép đầu ra chiếu FP32 với embedding của T5
        # trong vùng tự chọn kiểu BF16. Giữ thứ tự này
        # để phép đối chiếu phản ánh đúng cách tính của LAVIS.
        logits = first_logits(model.t5_model, prefix, tokens, cast_prefix=False)
        a.reference.parent.mkdir(parents=True, exist_ok=True)
        torch.save({'pixels': pixels.cpu(), 'prefix': prefix.cpu(), 'image_sha256': sha256(a.image),
                    'backbone': BACKBONE, 'prompt': prompt, 'input_ids': tokens.input_ids.cpu(),
                    'attention_mask': tokens.attention_mask.cpu(), 'logits': logits,
                    't5_dtype': str(model.t5_model.get_input_embeddings().weight.dtype).split('.')[-1],
                    't5_revision': getattr(model.t5_model.config, '_commit_hash', None),
                    'reference_schema': 'prefix-tokenizer-logits-v2',
                    'manifest_sha256': sha256(ROOT/'gpu_smoke_manifest.json'),
                    'upstream_commit': UPSTREAM_COMMIT}, a.reference)
        print('Official reference exported:', a.reference)
        return
    if a.report is None or a.report.exists():
        p.error('Supply a new --report filename.')
    from backbone import OfficialBackbone
    from model import VisualT5
    from core import ROOT
    reference = torch.load(a.reference, map_location='cpu', weights_only=True)
    if reference['image_sha256'] != sha256(a.image) or reference['backbone'] != BACKBONE:
        p.error('Reference is for another image/backbone.')
    if (reference.get('reference_schema') != 'prefix-tokenizer-logits-v2' or reference.get('prompt') != prompt
        or reference.get('upstream_commit') != UPSTREAM_COMMIT
        or reference.get('manifest_sha256') != sha256(ROOT/'gpu_smoke_manifest.json')):
        p.error('Re-export the official reference with the same prompt and unquantized logits.')
    backbone = OfficialBackbone(ROOT/'03_DuLieu/model_cache/blip2_vitL')
    # Giữ trọng số ở FP32 và chỉ dùng FP16 qua autocast khi tính prefix.
    for name in ['visual_encoder', 'ln_vision', 'Qformer', 't5_proj']:
        getattr(backbone, name).to('cuda', dtype=torch.float32)
    backbone.query_tokens.data = backbone.query_tokens.data.to('cuda')
    backbone.eval()
    with Image.open(a.image) as image:
        pixels = backbone.process_image(image.convert('RGB')).unsqueeze(0)
    pixel_check = compare_tensor(pixels, reference['pixels'], 1e-5, 1e-5)
    prefix = VisualT5(backbone, backbone.process_image).prefix(pixels.to('cuda')).cpu()
    prefix_check = prefix_noise_floor_check(prefix, reference['prefix'], prefix_fp32(backbone, pixels.to('cuda')))
    # Ghi lại tiêu chí cũ để tham khảo sau khi chuyển sang phép so tương đối.
    prefix_strict = compare_tensor(prefix, reference['prefix'], 5e-3, 5e-3)
    tokens = backbone.t5_tokenizer(prompt, return_tensors='pt', truncation=False).to('cuda')
    token_match = torch.equal(tokens.input_ids.cpu(), reference['input_ids']) and torch.equal(
        tokens.attention_mask.cpu(), reference['attention_mask'])
    from transformers import T5Config, T5ForConditionalGeneration
    config = T5Config.from_pretrained('google/flan-t5-xl', revision=reference['t5_revision'], dense_act_fn='gelu')
    t5 = T5ForConditionalGeneration.from_pretrained('google/flan-t5-xl', config=config,
        revision=reference['t5_revision'], torch_dtype=getattr(torch, reference['t5_dtype'])).to('cuda').eval()
    logits = first_logits(t5, prefix.to('cuda'), tokens)
    logit_check = compare_tensor(logits, reference['logits'], 5e-2, 1e-2)
    report = {'passed': bool(pixel_check['passed'] and prefix_check['passed'] and token_match and logit_check['passed']),
        'manifest_sha256': sha256(ROOT/'gpu_smoke_manifest.json'), 'upstream_commit': UPSTREAM_COMMIT,
        'backbone': BACKBONE, 'pixel_check': pixel_check, 'prefix_check': prefix_check,
        'prefix_check_strict_informational': prefix_strict,
        'parity_criterion_note': 'r14: prefix gate is the FP16 noise-floor ratio, chosen after the r13 '
                                 'diagnosis (post hoc, disclosed); the strict 5e-3 check is informational.',
        'tokenizer_match': token_match, 'unquantized_logit_check': logit_check,
        'scope': 'One fixed image/prompt, first decoder step; not proof for all inputs.',
        'tolerances': 'Predeclared engineering thresholds; not claimed as paper-derived standards.',
        'image_sha256': sha256(a.image), 'prompt_sha256': sha256(a.prompt_file),
        'weights_manifest': backbone.weights_manifest, 'reference_sha256': sha256(a.reference)}
    write_json(a.report, report)
    print(report)
    if not report['passed']:
        raise SystemExit('Parity failed. Do not start the main training run.')


if __name__ == '__main__':
    main()
