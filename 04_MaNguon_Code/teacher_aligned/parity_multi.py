"""Lấy mẫu Validation cố định và đối chiếu đầu ra từng mẫu giữa LAVIS với bản chuyển sang Transformers."""
from __future__ import annotations
import argparse
import random
from pathlib import Path

GREEDY_TOKENS = 16
SCHEMA = 'parity-multi-v1'


def select_samples(rows, n, seed=42):
    """Chọn mẫu có câu hỏi tiếng Anh, cân bằng giữa các bộ dữ liệu và giữ seed cố định."""
    if any(r.get('split') == 'test' for r in rows):
        raise ValueError('Parity samples must never include Test rows.')
    pool = {}
    for r in rows:
        if r.get('split') == 'validation' and str(r.get('question', '')).strip() and r.get('image_path'):
            pool.setdefault(r.get('dataset', 'unknown'), []).append(r)
    if not pool:
        raise ValueError('No usable Validation rows.')
    rng = random.Random(seed)
    names = sorted(pool)
    for name in names:
        pool[name].sort(key=lambda r: r['id'])
        rng.shuffle(pool[name])
    chosen, i = [], 0
    while len(chosen) < n and any(pool[k] for k in names):
        k = names[i % len(names)]
        if pool[k]:
            chosen.append(pool[k].pop())
        i += 1
    if len(chosen) < n:
        raise ValueError(f'Only {len(chosen)} usable rows for {n} requested.')
    return sorted(chosen, key=lambda r: r['id'])


def greedy_ids(t5, prefix, tokens, cast_prefix=True, new_tokens=GREEDY_TOKENS):
    """Sinh câu trả lời bằng cách chọn token có điểm cao nhất ở mỗi bước và trả về dãy mã token."""
    import torch
    from contextlib import nullcontext
    embeds = t5.get_input_embeddings()(tokens.input_ids)
    prefix = prefix.to(embeds.dtype) if cast_prefix else prefix
    mask = torch.cat([torch.ones(prefix.shape[:2], device=embeds.device,
                                 dtype=tokens.attention_mask.dtype), tokens.attention_mask], dim=1)
    autocast = torch.autocast('cuda', dtype=embeds.dtype) if embeds.is_cuda else nullcontext()
    with torch.no_grad(), autocast:
        out = t5.generate(inputs_embeds=torch.cat([prefix, embeds], dim=1), attention_mask=mask,
                          do_sample=False, num_beams=1, max_new_tokens=new_tokens)
    return out[0].tolist()


def main() -> None:
    """Tạo mẫu, xuất tham chiếu LAVIS hoặc đối chiếu hai mô hình, dừng nếu kết quả vượt ngưỡng sai lệch."""
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('mode', choices=['build-samples', 'export-lavis', 'check'])
    p.add_argument('--data', type=Path)
    p.add_argument('--n', type=int, default=80)
    p.add_argument('--seed', type=int, default=42)
    p.add_argument('--samples', type=Path, required=True)
    p.add_argument('--reference-dir', type=Path)
    p.add_argument('--report', type=Path)
    a = p.parse_args()
    from core import ROOT, BACKBONE, build_prompt, read_json, write_json, sha256, resolve_image_path
    if a.mode == 'build-samples':
        if a.samples.exists() or a.data is None:
            p.error('Supply --data and a new --samples filename.')
        if not 50 <= a.n <= 100:
            p.error('The supervisor asked for 50 to 100 samples.')
        rows = select_samples(read_json(a.data), a.n, a.seed)
        write_json(a.samples, {'schema': SCHEMA, 'seed': a.seed, 'greedy_tokens': GREEDY_TOKENS,
            'source_data_sha256': sha256(a.data),
            'samples': [{'id': r['id'], 'dataset': r.get('dataset'), 'image_path': r['image_path'],
                         'prompt': build_prompt(r)} for r in rows]})
        print('Wrote', len(rows), 'samples to', a.samples)
        return

    import torch
    from PIL import Image
    from validate_backbone import first_logits, prefix_fp32
    from experiment_v4.vast.workflow import check_cpu_evidence, UPSTREAM_COMMIT
    check_cpu_evidence(ROOT)
    if not torch.cuda.is_available():
        p.error('FP16 parity needs CUDA in each environment.')
    spec = read_json(a.samples)
    if spec.get('schema') != SCHEMA or not 50 <= len(spec['samples']) <= 100:
        p.error('Samples file must come from build-samples (50 to 100 samples).')
    if a.reference_dir is None:
        p.error('--reference-dir is required.')

    if a.mode == 'export-lavis':
        if a.reference_dir.exists():
            p.error('Reference directory exists; choose a new one.')
        import importlib.metadata
        import json
        from lavis.models import load_model_and_preprocess
        origin = json.loads(importlib.metadata.distribution('salesforce-lavis').read_text('direct_url.json'))
        if origin.get('vcs_info', {}).get('commit_id') != UPSTREAM_COMMIT:
            p.error('Installed LAVIS revision does not match the CPU-validated upstream.')
        model, processors, _ = load_model_and_preprocess(name='blip2_t5', model_type='pretrain_flant5xl_vitL',
                                                         is_eval=True, device='cuda')
        a.reference_dir.mkdir(parents=True)
        for i, s in enumerate(spec['samples']):
            path = resolve_image_path(s['image_path'], root=ROOT)
            with Image.open(path) as image:
                pixels = processors['eval'](image.convert('RGB')).unsqueeze(0).to('cuda')
            with torch.no_grad():
                with torch.autocast('cuda', dtype=torch.float16):
                    features = model.visual_encoder(pixels)
                features = model.ln_vision(features.float())
                queries = model.query_tokens.expand(1, -1, -1)
                out = model.Qformer.bert(query_embeds=queries, encoder_hidden_states=features,
                    encoder_attention_mask=torch.ones(features.shape[:2], device='cuda', dtype=torch.long),
                    return_dict=True)
                prefix = model.t5_proj(out.last_hidden_state)
            tokens = model.t5_tokenizer(s['prompt'], return_tensors='pt', truncation=False).to('cuda')
            torch.save({'id': s['id'], 'pixels': pixels.cpu(), 'prefix': prefix.cpu(),
                'logits': first_logits(model.t5_model, prefix, tokens, cast_prefix=False),
                'greedy': greedy_ids(model.t5_model, prefix, tokens, cast_prefix=False),
                'input_ids': tokens.input_ids.cpu(), 'attention_mask': tokens.attention_mask.cpu(),
                'image_sha256': sha256(path), 'prompt': s['prompt'], 'backbone': BACKBONE,
                't5_dtype': str(model.t5_model.get_input_embeddings().weight.dtype).split('.')[-1],
                't5_revision': getattr(model.t5_model.config, '_commit_hash', None),
                'upstream_commit': UPSTREAM_COMMIT, 'schema': SCHEMA},
                a.reference_dir / f'{i:03d}.pt')
        print('Exported', len(spec['samples']), 'references to', a.reference_dir)
        return

    if a.report is None or a.report.exists():
        p.error('Supply a new --report filename.')
    from backbone import OfficialBackbone
    from model import VisualT5
    from experiment_v4.gpu_smoke import compare_tensor
    from transformers import T5Config, T5ForConditionalGeneration
    import parity_stats as ps
    backbone = OfficialBackbone(ROOT / '03_DuLieu/model_cache/blip2_vitL')
    for name in ['visual_encoder', 'ln_vision', 'Qformer', 't5_proj']:
        getattr(backbone, name).to('cuda', dtype=torch.float32)
    backbone.query_tokens.data = backbone.query_tokens.data.to('cuda')
    backbone.eval()
    visual = VisualT5(backbone, backbone.process_image)
    first = torch.load(a.reference_dir / '000.pt', map_location='cpu', weights_only=False)
    config = T5Config.from_pretrained('google/flan-t5-xl', revision=first['t5_revision'], dense_act_fn='gelu')
    t5 = T5ForConditionalGeneration.from_pretrained('google/flan-t5-xl', config=config,
        revision=first['t5_revision'], torch_dtype=getattr(torch, first['t5_dtype'])).to('cuda').eval()
    records, problems = [], []
    for i, s in enumerate(spec['samples']):
        ref = torch.load(a.reference_dir / f'{i:03d}.pt', map_location='cpu', weights_only=False)
        path = resolve_image_path(s['image_path'], root=ROOT)
        if (ref['id'] != s['id'] or ref['image_sha256'] != sha256(path) or ref['prompt'] != s['prompt']
                or ref['upstream_commit'] != UPSTREAM_COMMIT or ref['schema'] != SCHEMA
                or ref['t5_revision'] != first['t5_revision']):
            problems.append(s['id'])
            continue
        with Image.open(path) as image:
            pixels = backbone.process_image(image.convert('RGB')).unsqueeze(0)
        prefix = visual.prefix(pixels.to('cuda')).cpu()
        tokens = backbone.t5_tokenizer(s['prompt'], return_tensors='pt', truncation=False).to('cuda')
        token_match = torch.equal(tokens.input_ids.cpu(), ref['input_ids']) and torch.equal(
            tokens.attention_mask.cpu(), ref['attention_mask'])
        logits = first_logits(t5, prefix.to('cuda'), tokens)
        record = ps.sample_record(s['id'], prefix, ref['prefix'], prefix_fp32(backbone, pixels.to('cuda')),
                                  logits, ref['logits'], greedy_ids(t5, prefix.to('cuda'), tokens), ref['greedy'])
        record['pixel_check_passed'] = compare_tensor(pixels, ref['pixels'], 1e-5, 1e-5)['passed']
        record['tokenizer_match'] = bool(token_match)
        record['dataset'] = s['dataset']
        records.append(record)
    summary = ps.summarize(records) if records else None
    report = {'schema': SCHEMA, 'upstream_commit': UPSTREAM_COMMIT, 'backbone': BACKBONE,
        'samples_sha256': sha256(a.samples), 'seed': spec['seed'], 'requested': len(spec['samples']),
        'reference_mismatches': problems, 'summary': summary,
        'verdict': ps.verdict(summary) if summary else {'passed': False},
        'gate': ps.gate(summary, records, len(spec['samples']), problems),
        'pixel_checks_passed': sum(r['pixel_check_passed'] for r in records),
        'tokenizer_matches': sum(r['tokenizer_match'] for r in records),
        'by_dataset': {d: ps.summarize([r for r in records if r['dataset'] == d]) for d in
                       sorted({r['dataset'] for r in records})},
        'scope': 'Validation samples only, unquantized, first decoder step plus %d greedy tokens; '
                 'the 0.25 limit is post hoc (chosen after r13) and is shown with a sensitivity table.' % GREEDY_TOKENS,
        'records': records}
    write_json(a.report, report)
    print({k: report[k] for k in ('requested', 'reference_mismatches', 'verdict', 'gate', 'pixel_checks_passed',
                                  'tokenizer_matches')})
    if not report['gate']['passed']:
        raise SystemExit('Multi-sample parity not met. Report the table; do not relax the limit afterwards.')


if __name__ == '__main__':
    main()
