"""Sinh dự đoán từ ảnh và câu hỏi rồi ghi đầu ra của từng lượt vào tệp mới."""
from __future__ import annotations
import argparse
import time
import uuid
from pathlib import Path
import torch
from PIL import Image
from core import (ROOT, read_json, write_json, sha256, audit_rows, build_prompt, parse_output,
                  resolve_image_path)
from model import load_model, environment, qformer_generate_kwargs
from recovery import translate_generated, translation_review_valid
from core import PROMPT_VERSION
from telemetry import PhaseRecorder, synchronize


def symbol_map_of(args):
    """Đọc lựa chọn bản đồ kí hiệu và trả về None khi tùy chọn này tắt."""
    value = getattr(args, 'symbol_map', 'none')
    return None if value == 'none' else value


def prompt_style_of(args):
    """Chọn mẫu hỏi của luận văn cho mô hình đã học hoặc mẫu trả lời ngắn cho S0-b."""
    return getattr(args, 'prompt_style', 'thesis').replace('-', '_')


def short_answer_mode(args):
    """Cho biết cấu hình chỉ yêu cầu đáp án ngắn hay còn cần lời giải thích."""
    return bool(args.answer_only) or prompt_style_of(args) == 'blip2_short'


def generate_prediction(row, model, translator, args):
    """Đo thời gian từ đầu vào đã chuẩn bị hoặc câu tiếng Việt đến lúc tách xong đáp án."""
    tokenizer = model.backbone.t5_tokenizer
    mode = 'answer_only' if short_answer_mode(args) else 'answer_explanation'
    # Mức C đưa bản dịch trực tiếp vào mô hình. Chế độ đo dịch trực tuyến chỉ đo thời gian ở bước này.
    machine = getattr(args, 'machine_question_translation', False)
    blank = getattr(args, 'image_condition', 'original') == 'blank'
    entry = {'id': row['id'], 'split': row['split'], 'source_group_id': row['source_group_id'],
             'question_id': row.get('question_id'), 'error': None,
             'image_condition': 'blank_same_size_white' if blank else 'original'}
    stage = 'input_validation'
    synchronize()
    start = time.perf_counter()
    try:
        path = resolve_image_path(row['image_path'], root=ROOT)
        if sha256(path) != row['image_sha256']:
            raise ValueError('Image changed after data preparation.')
        live_row = dict(row)
        question_ms = None
        if args.online_question_translation or machine:
            stage = 'question_translation'
            if not isinstance(row.get('question_vi'), str) or not row['question_vi'].strip():
                raise ValueError('Live translation requires original question_vi.')
            tick = time.perf_counter()
            text = translator.translate(row['question_vi'], 'English', kind='question')
            synchronize()
            question_ms = (time.perf_counter()-tick)*1000
            # Giữ đầu vào nhất quán để các phép đo có thể so sánh.
            if args.online_question_translation and text != row['question']:
                raise ValueError('Live question translation differs from frozen prepared question.')
            live_row['question'] = text
            if machine:
                entry['question_machine_en'] = text
        stage = 'generation'
        tick = time.perf_counter()
        with Image.open(path) as image:
            source = image.convert('RGB')
            if blank:
                # Ảnh trắng giữ kích thước gốc để chỉ loại nội dung thị giác.
                source = Image.new('RGB', source.size, (255, 255, 255))
            pixels = model.processor(source).unsqueeze(0).to('cuda', dtype=torch.float16)
        prompt = build_prompt(live_row, answer_only=args.answer_only, symbol_map=symbol_map_of(args),
                              style=prompt_style_of(args))
        inputs = tokenizer(prompt, return_tensors='pt', truncation=False).to('cuda')
        if inputs.input_ids.shape[1] > args.max_input:
            raise ValueError('Input exceeds declared budget; no silent truncation.')
        with torch.inference_mode(), torch.autocast('cuda', dtype=model.compute_dtype):
            generated = model.generate(pixels, inputs.input_ids, inputs.attention_mask,
                max_new_tokens=32 if short_answer_mode(args) else args.max_new_tokens,
                **qformer_generate_kwargs(model, live_row['question']))
        raw = tokenizer.decode(generated[0], skip_special_tokens=True)
        model_raw = raw
        if symbol_map_of(args):
            from symbol_map import restore
            raw = restore(raw, symbol_map_of(args))
        synchronize()
        entry.update(raw_output=model_raw,restored_output=raw,prompt=prompt,generation_ms=(time.perf_counter()-tick)*1000,
            input_tokens=int(inputs.input_ids.shape[1]), output_tokens=int(generated.shape[1]),
            output_token_scope='decoder sequence length including special tokens',
            potentially_truncated=bool(generated[0,-1].item()!=tokenizer.eos_token_id))
        stage = 'output_format'
        if entry['potentially_truncated']:
            raise ValueError('Generation may be truncated; this output receives zero.')
        raw_answer,raw_explanation = parse_output(raw,mode)
        entry.update(raw_answer=raw_answer,raw_explanation=raw_explanation)
        stage = 'output_translation'
        tick = time.perf_counter()
        entry.update(translate_generated(raw,translator,mode))
        synchronize()
        entry.update(output_translation_ms=(time.perf_counter()-tick)*1000,
                     question_translation_ms=question_ms)
        entry['pipeline_latency_ms'] = (time.perf_counter()-start)*1000
    except (RuntimeError,ValueError,OSError) as exc:
        synchronize()
        entry.update(error=f'{type(exc).__name__}: {exc}',error_stage=stage,
            parsed_answer='',parsed_explanation='',failure_elapsed_ms=(time.perf_counter()-start)*1000)
    entry['latency_scope'] = ('live_question_translation_image_preprocessing_generation_output_translation_parsing; excludes_loading_UI'
        if args.online_question_translation or machine else 'prepared_English_input_image_preprocessing_generation_output_translation_parsing; excludes_question_translation_loading_UI')
    return entry


def main() -> None:
    """Sinh dự đoán cho các mẫu đã chọn rồi lưu đầu ra và thông tin cấu hình suy luận."""
    p = argparse.ArgumentParser()
    p.add_argument('--data', type=Path, required=True)
    p.add_argument('--output', type=Path, required=True)
    p.add_argument('--adapter', type=str)
    p.add_argument('--split', choices=['validation', 'test'], default='validation')
    p.add_argument('--to-vietnamese', action='store_true')
    p.add_argument('--answer-only', action='store_true')
    p.add_argument('--prompt-style', choices=['thesis', 'blip2-short'], default='thesis',
                   help='blip2-short = original BLIP-2 zero-shot prompt "Question: ... Short answer:" for the S0-b baseline; '
                        'the whole output is the answer (answer-only parsing, 32 new tokens).')
    p.add_argument('--symbol-map', choices=['none', 't5-tags-v1'], default='none',
                   help='Must match the adapter run; rewrites <unk> characters as reversible tags (symbol_map.py).')
    p.add_argument('--full-precision-baseline', action='store_true')
    p.add_argument('--confirm-test', action='store_true')
    p.add_argument('--max-input', type=int, default=384)
    p.add_argument('--max-new-tokens', type=int, default=192)
    p.add_argument('--warmup', type=int, default=2, help='Unscored warm-up requests; failures stop the benchmark.')
    p.add_argument('--online-question-translation', action='store_true',
                   help='Measure live vi→en translation and require equality with frozen prepared questions.')
    p.add_argument('--machine-question-translation', action='store_true',
                   help='Level C: translate question_vi live and feed that machine translation to the model.')
    p.add_argument('--image-condition', choices=['original', 'blank'], default='original',
                   help='blank = image-blind baseline (white image of the same size).')
    p.add_argument('--translator-revision', help='Immutable translator commit, especially for live timing.')
    p.add_argument('--translator', choices=['qwen', 'qwen7b', 'qwen7b-bf16', 'vinai', 'vinai-tuned', 'nllb'], default='qwen')
    a = p.parse_args()
    if any(path.exists() for path in [a.output,a.output.with_suffix('.run.json'),a.output.with_suffix('.phases.jsonl')]):
        p.error('Existing prediction artifacts cannot be overwritten.')
    if a.split == 'test' and not a.confirm_test:
        p.error('Freeze the method on Validation first, then pass --confirm-test.')
    rows = read_json(a.data)
    audit_rows(rows)
    selected = [r for r in rows if r['split'] == a.split]
    if not selected:
        p.error('No examples in selected split.')
    if a.prompt_style == 'blip2-short' and a.answer_only:
        p.error('--prompt-style blip2-short already is answer-only; drop --answer-only.')
    if a.max_input < 1 or a.max_new_tokens < 1 or a.warmup < 0:
        p.error('Token budgets must be positive.')
    if any(r['dataset'] == 'eduvqa' and r.get('language') != 'en' for r in selected):
        p.error('Translate/review EduVQA questions to English before BLIP-2 inference; '
                'Vietnamese source input is not the declared English-bridge experiment.')
    if a.split == 'validation' and any(r['dataset'] == 'eduvqa' and not translation_review_valid(r) for r in selected):
        p.error('Validation requires approved English translations. Use translation_review.py.')
    if a.online_question_translation and (not a.to_vietnamese or not a.translator_revision):
        p.error('Live timing requires --to-vietnamese and an immutable --translator-revision.')
    if a.machine_question_translation and a.online_question_translation:
        p.error('Choose either level C (--machine-question-translation) or live timing, not both.')
    if a.machine_question_translation and (not a.to_vietnamese or not a.translator_revision):
        p.error('Level C requires --to-vietnamese and an immutable --translator-revision.')
    if a.machine_question_translation and any(not str(r.get('question_vi', '')).strip() for r in selected):
        p.error('Level C requires question_vi on every selected row.')
    if a.translator_revision:
        import re
        if not re.fullmatch('[0-9a-f]{40}',a.translator_revision):p.error('Translator revision must be a 40-character commit.')
    # Kiểm ngân sách token trước khi nạp trọng số vì câu quá dài sẽ bị tính lỗi.
    from transformers import AutoTokenizer
    budget_tokenizer = AutoTokenizer.from_pretrained('google/flan-t5-xl')
    over = [r['id'] for r in selected
            if len(budget_tokenizer(build_prompt(r, answer_only=a.answer_only, symbol_map=symbol_map_of(a),
                                                 style=prompt_style_of(a))).input_ids) > a.max_input]
    if over:
        p.error(f'{len(over)} inputs exceed --max-input {a.max_input} (e.g. {over[:3]}); '
                'raise the budget (ScienceQA needs about 768) instead of scoring them as failures.')
    recorder = PhaseRecorder(a.output.with_suffix('.phases.jsonl'),attempt=uuid.uuid4().hex)
    with recorder.phase('load_vqa_model'):
        model = load_model(qlora=not a.full_precision_baseline, adapter=a.adapter)
    model.eval()
    translator = None
    if a.to_vietnamese:
        from translate import load_translator
        with recorder.phase('load_translator'):
            translator = load_translator(a.translator, a.translator_revision)
        if a.translator_revision and getattr(translator.model.config,'_commit_hash',None)!=a.translator_revision:
            raise ValueError('Resolved translator revision differs from requested commit.')
    for i in range(a.warmup):
        with recorder.phase('warmup',request=i+1) as measurement:
            warm = generate_prediction(selected[0],model,translator,a)
            if warm['error']:
                measurement['status']='failed'
                raise RuntimeError('Warm-up failed; no latency benchmark: '+warm['error'])
    outputs = []
    for row in selected:
        with recorder.phase('inference_request',id=row['id']) as measurement:
            entry = generate_prediction(row,model,translator,a)
            if entry['error']:measurement['status']='failed'
        entry.update(peak_allocated_mb=measurement['peak_allocated_mb'],
                     peak_reserved_mb=measurement['peak_reserved_mb'])
        outputs.append(entry)
        print(row['id'], entry['error'] or entry['parsed_answer'], flush=True)
    write_json(a.output, outputs)
    write_json(a.output.with_suffix('.run.json'), {'environment': environment(), 'data_sha256': sha256(a.data),
        'adapter': a.adapter, 'adapter_config_sha256': sha256(Path(a.adapter)/'adapter_config.json') if a.adapter else None,
        'adapter_weights_sha256': sha256(Path(a.adapter)/'adapter_model.safetensors') if a.adapter else None,
        'split': a.split, 'answer_only': a.answer_only, 'to_vietnamese': a.to_vietnamese,
        'prompt_style': prompt_style_of(a), 'output_parse_mode': 'answer_only' if short_answer_mode(a) else 'answer_explanation',
        'symbol_map': symbol_map_of(a),
        'symbol_map_data_sha256': sha256(Path(__file__).with_name('symbol_map_t5_v1.json')) if symbol_map_of(a) else None,
        'full_precision_baseline':a.full_precision_baseline,
        'question_translation_mode':('machine_live' if a.machine_question_translation else
            'online_verified_frozen' if a.online_question_translation else 'prepared_english'),
        'image_condition': a.image_condition,
        'prompt_version':PROMPT_VERSION,'prompt_builder_source_sha256':sha256(Path(__file__).with_name('core.py')),
        'parser_revision':'unique-answer-fields-v2',
        'max_input': a.max_input, 'max_new_tokens': a.max_new_tokens,
        'output_translation_policy': 'parse_original_then_translate_fields',
        'generation_scoring_language': 'Vietnamese' if a.to_vietnamese else 'original_output',
        'warmup_requests':a.warmup,'latency_scope':outputs[0]['latency_scope'],
        'latency_quality':'warmed' if a.warmup else 'cold_first_request_included',
        'telemetry_file':a.output.with_suffix('.phases.jsonl').name,
        'weights_manifest': model.backbone.weights_manifest,
        'translation_model': translator.model_id if translator else None,
        'translation_revision': getattr(translator.model.config, '_commit_hash', None) if translator else None})


if __name__ == '__main__':
    main()
