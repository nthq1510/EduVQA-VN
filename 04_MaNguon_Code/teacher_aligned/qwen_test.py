"""Sinh dự đoán đối chứng bằng Qwen2-VL từ ảnh và câu hỏi tiếng Việt, giữ cấu hình sinh như khi thử trên Validation."""
from __future__ import annotations
import argparse
import json
import time
from pathlib import Path
from core import ROOT, read_json, write_json, sha256, audit_rows, resolve_image_path

QWEN_ID = 'Qwen/Qwen2-VL-7B-Instruct'
QWEN_REVISION = 'eed13092ef92e448dd6875b2a00151bd3f7db0ac'   # Cùng phiên bản mô hình đã dùng trên Validation.
QWEN_SUFFIX_VI = 'Chỉ trả lời bằng một cụm từ ngắn.'           # Giữ ngân sách ảnh của lượt Validation.
QWEN_MAX_PIXELS = 1280 * 28 * 28                               # Giữ cấu hình sinh của lượt Validation.


def main() -> None:
    """Chạy mô hình Qwen đối sánh trên dữ liệu đầu vào rồi lưu dự đoán cùng phiên bản mô hình."""
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--data', type=Path, required=True)
    p.add_argument('--output', type=Path, required=True)
    p.add_argument('--dry-run', action='store_true')
    a = p.parse_args()
    rows = read_json(a.data)
    audit_rows(rows)
    selected = [r for r in rows if r['split'] == 'test' and r['dataset'] == 'eduvqa']
    if len(selected) != 137 or any(not str(r.get('question_vi', '')).strip() for r in selected):
        raise SystemExit('Expected 137 Test rows with question_vi.')
    if any(k in r for r in selected for k in ('answer', 'answer_vi', 'explanation', 'visual_facts')):
        raise SystemExit('Test input must not carry labels.')
    if a.dry_run:
        print(json.dumps({'rows': len(selected), 'first_text': selected[0]['question_vi'] + '\n' + QWEN_SUFFIX_VI},
                         ensure_ascii=False))
        return
    if a.output.exists():
        raise SystemExit('Finished output exists; it is never overwritten.')
    import torch
    import transformers
    from PIL import Image
    from transformers import AutoProcessor, Qwen2VLForConditionalGeneration
    processor = AutoProcessor.from_pretrained(QWEN_ID, revision=QWEN_REVISION, max_pixels=QWEN_MAX_PIXELS)
    model = Qwen2VLForConditionalGeneration.from_pretrained(QWEN_ID, revision=QWEN_REVISION,
        torch_dtype=torch.bfloat16, device_map={'': 0}).eval()
    partial = a.output.with_suffix('.partial.jsonl')
    done = {}
    if partial.is_file():
        for line in partial.read_text(encoding='utf-8').splitlines():
            if line.strip():
                entry = json.loads(line); done[entry['id']] = entry
    with partial.open('a', encoding='utf-8') as log:
        for row in selected:
            if row['id'] in done:
                continue
            entry = {'id': row['id'], 'split': 'test', 'source_group_id': row['source_group_id'], 'error': None,
                     'image_condition': 'original', 'question_language': 'vi'}
            start = time.perf_counter()
            try:
                path = resolve_image_path(row['image_path'], root=ROOT)
                if sha256(path) != row['image_sha256']:
                    raise ValueError('Image changed after data preparation.')
                with Image.open(path) as image:
                    source = image.convert('RGB')
                text = row['question_vi'] + '\n' + QWEN_SUFFIX_VI
                chat = processor.apply_chat_template([{'role': 'user', 'content': [{'type': 'image'},
                    {'type': 'text', 'text': text}]}], tokenize=False, add_generation_prompt=True)
                inputs = processor(text=[chat], images=[source], return_tensors='pt').to('cuda')
                with torch.inference_mode():
                    generated = model.generate(**inputs, do_sample=False, max_new_tokens=64)
                new_tokens = generated[0, inputs.input_ids.shape[1]:]
                raw = processor.decode(new_tokens, skip_special_tokens=True).strip()
                entry.update(raw_output=raw, prompt=text, parsed_answer=raw, parsed_explanation='',
                             parse_status='answer_only', input_tokens=int(inputs.input_ids.shape[1]),
                             output_tokens=int(new_tokens.shape[0]))
            except (RuntimeError, ValueError, OSError) as exc:
                entry.update(error=f'{type(exc).__name__}: {exc}', parsed_answer='', parsed_explanation='')
            entry['elapsed_ms'] = (time.perf_counter() - start) * 1000
            log.write(json.dumps(entry, ensure_ascii=False) + '\n'); log.flush()
            done[row['id']] = entry
            print(row['id'], entry['error'] or entry['parsed_answer'], flush=True)
    outputs = [done[r['id']] for r in selected]
    write_json(a.output, outputs)
    write_json(a.output.with_suffix('.run.json'), {'model': QWEN_ID, 'revision': QWEN_REVISION,
        'resolved_revision': getattr(model.config, '_commit_hash', None), 'dtype': 'bfloat16',
        'max_pixels': QWEN_MAX_PIXELS, 'question_language': 'vi', 'prompt_suffix': QWEN_SUFFIX_VI,
        'decoding': {'num_beams': 1, 'max_new_tokens': 64}, 'image_condition': 'original',
        'data_sha256': sha256(a.data), 'torch': torch.__version__, 'transformers': transformers.__version__,
        'gpu': torch.cuda.get_device_name(0), 'rows': len(outputs), 'errors': sum(bool(e['error']) for e in outputs),
        'scope': 'external reference on Test (P2.1); settings frozen from the r20 Validation run'})


if __name__ == '__main__':
    main()
