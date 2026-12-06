"""Sinh đáp án từ ảnh và câu hỏi Validation rồi trả về dự đoán cùng số liệu đánh giá."""
from __future__ import annotations
import torch
from PIL import Image
from core import ROOT, build_prompt, parse_output_fields, sha256, resolve_image_path
from recovery import generation_score
from model import qformer_generate_kwargs


def generated_validation(model, rows, max_input=384, max_new_tokens=192, output_translator=None, selection_metric='strict_em',
                         symbol_map=None):
    """Sinh đáp án trên tập Validation và trả về dự đoán cùng điểm theo ngôn ngữ được chọn."""
    if not rows or any(row.get('split') != 'validation' for row in rows):
        raise ValueError('Generated validation accepts nonempty Validation rows only; never Test.')
    model.eval()
    tokenizer = model.backbone.t5_tokenizer
    predictions = []
    for row in rows:
        entry = {'id': row['id'], 'split': 'validation', 'error': None}
        error_kind = 'runtime'
        try:
            if row.get('_input_translation_error'):
                raise ValueError('Frozen question translation failed: '+str(row['_input_translation_error']))
            path = resolve_image_path(row['image_path'], root=ROOT)
            if sha256(path) != row['image_sha256']:
                raise ValueError('Image hash changed.')
            inputs = tokenizer(build_prompt(row, symbol_map=symbol_map), return_tensors='pt', truncation=False).to('cuda')
            if inputs.input_ids.shape[1] > max_input:
                raise ValueError(f'{row["id"]}: validation input exceeds token budget.')
            with Image.open(path) as image:
                pixels = model.processor(image.convert('RGB')).unsqueeze(0).to('cuda', dtype=torch.float16)
            with torch.no_grad(), torch.autocast('cuda', dtype=model.compute_dtype):
                generated = model.generate(pixels, inputs.input_ids, inputs.attention_mask,
                                           max_new_tokens=max_new_tokens, **qformer_generate_kwargs(model, row['question']))
            raw = tokenizer.decode(generated[0], skip_special_tokens=True)
            entry['raw_output'] = raw
            if symbol_map:
                from symbol_map import restore
                raw = restore(raw, symbol_map)
                entry['restored_output'] = raw
            error_kind = 'output'
            if generated[0, -1].item() != tokenizer.eos_token_id:
                entry['potentially_truncated'] = True
                raise ValueError('Generation may be truncated; this output receives zero.')
            fields = parse_output_fields(raw)
            entry.update(parse_status=fields['parse_status'], parsed_answer=fields['answer'], parsed_explanation=fields['explanation'],
                         potentially_truncated=bool(generated[0, -1].item() != tokenizer.eos_token_id))
        except (RuntimeError, ValueError, OSError) as error:
            entry.update(error=f'{type(error).__name__}: {error}', error_kind=error_kind,
                         parsed_answer='', parsed_explanation='')
        predictions.append(entry)
    if output_translator is not None:
        from vietnamese_selection import score_translated_validation
        return score_translated_validation(rows, predictions, output_translator)
    return predictions, generation_score(rows, predictions, selection_metric)
