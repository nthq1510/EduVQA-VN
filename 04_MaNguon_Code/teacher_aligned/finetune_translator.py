"""Tinh chỉnh hai chiều dịch của VinAI bằng các cặp Train đã duyệt. Xuất adapter LoRA riêng cho từng chiều."""
from __future__ import annotations
import argparse, json, random
from pathlib import Path
import torch
from core import read_json, write_json, sha256

SEED, RANK, ALPHA, DROPOUT, LR, EPOCHS, BATCH, MAXLEN = 42, 16, 32, 0.05, 2e-4, 3, 8, 256
TARGETS = ['q_proj', 'k_proj', 'v_proj', 'out_proj']
MODELS = {'vi2en': ('vinai/vinai-translate-vi2en-v2', 'vi_VN', 'en_XX'),
          'en2vi': ('vinai/vinai-translate-en2vi-v2', 'en_XX', 'vi_VN')}


def pairs(rows, direction):
    """Lấy các cặp văn bản theo hướng dịch đã chọn và từ chối mẫu ngoài tập Train."""
    if any(r['split'] != 'train' for r in rows):
        raise ValueError('Translator fine-tuning accepts Train rows only.')
    if direction == 'vi2en':
        return [(r['question_vi'], r['question']) for r in rows if r.get('question_vi') and r.get('question')]
    out = []
    for field in ('answer', 'explanation'):
        out += [(r[field], r[field + '_vi']) for r in rows if r.get(field) and r.get(field + '_vi')]
    return out


def main():
    """Tinh chỉnh bộ dịch trên các cặp văn bản Train rồi lưu mô hình cùng thông tin nguồn dữ liệu."""
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--data', type=Path, required=True)
    p.add_argument('--direction', choices=sorted(MODELS), required=True)
    p.add_argument('--revision', required=True, help='Exact 40-character commit of the base model.')
    p.add_argument('--output', type=Path, required=True)
    a = p.parse_args()
    if a.output.exists(): p.error('Choose a new output directory.')
    from transformers import AutoTokenizer, AutoModelForSeq2SeqLM
    from peft import LoraConfig, get_peft_model
    model_id, src_lang, tgt_lang = MODELS[a.direction]
    rows = [r for r in read_json(a.data) if r['split'] == 'train']
    data = pairs(rows, a.direction)
    tok = AutoTokenizer.from_pretrained(model_id, revision=a.revision, src_lang=src_lang, tgt_lang=tgt_lang)
    enc = []
    for s, t in data:
        e = tok(s, text_target=t, truncation=False)
        if len(e['input_ids']) <= MAXLEN and len(e['labels']) <= MAXLEN: enc.append(e)
    random.seed(SEED); torch.manual_seed(SEED)
    model = AutoModelForSeq2SeqLM.from_pretrained(model_id, revision=a.revision, torch_dtype=torch.float32).to('cuda')
    model = get_peft_model(model, LoraConfig(r=RANK, lora_alpha=ALPHA, lora_dropout=DROPOUT,
                                             target_modules=TARGETS, task_type='SEQ_2_SEQ_LM'))
    opt = torch.optim.AdamW([q for q in model.parameters() if q.requires_grad], lr=LR)
    pad = tok.pad_token_id
    log = []
    model.train()
    for epoch in range(EPOCHS):
        random.shuffle(enc)
        total, n = 0.0, 0
        for i in range(0, len(enc), BATCH):
            batch = enc[i:i + BATCH]
            width_i = max(len(e['input_ids']) for e in batch); width_l = max(len(e['labels']) for e in batch)
            ids = torch.tensor([e['input_ids'] + [pad] * (width_i - len(e['input_ids'])) for e in batch]).cuda()
            att = (ids != pad).long()
            lab = torch.tensor([e['labels'] + [-100] * (width_l - len(e['labels'])) for e in batch]).cuda()
            with torch.autocast('cuda', dtype=torch.bfloat16):
                loss = model(input_ids=ids, attention_mask=att, labels=lab).loss
            loss.backward(); opt.step(); opt.zero_grad()
            total += loss.item(); n += 1
        log.append({'epoch': epoch + 1, 'mean_train_loss': round(total / n, 4), 'batches': n})
        print(log[-1], flush=True)
    model.save_pretrained(a.output)
    write_json(a.output / 'finetune_report.json', {
        'direction': a.direction, 'base_model': model_id, 'base_revision': a.revision,
        'data_sha256': sha256(a.data), 'train_rows': len(rows), 'pairs': len(data), 'pairs_used': len(enc),
        'hyperparameters': {'seed': SEED, 'rank': RANK, 'alpha': ALPHA, 'dropout': DROPOUT, 'lr': LR,
                            'epochs': EPOCHS, 'batch': BATCH, 'max_len': MAXLEN, 'targets': TARGETS},
        'log': log, 'adapter_sha256': sha256(a.output / 'adapter_model.safetensors'),
        'validation_used': False, 'test_used': False, 'tuned_on_heldout_suite': False})


if __name__ == '__main__': main()
