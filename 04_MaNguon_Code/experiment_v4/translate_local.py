"""Dịch nháp trên CPU từ dữ liệu nguồn rồi ghi tiến độ để có thể tiếp tục và chuyển sang bước duyệt."""
import argparse
from pathlib import Path
import re
import sys
import time

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from experiment_v4.prepare import ROOT, OUT, read, write, digest

EXACT = {'': '', 'Có.':'Yes.', 'Không.':'No.', 'Không đủ dữ kiện.':'Insufficient information.',
         'Đèn cồn.':'Alcohol burner.', 'Giá đỡ thí nghiệm.':'Laboratory stand.'}
DOMAIN_TERMS = ('điểm ba', 'bấc', 'từ thông', 'cảm ứng từ', 'suất điện động',
                'hạt nhân', 'chu kì bán rã', 'chu kỳ bán rã', 'đồng vị')


def main():
    """Dịch các mẫu bằng mô hình cục bộ và ghi thông tin phiên bản cùng mã băm trọng số để đối chiếu."""
    import torch
    from transformers import AutoTokenizer, AutoModelForSeq2SeqLM
    from transformers.utils import logging
    logging.set_verbosity_error()
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--data',type=Path,default=OUT/'trainer/train_validation_vi.json')
    p.add_argument('--output',type=Path,default=OUT/'trainer/train_validation_en_draft.json')
    p.add_argument('--batch-size',type=int,default=8)
    p.add_argument('--threads',type=int,default=4)
    p.add_argument('--model',choices=['marian','nllb'],default='nllb')
    p.add_argument('--device',choices=['cpu','mps'],default='cpu')
    args=p.parse_args()
    if args.output.exists():raise ValueError('Draft release exists; use a new output')
    rows=read(args.data)
    if any(r['split'] not in ('train','validation') for r in rows):
        raise ValueError('Test targets/questions must not enter the translation-draft stage')
    sys.path.insert(0,str(ROOT/'04_MaNguon_Code/teacher_aligned'))
    from recovery import check_translation
    from translation_review import prepare_sheet
    cache_path=OUT/'review'/f'translation_cache_{args.model}.json'
    cached=read(cache_path) if cache_path.exists() else {}
    translations=dict(EXACT)
    for original,record in cached.items():translations[original]=record['translation']
    texts=list(dict.fromkeys(r.get(f,'') for r in rows for f in ('question','answer','explanation')))
    pending=[]
    for text in texts:
        if text in translations:continue
        # Chép nguyên đáp án chỉ chứa số hoặc kí hiệu vì chúng không cần sinh bản dịch.
        if re.fullmatch(r'[\d\s.,+\-−%°^×*/=()A-Za-zα-ωΑ-Ω₀-₉⁰-⁹]+',text) and (
                any(c.isdigit() for c in text) or len(text.rstrip('.'))<=3):
            translations[text]=text
            cached[text]={'translation':text,'method':'scientific_notation_passthrough','truncated':False}
        else:pending.append(text)
    is_nllb=args.model=='nllb'
    model_path=Path.home()/('.cache/huggingface/hub/models--facebook--nllb-200-distilled-600M/'
        'snapshots/f8d333a098d19b4fd9a8b18f94170487ad3f821d' if is_nllb else
        '.cache/huggingface/hub/models--Helsinki-NLP--opus-mt-vi-en/'
        'snapshots/c8d2853e77f5fae31124d993e0b35176b1c8914e')
    torch.set_num_threads(args.threads)
    tokenizer=AutoTokenizer.from_pretrained(model_path,local_files_only=True,
        **({'src_lang':'vie_Latn'} if is_nllb else {}))
    model=AutoModelForSeq2SeqLM.from_pretrained(model_path,local_files_only=True,
        dtype=torch.float16 if args.device=='mps' else torch.float32).to(args.device).eval()
    started=time.monotonic()
    # Gom chuỗi cùng độ dài để giảm phần đệm mà không thiên về câu dễ.
    segments={text:re.split(r'(?<=[.!?])\s+(?=[A-ZÀ-Ỹ])',text) for text in pending}
    pending_segments=list(dict.fromkeys(s for parts in segments.values() for s in parts if s not in translations))
    pending_segments.sort(key=len)
    for start in range(0,len(pending_segments),args.batch_size):
        batch=pending_segments[start:start+args.batch_size]
        inputs=tokenizer(batch,padding=True,truncation=False,return_tensors='pt')
        if inputs.input_ids.shape[1]>512:raise ValueError('Source exceeds model context; no truncation')
        inputs=inputs.to(args.device)
        with torch.inference_mode():
            generated=model.generate(**inputs,max_new_tokens=256,num_beams=2,do_sample=False,
                **({'forced_bos_token_id':tokenizer.convert_tokens_to_ids('eng_Latn')} if is_nllb else {}))
        decoded=tokenizer.batch_decode(generated,skip_special_tokens=True)
        for original,tokens,text in zip(batch,generated,decoded):
            truncated=int(tokens[-1]) not in (tokenizer.eos_token_id,tokenizer.pad_token_id)
            translated=text.strip()
            if 'điểm ba' in original.casefold():
                translated=translated.replace('three-point','triple point').replace('third point','triple point')
            if 'mũi tên' in original.casefold():
                translated=re.sub(r'\bname(?= \(?\d)', 'arrow', translated, flags=re.I)
            if 'bấc' in original.casefold():translated=translated.replace('a spike','a wick')
            cached[original]={'translation':translated,'method':args.model,
                              'truncated':truncated}
            translations[original]=translated
        write(cache_path,cached)
        if start//args.batch_size%10==0:
            print(f'translated_segments={min(start+args.batch_size,len(pending_segments))}/{len(pending_segments)} '
                  f'elapsed_seconds={time.monotonic()-started:.1f}',flush=True)
    for text,parts in segments.items():
        translations[text]=' '.join(translations[s] for s in parts)
        cached[text]={'translation':translations[text],'method':args.model+'_sentence_aligned',
                      'truncated':any(cached.get(s,{}).get('truncated',False) for s in parts)}
    write(cache_path,cached)
    flagged=[]
    for row in rows:
        errors=[]
        for field in ('question','answer','explanation'):
            original=row.get(field,'');row[field+'_vi']=original
            translated=translations[original];row[field]=translated
            if cached.get(original,{}).get('truncated'):
                errors.append({'field':field,'error':'generation reached output limit'})
            try:check_translation(original,translated,'English',field)
            except ValueError as e:errors.append({'field':field,'error':str(e)})
            if any(term in original.casefold() for term in DOMAIN_TERMS):
                errors.append({'field':field,'error':'physics terminology requires semantic review'})
        row.update(language='en',translation_reviewed=False,
            translation_status='machine_draft_requires_human_review',translation_errors=errors)
        row.pop('translation_review',None)
        if errors:flagged.append({'id':row['id'],'issues':errors})
    write(args.output,rows)
    write(OUT/'review/translation_flags.json',flagged)
    prepare_sheet(read(args.data),OUT/'review/translation_review.tsv',rows)
    write(OUT/'review/translation_run.json',{'model':'facebook/nllb-200-distilled-600M' if is_nllb else 'Helsinki-NLP/opus-mt-vi-en',
        'model_config_revision':model_path.name,'weights_sha256':digest(model_path/'pytorch_model.bin'),
        'input_sha256':digest(args.data),'device':args.device,'threads':args.threads,
        'num_beams':2,'max_new_tokens':256,'source_rows':len(rows),'unique_fields':len(texts),
        'flagged_rows':len(flagged),'human_approved_rows':0,'test_processed':False,
        'purpose':'unapproved preparation draft; not final translator selection',
        'quality_observation':'Pilots contained mistranslated physics terms; all rows require human semantic review.',
        'sentence_alignment':True,'deterministic_glossary_fixes':['điểm ba/triple point','mũi tên/arrow','bấc/wick'],
        'other_pilot':'CPU NLLB pilot stopped; Marian draft retained as a rejected pilot, not training targets.'})
    print(f'wrote_unapproved_rows={len(rows)} flagged_rows={len(flagged)}',flush=True)


if __name__=='__main__':main()
