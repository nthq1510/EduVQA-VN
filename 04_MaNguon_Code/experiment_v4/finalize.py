"""Kiểm tra bản dịch nháp, giới hạn token và ảnh trùng giữa hai bộ dữ liệu rồi ghi hồ sơ chuẩn bị."""
from collections import Counter
from hashlib import sha256
import json
import os
from pathlib import Path
import shutil
import sys
from zipfile import ZipFile, ZIP_DEFLATED

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from experiment_v4.prepare import ROOT, OUT, read, write, digest


def main():
    """Kiểm tra các bản dịch nháp, thống kê độ dài theo token và ghi nhận ảnh trùng giữa hai bộ dữ liệu."""
    from PIL import Image
    from transformers import AutoTokenizer
    sys.path.insert(0,str(ROOT/'04_MaNguon_Code/teacher_aligned'))
    from recovery import check_translation, training_row
    from core import build_prompt, build_target
    from translation_review import prepare_sheet
    import csv
    sheet=OUT/'review/translation_review.tsv'
    with sheet.open(encoding='utf-8-sig') as f:
        if any(r['status']!='pending' for r in csv.DictReader(f,delimiter='\t')):
            raise ValueError('Human decisions exist; do not overwrite review sheet')
    drafts=read(OUT/'trainer/train_validation_en_draft.json')
    flags=[]
    for r in drafts:
        errors=[e for e in r['translation_errors'] if 'physics terminology' in e['error'] or
                'output limit' in e['error']]
        for field in ('question','answer','explanation'):
            try:check_translation(r[field+'_vi'],r[field],'English',field)
            except ValueError as e:errors.append({'field':field,'error':str(e)})
        r['translation_errors']=errors
        if errors:flags.append({'id':r['id'],'issues':errors})
    write(OUT/'trainer/train_validation_en_draft.json',drafts)
    write(OUT/'review/translation_flags.json',flags)
    temp=sheet.with_suffix('.rechecked.tsv')
    prepare_sheet(read(OUT/'trainer/train_validation_vi.json'),temp,drafts);os.replace(temp,sheet)
    run=read(OUT/'review/translation_run.json');run['flagged_rows']=len(flags)
    run['latest_guard_version']='v4 Greek/indexed symbols, unit prefixes, explicit left/right'
    write(OUT/'review/translation_run.json',run)
    tok=AutoTokenizer.from_pretrained('google/flan-t5-xl',local_files_only=True)
    budgets={}
    for name,rows,limits in [('eduvqa',drafts,(384,512)),
        ('scienceqa',read(OUT/'scienceqa/train_validation.json'),(768,768))]:
        prepared=[training_row(r) for r in rows]
        lengths=[(len(tok(build_prompt(r),truncation=False).input_ids),
                  len(tok(build_target(r),truncation=False).input_ids)) for r in prepared]
        budgets[name]={'n':len(rows),'max_input':max(a for a,b in lengths),
            'max_target':max(b for a,b in lengths),'declared_limits':list(limits),
            'oversized_ids':[r['id'] for r,(a,b) in zip(prepared,lengths) if a>limits[0] or b>limits[1]]}
    write(OUT/'reviews/token_budget_report.json',budgets)
    if any(v['oversized_ids'] for v in budgets.values()):raise ValueError('Token budget exceeded')
    science=read(OUT/'scienceqa/official_image_subset.json')
    science_pixels={r['source_group_id'].removeprefix('scienceqa_image_') for r in science}
    overlaps=[]
    for im in read(OUT/'images.json')['images']:
        with Image.open(ROOT/im['image_path']) as pic:
            pic=pic.convert('RGB');pixels=sha256(str(pic.size).encode()+pic.tobytes()).hexdigest()
        if pixels in science_pixels:overlaps.append(im['image_id'])
    write(OUT/'reviews/cross_dataset_images.json',{'same_RGB_image_ids':overlaps,
        'scope':'Exact RGB pixels+dimensions across EduVQA and official image-bearing ScienceQA; not semantic similarity.'})
    if overlaps:raise ValueError('Cross-dataset image duplicates need adjudication before release')
    # Giữ bản thử đã loại để truy nguyên lỗi khi cần.
    pilot=OUT/'review/pilot_marian_not_approved'
    if pilot.exists():
        rejected=read(pilot/'train_validation_en_draft.json')
        write(OUT/'reviews/translation_pilot_comparison.json',{
            'marian':read(pilot/'translation_run.json'), 'nllb':run,
            'examples_marian':[{k:r[k] for k in ('id','question','answer','explanation')} for r in rejected[:3]],
            'not_a_quality_benchmark':'Heuristic flags are not measured translation accuracy; neither pilot is human-approved.'})
        shutil.rmtree(pilot)
    print(json.dumps({'draft_rows':len(drafts),'flagged_rows':len(flags),'budgets':budgets,
                      'cross_dataset_exact_images':len(overlaps)},ensure_ascii=False),flush=True)


if __name__=='__main__':main()
