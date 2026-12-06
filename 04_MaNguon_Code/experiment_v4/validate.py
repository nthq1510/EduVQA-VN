"""Kiểm cấu trúc, quan hệ giữa các bản dữ liệu và xuất kết quả đối chiếu để người duyệt kiểm lại."""
from collections import Counter
from copy import deepcopy
import json
from pathlib import Path
import sys

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from experiment_v4.prepare import ROOT, SOURCE, OUT, SPLITS, read, write, digest
from experiment_v4.scoring import score_answer


def isolation_errors(rows, images, groups):
    """Liệt kê nhóm nguồn bị chia sang nhiều tập hoặc thuộc dữ liệu phát triển nhưng xuất hiện trong Test."""
    errors=[];owners={};seen=set()
    image_map={i['image_id']:i for i in images}
    image_group={i:g for g,v in groups.items() for i in v['image_ids']}
    for row in rows:
        if row['id'] in seen:errors.append('duplicate QA ID: '+row['id'])
        seen.add(row['id'])
        im=image_map[row['image_id']];g=image_group[row['image_id']]
        if row['split']!=groups[g]['split']:errors.append('group assignment differs: '+row['id'])
        for key in [('image',row['image_id']),('hash',im['sha256']),
                    ('original_group',im['source_group_id']),('final_group',g)]:
            if key in owners and owners[key]!=row['split']:errors.append('cross-split '+str(key))
            owners[key]=row['split']
        if row['split']=='test' and groups[g]['excluded_from_new_test_reasons']:
            errors.append('known development group in Test: '+g)
    return errors


def validate():
    """Kiểm tra bản dữ liệu theo lược đồ và các ràng buộc chia tập rồi trả về báo cáo."""
    from jsonschema import Draft202012Validator
    errors=[]
    qa=read(OUT/'qa_reviewed.json');source=read(SOURCE/'qa_reviewed.json')
    images=read(OUT/'images.json')['images'];groups=read(OUT/'split_groups.json')
    schema=read(OUT/'qa_reviewed.schema.json');Draft202012Validator.check_schema(schema)
    errors.extend(str(e) for e in Draft202012Validator(schema).iter_errors(qa))
    previous={q['id']:q for q in source}
    if {q['id'] for q in qa}!=set(previous):errors.append('QA coverage changed')
    for q in qa:
        restored=deepcopy(q);old=previous[q['id']]
        restored['schema_version']=old['schema_version'];restored['split']=old['split']
        if restored!=old:errors.append('unlogged content/approval change: '+q['id'])
    errors.extend(isolation_errors(qa,images,groups))
    original_groups=read(SOURCE/'chuan_bi_thuc_nghiem/split_groups.json')
    if {g:sorted(v['image_ids']) for g,v in groups.items()}!={
            g:sorted(v['image_ids']) for g,v in original_groups.items()}:
        errors.append('Source-group membership changed without review')
    for p,h in read(OUT/'source_manifest.json')['source_files'].items():
        if digest(ROOT/p)!=h:errors.append('Frozen source changed: '+p)
    for im in images:
        if digest(ROOT/im['image_path'])!=im['sha256']:errors.append('Image changed: '+im['image_id'])
    policy=read(OUT/'answer_policy.json')['by_qa']
    for q in qa:
        if score_answer(q['answer'],q,policy[q['id']])['exact_match']!=1:
            errors.append('Strict reference self-check: '+q['id'])
        if not score_answer(q['answer'],q,policy[q['id']])['primary_correct']:
            errors.append('Auxiliary reference self-check: '+q['id'])
    summary=read(OUT/'split_summary.json')
    for split in SPLITS:
        rows=[q for q in qa if q['split']==split]
        if len(rows)!=summary[split]['qa']:errors.append('Split summary differs')
        if len(summary[split]['by_book'])!=3 or len(summary[split]['by_topic'])!=4:
            errors.append('Book/topic coverage missing: '+split)
        inputs=[json.loads(s) for s in (OUT/'splits'/f'{split}_inputs.jsonl').read_text().splitlines()]
        if {r['id'] for r in inputs}!={r['id'] for r in rows}:errors.append('Export IDs differ')
        if any(set(r)!={'id','image','question'} for r in inputs):errors.append('Reference leak in inputs')
    vi=read(OUT/'trainer/train_validation_vi.json')
    if any(r['split']=='test' for r in vi):errors.append('Test in trainer payload')
    sealed=read(OUT/'trainer/test_inputs_vi.json')
    if any(set(r)&{'answer','explanation','numeric','visual_facts','knowledge_facts','lecture'} for r in sealed):
        errors.append('Test input includes reference fields')
    sci=read(OUT/'scienceqa/train_validation.json')
    sci_owners={}
    for r in sci+read(OUT/'scienceqa/test_references.json'):
        for key in (r['source_group_id'],r['image_sha256']):
            if key in sci_owners and sci_owners[key]!=r['split']:errors.append('ScienceQA image leakage')
            sci_owners[key]=r['split']
    checked_assets={}
    for r in sci+read(OUT/'scienceqa/test_references.json'):
        if r['image_path'] not in checked_assets:
            checked_assets[r['image_path']]=digest(ROOT/r['image_path'])
        if checked_assets[r['image_path']]!=r['image_sha256']:
            errors.append('ScienceQA asset hash changed: '+r['id'])
    draft_path=OUT/'trainer/train_validation_en_draft.json'
    draft=read(draft_path) if draft_path.exists() else []
    if draft and {r['id'] for r in draft}!={r['id'] for r in vi}:errors.append('Draft coverage differs')
    for r in draft:
        original=next(v for v in vi if v['id']==r['id'])
        if any(r[f+'_vi']!=original[f] for f in ['question','answer','explanation']):
            errors.append('Draft source mismatch: '+r['id'])
        if r['translation_reviewed']:errors.append('Unexpected machine-added human approval')
    pending_metadata=sum(r.get('human_status')!='approved' or not r.get('reviewer','').strip()
                         for r in read(OUT/'review/metadata_71.json'))
    pending_initial_metadata = pending_metadata
    pending_followup_metadata = 0
    followup_path = OUT/'review/metadata_followup_9.json'
    if followup_path.exists():
        from experiment_v4.metadata_review import row_hash
        qa_by_id = {r['id']: r for r in qa}
        followup = read(followup_path)
        ids = [r['id'] for r in followup]
        if len(ids) != len(set(ids)):
            errors.append('Duplicate follow-up metadata IDs')
        for record in followup:
            source = qa_by_id.get(record['id'])
            if source is None or record['source_row_sha256'] != row_hash(source):
                errors.append('Follow-up metadata source changed: '+record['id'])
        pending_followup_metadata = sum(
            r.get('human_status')!='approved' or not r.get('reviewer','').strip()
            for r in followup)
        pending_metadata += pending_followup_metadata
    pending_translation=len(vi)
    approved_path=OUT/'trainer/train_validation_en_reviewed.json'
    approved=[]
    if approved_path.exists():
        import sys
        sys.path.insert(0,str(ROOT/'04_MaNguon_Code/teacher_aligned'))
        from recovery import translation_review_valid
        approved=read(approved_path)
        if {r['id'] for r in approved}!={r['id'] for r in vi}:
            errors.append('Reviewed translation ID coverage differs')
        pending_translation=sum(not translation_review_valid(r) for r in approved)
    sealed_path=OUT/'preparation_manifest.json'
    if sealed_path.exists():
        sealed=read(sealed_path)
        for p,h in sealed['files'].items():
            if not (OUT/p).is_file() or digest(OUT/p)!=h:errors.append('Sealed preparation changed: '+p)
    report={'structural_passed':not errors,'errors':errors,'qa_count':len(qa),
        'images':len(images),'groups':len(groups),'split_summary':summary,
        'reference_self_check_is_not_model_accuracy':True,
        'unchanged_question_answer_explanation_review_history':True,
        'scienceqa_variant_counts':dict(Counter(r['split'] for r in sci)),
        'translation_draft_rows':len(draft),'metadata_reapproval_pending':pending_metadata,
        'metadata_initial_71_pending':pending_initial_metadata,
        'metadata_followup_pending':pending_followup_metadata,
        'translation_human_approval_pending':pending_translation,
        'data_ready_for_gpu_smoke_test':not errors and not pending_metadata and not pending_translation
            and bool(approved) and not any(r.get('metadata_reapproval_pending') for r in approved),
        'training_ready':False,
        'remaining_gates':['metadata reapproval by actual reviewer',
                           'semantic review/correction of English translations',
                           'backbone numerical parity and GPU smoke test at step 4'],
        'claims_not_made':['all physics answers independently verified',
                           'test globally unseen','optimal split ratio','trained neural model']}
    write(OUT/'reviews/validation_report.json',report)
    print(json.dumps({k:v for k,v in report.items() if k not in ('split_summary','remaining_gates','claims_not_made')},
                     ensure_ascii=False),flush=True)
    return report


if __name__=='__main__':
    raise SystemExit(0 if validate()['structural_passed'] else 1)
