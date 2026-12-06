"""Tổng hợp số liệu mô tả từ dự đoán và nhật kí được chỉ định rồi xuất bảng báo cáo."""
from __future__ import annotations
import argparse
from collections import Counter, defaultdict
import csv
import hashlib
import json
import math
from pathlib import Path
import random
import unicodedata

ROOT = Path(__file__).resolve().parents[2]
VERSION = 'eduvqa-reporting-v1'


def digest(path):
    """Tính SHA-256 để nhận diện phiên bản của tệp dùng trong báo cáo."""
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def read(path):
    """Đọc tệp JSON bằng UTF-8."""
    return json.loads(Path(path).read_text(encoding='utf-8'))


def write(path, value):
    """Ghi JSON có dấu và báo lỗi nếu gặp giá trị số không biểu diễn được trong JSON chuẩn."""
    Path(path).write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False)+'\n', encoding='utf-8')


def new_output(path):
    """Tạo thư mục cho báo cáo mới và báo lỗi nếu đường dẫn đã tồn tại."""
    Path(path).mkdir(parents=True, exist_ok=False)


def write_csv(path, rows):
    """Xuất các bản ghi ra CSV, ghi trường dạng danh sách hoặc từ điển dưới dạng JSON."""
    if not rows:
        return
    fields = list(dict.fromkeys(k for row in rows for k in row))
    with Path(path).open('w', encoding='utf-8-sig', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        for row in rows:
            writer.writerow({k: json.dumps(v, ensure_ascii=False) if isinstance(v, (list,dict)) else v
                             for k,v in row.items()})


def percentile(values, q):
    """Nội suy tuyến tính giữa hai quan sát đã sắp xếp, theo quy ước của NumPy."""
    if not values:
        return None
    values = sorted(values)
    position = (len(values)-1)*q
    lo = math.floor(position)
    hi = math.ceil(position)
    return values[lo]+(values[hi]-values[lo])*(position-lo)


def indexed(rows):
    """Lập bảng tra theo mã chuỗi và báo lỗi nếu danh sách rỗng, mã thiếu hoặc trùng."""
    if not rows or any(not isinstance(r.get('id'), str) or not r['id'] for r in rows):
        raise ValueError('Nonempty records with explicit string IDs required.')
    result = {r['id']:r for r in rows}
    if len(result) != len(rows):
        raise ValueError('Duplicate IDs.')
    return result


def validate_scores(rows):
    """Kiểm tra mã mẫu, tập dữ liệu và miền giá trị của từng chỉ số trước khi tổng hợp điểm."""
    indexed(rows)
    splits = {r.get('split') for r in rows}
    if len(splits) != 1 or not splits <= {'validation','test'}:
        raise ValueError('One explicit evaluation split required.')
    for row in rows:
        if not row.get('source_group_id'):
            raise ValueError('Missing final source group.')
        for name in ['exact_match','canonical_exact_match','token_f1','primary_correct']:
            value = row.get(name)
            if not isinstance(value,(int,float)) or not math.isfinite(value) or not 0 <= value <= 1:
                raise ValueError('Invalid score: '+name)
            if row.get('error') and value != 0:
                raise ValueError('Failed predictions must receive zero credit.')
            if name!='token_f1' and value not in {0,1}:
                raise ValueError('Correctness indicators must be binary.')


def group_scores(rows, field):
    """Gom điểm theo trường đã chọn và thống kê cả các mẫu dự đoán lỗi trong từng nhóm."""
    validate_scores(rows)
    groups = defaultdict(list)
    for row in rows:
        groups[row.get(field) or 'unknown'].append(row)
    result = []
    for name, items in sorted(groups.items()):
        n = len(items)
        result.append(dict(group=name, field=field, n=n,
            source_groups=len({r['source_group_id'] for r in items}),
            failed_n=sum(bool(r.get('error')) for r in items),
            strict_em_pct=100*sum(r['exact_match'] for r in items)/n,
            canonical_em_pct=100*sum(r['canonical_exact_match'] for r in items)/n,
            token_f1_pct=100*sum(r['token_f1'] for r in items)/n,
            type_aware_accuracy_pct=100*sum(r['primary_correct'] for r in items)/n))
    return result


METRIC_NAMES = {'exact_match':'strict_em','canonical_exact_match':'canonical_em','primary_correct':'type_aware'}


def paired_cluster_bootstrap(left, right, n_resamples=2000, seed=42, metric='exact_match'):
    """Lấy mẫu lại theo cụm trên các câu hỏi ghép cặp để ước lượng chênh lệch điểm và khoảng tin cậy."""
    if metric not in METRIC_NAMES:
        raise ValueError('Bootstrap metric must be a binary per-QA indicator.')
    validate_scores(left)
    validate_scores(right)
    a,b = indexed(left),indexed(right)
    if a.keys() != b.keys():
        raise ValueError('Bootstrap requires identical QA IDs.')
    if n_resamples < 2:
        raise ValueError('At least two bootstrap resamples required.')
    groups = defaultdict(list)
    for qa in sorted(a):
        if (a[qa]['split'],a[qa]['source_group_id']) != (b[qa]['split'],b[qa]['source_group_id']):
            raise ValueError('Different split or group assignment.')
        groups[a[qa]['source_group_id']].append(int(a[qa][metric])-int(b[qa][metric]))
    if len(groups) < 2:
        raise ValueError('At least two independent source groups required.')
    totals = [(sum(groups[g]),len(groups[g])) for g in sorted(groups)]
    rng = random.Random(seed)
    replicates = []
    for _ in range(n_resamples):
        # Một nhóm có thể được lấy nhiều lần. Bỏ các lần lặp sẽ làm đổi ước lượng.
        sample = rng.choices(totals,k=len(totals))
        replicates.append(100*sum(s for s,n in sample)/sum(n for s,n in sample))
    return dict(metric=METRIC_NAMES[metric]+'_difference_pp', difference_pp=100*sum(s for s,n in totals)/len(a),
        ci95_pp=[percentile(replicates,.025),percentile(replicates,.975)],
        n=len(a), groups=len(groups), n_resamples=n_resamples, seed=seed,
        estimator='QA micro-average; paired cluster resampling with replacement',
        uncertainty_scope='test/validation source-group sampling only; not training-seed variability',
        replicates_pp=replicates)


def latency_summary(predictions):
    """Tổng hợp độ trễ đã đo trên các dự đoán thành công và đếm riêng các mẫu lỗi hoặc thiếu thời gian."""
    values = []
    successful = [r for r in predictions if not r.get('error')]
    for row in successful:
        value = row.get('pipeline_latency_ms')
        if value is not None:
            if not isinstance(value,(int,float)) or not math.isfinite(value) or value < 0:
                raise ValueError('Invalid latency observation.')
            values.append(value)
    return dict(n=len(predictions),failed_n=len(predictions)-len(successful),
        successful_measured_n=len(values),missing_success_latency_n=len(successful)-len(values),
        p50_ms=percentile(values,.5),p90_ms=percentile(values,.9),
        scope='successful measured requests only; see each run for online vs prepared-input scope')


def training_costs(phase_summary,configs):
    """Cộng thời gian thực của từng lần chạy, kể cả lần bị ngắt. Tránh cộng lại các pha lồng nhau."""
    wall={r['config']:r['consumed_elapsed_ms'] for r in phase_summary
          if r['origin']=='training' and r['phase']=='training_attempt_wall'}
    result=[]
    for name in configs:
        own=wall.get(name)
        total=(own+wall['S1'] if name=='S2' and own is not None and 'S1' in wall
               else own if name in {'S1','S3'} else None)
        result.append(dict(config=name,own_stage_attempt_wall_ms=own,
            total_training_attempt_wall_ms=total,
            scope='S0: N/A; S2: S1 ScienceQA plus S2 EduVQA; all attempts, including setup, validation, checkpoint and recovery overhead',
            status='not_applicable' if name=='S0' else 'measured' if total is not None else 'missing_stage_measurements'))
    return result


def dataset_inventory(root=ROOT):
    """Thống kê số mẫu, độ dài và siêu dữ liệu theo từng tập của bản dữ liệu đã khóa."""
    root=Path(root)
    base=root/'03_DuLieu/THUC_NGHIEM_CHINH'
    active_path=base/'active_experiment_release.json'
    active=read(active_path)
    images_path=base/'images.json'
    topics_path=base/'image_topics.json'
    images=indexed([dict(r,id=r['image_id']) for r in read(images_path)['images']])
    topics=read(topics_path)['by_image']
    sources={str(p.relative_to(root)):digest(p) for p in [active_path,images_path,topics_path]}
    splits=[]; counts=[]; lengths=[]; metadata=[]; owners={}; ids=set()
    for split in ['train','validation','test']:
        path=root/active['references_directory']/(split+'_references.jsonl')
        rows=[json.loads(line) for line in path.read_text(encoding='utf-8').splitlines() if line.strip()]
        indexed(rows);sources[str(path.relative_to(root))]=digest(path)
        for row in rows:
            if row['split']!=split or row['id'] in ids:
                raise ValueError('Changed split or duplicate QA ID.')
            ids.add(row['id'])
            group=row['source_group_id']
            if group in owners and owners[group]!=split:
                raise ValueError('Cross-split source group.')
            owners[group]=split
            image=images[row['image_id']]
            row=dict(row, book_code=image['book_code'],topic=topics[row['image_id']]['topic'])
            metadata.append(row)
            for field in ['question','answer','explanation']:
                lengths.append(dict(id=row['id'],split=split,field=field,
                    length=len(unicodedata.normalize('NFC',row[field]).split())))
        current=metadata[-len(rows):]
        splits.append(dict(split=split,qa=len(rows),images=len({r['image_id'] for r in rows}),
                           groups=len({r['source_group_id'] for r in rows})))
        for field in ['book_code','topic','question_type','answer_type']:
            for group,n in sorted(Counter(r[field] for r in current).items()):
                counts.append(dict(split=split,field=field,group=group,n=n))
    return dict(format=VERSION,release=active['release'],splits=splits,counts=counts,lengths=lengths,
        metadata=metadata,source_sha256=sources,
        length_unit='NFC whitespace-delimited units; not Vietnamese word segmentation or model tokens',
        topic_scope='source-book chapter membership; not per-QA semantic topic validation')


def finalize(output, sources, kind, missing=None):
    """Ghi danh mục đầu ra cùng mã băm nguồn và phiên bản các thư viện dùng lập báo cáo."""
    output=Path(output)
    import importlib.metadata
    versions={}
    for name in ['matplotlib','numpy','Pillow']:
        try:versions[name]=importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:versions[name]=None
    write(output/'manifest.json',dict(format=VERSION,kind=kind,source_sha256=sources,
        software_versions=versions,reporting_source_sha256=digest(Path(__file__)),
        figure_source_sha256=digest(Path(__file__).with_name('figures.py')),
        missing=missing or [],publisher_compliance='not asserted; thesis figures, no journal specified',
        output_sha256={p.name:digest(p) for p in sorted(output.iterdir()) if p.is_file()}))


def dataset_report(output,root=ROOT):
    """Tạo bảng, hình và chú thích từ thống kê của bản dữ liệu đã khóa."""
    inventory=dataset_inventory(root)
    new_output(output);output=Path(output)
    write(output/'inventory.json',{k:v for k,v in inventory.items() if k!='metadata'})
    for key in ['splits','counts','lengths']:
        write_csv(output/(key+'.csv'),inventory[key])
    from .figures import dataset_figures
    captions=dataset_figures(inventory,output)
    (output/'CAPTIONS.md').write_text(captions,encoding='utf-8')
    finalize(output,inventory['source_sha256'],'frozen_dataset_metadata_only')


def result_report(plan_path,output,root=ROOT):
    """Đọc các kết quả đã chỉ rõ để tránh tự chọn những lượt có điểm cao."""
    plan_path=Path(plan_path).resolve();plan=read(plan_path)
    inventory=dataset_inventory(root);meta=indexed(inventory['metadata'])
    sources=dict(inventory['source_sha256']);sources[str(plan_path)]=digest(plan_path)
    results={};groups=[];overall=[];resources=[];histories={};missing=[];profile=None;phase_rows=[]
    resource_profile=None
    for name,entry in plan['runs'].items():
        if name not in {'S0','S1','S2','S3'}:
            raise ValueError('Only the frozen S0–S3 design is supported.')
        path=(plan_path.parent/entry['metrics']).resolve();value=read(path)
        if value.get('dataset')!='eduvqa' or value.get('reference_language')!='vi':
            raise ValueError('This report requires EduVQA Vietnamese evaluation, separately from other benchmarks.')
        if value.get('reporting_format')!=VERSION:
            raise ValueError('Re-evaluate saved predictions to export the current per-QA contract.')
        current=value['comparison_profile']
        required=['dataset_sha256','scorer_revision','prompt_version','prompt_builder_source_sha256',
                  'parser_revision','max_input','max_new_tokens','weights_manifest','translation_model',
                  'translation_revision','question_translation_mode','output_translation_policy']
        if not isinstance(current,dict) or any(current.get(k) is None for k in required) or current.get('to_vietnamese') is not True:
            raise ValueError('Incomplete prediction provenance or untranslated outputs; cannot compare as Vietnamese results.')
        if current.get('full_precision_baseline') is not False or current.get('answer_only') is not False:
            raise ValueError('S0–S3 require the shared quantized answer-and-explanation protocol.')
        if profile is None:profile=current
        if current!=profile:
            raise ValueError('Different data/prompt/scorer/translation/decoding conditions; do not combine runs.')
        records=[]
        for score in value['per_qa']:
            row=meta.get(score['id'])
            if row is None or (row['split'],row['source_group_id'])!=(score['split'],score['source_group_id']):
                raise ValueError('Score metadata does not match active frozen references.')
            from .scoring import normalize_text
            if score.get('reference_answer_sha256')!=hashlib.sha256(normalize_text(row['answer']).encode()).hexdigest():
                raise ValueError('Evaluated answer differs from frozen Vietnamese reference.')
            if score.get('image_id')!=row['image_id']:
                raise ValueError('Evaluated image ID differs from frozen reference.')
            records.append(dict(score,**{k:row[k] for k in ['question_type','answer_type','book_code','topic']}))
        validate_scores(records)
        expected={r['id'] for r in inventory['metadata'] if r['split']==value['split']}
        if set(indexed(records))!=expected:
            raise ValueError('Incomplete frozen evaluation split.')
        results[name]=records;sources[str(path)]=digest(path)
        recomputed=group_scores([dict(r,all='all') for r in records],'all')[0]
        if value['n']!=len(records) or any(not math.isclose(value[k],recomputed[k],abs_tol=1e-9)
            for k in ['strict_em_pct','canonical_em_pct','token_f1_pct','type_aware_accuracy_pct']):
            raise ValueError('Aggregate metrics disagree with per-QA scores.')
        overall.append(dict(config=name,**group_scores([dict(r,all='all') for r in records],'all')[0],
            bleu4_explanation_pct=value['bleu4_explanation_pct'],rougeL_explanation_pct=value['rougeL_explanation_pct']))
        for field in ['question_type','answer_type','book_code','topic']:
            groups.extend(dict(config=name,**r) for r in group_scores(records,field))
        # Để trống phần tài nguyên nếu lượt chạy không có số đo.
        if entry.get('predictions'):
            pred=(plan_path.parent/entry['predictions']).resolve()
            if digest(pred)!=value['prediction_sha256']:raise ValueError('Prediction hash mismatch.')
            sources[str(pred)]=digest(pred)
            sidecar=pred.with_suffix('.run.json')
            if not sidecar.is_file() or digest(sidecar)!=value.get('prediction_run_sha256'):
                raise ValueError('Prediction provenance sidecar missing or changed.')
            sources[str(sidecar)]=digest(sidecar);run_meta=read(sidecar)
            predictions=read(pred)
            if set(indexed(predictions))!=set(indexed(records)):raise ValueError('Prediction IDs differ.')
            resource=dict(config=name,**latency_summary(predictions),warmup_requests=run_meta.get('warmup_requests'),
                latency_scope=run_meta.get('latency_scope'),environment=run_meta.get('environment'))
            this_profile={k:run_meta.get(k) for k in ['warmup_requests','latency_scope','environment']}
            if resource_profile is None:resource_profile=this_profile
            resource['comparable']=this_profile==resource_profile and (run_meta.get('warmup_requests') or 0)>0
            if not resource['comparable']:missing.append(name+': latency is cold or environment/scope differs; omit comparison plot')
            resources.append(resource)
            phases=pred.with_suffix('.phases.jsonl')
            if phases.is_file():
                sources[str(phases)]=digest(phases)
                phase_rows.extend(dict(config=name,origin='inference',**json.loads(line)) for line in phases.read_text().splitlines() if line.strip())
        else:missing.append(name+': predictions not supplied; latency absent')
        if entry.get('training_directory'):
            directory=(plan_path.parent/entry['training_directory']).resolve()
            run=read(directory/'run.json');complete=read(directory/'complete.json')
            history=read(directory/'history.json')
            if not complete.get('selection_complete'):
                raise ValueError('Training selection is incomplete.')
            if run.get('exploratory'):
                raise ValueError('Exploratory/smoke training history is not an official result.')
            best=directory/'best/adapter_model.safetensors'
            if not best.is_file() or digest(best)!=value.get('adapter_weights_sha256'):
                raise ValueError('Training history is not linked to the evaluated selected adapter.')
            sources[str(best)]=digest(best)
            histories[name]=dict(history=history,complete=complete,run=run)
            for f in ['run.json','history.json','complete.json']:
                sources[str(directory/f)]=digest(directory/f)
            phases=directory/'phases.jsonl'
            if phases.is_file():
                sources[str(phases)]=digest(phases)
                phase_rows.extend(dict(config=name,origin='training',**json.loads(line)) for line in phases.read_text().splitlines() if line.strip())
        elif name!='S0':missing.append(name+': training history not supplied')
    if not results:raise ValueError('No evaluated runs supplied.')
    comparisons=[]
    for right in ['S0','S3']:
        if 'S2' in results and right in results:
            comparisons.append(dict(comparison='S2−'+right,**paired_cluster_bootstrap(results['S2'],results[right])))
        else:missing.append('S2−'+right+': missing evaluated configuration')
    missing.extend(name+': no results' for name in ['S0','S1','S2','S3'] if name not in results)
    new_output(output);output=Path(output)
    write(output/'analysis.json',dict(comparison_profile=profile,overall=overall,groups=groups,
                                    comparisons=comparisons,resources=resources,missing=missing))
    write_csv(output/'overall.csv',overall);write_csv(output/'groups.csv',groups)
    write_csv(output/'resources.csv',resources)
    write_csv(output/'phases.csv',phase_rows)
    phase_summary=[]
    for config,origin,phase in sorted({(r['config'],r['origin'],r['phase']) for r in phase_rows}):
        items=[r for r in phase_rows if (r['config'],r['origin'],r['phase'])==(config,origin,phase)]
        peaks=[r['peak_allocated_mb'] for r in items if r.get('peak_allocated_mb') is not None]
        phase_summary.append(dict(config=config,origin=origin,phase=phase,segments=len(items),
            failed_segments=sum(r['status']!='complete' for r in items),
            consumed_elapsed_ms=sum(r['elapsed_ms'] for r in items),
            peak_allocated_mb=max(peaks) if peaks else None,
            scope='all measured attempts including failed/rolled-back work; phases can overlap; never sum phases'))
    write_csv(output/'phase_summary.csv',phase_summary)
    costs=training_costs(phase_summary,list(results))
    write_csv(output/'training_costs.csv',costs)
    write_csv(output/'comparisons.csv',[{k:v for k,v in r.items() if k!='replicates_pp'} for r in comparisons])
    write_csv(output/'bootstrap_replicates.csv',[dict(comparison=r['comparison'],replicate=i+1,difference_pp=v)
                for r in comparisons for i,v in enumerate(r['replicates_pp'])])
    for name,rows in results.items():write_csv(output/(name+'_per_qa.csv'),rows)
    from .figures import result_figures
    captions=result_figures(overall,groups,comparisons,histories,resources,output,phase_summary,costs)
    write(output/'histories.json',histories)
    (output/'CAPTIONS.md').write_text(captions+'\n\nMissing evidence:\n'+'\n'.join('- '+s for s in missing),encoding='utf-8')
    finalize(output,sources,'evaluated_predictions_only',missing)


def main():
    """Dựng báo cáo dữ liệu hoặc báo cáo kết quả theo tham số dòng lệnh."""
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('kind',choices=['dataset','results'])
    p.add_argument('--output',type=Path,required=True)
    p.add_argument('--runs',type=Path)
    a=p.parse_args()
    if a.kind=='dataset':dataset_report(a.output)
    elif a.runs:result_report(a.runs,a.output)
    else:p.error('--runs is required for results; no dummy data fallback.')


if __name__=='__main__':main()
