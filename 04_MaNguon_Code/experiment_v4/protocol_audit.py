"""Kiểm tra lịch sử chia tập theo nhóm nguồn và xuất mẫu Train/Validation đã ẩn thông tin để duyệt nhãn."""
from collections import Counter,defaultdict
from pathlib import Path
import argparse,csv,hashlib,json,random,re

ROOT=Path(__file__).resolve().parents[2]
BASE=ROOT/'03_DuLieu/THUC_NGHIEM_CHINH'
SEED=20261029


def read(p):
    """Giải mã nội dung tệp JSON."""
    return json.loads(Path(p).read_text())
def digest(p):
    """Tính mã SHA-256 từ các byte trong tệp."""
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def write(p,value):
    """Ghi JSON vào đường dẫn đích, tạo thư mục cha khi cần."""
    p=Path(p);p.parent.mkdir(parents=True,exist_ok=True);p.write_text(json.dumps(value,ensure_ascii=False,indent=2)+'\n')


def release_file(path, manifest_path, manifest):
    """Trả về đường dẫn tệp sau khi đối chiếu mã băm với danh mục của bản phát hành."""
    name=path.relative_to(manifest_path.parent).as_posix()
    if digest(path)!=manifest['files'].get(name):
        raise ValueError('Active release file differs from manifest: '+name)
    return path


def split_history_audit(root=ROOT):
    """Đối chiếu các lần chia tập và trả về báo cáo lịch sử cùng bảng phân nhóm."""
    root=Path(root);base=root/'03_DuLieu/THUC_NGHIEM_CHINH'
    active=read(base/'active_experiment_release.json');groups=read(base/'split_groups.json')
    manifest_path=root/active['manifest'];manifest=read(manifest_path)
    if manifest['release']!=active['release']:raise ValueError('Active release identity differs.')
    splits=root/active['splits_directory']
    image_path=release_file(root/active['images'],manifest_path,manifest)
    summary_path=release_file(manifest_path.parent/'split_summary.json',manifest_path,manifest)
    summary=read(summary_path)
    design=read(base/'split_design.json');source=read(base/'source_manifest.json')
    original_path=root/'03_DuLieu/NHAN_CHINH/chuan_bi_thuc_nghiem/split_groups.json'
    original=read(original_path)
    if digest(original_path)!=source['source_files'][str(original_path.relative_to(root))]:
        raise ValueError('Historical 3.2 source groups differ from the recorded source manifest.')
    old_path=root/'05_KetQuaThucNghiem/00_GiaiDoanCu_v2/eduvqa_vn_v2_with_splits.json'
    # Chỉ cần mã ảnh và tên tập để tra lịch sử phân chia.
    historical=[{'image_id':r['image_id'],'split':r['split']} for r in read(old_path)]
    if set(groups)!=set(original):raise ValueError('Current/source group sets differ.')
    image_group={};number_groups=defaultdict(set)
    for group,v in groups.items():
        if sorted(v['image_ids'])!=sorted(original[group]['image_ids']):raise ValueError('Group membership changed.')
        for image in v['image_ids']:
            if image in image_group:raise ValueError('Image belongs to multiple groups.')
            image_group[image]=group;number_groups[str(int(image.split('_')[1]))].add(group)
    if any(len(v)>1 for v in number_groups.values()):raise ValueError('Ambiguous historical numeric image mapping.')
    reasons=defaultdict(set);old_exposure=defaultdict(set)
    for group,v in original.items():
        if v['split']=='validation':reasons[group].add('3.2_validation_lexical_score_already_inspected')
    for row in historical:
        match=re.match(r'physic_(\d+)_',row['image_id'])
        if not match or str(int(match[1])) not in number_groups:continue
        group=next(iter(number_groups[str(int(match[1]))]));old_exposure[group].add(row['split'])
        if row['split'] in {'validation','test'}:reasons[group].add('legacy_'+row['split']+'_development_or_diagnostic')
    rebuilt={g:sorted(v) for g,v in sorted(reasons.items())}
    if rebuilt!=design['known_development_exclusions']:raise ValueError('66-group exclusion ledger cannot be reconstructed.')
    for g,v in groups.items():
        if sorted(v['excluded_from_new_test_reasons'])!=rebuilt.get(g,[]):raise ValueError('Exclusion annotations differ.')
        if g in rebuilt and v['split']=='test':raise ValueError('Previously evaluated group entered current Test.')
    images=read(image_path)['images'];by_path={r['image_path']:r for r in images}
    if len(by_path)!=len(images):raise ValueError('Duplicate active image paths.')
    owners={};ids={};counts={};assignment=[]
    inputs=[]
    for split in ['train','validation','test']:
        # Dùng mã và thông tin ảnh để tránh đưa nhãn vào bước kiểm tra đầu vào.
        path=release_file(splits/f'{split}_inputs.jsonl',manifest_path,manifest)
        inputs.append(path)
        records=[json.loads(line) for line in path.read_text().splitlines() if line.strip()]
        keys={r['id'] for r in records}
        if len(keys)!=len(records) or any(keys&v for v in ids.values()):raise ValueError('QA IDs overlap or repeat.')
        ids[split]=keys;gs=set();imids=set()
        for row in records:
            im=by_path[row['image']];g=image_group[im['image_id']]
            if groups[g]['split']!=split:raise ValueError('Input membership differs from group allocation.')
            gs.add(g);imids.add(im['image_id'])
            for key in [('group',g),('image',im['image_id']),('hash',im['sha256'])]:
                if key in owners and owners[key]!=split:raise ValueError('Cross-split leakage: '+str(key))
                owners[key]=split
        counts[split]={'qa':len(records),'images':len(imids),'groups':len(gs)}
    expected={split:{k:summary[split][k] for k in ('qa','images','groups')} for split in counts}
    # Giữ cả những nhóm đã phân bổ nhưng không còn câu hỏi sau khi lọc.
    allocated_groups=Counter(v['split'] for v in groups.values())
    summary_basis={s:dict(v,groups=allocated_groups[s]) for s,v in counts.items()}
    if summary_basis!=expected or {s:v['qa'] for s,v in counts.items()}!=manifest['split_qa']:
        raise ValueError('Active split counts differ from the release summary or manifest.')
    for g,v in groups.items():
        assignment.append({'group_id':g,'current_split':v['split'],'image_ids':v['image_ids'],
            'split_3_2':original[g]['split'],'legacy_v2_splits':sorted(old_exposure[g]),
            'excluded_from_test':g in rebuilt,'exclusion_reasons':rebuilt.get(g,[]),
            'legacy_exposure_recorded':v['legacy_exposure_recorded']})
    before_types={k.split(':',1)[1]:v for k,v in design['feature_totals'].items() if k.startswith('question_type:')}
    coverage={}
    for field in ['by_book','by_topic','by_question_type','by_answer_type']:
        categories=set().union(*(set(s[field]) for s in summary.values()))
        coverage[field]={split:sorted(k for k in categories if s[field].get(k,0)<=0)
                         for split,s in summary.items()}
    if any(missing for splits in coverage.values() for missing in splits.values()):
        raise ValueError('A current metadata category has no representation in a split.')
    current_types=Counter()
    for s in summary.values():current_types.update(s['by_question_type'])
    result={'release':active['release'],'counts':counts,'allocated_groups':dict(allocated_groups),
        'reconstructed_excluded_groups':len(rebuilt),'excluded_in_test':0,
        'old_reason_counts':dict(Counter(r for rs in rebuilt.values() for r in rs)),
        'test_groups_with_old_train_records':sum(v['current_split']=='test' and 'train' in v['legacy_v2_splits'] for v in assignment),
        'test_groups_with_recorded_exposure':sum(v['current_split']=='test' and bool(v['legacy_exposure_recorded']) for v in assignment),
        'history_completeness':'known recorded use only; not proof of globally unseen sources or complete developer memory',
        'weights':design['weights'],'recorded_scipy_version':design['scipy_version'],
        'solver_status':design['solver_status'],'solver_message':design['solver_message'],
        'relative_gap':design['relative_gap'],'time_limit_seconds':design['time_limit_seconds'],
        'global_optimality_proven':False,'milp_rerun':False,
        'allocation_snapshot_question_type_counts':before_types,'current_question_type_counts':dict(current_types),
        'metadata_revisions_changed_marginal_counts':before_types!=dict(current_types),
        'category_coverage_missing':coverage,
        'test_reference_files_parsed':False,'test_predictions_used':False,
        'source_sha256':{str(p.relative_to(root)):digest(p) for p in [
            original_path,old_path,base/'split_design.json',base/'split_groups.json',
            manifest_path,image_path,summary_path,*inputs]}}
    try:
        import scipy
        from scipy.optimize._highspy import _core
        result['current_scipy_version']=scipy.__version__
        result['currently_installed_highs_version']='.'.join(str(getattr(_core,'HIGHS_VERSION_'+x)) for x in ['MAJOR','MINOR','PATCH'])
        result['original_highs_binary_identity_proven']=False
    except ImportError:result['currently_installed_highs_version']=None
    return result,assignment


def proportional_quotas(strata,n):
    """Chia số mẫu theo tỉ lệ kích thước từng tầng, bảo đảm mỗi tầng có đại diện."""
    if not 0<n<=sum(len(v) for v in strata.values()) or n<len(strata):raise ValueError('Sample too small for nonempty strata.')
    sizes={k:len(v) for k,v in strata.items()};total=sum(sizes.values());q={k:1 for k in strata}
    while sum(q.values())<n:
        available=[k for k in q if q[k]<sizes[k]]
        chosen=max(available,key=lambda k:(n*sizes[k]/total-q[k],k))
        q[chosen]+=1
    return q


def select_label_audit(rows,images,n_random=40,n_risk=20,seed=SEED):
    """Chọn mẫu ngẫu nhiên và mẫu có nguy cơ sai nhãn từ Train và Validation theo giới hạn mỗi ảnh."""
    if not rows or any(r['split'] not in {'train','validation'} for r in rows):raise ValueError('Label audit is development-only.')
    if len({r['id'] for r in rows})!=len(rows):raise ValueError('Duplicate label IDs.')
    image_map={r['image_id']:r for r in images};strata=defaultdict(list)
    for r in rows:strata[image_map[r['image_id']]['book_code']+'|'+r['question_type']].append(r)
    quotas=proportional_quotas(strata,n_random);rng=random.Random(seed);random_ids=[];sampling=[]
    for k in sorted(strata):
        items=sorted(strata[k],key=lambda r:r['id']);selected=rng.sample(items,quotas[k]);random_ids.extend(r['id'] for r in selected)
        sampling.append({'stratum':k,'population':len(items),'sample':quotas[k],'inclusion_probability':quotas[k]/len(items)})
    selected_set=set(random_ids);risks=[]
    for r in sorted(rows,key=lambda r:r['id']):
        if r['id'] in selected_set:continue
        risk=[]
        if r['question_type'] in {'physics_reasoning','calculation','graph_reading'}:risk.append('reasoning_calculation_or_graph')
        if image_map[r['image_id']]['source_status']=='partial_match':risk.append('partial_source_match')
        if r.get('numeric'):risk.append('numeric_unit_or_tolerance')
        if r.get('reading_requirements'):risk.append('explicit_reading_requirement')
        if r.get('issues') or image_map[r['image_id']].get('issues'):risk.append('recorded_issue')
        risks.append((len(risk),rng.random(),r,risk))
    counts=Counter();risk_rows=[]
    for _,_,r,risk in sorted(risks,key=lambda x:(-x[0],x[1])):
        if counts[r['image_id']]>=2:continue
        risk_rows.append({'id':r['id'],'risks':risk});counts[r['image_id']]+=1
        if len(risk_rows)==n_risk:break
    if len(risk_rows)!=n_risk:raise ValueError('Not enough risk cases under the image cap.')
    return {'seed':seed,'population':len(rows),'random_ids':random_ids,'risk_cases':risk_rows,'strata':sampling,
            'test_used':False,'random_estimation_scope':'771 development QA only; stratified weights and image/group dependence required',
            'risk_estimation_scope':'purposive error finding only; no population error-rate claim'}


def export_label_audit(root,output):
    """Xuất hồ sơ để người duyệt kiểm tra nhãn, kèm mã băm của các tệp."""
    root=Path(root);output=Path(output)
    if output.exists():raise ValueError('Use a new audit version; do not overwrite human work.')
    base=root/'03_DuLieu/THUC_NGHIEM_CHINH';active=read(base/'active_experiment_release.json')
    manifest_path=root/active['manifest'];manifest=read(manifest_path)
    if manifest['release']!=active['release']:raise ValueError('Active release identity differs.')
    rows=[];source_files=[]
    for split in ['train','validation']:
        p=release_file(root/active['references_directory']/(split+'_references.jsonl'),manifest_path,manifest)
        source_files.append(p)
        rows.extend(json.loads(line) for line in p.read_text().splitlines() if line.strip())
    image_path=release_file(root/active['images'],manifest_path,manifest)
    source_files.extend([manifest_path,image_path])
    images=read(image_path)['images'];im={r['image_id']:r for r in images}
    selection=select_label_audit(rows,images);selected=set(selection['random_ids'])|{r['id'] for r in selection['risk_cases']}
    by_id={r['id']:r for r in rows};blind=[];private=[]
    for i,qa in enumerate(sorted(selected)):
        row=by_id[qa];image=im[row['image_id']];anonymous=f'LA{i+1:03d}'
        blind.append({'audit_id':anonymous,'qa_id':qa,'split':row['split'],'image_path':image['image_path'],
            'image_sha256':image['sha256'],'question':row['question'],'independent_answer':None,
            'independent_reasoning':None,'source_consulted':None,'reviewer':None,'reviewed_at':None,
            'prior_involvement_disclosed':None,'status':'pending'})
        private.append({'audit_id':anonymous,'qa_id':qa,'sample_component':'random' if qa in selection['random_ids'] else 'risk',
            'reference':row,'source':{k:image.get(k) for k in ['book_code','source_pdf','source_pdf_page_1based','source_printed_page','source_figure','source_status']},
            'comparison_decision':None,'adjudicator':None,'adjudicated_at':None})
    output.mkdir(parents=True)
    write(output/'selection.json',selection);write(output/'blind_review.json',blind);write(output/'private_reference_key.json',private)
    with (output/'blind_review.tsv').open('w',encoding='utf-8-sig',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=list(blind[0]),delimiter='\t');writer.writeheader();writer.writerows(blind)
    write(output/'manifest.json',{'purpose':'pending independent development label audit; no new approval',
        'random_n':len(selection['random_ids']),'risk_n':len(selection['risk_cases']),
        'files':{p.name:digest(p) for p in output.iterdir() if p.is_file()},
        'source_sha256':{str(p.relative_to(root)):digest(p) for p in source_files},'test_used':False})
    return selection


def main():
    """Ghi kết quả kiểm tra lịch sử chia tập và xuất hồ sơ duyệt nhãn nếu được yêu cầu."""
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--output',type=Path,required=True)
    p.add_argument('--export-label-audit',type=Path);a=p.parse_args()
    if a.output.exists():p.error('Use a new report output.')
    report,groups=split_history_audit();write(a.output,dict(report,group_history=groups))
    if a.export_label_audit:export_label_audit(ROOT,a.export_label_audit)


if __name__=='__main__':main()
