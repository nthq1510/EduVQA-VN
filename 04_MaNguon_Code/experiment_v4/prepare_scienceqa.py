"""Ghép các hàng Parquet với mã chính thức của ScienceQA rồi xuất dữ liệu và thống kê lọc ảnh."""
from collections import Counter, defaultdict
from hashlib import sha256
from io import BytesIO
import json
from pathlib import Path
import sys

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from experiment_v4.prepare import ROOT, OUT, read, write, digest


def build():
    """Lọc mẫu ScienceQA từ các tệp Parquet, xuất ảnh và ghi báo cáo chuẩn bị dữ liệu."""
    import pyarrow.parquet as pq
    from PIL import Image
    source = ROOT/'03_DuLieu/NGUON_BEN_NGOAI/ScienceQA'
    target = OUT/'scienceqa'
    if (target/'train_validation.json').exists():
        raise ValueError('ScienceQA release already exists')
    upstream = ROOT/'05_KetQuaThucNghiem/finetune_audit_2026-10-19/upstream'
    problems, splits = read(upstream/'scienceqa_problems.json'), read(upstream/'scienceqa_pid_splits.json')
    official, stats, owners = [], {}, defaultdict(set)
    paths = {}
    fields = ['question','choices','answer','hint','lecture','solution','grade','task','subject','topic','category','skill']
    for split, key in [('train','train'),('validation','val'),('test','test')]:
        path=source/'parquet'/f'{split}.parquet';data=pq.read_table(path).to_pylist()
        if len(data)!=len(splits[key]):raise ValueError('Official row count mismatch')
        count=0
        for item,pid in zip(data,splits[key]):
            original=problems[pid]
            if any(item[f]!=original[f] for f in fields):
                raise ValueError(f'Official ID mapping differs: {split}/{pid}')
            if item['image'] is None:
                if original['image']:raise ValueError('Source image mismatch')
                continue
            with Image.open(BytesIO(item['image']['bytes'])) as img:
                img=img.convert('RGB')
                pixels=sha256(str(img.size).encode()+img.tobytes()).hexdigest()
                output=source/'images'/f'{pixels}.png'
                if not output.exists():output.parent.mkdir(parents=True,exist_ok=True);img.save(output)
            path_hash=digest(output);owners[pixels].add(split);count+=1
            official.append({'id':f'scienceqa_{pid}','official_problem_id':str(pid),
                'dataset':'scienceqa','language':'en','split':split,
                'image_path':str(output.relative_to(ROOT)), 'image_sha256':path_hash,
                'source_group_id':'scienceqa_image_'+pixels,
                'question':item['question'],'choices':item['choices'],'hint':item['hint'],
                'answer':chr(65+item['answer']),'answer_type':'choice',
                'explanation':item['solution'],'lecture':item['lecture'],
                'subject':item['subject'],'topic':item['topic'],
                'human_reviewed':False,'reviewer_count':0,'reviewers':[],
                'annotation_provenance':'ScienceQA published source; no new team approval claimed',
                'target_policy':'solution_only; lecture never provided as inference input'})
        stats[split]={'official_all':len(data),'image_bearing':count,'parquet_sha256':digest(path)}
    # Giữ danh sách gốc để có thể đối chiếu với biến thể đã lọc trùng.
    write(target/'official_image_subset.json',official)
    seen, filtered, removals = set(), [], []
    for split in ('train','validation','test'):
        rows=[r for r in official if r['split']==split]
        for row in rows:
            if row['source_group_id'] in seen:
                removals.append({'id':row['id'],'split':split,'reason':'same_RGB_image_in_earlier_split'})
            else:filtered.append(row)
        seen.update(r['source_group_id'] for r in rows)
    # Loại phần bài giảng vì nội dung này có thể tiết lộ lời giải.
    for row in filtered:row.pop('lecture',None)
    write(target/'train_validation.json',[r for r in filtered if r['split']!='test'])
    write(target/'test_references.json',[r for r in filtered if r['split']=='test'])
    write(target/'test_inputs.json',[{k:r[k] for k in
        ('id','dataset','language','split','image_path','image_sha256','source_group_id','question','choices','hint')}
        for r in filtered if r['split']=='test'])
    write(target/'preparation_report.json',{'source_dataset':'derek-thomas/ScienceQA',
        'download_urls':{s:f'https://huggingface.co/api/datasets/derek-thomas/ScienceQA/parquet/default/{s}/0.parquet'
                         for s in ('train','validation','test')},
        'official_sources':{'problems_sha256':digest(upstream/'scienceqa_problems.json'),
                            'pid_splits_sha256':digest(upstream/'scienceqa_pid_splits.json')},
        'all_fields_matched_to_official_order':True,'official':stats,
        'cross_split_RGB_images':sum(len(v)>1 for v in owners.values()),
        'filtered_counts':dict(Counter(r['split'] for r in filtered)),
        'removed_rows':removals,'filter_priority':['train','validation','test'],
        'variant_name':'ScienceQA image-bearing, cross-split-image-disjoint subset',
        'benchmark_claim':'Filtered variant; not the full official ScienceQA score.',
        'license':'CC BY-NC-SA 4.0, per dataset project page; preserve attribution and source terms.'})
    print(json.dumps({'image_bearing':{k:v['image_bearing'] for k,v in stats.items()},
                      'filtered':dict(Counter(r['split'] for r in filtered)),
                      'removed':len(removals)},ensure_ascii=False),flush=True)


if __name__=='__main__':build()
