"""Chia câu hỏi theo nhóm nguồn và siêu dữ liệu, rồi xuất các tập và dữ liệu huấn luyện."""
from collections import Counter, defaultdict
from copy import deepcopy
from hashlib import sha256
import json
from pathlib import Path
import random
import re

ROOT = Path(__file__).resolve().parents[2]
SOURCE = ROOT / '03_DuLieu/NHAN_CHINH'
OUT = ROOT / '03_DuLieu/THUC_NGHIEM_CHINH'
VERSION = '4.0-experiment-restart'
SPLITS = ('train', 'validation', 'test')
RATIOS = (0.70, 0.15, 0.15)
TOPICS = ('thermal', 'ideal_gas', 'magnetism', 'nuclear')


def read(p):
    """Đọc dữ liệu từ tệp JSON mã hóa UTF-8."""
    return json.loads(Path(p).read_text(encoding='utf-8'))


def digest(p):
    """Tính SHA-256 của tệp nguồn."""
    return sha256(Path(p).read_bytes()).hexdigest()


def write(p, value):
    """Tạo thư mục cha và ghi giá trị dưới dạng JSON có dấu tiếng Việt."""
    p = Path(p)
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(value, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')


def image_topic(im):
    """Lấy chủ đề theo chương sách chứa hình."""
    book, page = im['book_code'], im['source_printed_page']
    if book == 'cd':
        match = re.search(r'_c([1-4])_', im['image_id'])
        if match:
            chapter = int(match[1])
        elif im['image_id'] == 'physic_291_cd_unverified_pickup_guitar':
            chapter = 3  # Hình 3.13 của bộ Cánh Diều thuộc phần cảm ứng điện từ.
        else:
            raise ValueError('Unmapped CD chapter: ' + im['image_id'])
    elif book == 'kntt':
        chapter = 1 if page < 33 else 2 if page < 55 else 3 if page < 90 else 4
    elif book == 'ctst':
        chapter = 1 if page < 37 else 2 if page < 59 else 3 if page < 94 else 4
    else:
        raise ValueError('Unknown book')
    return TOPICS[chapter - 1]


def known_development_groups(groups):
    """Giữ các nguồn từng dùng để đánh giá ngoài tập Test mới. Nguồn từng thuộc Train được xử lí theo quy ước của lượt khởi tạo từ mô hình nền."""
    image_group = {i: g for g, v in groups.items() for i in v['image_ids']}
    number_group = {str(int(i.split('_')[1])): g for i, g in image_group.items()}
    reasons = defaultdict(set)
    for g, v in groups.items():
        if v['split'] == 'validation':
            reasons[g].add('3.2_validation_lexical_score_already_inspected')
    old = read(ROOT / '05_KetQuaThucNghiem/00_GiaiDoanCu_v2/eduvqa_vn_v2_with_splits.json')
    for row in old:
        if row['split'] not in ('validation', 'test'):
            continue
        m = re.match(r'physic_(\d+)_', row['image_id'])
        if m and str(int(m[1])) in number_group:
            reasons[number_group[str(int(m[1]))]].add('legacy_' + row['split'] + '_development_or_diagnostic')
    return {g: sorted(v) for g, v in sorted(reasons.items())}


def allocate(groups, features, exclusions, time_limit=45):
    """Giải bài toán tối ưu nguyên để giữ nguyên từng nhóm và giảm độ lệch phân bố. Khi hết giờ, chỉ ghi nhận mức khả thi mà bộ giải đã xác nhận."""
    import numpy as np
    import scipy
    from scipy.optimize import milp, Bounds, LinearConstraint
    from scipy.sparse import lil_matrix

    ids = sorted(groups)
    keys = sorted({k for f in features.values() for k in f})
    n, m = len(ids), len(keys)
    counts = [round(RATIOS[1]*n), round(RATIOS[2]*n)]
    capacities = [n - sum(counts), *counts]
    totals = {k: sum(features[g].get(k, 0) for g in ids) for k in keys}
    nx = n*3
    size = nx + m*3
    rows, lower, upper = [], [], []
    def add(entries, lo, hi):
        """Thêm một hàng ràng buộc cùng cận dưới và cận trên của hàng đó."""
        rows.append(entries); lower.append(lo); upper.append(hi)
    for i in range(n):
        add({i*3+s: 1. for s in range(3)}, 1., 1.)
    for s in range(3):
        add({i*3+s: 1. for i in range(n)}, capacities[s], capacities[s])
    c = np.zeros(size)
    rng = random.Random(42)
    c[:nx] = [rng.random()*1e-8 for _ in range(nx)]  # Phá hòa bằng siêu dữ liệu cố định để có thể lặp lại cách chia.
    for j, key in enumerate(keys):
        category = key.split(':')[0]
        weight = {'qa': 4., 'images': 1., 'book': 3., 'topic': 3.,
                  'question_type': 1., 'answer_type': 1., 'book_topic': .5}[category]
        for s in range(3):
            d = nx+j*3+s
            target = totals[key]*RATIOS[s]
            c[d] = weight/max(target, 1.)
            coeff = {i*3+s: features[g].get(key, 0) for i, g in enumerate(ids)
                     if features[g].get(key, 0)}
            add(dict(coeff, **{}) | {d: -1.}, -np.inf, target)
            add({i: -v for i, v in coeff.items()} | {d: -1.}, -np.inf, -target)
        if category in ('book', 'topic', 'question_type', 'answer_type'):
            # Mỗi tập cần đủ nhóm nguồn cho từng loại.
            eligible = [i for i, g in enumerate(ids) if features[g].get(key, 0)]
            if len(eligible) >= 3:
                for s in range(3):
                    add({i*3+s: 1. for i in eligible}, 1., np.inf)
    mat = lil_matrix((len(rows), size))
    for j, row in enumerate(rows):
        for i, v in row.items(): mat[j, i] = v
    lb = np.zeros(size); ub = np.full(size, np.inf); ub[:nx] = 1.
    for i, g in enumerate(ids):
        if g in exclusions: ub[i*3+2] = 0.
    result = milp(c, integrality=np.r_[np.ones(nx), np.zeros(size-nx)],
                  bounds=Bounds(lb, ub),
                  constraints=LinearConstraint(mat.tocsr(), np.array(lower), np.array(upper)),
                  options={'time_limit': time_limit, 'mip_rel_gap': .02})
    if result.x is None:
        raise RuntimeError('No feasible split: ' + str(result.message))
    x = result.x[:nx].reshape(n, 3)
    if not np.allclose(x, np.round(x), atol=1e-5):
        raise RuntimeError('Non-integral split; refusing export')
    assignment = {g: SPLITS[int(x[i].argmax())] for i, g in enumerate(ids)}
    return assignment, {'algorithm': 'custom_group_MILP_weighted_marginal_absolute_deviation',
        'scipy_version': scipy.__version__, 'seed': 42, 'group_capacities': capacities,
        'time_limit_seconds': time_limit, 'solver_status': int(result.status),
        'solver_message': result.message, 'objective': float(result.fun),
        'relative_gap': float(result.mip_gap), 'uses_model_scores': False,
        'globally_optimal_claim': bool(result.status == 0 and result.mip_gap == 0),
        'feature_totals': totals,
        'weights': {'qa':4, 'images':1, 'book':3, 'topic':3, 'question_type':1,
                    'answer_type':1, 'book_topic':.5}}


def build():
    """Dựng bản dữ liệu đã chia tập và lưu mã băm nguồn, dừng nếu bản chuẩn bị đã tồn tại."""
    if (OUT/'qa_reviewed.json').exists():
        raise ValueError('Version exists; never overwrite a prepared release')
    qa = read(SOURCE/'qa_reviewed.json')
    images = read(SOURCE/'images.json')['images']
    groups = read(SOURCE/'chuan_bi_thuc_nghiem/split_groups.json')
    image_map = {i['image_id']: i for i in images}
    image_group = {i:g for g,v in groups.items() for i in v['image_ids']}
    features = {g:Counter(images=len(v['image_ids'])) for g,v in groups.items()}
    for row in qa:
        im = image_map[row['image_id']]; f = features[image_group[row['image_id']]]
        f.update(['qa', 'book:'+im['book_code'], 'topic:'+image_topic(im),
                  'question_type:'+row['question_type'], 'answer_type:'+row['answer_type'],
                  'book_topic:'+im['book_code']+':'+image_topic(im)])
    exclusions = known_development_groups(groups)
    assignment, allocation = allocate(groups, features, exclusions)
    current = deepcopy(qa)
    for row in current:
        row['schema_version'] = VERSION
        row['split'] = assignment[image_group[row['image_id']]]
    write(OUT/'qa_reviewed.json', current)
    write(OUT/'images.json', read(SOURCE/'images.json'))
    schema = read(SOURCE/'qa_reviewed.schema.json')
    schema['items']['properties']['schema_version'] = {'const':VERSION}
    schema['title'] = 'EduVQA 4.0: unchanged authored content, versioned resplit'
    write(OUT/'qa_reviewed.schema.json', schema)
    policy = read(SOURCE/'chuan_bi_thuc_nghiem/answer_policy.json')
    policy['version'] = '4.0-strict-em-and-conservative-auxiliary'
    for row in current:
        if row['answer_type'] == 'boolean':
            answer = row['answer'].strip().rstrip('.').casefold()
            if answer in ('có', 'đúng'): target = True
            elif answer in ('không', 'sai') or answer.startswith('không đủ dữ kiện'): target = False
            else: raise ValueError('Unreviewed boolean reference: '+row['id'])
            policy['by_qa'][row['id']]['boolean_target'] = target
    write(OUT/'answer_policy.json', policy)
    topic_doc = {'method':'book_chapter_membership_from_inspected_TOC_and_existing_source_metadata',
        'not_claimed':'per-question topic verification or unseen-lesson generalization',
        'evidence':{'kntt':{'toc_pdf_page':6,'printed_chapter_starts':[5,33,55,90]},
                    'ctst':{'toc_pdf_page':6,'printed_chapter_starts':[5,37,59,94]},
                    'cd':{'rule':'existing source chapter c1..c4, with verified pickup-guitar exception'}},
        'by_image':{im['image_id']:{'topic':image_topic(im),'book_code':im['book_code'],
                    'source_pdf':im['source_pdf'],'printed_page':im['source_printed_page']} for im in images}}
    write(OUT/'image_topics.json', topic_doc)
    write(OUT/'split_groups.json', {g:{'image_ids':v['image_ids'],'split':assignment[g],
        'legacy_exposure_recorded':v['historical_exposure'],
        'excluded_from_new_test_reasons':exclusions.get(g,[])} for g,v in groups.items()})
    write(OUT/'split_design.json', dict(allocation, known_development_exclusions=exclusions,
        legacy_train_allowed_in_holdouts=True, cold_pretrained_initialization_required=True,
        test_claim='prospective frozen holdout; historical exposure disclosed, not proven globally unseen'))
    summary = {}
    trainer = []
    for row in current:
        im=image_map[row['image_id']]; g=image_group[row['image_id']]
        reviewed = bool(row['review_events']) and all(v['decision']=='keep' for v in row['review_events'])
        trainer.append({'id':row['id'],'dataset':'eduvqa','language':'vi','split':row['split'],
            'image_id':row['image_id'],'image_path':im['image_path'],'image_sha256':im['sha256'],
            'source_group_id':g,'question':row['question'],'answer':row['answer'],
            'explanation':row['explanation'],'answer_type':row['answer_type'],'numeric':row['numeric'],
            'scoring_contract':'eduvqa-v4','scoring_policy':policy['by_qa'][row['id']],
            'human_reviewed':reviewed,'reviewer_count':len({v['reviewer'] for v in row['review_events']}),
            'reviewers':sorted({v['reviewer'] for v in row['review_events']}),
            'content_review_scope':'original question/answer/explanation; no invented new approval',
            'metadata_reapproval_pending':bool(row['revision_events']),
            'translation_reviewed':False})
    for split in SPLITS:
        rows = [q for q in current if q['split']==split]
        gs = [g for g,s in assignment.items() if s==split]
        ids = {q['image_id'] for q in rows}
        summary[split] = {'qa':len(rows),'groups':len(gs),'images':len(ids),
            'by_book':dict(Counter(image_map[q['image_id']]['book_code'] for q in rows)),
            'by_topic':dict(Counter(image_topic(image_map[q['image_id']]) for q in rows)),
            'by_question_type':dict(Counter(q['question_type'] for q in rows)),
            'by_answer_type':dict(Counter(q['answer_type'] for q in rows))}
        inputs = [{'id':q['id'],'image':image_map[q['image_id']]['image_path'],
                   'question':q['question']} for q in rows]
        refs = [dict(q,source_group_id=image_group[q['image_id']]) for q in rows]
        for kind,values in [('inputs',inputs),('references',refs)]:
            path=OUT/'splits'/f'{split}_{kind}.jsonl';path.parent.mkdir(exist_ok=True)
            path.write_text(''.join(json.dumps(v,ensure_ascii=False)+'\n' for v in values))
    write(OUT/'split_summary.json', summary)
    write(OUT/'trainer/train_validation_vi.json', [r for r in trainer if r['split']!='test'])
    # Lưu nhãn riêng để tệp suy luận chỉ mang thông tin đầu vào.
    write(OUT/'trainer/test_inputs_vi.json', [{k:r[k] for k in
        ('id','dataset','language','split','image_id','image_path','image_sha256','source_group_id','question')}
        for r in trainer if r['split']=='test'])
    write(OUT/'trainer/test_references_vi.json',[r for r in trainer if r['split']=='test'])
    write(OUT/'source_manifest.json', {'version':VERSION,
        'source_files':{str(p.relative_to(ROOT)):digest(p) for p in
            [SOURCE/'qa_reviewed.json',SOURCE/'images.json',SOURCE/'release_manifest.json',
             SOURCE/'chuan_bi_thuc_nghiem/split_groups.json']},
        'content_fields_unchanged':['question','answer','explanation','numeric','knowledge_facts',
            'visual_facts','required_visual_fact_ids','review_events','revision_events'],
        'changed_fields':['split','schema_version'],
        'human_reapproval_added':False,'model_inference_performed':False})
    print(json.dumps(summary,ensure_ascii=False),flush=True)


if __name__=='__main__':build()
