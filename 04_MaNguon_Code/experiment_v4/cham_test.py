"""Chấm các dự đoán đã lưu ở mức A và C. Xuất bảng kết quả, so sánh theo nhóm nguồn và ví dụ để đọc lại."""
from __future__ import annotations
import argparse
import csv
import json
import math
import random
import statistics
import sys
from collections import Counter, defaultdict
from hashlib import sha256
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(HERE.parent))
from experiment_v4.metrics import score_rows
from experiment_v4.scoring import CANDIDATE_V4_SCORER, normalize_text, expresses_insufficiency
from experiment_v4.reporting import paired_cluster_bootstrap
from experiment_v4.en_canonical_v4 import choice_options
from experiment_v4.diagnostics import majority_map
from experiment_v4.score_levels import NAME, parse_name, check_sidecar, mcnemar_exact, wilson
from experiment_v4 import text_metrics

REL = ROOT / '03_DuLieu/THUC_NGHIEM_CHINH/releases/4.3_sgk_fix'
REF_VI = REL / 'splits/test_references.jsonl'
REF_EN = ROOT / '08_ChuanBi_Mac_2026-11-01/03_Dich_Chuan_Test/tham_chieu_en_muc_A_2026-11-26/test_references_en_v2.jsonl'
PINNED = {REF_VI: 'a15d1e0c3bd7c2df', REF_EN: '8fff724003b522e3'}
TRAIN = REL / 'trainer/train_validation_en_reviewed.json'
QA = REL / 'qa_reviewed.json'
HISTORY = ROOT / '06_BaoCao/03_KeHoach_va_RaSoat/chot_giao_thuc_2026-10-29/lich_su_234_nhom.csv'
KEY = ROOT / '08_ChuanBi_Mac_2026-11-01/02_Kiem_Nhan_Doc_Lap/phieu_giao_vien_tra_2026-11-26/key_4_3_dung_cho_doi_chieu.json'
TEACHER = ROOT / '08_ChuanBi_Mac_2026-11-01/02_Kiem_Nhan_Doc_Lap/phieu_giao_vien_tra_2026-11-26/PHIEU_gop_137_theo_anh_4_3.csv'
RUBRIC = ROOT / '05_KetQuaThucNghiem/01_Chay_GPU/Goi_r28_Test/khoa_truoc_khi_chay/cau_rubric_30.json'
N_RESAMPLES, SEED = 2000, 42


def read(p):
    """Đọc dữ liệu JSON từ tệp UTF-8."""
    return json.loads(Path(p).read_text(encoding='utf-8'))
def jsonl(p):
    """Giải mã từng dòng JSON có nội dung và trả về danh sách bản ghi."""
    return [json.loads(x) for x in Path(p).read_text(encoding='utf-8').splitlines() if x.strip()]
def digest(p):
    """Tính mã SHA-256 của tệp để đối chiếu nội dung."""
    return sha256(Path(p).read_bytes()).hexdigest()
def vn(x, d=1):
    """Định dạng số với dấu phẩy thập phân và dùng dấu gạch cho giá trị thiếu."""
    return '–' if x is None else f'{x:.{d}f}'.replace('.', ',')


def write_csv(path, rows):
    """Tạo mới tệp CSV với tên cột lấy từ bản ghi đầu tiên."""
    fields = list(rows[0]) if rows else ['empty']
    with open(path, 'x', newline='', encoding='utf-8-sig') as f:
        w = csv.DictWriter(f, fields); w.writeheader(); w.writerows(rows)


def score(preds, refs, lang):
    """Tạo bản ghi từng câu với các trường cần cho phép lấy mẫu lại."""
    summary = score_rows(refs, preds, scorer_revision=CANDIDATE_V4_SCORER, reference_language=lang)
    by = {r['id']: r for r in refs}; pred = {p['id']: p for p in preds}
    return [dict(id=s['id'], split='test', source_group_id=by[s['id']]['source_group_id'],
                 question_type=by[s['id']]['question_type'], primary_correct=int(bool(s['primary_correct'])),
                 exact_match=int(s['exact_match']), canonical_exact_match=int(s['canonical_exact_match']),
                 token_f1=float(s['token_f1']), error=pred[s['id']].get('error'), prediction=pred[s['id']].get('parsed_answer', ''),
                 explanation=pred[s['id']].get('parsed_explanation', ''), gold=by[s['id']]['answer'])
            for s in summary['scores']]


def pct(records, field='primary_correct'):
    """Tính phần trăm từ giá trị trung bình của trường điểm trên tất cả bản ghi."""
    return 100 * sum(r[field] for r in records) / len(records)


def cluster_boot(left, right, field='primary_correct'):
    """Lấy mẫu lại các nhóm nguồn theo cặp để ước lượng khoảng tin cậy của chênh lệch."""
    lv, rv = {k: v for k, v in left.items()}, {k: v for k, v in right.items()}
    if lv.keys() != rv.keys(): raise ValueError('Different questions.')
    groups = defaultdict(list)
    for qid, (g, a) in lv.items():
        groups[g].append(a - rv[qid][1])
    totals = [(sum(v), len(v)) for _, v in sorted(groups.items())]
    rng = random.Random(SEED); reps = []
    for _ in range(N_RESAMPLES):
        s = rng.choices(totals, k=len(totals)); reps.append(100 * sum(a for a, _ in s) / sum(n for _, n in s))
    reps.sort()
    q = lambda p: reps[min(len(reps) - 1, max(0, int(round(p * (len(reps) - 1)))))]
    return dict(diff_pp=100 * sum(a for a, _ in totals) / sum(n for _, n in totals), ci_low=q(.025), ci_high=q(.975),
                groups=len(totals), n=sum(n for _, n in totals))


def averaged(runs, field='primary_correct'):
    """Ghép mỗi mã câu với nhóm nguồn và điểm trung bình qua các lượt chạy."""
    out = {}
    for recs in zip(*[sorted(r, key=lambda x: x['id']) for r in runs]):
        out[recs[0]['id']] = (recs[0]['source_group_id'], sum(x[field] for x in recs) / len(recs))
    return out


def main():
    """Chấm các tệp dự đoán Test và xuất bảng điểm cùng các so sánh giữa cấu hình."""
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--runs', type=Path, required=True)
    p.add_argument('--output', type=Path, required=True)
    a = p.parse_args()
    if a.output.exists(): raise SystemExit('Output exists; choose a new directory.')
    for path, prefix in PINNED.items():
        if not digest(path).startswith(prefix): raise SystemExit(f'Reference file changed: {path}')
    # Quy tắc chốt trước suy luận bổ sung cách chấm câu thiếu dữ kiện.
    # Dùng nhãn tiếng Việt để nhận cùng quy tắc như trên Train và Validation.
    # Nếu thiếu quy tắc, bộ chấm có thể bác chính câu tham chiếu.
    refs = {'C': [dict(r, scoring_policy=({'boolean_target': False} if r['answer_type'] == 'boolean'
                                          and expresses_insufficiency(r['answer']) else (r.get('scoring_policy') or {})))
                  for r in jsonl(REF_VI)]}
    en = {r['id']: r for r in jsonl(REF_EN)}
    # Ở mức A, bộ chấm cần cả câu hỏi tiếng Anh để nhận hai phương án trong câu hỏi lựa chọn.
    refs['A'] = [dict(r, answer=en[r['id']]['answer'], question=en[r['id']]['question']) for r in refs['C']]
    if any(r['question'] == v['question'] for r, v in zip(refs['A'], refs['C'])):
        raise SystemExit('Level A references must carry the English question.')
    for level, lang in (('A', 'en'), ('C', 'vi')):   # Tự đối chiếu để phát hiện tham chiếu mà bộ chấm không thể nhận đúng.
        self_check = score(sorted([dict(id=r['id'], parsed_answer=r['answer'], error=None) for r in refs[level]], key=lambda x: x['id']), refs[level], lang)
        failing = [x['id'] for x in self_check if not x['primary_correct']]
        if failing: raise SystemExit(f'Level {level}: references not scoreable against themselves: {failing}')
    files = sorted(f for f in a.runs.glob('*.json') if NAME.match(f.stem))
    problems = [x for f in files for x in check_sidecar(f, 'test')]
    if problems: raise SystemExit('\n'.join(problems))
    runs = {}
    for f in files:
        _, _, level, _ = parse_name(f.stem)
        runs[f.stem] = score(read(f), refs[level], 'en' if level == 'A' else 'vi')
    a.output.mkdir(parents=True)
    out = a.output

    def members(stage, level, blank=False):
        """Lọc và sắp xếp tên lượt theo giai đoạn, mức đánh giá và điều kiện ảnh trắng."""
        return sorted(n for n in runs if parse_name(n)[0] == stage and parse_name(n)[2] == level and parse_name(n)[3] == blank)

    # Chỉ dùng Train để lập các mốc so sánh.
    types = {r['id']: r['question_type'] for r in (read(QA) if isinstance(read(QA), list) else read(QA)['items'])}
    train = [r for r in read(TRAIN) if r['split'] == 'train']
    base = {}
    maj_en = majority_map(train, types)
    maj_vi = majority_map([dict(r, answer=r['answer_vi']) for r in train], types)
    for level, mapping in (('A', maj_en), ('C', maj_vi)):
        preds = [dict(id=r['id'], parsed_answer=mapping[r['question_type']]['answer'], error=None) for r in refs[level]]
        base[f'majority_{level}'] = score(preds, refs[level], 'en' if level == 'A' else 'vi')
    first = []
    for r in refs['A']:
        o = choice_options(r['question'])
        first.append(dict(id=r['id'], parsed_answer=o[0] if o else '', error=None))
    base['first_option_A'] = score(first, refs['A'], 'en')
    n_alt = sum(1 for r in refs['A'] if choice_options(r['question']))
    # Chấm lời đáp tiếng Việt của giáo viên bằng cùng cách chấm mức C.
    key = {str(k['stt']): k['id'] for k in read(KEY)}
    sheet = list(csv.DictReader(open(TEACHER, encoding='utf-8-sig')))
    human = score([dict(id=key[s['stt']], parsed_answer=s['cau_tra_loi_cua_ban'].strip(), error=None) for s in sheet], refs['C'], 'vi')
    qwen_file = a.runs / 'qwen2vl_vi_test.json'
    qwen = score(read(qwen_file), refs['C'], 'vi') if qwen_file.is_file() else None

    # Số liệu cho Bảng 5.9.
    def seeded(stage, level, blank=False):
        """Trả về các lượt phù hợp cùng điểm phần trăm của từng lượt."""
        names = members(stage, level, blank)
        return names, [pct(runs[n]) for n in names]

    def cell(stage, level, blank=False):
        """Định dạng ô điểm, kèm độ lệch chuẩn khi có nhiều lượt."""
        names, vals = seeded(stage, level, blank)
        if not names: return 'Chờ'
        if len(vals) == 1: return vn(vals[0])
        return f'{vn(statistics.mean(vals))} ± {vn(statistics.stdev(vals))}'

    def em_f1(stage, level, blank=False):
        """Định dạng cặp điểm khớp chính xác và F1 theo từ, lấy trung bình qua các lượt."""
        names = members(stage, level, blank)
        if not names: return 'Chờ'
        em = statistics.mean(pct(runs[n], 'exact_match') for n in names)
        f1 = statistics.mean(pct(runs[n], 'token_f1') for n in names)
        return f'{vn(em)} / {vn(f1)}'

    def diff_vs_s0b(stage, blank=False):
        """Ước lượng chênh lệch điểm so với S0b và khoảng tin cậy bằng lấy mẫu lại theo cụm."""
        names = members(stage, 'A', blank)
        if not names or not members('S0b', 'A'): return 'Chờ'
        b = cluster_boot(averaged([runs[n] for n in names]), averaged([runs[members('S0b', 'A')[0]]]))
        return f"{vn(b['diff_pp'])} [{vn(b['ci_low'])}; {vn(b['ci_high'])}]"

    t59 = [
        {'Cấu hình': 'Đoán đáp án phổ biến nhất theo loại câu hỏi', 'Mức A (%)': vn(pct(base['majority_A'])),
         'Mức C (%)': vn(pct(base['majority_C'])),
         'Mức C: EM / Token F1 (%)': f"{vn(pct(base['majority_C'], 'exact_match'))} / {vn(pct(base['majority_C'], 'token_f1'))}",
         'Chênh lệch so với S0-b ở mức A (KTC 95%)': '–'},
        {'Cấu hình': 'Luôn chọn phương án đứng trước (câu "X hay Y?")', 'Mức A (%)': vn(pct(base['first_option_A'])),
         'Mức C (%)': '–', 'Mức C: EM / Token F1 (%)': '–', 'Chênh lệch so với S0-b ở mức A (KTC 95%)': '–'},
        {'Cấu hình': 'S0-b: BLIP-2 gốc, prompt trả lời ngắn', 'Mức A (%)': cell('S0b', 'A'), 'Mức C (%)': cell('S0b', 'C'),
         'Mức C: EM / Token F1 (%)': em_f1('S0b', 'C'), 'Chênh lệch so với S0-b ở mức A (KTC 95%)': '–'}]
    for label, stage, blank in (('S2 (trung bình 3 seed ± độ lệch chuẩn)', 'S2', False),
                                ('S3 (trung bình 3 seed ± độ lệch chuẩn)', 'S3', False), ('S3 với ảnh trắng', 'S3', True)):
        t59.append({'Cấu hình': label, 'Mức A (%)': cell(stage, 'A', blank), 'Mức C (%)': cell(stage, 'C', blank),
                    'Mức C: EM / Token F1 (%)': em_f1(stage, 'C', blank),
                    'Chênh lệch so với S0-b ở mức A (KTC 95%)': diff_vs_s0b(stage, blank)})
    t59.append({'Cấu hình': 'Qwen2-VL-7B zero-shot', 'Mức A (%)': '–', 'Mức C (%)': vn(pct(qwen)) if qwen else 'không chạy',
                'Mức C: EM / Token F1 (%)': f"{vn(pct(qwen, 'exact_match'))} / {vn(pct(qwen, 'token_f1'))}" if qwen else '–',
                'Chênh lệch so với S0-b ở mức A (KTC 95%)': '–'})
    t59.append({'Cấu hình': 'Người giải (giáo viên Vật lí, lượt kiểm nhãn)', 'Mức A (%)': '–', 'Mức C (%)': vn(pct(human)),
                'Mức C: EM / Token F1 (%)': f"{vn(pct(human, 'exact_match'))} / {vn(pct(human, 'token_f1'))}",
                'Chênh lệch so với S0-b ở mức A (KTC 95%)': '–'})
    write_csv(out / 'bang_5_9.csv', t59)

    # Ghép các cấu hình theo kế hoạch và so McNemar trên từng cặp cùng seed.
    comps = []
    def add(label, left_names, right_names):
        """Thêm kết quả so sánh hai nhóm lượt vào bảng và ghi chú khi thiếu dữ liệu."""
        if not left_names or not right_names: comps.append(dict(so_sanh=label, ghi_chu='thiếu lượt')); return
        b = cluster_boot(averaged([runs[n] for n in left_names]), averaged([runs[n] for n in right_names]))
        comps.append(dict(so_sanh=label, chenh_lech_pp=round(b['diff_pp'], 2), ktc95_thap=round(b['ci_low'], 2),
                          ktc95_cao=round(b['ci_high'], 2), so_nhom=b['groups'], n=b['n'], bootstrap=f'{N_RESAMPLES} lượt, seed {SEED}'))
    for level in 'AC':
        add(f'S2 − S0-b (mức {level})', members('S2', level), members('S0b', level))
        add(f'S3 − S0-b (mức {level})', members('S3', level), members('S0b', level))
        add(f'S2 − S3 (mức {level})', members('S2', level), members('S3', level))
        add(f'S3 − S3 ảnh trắng = Δ_img (mức {level})', members('S3', level), members('S3', level, True))
    for stage, blank in (('S0b', False), ('S2', False), ('S3', False), ('S3', True)):
        add(f"{stage}{' ảnh trắng' if blank else ''}: mức A − mức C", members(stage, 'A', blank), members(stage, 'C', blank))
    write_csv(out / 'so_sanh_bootstrap.csv', comps)
    mc = []
    for level in 'AC':
        for s in (42, 43, 44):
            l, r = f'S2_seed{s}_{level}', f'S3_seed{s}_{level}'
            if l in runs and r in runs:
                rr = {x['id']: x['primary_correct'] for x in runs[r]}
                b = sum(1 for x in runs[l] if x['primary_correct'] and not rr[x['id']])
                c = sum(1 for x in runs[l] if not x['primary_correct'] and rr[x['id']])
                single = paired_cluster_bootstrap(runs[l], runs[r], n_resamples=N_RESAMPLES, seed=SEED, metric='primary_correct')
                mc.append(dict(cap=f'S2 − S3 seed {s} mức {level}', chi_S2_dung=b, chi_S3_dung=c, mcnemar_p=round(mcnemar_exact(b, c), 4),
                               chenh_lech_pp=round(single['difference_pp'], 2), ktc95=json.dumps([round(x, 2) for x in single['ci95_pp']])))
    for stage, blank in (('S2', False), ('S3', False)):
        for s in (42, 43, 44):
            l, r = f'{stage}_seed{s}_A', f'{stage}_seed{s}_C'
            if l in runs and r in runs:
                cc = {x['id']: x['primary_correct'] for x in runs[r]}
                cells = Counter((x['primary_correct'], cc[x['id']]) for x in runs[l])
                mc.append(dict(cap=f'{stage} seed {s}: mức A × mức C (A đúng C đúng/A đúng C sai/A sai C đúng/A sai C sai)',
                               chi_S2_dung=f"{cells[(1,1)]}/{cells[(1,0)]}/{cells[(0,1)]}/{cells[(0,0)]}", chi_S3_dung='',
                               mcnemar_p=round(mcnemar_exact(cells[(1, 0)], cells[(0, 1)]), 4), chenh_lech_pp='', ktc95=''))
    write_csv(out / 'mcnemar_va_bang_2x2.csv', mc)

    # Tách nhóm nguồn theo lịch sử xuất hiện trong Train cho Bảng 5.10.
    hist = {r['group_id']: r for r in csv.DictReader(open(HISTORY, encoding='utf-8-sig'))}
    used = {g for g, r in hist.items() if r['current_split'] == 'test' and 'train' in r['legacy_v2_splits']}
    t510 = []
    for label, keep in (('Chưa từng dùng', lambda g: g not in used), ('Từng nằm trong tập huấn luyện của bản thử trước', lambda g: g in used),
                        ('Toàn bộ Test', lambda g: True)):
        sub = [r for r in refs['A'] if keep(r['source_group_id'])]
        ids = {r['id'] for r in sub}
        row = {'Nhóm nguồn': label, 'Số nhóm': len({r['source_group_id'] for r in sub}), 'Số câu': len(sub)}
        for col, stage, blank in (('S0-b', 'S0b', False), ('S2', 'S2', False), ('S3', 'S3', False), ('S3 ảnh trắng', 'S3', True)):
            names = members(stage, 'A', blank)
            row[col] = vn(statistics.mean(pct([x for x in runs[n] if x['id'] in ids]) for n in names)) if names else 'Chờ'
        t510.append(row)
    write_csv(out / 'bang_5_10.csv', t510)

    # Tính BLEU-4 và ROUGE-L của lời giải tiếng Việt ở mức C với seed 42.
    tok = lambda t: normalize_text(t).split()
    gold_expl = {r['id']: r.get('explanation', '') for r in refs['C']}
    t511 = []
    for name in ('S2_seed42_C', 'S3_seed42_C'):
        if name in runs:
            recs = sorted(runs[name], key=lambda x: x['id'])
            preds_e = ['' if x['error'] else x['explanation'] for x in recs]; golds = [gold_expl[x['id']] for x in recs]
            t511.append(dict(cau_hinh=name, bleu4=round(100 * text_metrics.compute_corpus_bleu4(preds_e, golds, tokenizer=tok), 2),
                             rougeL=round(100 * sum(text_metrics.compute_rouge_l(pp, g, tokenizer=tok) for pp, g in zip(preds_e, golds)) / len(golds), 2),
                             n=len(recs), loi_giai_rong=sum(1 for e in preds_e if not e.strip())))
    write_csv(out / 'bang_5_11_bleu_rouge.csv', t511)

    # Xuất kết quả theo lượt, theo loại và theo từng câu hỏi.
    overall = []
    for n, recs in sorted(runs.items()):
        k = sum(x['primary_correct'] for x in recs)
        overall.append(dict(luot=n, dung=k, n=len(recs), pct=round(pct(recs), 2), wilson95=json.dumps([round(x, 1) for x in wilson(k, len(recs))]),
                            em_pct=round(pct(recs, 'exact_match'), 2), token_f1_pct=round(pct(recs, 'token_f1'), 2),
                            loi=sum(1 for x in recs if x['error'])))
    for n, recs in (('Người giải', human),) + ((('Qwen2-VL-7B', qwen),) if qwen else ()) + tuple(base.items()):
        k = sum(x['primary_correct'] for x in recs)
        overall.append(dict(luot=n, dung=k, n=len(recs), pct=round(pct(recs), 2), wilson95=json.dumps([round(x, 1) for x in wilson(k, len(recs))]),
                            em_pct=round(pct(recs, 'exact_match'), 2), token_f1_pct=round(pct(recs, 'token_f1'), 2), loi=0))
    write_csv(out / 'tung_luot.csv', overall)
    by_type = []
    for n, recs in sorted(runs.items()):
        g = defaultdict(list)
        for x in recs: g[x['question_type']].append(x)
        for t, items in sorted(g.items()):
            by_type.append(dict(luot=n, loai=t, n=len(items), dung=sum(x['primary_correct'] for x in items), pct=round(pct(items), 1)))
    write_csv(out / 'theo_loai_cau_hoi.csv', by_type)
    write_csv(out / 'tung_cau.csv', [dict(luot=n, **{k: x[k] for k in ('id', 'source_group_id', 'question_type', 'gold', 'prediction',
              'primary_correct', 'exact_match', 'token_f1', 'error')}) for n, recs in sorted(runs.items()) for x in recs])
    # Lấy câu đầu theo mã của mỗi loại như đã quy định trước khi chạy.
    ex = {}
    if 'S3_seed42_C' in runs:
        for x in sorted(runs['S3_seed42_C'], key=lambda r: r['id']):
            ex.setdefault(x['question_type'], {}).setdefault('dung' if x['primary_correct'] else 'sai', x)
    (out / 'vi_du_dung_sai.json').write_text(json.dumps(ex, ensure_ascii=False, indent=1) + '\n', encoding='utf-8')
    (out / 'manifest.json').write_text(json.dumps({
        'decision': '07_BienBan_TraoDoi/QUYET_DINH_CHAY_TEST_2026-11-26.md', 'scorer': CANDIDATE_V4_SCORER,
        'runs': sorted(runs), 'n_alt_questions_A': n_alt, 'legacy_v2_train_groups': len(used),
        'majority_map_A': maj_en, 'majority_map_C': maj_vi, 'bootstrap': {'n': N_RESAMPLES, 'seed': SEED},
        'sources_sha256': {str(f.relative_to(ROOT)) if f.is_relative_to(ROOT) else str(f): digest(f)
                           for f in [REF_VI, REF_EN, TRAIN, QA, HISTORY, KEY, TEACHER, RUBRIC, Path(__file__)] + files}},
        ensure_ascii=False, indent=1) + '\n', encoding='utf-8')
    print(json.dumps({'runs': len(runs), 'output': str(out)}, ensure_ascii=False))
    for r in t59: print(r)


if __name__ == '__main__':
    main()
