"""Chấm dự đoán đã lưu theo mức A, B và C rồi xuất bảng cho từng cấu hình, loại câu hỏi và lượt chạy."""
from __future__ import annotations
import argparse
import csv
import json
import math
import random
import re
import subprocess
import sys
from collections import Counter, defaultdict
from hashlib import sha256
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from experiment_v4.reporting import paired_cluster_bootstrap, validate_scores

# Tên tệp ghi cấu hình, seed, mức đánh giá và điều kiện ảnh trắng nếu có.
# Đối chiếu hồ sơ sinh dự đoán để tránh bỏ sót lượt đặt sai tên.
NAME = re.compile(r'^(S0b|S[0-3])(?:_seed(\d+))?_([ABC])(_blank)?$')
LOOKS_LIKE_RUN = re.compile(r'^S(?:0b|[0-3])(?:_|$)')


def parse_name(name):
    """Đọc cấu hình, seed, mức đánh giá và điều kiện ảnh từ tên tệp hợp lệ."""
    m = NAME.match(name)
    if not m: return None
    stage, seed, level, blank = m.groups()
    return stage, int(seed) if seed else None, level, bool(blank)


def config_key(name):
    """Bỏ seed khỏi tên lượt để gộp theo cấu hình."""
    stage, _, level, blank = parse_name(name)
    return f'{stage}_{level}' + ('_blank' if blank else '')


def check_sidecar(path, split):
    """Đối chiếu điều kiện trong tên tệp với hồ sơ do chương trình dự đoán ghi."""
    stage, _, level, blank = parse_name(path.stem)
    side = path.with_suffix('.run.json')
    if not side.is_file():
        return [f'{path.name}: missing {side.name}']
    r = read(side)
    expected = {'image_condition': 'blank' if blank else 'original',
                'prompt_style': 'blip2_short' if stage == 'S0b' else 'thesis',
                'adapter': stage in ('S1', 'S2', 'S3'),
                'to_vietnamese': level in 'BC',
                'question_translation_mode': 'machine_live' if level == 'C' else 'prepared_english',
                'split': split}
    actual = {'image_condition': r.get('image_condition', 'original'), 'prompt_style': r.get('prompt_style', 'thesis'),
              'adapter': bool(r.get('adapter')), 'to_vietnamese': bool(r.get('to_vietnamese')),
              'question_translation_mode': r.get('question_translation_mode', 'prepared_english'),
              'split': r.get('split', split)}
    return [f'{path.name}: {k} is {actual[k]!r}, name implies {v!r}' for k, v in expected.items() if actual[k] != v]
MAIN = 'primary_correct'  # Độ đúng theo loại đáp án.
LEVELS = {'A': 'en', 'B': 'vi', 'C': 'vi'}
METRICS = ['exact_match', 'canonical_exact_match', 'primary_correct', 'token_f1']
HUMAN = 'Người giải'
# Giữ nguyên các cặp so sánh đã định. Báo thiếu khi một phía chưa có số liệu.
def planned(levels):
    """Liệt kê các cặp cấu hình cần so sánh và mục đích của từng phép so sánh."""
    pairs = []
    for level in levels:
        pairs += [(f'S2_{level}', f'S0b_{level}', 'RQ1: thay đổi so với BLIP-2 gốc (prompt trả lời ngắn)'),
                  (f'S3_{level}', f'S0b_{level}', 'RQ1: thay đổi so với BLIP-2 gốc (prompt trả lời ngắn)'),
                  (f'S2_{level}', f'S0_{level}', 'RQ1: thay đổi sau tinh chỉnh'),
                  (f'S2_{level}', f'S3_{level}', 'RQ2: tác động của giai đoạn ScienceQA'),
                  (f'S3_{level}', f'S0_{level}', 'S3 so với mô hình gốc')]
    for stage in ['S0', 'S2', 'S3']:
        pairs += [(f'{stage}_A', f'{stage}_B', 'mất mát do dịch đầu ra'),
                  (f'{stage}_B', f'{stage}_C', 'mất mát do dịch câu hỏi')]
    pairs += [(f'{s}_A', f'{s}_A_blank', 'đóng góp của ảnh') for s in ['S2', 'S3']]
    pairs += [(HUMAN, f'{s}_{level}', 'khoảng cách tới người giải') for level in ['B', 'C'] for s in ['S2', 'S3']]
    return pairs


def read(p):
    """Đọc bản ghi JSON bằng UTF-8."""
    return json.loads(Path(p).read_text(encoding='utf-8'))
def digest(p):
    """Tính mã SHA-256 của tệp đầu vào."""
    return sha256(Path(p).read_bytes()).hexdigest()


def write_csv(path, rows, fields=None):
    """Tạo mới bảng CSV theo danh sách cột cho trước hoặc theo bản ghi đầu tiên."""
    fields = fields or (list(rows[0]) if rows else ['empty'])
    with open(path, 'x', newline='', encoding='utf-8-sig') as f:
        w = csv.DictWriter(f, fields, extrasaction='ignore'); w.writeheader(); w.writerows(rows)


def vn(x, digits=1):
    """Dùng dấu phẩy thập phân trong bảng tiếng Việt."""
    return 'Chờ' if x is None else f'{x:.{digits}f}'.replace('.', ',')


def wilson(k, n, z=1.96):
    """Tính khoảng Wilson theo phần trăm cho tỉ lệ đúng và trả về None khi không có mẫu."""
    if not n: return None
    p = k / n; d = 1 + z * z / n; c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return [100 * max(0, c - h), 100 * min(1, c + h)]


def mcnemar_exact(b, c):
    """Tính giá trị p hai phía của phép McNemar trên các cặp có kết quả khác nhau."""
    n = b + c
    if n == 0: return 1.0
    tail = sum(math.comb(n, i) for i in range(0, min(b, c) + 1)) / 2 ** n
    return min(1.0, 2 * tail)


def evaluate(data, split, prediction, output, language, references=None):
    """Gọi bộ chấm với tập, ngôn ngữ và tệp dự đoán đã chọn, báo lỗi nếu tiến trình chấm thất bại."""
    cmd = [sys.executable, '-B', str(HERE.parent / 'teacher_aligned/evaluate.py'), '--data', str(data),
           '--split', split, '--predictions', str(prediction), '--output', str(output),
           '--reference-language', language]
    if references: cmd += ['--references', str(references)]
    result = subprocess.run(cmd, capture_output=True, text=True)
    if result.returncode:
        raise RuntimeError(f'evaluate.py failed for {prediction.name}: {result.stderr[-800:]}')
    return read(output)


def summary(name, records, metrics):
    """Tóm tắt điểm và số lỗi của một cấu hình, kèm giai đoạn, hạt giống và điều kiện ảnh."""
    n = len(records); errors = [r for r in records if r.get('error')]
    output_failed = sum(r.get('error_stage') == 'output_format' or r.get('error_kind') == 'output' for r in errors)
    k = sum(r['canonical_exact_match'] for r in records)
    kt = sum(bool(r['primary_correct']) for r in records)
    stage, seed, level, blank = parse_name(name) or (HUMAN, None, None, False)
    return dict(config=name, config_key=config_key(name) if parse_name(name) else name, seed=seed,
        stage=stage, level=level, image='trống' if blank else 'gốc', n=n,
        failed_n=len(errors), output_failed_n=output_failed, runtime_failed_n=len(errors) - output_failed,
        strict_em_correct=sum(r['exact_match'] for r in records),
        strict_em_pct=100 * sum(r['exact_match'] for r in records) / n,
        canonical_em_pct=100 * k / n, canonical_em_wilson95=wilson(k, n),
        type_aware_correct=kt, type_aware_pct=100 * kt / n, type_aware_wilson95=wilson(kt, n),
        token_f1_pct=100 * sum(r['token_f1'] for r in records) / n,
        bleu4_explanation_pct=(metrics or {}).get('bleu4_explanation_pct'),
        rougeL_explanation_pct=(metrics or {}).get('rougeL_explanation_pct'))


def score(a):
    """Chấm các cấu hình, tổng hợp so sánh và ghi danh mục kết quả vào thư mục mới."""
    out = a.output
    if out.exists(): raise SystemExit('Output directory exists; choose a new one.')
    rows = {r['id']: r for r in read(a.data) if r['split'] == a.split}
    if a.references:
        refs = read(a.references) if a.references.suffix == '.json' else [
            json.loads(x) for x in a.references.read_text(encoding='utf-8').splitlines() if x.strip()]
        for r in refs:
            if r['id'] in rows: rows[r['id']] = dict(rows[r['id']], **r)
    files = sorted(p for p in a.predictions_dir.glob('*.json') if not p.name.endswith('.run.json'))
    named = [p for p in files if NAME.match(p.stem)]
    malformed = [p.name for p in files if not NAME.match(p.stem) and LOOKS_LIKE_RUN.match(p.stem)]
    if malformed:
        raise SystemExit(f'Run files must be named like S2_A.json or S2_seed42_A.json: {malformed}')
    ignored = [p.name for p in files if not NAME.match(p.stem)]
    if not named and not a.human: raise SystemExit('No prediction files named like S2_B.json.')
    seeds_of = defaultdict(list)
    for p in named: seeds_of[config_key(p.stem)].append(parse_name(p.stem)[1])
    for key, seeds in sorted(seeds_of.items()):
        if None in seeds and len(seeds) > 1:
            raise SystemExit(f'{key}: mixes seeded and unseeded prediction files.')
        if a.expected_seeds and None not in seeds and sorted(seeds) != a.expected_seeds:
            raise SystemExit(f'{key}: seeds {sorted(seeds)} differ from --expected-seeds {a.expected_seeds}.')
    problems = [x for p in named for x in check_sidecar(p, a.split)]
    if problems:
        raise SystemExit('Run conditions do not match file names:\n' + '\n'.join(problems))
    (out / 'metrics').mkdir(parents=True)
    runs, overall, sources = {}, [], {str(a.data): digest(a.data)}
    if a.references: sources[str(a.references)] = digest(a.references)
    for p in named:
        stage, _, level, blank = parse_name(p.stem)
        metrics = evaluate(a.data, a.split, p, out / 'metrics' / p.name, LEVELS[level], a.references)
        preds = {x['id']: x for x in read(p)}
        records = []
        for s in metrics['per_qa']:
            row, pred = rows[s['id']], preds[s['id']]
            records.append(dict(s, config=p.stem, question_type=row.get('question_type'), answer_type=row.get('answer_type'),
                question_used=pred.get('question_machine_en') or (row.get('question') if level != 'C' else None),
                question_vi=row.get('question_vi'), gold=row.get('answer') if level == 'A' else row.get('answer_vi'),
                prediction=pred.get('parsed_answer', ''), raw_output=pred.get('raw_output'),
                error_stage=pred.get('error_stage'), error_kind=pred.get('error_kind')))
        validate_scores(records)
        runs[p.stem] = records; overall.append(summary(p.stem, records, metrics))
        sources[str(p)] = digest(p)
    if a.human:
        human = read(a.human); sources[str(a.human)] = digest(a.human)
        if {r['id'] for r in human} != set(rows): raise SystemExit('Human answers must cover the same questions.')
        validate_scores(human)
        runs[HUMAN] = [dict(r, config=HUMAN, gold=r.get('label_answer'), prediction=r.get('human_answer')) for r in human]
        overall.append(summary(HUMAN, runs[HUMAN], None))
    write_csv(out / 'overall.csv', [dict(r, canonical_em_wilson95=json.dumps(r['canonical_em_wilson95']),
                                         type_aware_wilson95=json.dumps(r['type_aware_wilson95'])) for r in overall])

    by_type = []
    for name, records in runs.items():
        groups = defaultdict(list)
        for r in records: groups[r.get('question_type') or 'unknown'].append(r)
        for t, items in sorted(groups.items()):
            by_type.append(dict(config=name, question_type=t, n=len(items),
                canonical_em_pct=100 * sum(r['canonical_exact_match'] for r in items) / len(items),
                type_aware_pct=100 * sum(bool(r['primary_correct']) for r in items) / len(items)))
    write_csv(out / 'by_question_type.csv', by_type)

    def members(key):
        """Tìm những lượt thuộc cấu hình cần so sánh, kể cả cấu hình người giải."""
        if key == HUMAN: return [HUMAN] if HUMAN in runs else []
        return sorted(n for n in runs if n != HUMAN and config_key(n) == key)

    def seed_pairs(left, right):
        """Ghép cùng seed khi cả hai bên có nhiều lượt. Nếu một bên chỉ có một lượt, dùng lượt đó làm mốc."""
        seed = lambda n: None if n == HUMAN else parse_name(n)[1]
        return [(l, r) for l in members(left) for r in members(right)
                if seed(l) is None or seed(r) is None or seed(l) == seed(r)]

    two = []
    for stage in ['S0', 'S2', 'S3']:
        for bn, cn in seed_pairs(f'{stage}_B', f'{stage}_C'):
            b, c = runs[bn], runs[cn]
            cb = {r['id']: int(r[MAIN]) for r in c}
            cells = Counter((int(r[MAIN]), cb[r['id']]) for r in b)
            two.append(dict(stage=stage, seed=parse_name(bn)[1], metric='type_aware', B_dung_C_dung=cells[(1, 1)],
                B_dung_C_sai=cells[(1, 0)], B_sai_C_dung=cells[(0, 1)], B_sai_C_sai=cells[(0, 0)], n=len(b),
                mcnemar_exact_p=mcnemar_exact(cells[(1, 0)], cells[(0, 1)])))
    write_csv(out / 'bang_2x2_B_C.csv', two, ['stage', 'seed', 'metric', 'B_dung_C_dung', 'B_dung_C_sai', 'B_sai_C_dung',
                                              'B_sai_C_sai', 'n', 'mcnemar_exact_p'])
    seed_rows = []
    for key in sorted({r['config_key'] for r in overall if r['seed'] is not None}):
        rows_k = sorted((r for r in overall if r['config_key'] == key), key=lambda r: r['seed'])
        mean = lambda f: sum(r[f] for r in rows_k) / len(rows_k)
        sd = lambda f: (sum((r[f] - mean(f)) ** 2 for r in rows_k) / (len(rows_k) - 1)) ** .5 if len(rows_k) > 1 else None
        seed_rows.append(dict(config_key=key, n_seeds=len(rows_k), seeds=json.dumps([r['seed'] for r in rows_k]),
            type_aware_correct_by_seed=json.dumps([r['type_aware_correct'] for r in rows_k]), n=rows_k[0]['n'],
            type_aware_mean_pct=mean('type_aware_pct'), type_aware_sd_pct=sd('type_aware_pct'),
            canonical_em_mean_pct=mean('canonical_em_pct'), canonical_em_sd_pct=sd('canonical_em_pct'),
            failed_n_by_seed=json.dumps([r['failed_n'] for r in rows_k])))
    write_csv(out / 'seeds.csv', seed_rows, ['config_key', 'n_seeds', 'seeds', 'type_aware_correct_by_seed', 'n',
              'type_aware_mean_pct', 'type_aware_sd_pct', 'canonical_em_mean_pct', 'canonical_em_sd_pct', 'failed_n_by_seed'])

    comparisons, missing = [], []
    for left_key, right_key, question in planned(['A', 'B', 'C']):
      pairs = seed_pairs(left_key, right_key)
      if not pairs:
          missing.append(f'{left_key} − {right_key}'); continue
      for left, right in pairs:
        right_ok = {r['id']: int(r[MAIN]) for r in runs[right]}
        b = sum(1 for r in runs[left] if int(r[MAIN]) == 1 and right_ok[r['id']] == 0)
        c = sum(1 for r in runs[left] if int(r[MAIN]) == 0 and right_ok[r['id']] == 1)
        for metric in [MAIN, 'canonical_exact_match', 'exact_match']:
            r = paired_cluster_bootstrap(runs[left], runs[right], n_resamples=a.resamples, seed=a.seed, metric=metric)
            comparisons.append(dict(comparison=f'{left} − {right}', planned=f'{left_key} − {right_key}', question=question, metric=r['metric'],
                difference_pp=r['difference_pp'], ci95_low=r['ci95_pp'][0], ci95_high=r['ci95_pp'][1],
                n=r['n'], groups=r['groups'], n_resamples=r['n_resamples'], seed=r['seed'],
                discordant_left_only=b if metric == MAIN else '', discordant_right_only=c if metric == MAIN else '',
                mcnemar_exact_p=mcnemar_exact(b, c) if metric == MAIN else ''))
    write_csv(out / 'comparisons.csv', comparisons, ['comparison', 'planned', 'question', 'metric', 'difference_pp',
              'ci95_low', 'ci95_high', 'n', 'groups', 'n_resamples', 'seed', 'discordant_left_only',
              'discordant_right_only', 'mcnemar_exact_p'])

    per_question = [{k: r.get(k) for k in ['config', 'id', 'source_group_id', 'question_type', 'answer_type',
                     'question_vi', 'question_used', 'gold', 'prediction', 'canonical_exact_match', 'primary_correct',
                     'exact_match', 'token_f1', 'error', 'error_stage']} for records in runs.values() for r in records]
    write_csv(out / 'per_question.csv', per_question)
    rng = random.Random(a.seed); examples = {}
    for name, records in runs.items():
        for t in sorted({r.get('question_type') for r in records}):
            for ok in [1, 0]:
                pool = sorted((r for r in records if r.get('question_type') == t and int(r[MAIN]) == ok
                               and not r.get('error')), key=lambda r: r['id'])
                examples.setdefault(name, {}).setdefault(t, {})['dung' if ok else 'sai'] = [
                    {k: r.get(k) for k in ['id', 'question_vi', 'question_used', 'gold', 'prediction']}
                    for r in rng.sample(pool, min(2, len(pool)))]
    (out / 'examples.json').write_text(json.dumps(examples, ensure_ascii=False, indent=1) + '\n', encoding='utf-8')

    thesis_tables(out, overall, comparisons, runs, a.split, seed_rows)
    figure(out, by_type, a.figure_level)
    (out / 'manifest.json').write_text(json.dumps({'split': a.split, 'seed': a.seed, 'resamples': a.resamples,
        'main_metric': 'type_aware', 'ignored_files': ignored, 'missing_comparisons': missing,
        'expected_seeds': a.expected_seeds, 'seeds_by_config': {k: v for k, v in sorted(seeds_of.items())},
        'source_sha256': sources, 'script_sha256': digest(Path(__file__)),
        'scope': 'Bootstrap reflects resampling of evaluation source groups only, not training-seed variability.'},
        ensure_ascii=False, indent=1) + '\n', encoding='utf-8')
    print(json.dumps({'runs': list(runs), 'missing_comparisons': len(missing), 'output': str(out)}, ensure_ascii=False))


def thesis_tables(out, overall, comparisons, runs, split, seed_rows=()):
    """Xuất bảng CSV theo hàng cột của luận văn. Giữ kết quả từng seed để tra lại số trung bình và độ lệch chuẩn."""
    by = {r['config']: r for r in overall}
    seeded = {s['config_key']: s for s in seed_rows}
    for key, s in seeded.items():
        rows_k = [r for r in overall if r['config_key'] == key]
        by[key] = dict(rows_k[0], config=key, seed=None,
            type_aware_correct=f"{s['type_aware_mean_pct'] * s['n'] / 100:.1f}", type_aware_pct=s['type_aware_mean_pct'],
            canonical_em_pct=s['canonical_em_mean_pct'],
            strict_em_pct=sum(r['strict_em_pct'] for r in rows_k) / len(rows_k),
            token_f1_pct=sum(r['token_f1_pct'] for r in rows_k) / len(rows_k),
            failed_n='/'.join(str(r['failed_n']) for r in sorted(rows_k, key=lambda r: r['seed'])),
            bleu4_explanation_pct=None, rougeL_explanation_pct=None, seed_sd=s['type_aware_sd_pct'],
            seed_count=s['n_seeds'])
    for level in ['A', 'B', 'C']:
        rows = []
        for label, key in [('S0-a', 'S0'), ('S0-b', 'S0b'), ('S1', 'S1'), ('S2', 'S2'), ('S3', 'S3'),
                           ('S2, ảnh trống', 'S2_blank'), ('S3, ảnh trống', 'S3_blank'),
                           ('Người giải (Test)', HUMAN), ('Qwen2-VL-7B', None)]:
            name = HUMAN if key == HUMAN else (f'{key[:2]}_{level}_blank' if key.endswith('_blank') else f'{key}_{level}') if key else None
            r = by.get(name) if (name and (key != HUMAN or level in 'BC')) else None
            rows.append({'Cấu hình': label,
                'Đúng theo loại / n': (f"{r['type_aware_correct']}/{r['n']}" + (f" (TB {r['seed_count']} seed)" if r.get('seed_count') else '')) if r else 'Chờ',
                'Đúng theo loại (%)': (vn(r['type_aware_pct']) + (f" ± {vn(r['seed_sd'])}" if r.get('seed_sd') is not None else '')) if r else 'Chờ',
                'Canonical EM (%)': vn(r and r['canonical_em_pct']),
                'EM (%)': vn(r and r['strict_em_pct']), 'Token F1 (%)': vn(r and r['token_f1_pct']),
                'Tổng số mẫu lỗi (n)': ('–' if key == HUMAN else str(r['failed_n'])) if r else ('–' if key == HUMAN else 'Chờ')})
        write_csv(out / f'bang_5_4_muc_{level}.csv', rows)
        rows = []
        for label, field in [('BLEU-4 (0–100)', 'bleu4_explanation_pct'), ('ROUGE-L (0–100)', 'rougeL_explanation_pct')]:
            rows.append({'Chỉ số / tiêu chí': label, **{s: vn(by.get(f'{s}_{level}', {}).get(field)) for s in ['S0', 'S1', 'S2', 'S3']}})
        write_csv(out / f'bang_5_5_muc_{level}.csv', rows)
        rows = []
        index = {(c['comparison'], c['metric']): c for c in comparisons}
        for label, left, right in [('S2 − S0-b', 'S2', 'S0b'), ('S3 − S0-b', 'S3', 'S0b'), ('S2 − S3', 'S2', 'S3')]:
            c = index.get((f'{left}_{level} − {right}_{level}', 'type_aware_difference_pp'))
            per_seed = [x for x in comparisons if x['planned'] == f'{left}_{level} − {right}_{level}'
                        and x['metric'] == 'type_aware_difference_pp' and x['comparison'] != x['planned']]
            if c is None and per_seed:
                rows.append({'So sánh': label + f' (TB {len(per_seed)} cặp seed)',
                    'Chênh lệch độ đúng theo loại (điểm %)': vn(sum(x['difference_pp'] for x in per_seed) / len(per_seed)),
                    'Khoảng tin cậy 95%': 'theo từng seed, xem comparisons.csv',
                    'McNemar p': 'theo từng seed, xem comparisons.csv'})
                continue
            rows.append({'So sánh': label, 'Chênh lệch độ đúng theo loại (điểm %)': vn(c and c['difference_pp']),
                'Khoảng tin cậy 95%': f"[{vn(c['ci95_low'])}; {vn(c['ci95_high'])}]" if c else 'Chờ',
                'McNemar p': (f"{c['mcnemar_exact_p']:.3f}".replace('.', ',') if c and c['mcnemar_exact_p'] != '' else 'Chờ')})
        write_csv(out / f'bang_5_7_muc_{level}.csv', rows)
    sheet = []
    for name, records in runs.items():
        if not parse_name(name) or parse_name(name)[3]: continue
        for r in records:
            if int(r[MAIN]): continue
            auto = 'Định dạng / rỗng / cắt ngắn' if r.get('error_stage') == 'output_format' or r.get('error_kind') == 'output' else ''
            sheet.append({'config': name, 'id': r['id'], 'question_vi': r.get('question_vi'), 'question_used': r.get('question_used'),
                          'gold': r.get('gold'), 'prediction': r.get('prediction'), 'error': r.get('error'),
                          'loai_loi': auto, 'ghi_chu': ''})
    write_csv(out / 'phieu_gan_loi.csv', sheet, ['config', 'id', 'question_vi', 'question_used', 'gold', 'prediction',
                                                'error', 'loai_loi', 'ghi_chu'])


ERROR_ROWS = ['Dịch câu hỏi', 'Đọc ảnh', 'Kiến thức / suy luận', 'Tính toán / đơn vị', 'Dịch đầu ra',
              'Định dạng / rỗng / cắt ngắn']


def errors(a):
    """Đọc phiếu phân loại lỗi và xuất bảng thống kê các lỗi đã ghi nhận."""
    with open(a.sheet, newline='', encoding='utf-8-sig') as f: rows = list(csv.DictReader(f))
    bad = [r['id'] for r in rows if r['loai_loi'].strip() not in ERROR_ROWS]
    if bad: raise SystemExit(f'{len(bad)} rows without a valid loai_loi (e.g. {bad[:3]}); allowed: {ERROR_ROWS}')
    levels = {parse_name(r['config'])[2] for r in rows}
    if len(levels) != 1: raise SystemExit('Fill one level per sheet so the table has one meaning.')
    counts = Counter((parse_name(r['config'])[0], r['loai_loi'].strip()) for r in rows)
    stages = {parse_name(r['config'])[0] for r in rows}
    table = [{'Loại lỗi cần rà': e, **{f'{s} (n)': str(counts[(s, e)]) if s in stages else 'Chờ'
              for s in ['S0', 'S1', 'S2', 'S3']}} for e in ERROR_ROWS]
    write_csv(a.output, table)
    print(json.dumps(table, ensure_ascii=False))


# Dùng tên loại câu hỏi thống nhất với hình ở Chương 4.
TYPE_VI = {'spatial_relation': 'Quan hệ không gian', 'physics_reasoning': 'Suy luận Vật lí',
           'identification': 'Nhận diện', 'reading': 'Đọc thông tin', 'graph_reading': 'Đọc đồ thị',
           'calculation': 'Tính toán hoặc đếm', 'comparison': 'So sánh', 'answerability': 'Kiểm tra đủ dữ kiện'}


def figure(out, by_type, level):
    """Vẽ độ đúng theo loại câu hỏi ở một mức đánh giá. In cả giá trị bằng 0 bên cạnh cột."""
    configs = [c for c in [f'S0_{level}', f'S2_{level}', f'S3_{level}', HUMAN] if any(r['config'] == c for r in by_type)]
    if not configs: return
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    types = sorted({r['question_type'] for r in by_type if r['config'] in configs})
    value = {(r['config'], r['question_type']): r for r in by_type}
    colors, hatches = ['#999999', '#0072B2', '#E69F00', '#009E73'], ['', '//', '\\\\', '..']
    with plt.rc_context({'hatch.linewidth': 0.4, 'font.size': 8}):
        fig, ax = plt.subplots(figsize=(7.2, 3.6), layout='constrained')
        width = 0.8 / len(configs)
        for i, c in enumerate(configs):
            ys = [value.get((c, t), {}).get('type_aware_pct', 0) for t in types]
            bars = ax.bar([x + i * width for x in range(len(types))], ys, width, label=c.replace('_', ', mức '),
                          color=colors[i], hatch=hatches[i], edgecolor='black', linewidth=0.4)
            ax.bar_label(bars, labels=[vn(y, 0) for y in ys], fontsize=6, padding=1)
        n = {t: next(r['n'] for r in by_type if r['question_type'] == t) for t in types}
        ax.set_xticks([x + width * (len(configs) - 1) / 2 for x in range(len(types))],
                      [f'{TYPE_VI.get(t, t)}\n(n = {n[t]})' for t in types], fontsize=7)
        ax.set(ylim=(0, 105), ylabel='Đúng theo loại (%)')
        ax.spines[['top', 'right']].set_visible(False)
        ax.legend(fontsize=7, frameon=False, ncol=len(configs), loc='upper center', bbox_to_anchor=(0.5, 1.08))
        fig.savefig(out / f'hinh_theo_loai_cau_hoi_muc_{level}.png', dpi=300)
        plt.close(fig)


def main():
    """Chọn chế độ chấm điểm hoặc tổng hợp phiếu lỗi theo lệnh người dùng."""
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest='cmd', required=True)
    s = sub.add_parser('score')
    s.add_argument('--data', type=Path, required=True)
    s.add_argument('--split', choices=['validation', 'test'], required=True)
    s.add_argument('--predictions-dir', type=Path, required=True)
    s.add_argument('--output', type=Path, required=True)
    s.add_argument('--references', type=Path)
    s.add_argument('--human', type=Path, help='human_per_qa.json from compute_agreement.py human')
    s.add_argument('--resamples', type=int, default=2000)
    s.add_argument('--seed', type=int, default=42)
    s.add_argument('--figure-level', choices=['A', 'B', 'C'], default='B')
    s.add_argument('--expected-seeds', type=lambda x: sorted(int(v) for v in x.split(',')),
                   help='Comma list, e.g. 42,43,44: every seeded configuration must have exactly these seeds.')
    e = sub.add_parser('errors')
    e.add_argument('--sheet', type=Path, required=True)
    e.add_argument('--output', type=Path, required=True)
    a = p.parse_args()
    score(a) if a.cmd == 'score' else errors(a)


if __name__ == '__main__':
    main()
