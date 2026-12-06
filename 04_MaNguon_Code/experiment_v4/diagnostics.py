"""Phân tích dự đoán Validation và tính các mốc so sánh từ Train. Xuất điểm theo cấu hình và loại câu hỏi."""
from __future__ import annotations
import argparse
import csv
import json
import statistics
import sys
from collections import Counter, defaultdict
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from experiment_v4.score_levels import evaluate, vn
from experiment_v4.scoring import normalize_text

TYPE_VI = {'spatial_relation': 'Quan hệ không gian', 'physics_reasoning': 'Suy luận Vật lí', 'identification': 'Nhận diện',
           'reading': 'Đọc thông tin', 'graph_reading': 'Đọc đồ thị', 'calculation': 'Tính toán hoặc đếm',
           'comparison': 'So sánh', 'answerability': 'Kiểm tra đủ dữ kiện'}


def read(p):
    """Đọc dữ liệu chẩn đoán từ tệp JSON."""
    return json.loads(Path(p).read_text(encoding='utf-8'))


def write(p, x):
    """Ghi dữ liệu JSON bằng UTF-8 và giữ nguyên dấu tiếng Việt."""
    Path(p).write_text(json.dumps(x, ensure_ascii=False, indent=1) + '\n', encoding='utf-8')


def write_csv(path, rows, fields):
    """Tạo mới bảng CSV theo thứ tự cột được chỉ định."""
    with open(path, 'x', newline='', encoding='utf-8-sig') as f:
        w = csv.DictWriter(f, fields); w.writeheader(); w.writerows(rows)


def question_types(qa_path):
    """Lập bảng tra loại câu hỏi theo mã mẫu và dừng nếu tệp nhãn rỗng."""
    types = {r['id']: r['question_type'] for r in read(qa_path)}
    if not types: raise SystemExit('No question types in the label file.')
    return types


def rows_of(data, split, types):
    """Lọc mẫu EduVQA theo tập dữ liệu và báo lỗi khi mẫu thiếu loại câu hỏi."""
    rows = [r for r in read(data) if r['split'] == split and r.get('dataset', 'eduvqa') == 'eduvqa']
    missing = [r['id'] for r in rows if r['id'] not in types]
    if missing: raise SystemExit(f'{len(missing)} rows lack a question type (e.g. {missing[:3]}).')
    return rows


def majority_map(train_rows, types):
    """Chọn đáp án phổ biến nhất của từng loại trên Train. Nếu bằng nhau, xét văn bản đã chuẩn hóa rồi đến văn bản gốc."""
    by_type = defaultdict(Counter); surface = {}
    for r in train_rows:
        key = normalize_text(r['answer'])
        by_type[types[r['id']]][key] += 1
        surface.setdefault((types[r['id']], key), r['answer'])
    out = {}
    for t, counts in sorted(by_type.items()):
        top = max(counts.values())
        winners = sorted(k for k, c in counts.items() if c == top)
        out[t] = dict(answer=surface[(t, winners[0])], count=top, n_train=sum(counts.values()), tied_with=winners[1:])
    return out


def cmd_majority(a):
    """Dự đoán bằng đáp án phổ biến theo nhóm rồi ghi dự đoán cùng kết quả đánh giá."""
    if a.output.exists(): raise SystemExit('Output directory exists; choose a new one.')
    types = question_types(a.qa)
    train = rows_of(a.data, 'train', types); rows = rows_of(a.data, a.split, types)
    mapping = majority_map(train, types)
    absent = sorted({types[r['id']] for r in rows} - set(mapping))
    if absent: raise SystemExit(f'Question types without Train rows: {absent}')
    a.output.mkdir(parents=True)
    preds = [dict(id=r['id'], split=r['split'], error=None, parsed_answer=mapping[types[r['id']]]['answer'],
                  parsed_explanation='', baseline='majority_answer_by_question_type_from_train') for r in rows]
    write(a.output / 'majority_map.json', mapping)
    write(a.output / 'predictions.json', preds)
    metrics = evaluate(a.data, a.split, a.output / 'predictions.json', a.output / 'metrics.json', 'en')
    print(json.dumps({'type_aware_accuracy_pct': metrics['type_aware_accuracy_pct'],
                      'canonical_em_pct': metrics['canonical_em_pct'], 'n': metrics['n']}, ensure_ascii=False))


def cmd_selected(a):
    """In đường dẫn tệp dự đoán của vòng học đã chọn cho từng lượt hoàn tất."""
    for run in sorted(p for p in a.runs_dir.iterdir() if (p / 'complete.json').is_file()):
        epoch = read(run / 'complete.json')['selected_epoch']
        f = run / 'epochs' / f'epoch-{epoch:03d}.validation_predictions.json'
        if not f.is_file(): raise SystemExit(f'Missing selected predictions: {f}')
        print(f'{run.name}\t{epoch}\t{f}')


def per_run(records, types):
    """Tính điểm của một lượt trên toàn bộ mẫu và tổng hợp theo loại câu hỏi."""
    n = len(records)
    correct = sum(int(r['primary_correct']) for r in records)
    by = defaultdict(list)
    for r in records: by[types[r['id']]].append(r)
    return dict(n=n, type_aware_correct=correct, type_aware_pct=100 * correct / n,
                canonical_em_pct=100 * sum(int(r['canonical_exact_match']) for r in records) / n,
                failed_n=sum(bool(r.get('error')) for r in records),
                by_type={t: dict(n=len(v), type_aware_correct=sum(int(r['primary_correct']) for r in v),
                                 type_aware_pct=100 * sum(int(r['primary_correct']) for r in v) / len(v))
                         for t, v in sorted(by.items())})


def aggregate(results):
    """Tổng hợp kết quả của các seed thuộc cùng cấu hình."""
    ta = [r['type_aware_pct'] for r in results]; ce = [r['canonical_em_pct'] for r in results]
    sd = (lambda xs: statistics.stdev(xs) if len(xs) > 1 else None)
    types = sorted({t for r in results for t in r['by_type']})
    return dict(seeds=len(results), n=results[0]['n'], type_aware_mean=statistics.mean(ta), type_aware_sd=sd(ta),
                canonical_em_mean=statistics.mean(ce), canonical_em_sd=sd(ce),
                type_aware_correct=[r['type_aware_correct'] for r in results],
                by_type={t: dict(n=results[0]['by_type'][t]['n'],
                                 type_aware_mean=statistics.mean(r['by_type'][t]['type_aware_pct'] for r in results))
                         for t in types})


def cmd_table(a):
    """Xuất các bảng chẩn đoán theo cấu hình và loại câu hỏi vào thư mục mới."""
    if a.output.exists(): raise SystemExit('Output directory exists; choose a new one.')
    types = question_types(a.qa)
    rows = rows_of(a.data, a.split, types); ids = {r['id'] for r in rows}
    specs = []
    for spec in a.run:
        label, _, path = spec.partition('=')
        if not path: raise SystemExit(f'Use LABEL=PREDICTIONS, got {spec!r}')
        base, _, seed = label.partition('@')
        specs.append((label, base, seed or None, Path(path)))
    (a.output / 'metrics').mkdir(parents=True)
    groups, order, sources = defaultdict(list), [], {}
    for label, base, seed, path in specs:
        safe = label.replace('@', '_seed').replace('/', '_')
        metrics = evaluate(a.data, a.split, path, a.output / 'metrics' / f'{safe}.json', 'en')
        records = metrics['per_qa']
        if {r['id'] for r in records} != ids: raise SystemExit(f'{label}: predictions do not cover the {a.split} set.')
        res = per_run(records, types); res.update(label=label, seed=seed, predictions=str(path))
        groups[base].append(res); sources[label] = dict(path=str(path), type_aware_pct=res['type_aware_pct'])
        if base not in order: order.append(base)
    summary = {base: aggregate(groups[base]) for base in order}
    write(a.output / 'summary.json', dict(split=a.split, main_metric='type_aware', runs=sources, configurations=summary,
                                          scope='Validation, English reviewed references (level A); no Test data.'))
    def pct(m, sd):
        """Định dạng điểm trung bình và thêm độ lệch chuẩn nếu có."""
        return vn(m) + ('' if sd is None else ' ± ' + vn(sd))
    t53b = []
    for base in order:
        s = summary[base]
        t53b.append({'Điều kiện': base, 'Độ đúng theo loại (%)': pct(s['type_aware_mean'], s['type_aware_sd']),
                     'Canonical EM (%)': pct(s['canonical_em_mean'], s['canonical_em_sd']),
                     'Số câu đúng': ', '.join(str(k) for k in s['type_aware_correct']) + f" / {s['n']}",
                     'Số seed': str(s['seeds'])})
    write_csv(a.output / 'bang_5_3b.csv', t53b, ['Điều kiện', 'Độ đúng theo loại (%)', 'Canonical EM (%)', 'Số câu đúng', 'Số seed'])
    t53c = []
    present = sorted({t for s in summary.values() for t in s['by_type']}, key=lambda t: list(TYPE_VI).index(t) if t in TYPE_VI else 99)
    for t in present:
        n = next(s['by_type'][t]['n'] for s in summary.values() if t in s['by_type'])
        row = {'Loại câu hỏi': TYPE_VI.get(t, t), 'Số câu': str(n)}
        for base in order:
            bt = summary[base]['by_type'].get(t)
            row[base] = vn(bt['type_aware_mean']) if bt else '–'
        t53c.append(row)
    write_csv(a.output / 'bang_5_3c.csv', t53c, ['Loại câu hỏi', 'Số câu'] + order)
    print(json.dumps({b: round(summary[b]['type_aware_mean'], 2) for b in order}, ensure_ascii=False))


def main():
    """Đọc tham số và gọi lệnh dựng mốc đa số, tìm dự đoán đã chọn hoặc xuất bảng."""
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest='cmd', required=True)
    m = sub.add_parser('majority')
    for x in (m,):
        x.add_argument('--data', type=Path, required=True); x.add_argument('--qa', type=Path, required=True)
        x.add_argument('--split', choices=['validation'], default='validation'); x.add_argument('--output', type=Path, required=True)
    s = sub.add_parser('selected'); s.add_argument('--runs-dir', type=Path, required=True)
    t = sub.add_parser('table')
    t.add_argument('--data', type=Path, required=True); t.add_argument('--qa', type=Path, required=True)
    t.add_argument('--split', choices=['validation'], default='validation'); t.add_argument('--output', type=Path, required=True)
    t.add_argument('--run', action='append', required=True, help='LABEL[@SEED]=predictions.json (repeatable)')
    a = p.parse_args()
    {'majority': cmd_majority, 'selected': cmd_selected, 'table': cmd_table}[a.cmd](a)


if __name__ == '__main__':
    main()
