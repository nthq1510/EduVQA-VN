"""Gửi liên tiếp câu hỏi Validation tới API trong cùng tiến trình, ghi độ trễ từng câu và số liệu tổng hợp. Chế độ real dùng cùng bộ suy luận với web."""
from __future__ import annotations
import argparse
import hashlib
import json
import random
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(ROOT / '04_MaNguon_Code' / 'teacher_aligned'))


def percentile(values, q):
    """Nội suy phân vị từ các giá trị đã sắp xếp và trả về None khi không có quan sát."""
    if not values:
        return None
    values = sorted(values)
    k = (len(values) - 1) * q
    lo, hi = int(k), min(int(k) + 1, len(values) - 1)
    return values[lo] + (values[hi] - values[lo]) * (k - lo)


def main() -> None:
    """Gửi yêu cầu hỏi đáp trong cùng tiến trình và lưu thống kê độ trễ từ phía khách và máy chủ."""
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--data', type=Path, required=True)
    p.add_argument('--output', type=Path, required=True)
    p.add_argument('--mode', choices=['real', 'mock'], required=True)
    p.add_argument('--n', type=int, default=50)
    p.add_argument('--seed', type=int, default=42)
    p.add_argument('--warmup', type=int, default=2)
    a = p.parse_args()
    if a.output.exists():
        p.error('Output exists; choose a new file.')
    from core import read_json, resolve_image_path
    everything = read_json(a.data)
    if any(r.get('split') == 'test' for r in everything):
        p.error('Latency is measured on Validation only; the data file contains Test rows.')
    rows = [r for r in everything if r.get('split') == 'validation' and r.get('dataset') == 'eduvqa']
    rows.sort(key=lambda r: r['id'])
    if not 1 <= a.n <= len(rows) or a.warmup < 0:
        p.error(f'Choose 1 to {len(rows)} questions and a non-negative warm-up.')
    chosen = random.Random(a.seed).sample(rows, a.n)
    from fastapi.testclient import TestClient
    import app as server
    started = time.perf_counter()
    engine = server.RealEngine() if a.mode == 'real' else server.MockEngine()
    load_ms = (time.perf_counter() - started) * 1000
    client = TestClient(server.make_app(engine))

    def ask(row):
        """Đọc ảnh của mẫu, gửi yêu cầu hỏi đáp và thu mã phản hồi cùng thời gian thực đo."""
        path = resolve_image_path(row['image_path'], root=ROOT)
        data = path.read_bytes()
        if hashlib.sha256(data).hexdigest() != row['image_sha256']:
            raise ValueError('Image changed: ' + row['id'])
        kind = {'.png': 'image/png', '.jpg': 'image/jpeg', '.jpeg': 'image/jpeg', '.webp': 'image/webp'}[path.suffix.lower()]
        tick = time.perf_counter()
        response = client.post('/api/ask', files={'image': (path.name, data, kind)}, data={'question': row['question_vi']})
        client_ms = (time.perf_counter() - tick) * 1000
        body = response.json()
        return dict(id=row['id'], status=response.status_code, client_ms=client_ms, demo=body.get('demo'),
                    server_total_ms=body.get('total_ms'), timings_ms=(body.get('steps') or {}).get('timings_ms'),
                    answer_vi=(body.get('steps') or {}).get('answer_vi'), detail=body.get('detail'),
                    image_bytes=len(data))

    for i in range(a.warmup):
        warm = ask(chosen[i % len(chosen)])
        if warm['status'] != 200:
            raise SystemExit('Warm-up failed; no latency measurement: ' + str(warm['detail']))
    records = [ask(row) for row in chosen]
    ok = [r for r in records if r['status'] == 200]
    summary = {'n': len(records), 'failed_n': len(records) - len(ok)}
    for key in ['client_ms', 'server_total_ms']:
        values = [r[key] for r in ok if r[key] is not None]
        summary[key] = {'p50': percentile(values, .5), 'p90': percentile(values, .9),
                        'mean': sum(values) / len(values) if values else None, 'max': max(values, default=None)}
    for step in sorted({k for r in ok for k in (r['timings_ms'] or {})}):
        values = [r['timings_ms'][step] for r in ok if step in (r['timings_ms'] or {})]
        summary['step_' + step] = {'p50': percentile(values, .5), 'p90': percentile(values, .9)}
    environment = {'mode': a.mode, 'engine_info': engine.info, 'engine_load_ms': load_ms}
    if a.mode == 'real':
        import os
        import torch
        adapter = Path(os.environ['EDUVQA_ADAPTER'])
        environment.update(gpu=torch.cuda.get_device_name(0), torch=torch.__version__,
            peak_allocated_mb=torch.cuda.max_memory_allocated() / 2**20,
            adapter_weights_sha256=hashlib.sha256((adapter / 'adapter_model.safetensors').read_bytes()).hexdigest())
    a.output.parent.mkdir(parents=True, exist_ok=True)
    a.output.write_text(json.dumps({
        'scope': 'in-process HTTP request to /api/ask: upload parsing, image checks, translation vi→en, '
                 'generation, translation en→vi, JSON; excludes browser rendering and network',
        'mode': a.mode, 'demo_numbers': a.mode == 'mock', 'seed': a.seed, 'warmup_requests': a.warmup,
        'data_sha256': hashlib.sha256(a.data.read_bytes()).hexdigest(),
        'app_source_sha256': hashlib.sha256((HERE / 'app.py').read_bytes()).hexdigest(),
        'environment': environment, 'summary': summary, 'records': records}, ensure_ascii=False, indent=2) + '\n')
    print(json.dumps(summary, ensure_ascii=False))


if __name__ == '__main__':
    main()
