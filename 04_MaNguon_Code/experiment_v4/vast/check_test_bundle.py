"""Đối chiếu gói với danh mục mã băm, kiểm đầu vào chỉ chứa câu hỏi và kiểm adapter trước khi tải trọng số."""
from __future__ import annotations
import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
ALLOWED = {'dataset', 'id', 'image_id', 'image_path', 'image_sha256', 'language', 'question', 'question_vi',
           'source_group_id', 'split'}


def digest(path: Path) -> str:
    """Tính mã SHA-256 của tệp trong gói."""
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main() -> None:
    """Kiểm tra danh mục tệp và các bộ trọng số trước khi cho phép dùng gói Test."""
    manifest = json.loads((ROOT / 'gpu_smoke_manifest.json').read_text(encoding='utf-8'))
    bad = [name for name, h in manifest['files'].items() if not (ROOT / name).is_file() or digest(ROOT / name) != h]
    if bad:
        raise SystemExit(f'{len(bad)} bundle files missing or changed, e.g. {bad[:5]}')
    rows = json.loads((ROOT / 'test_inputs/test_inputs_en.json').read_text(encoding='utf-8'))
    extra = sorted({k for r in rows for k in r} - ALLOWED)
    if extra:
        raise SystemExit(f'Test inputs carry non-input fields: {extra}')
    expect = manifest['test_inputs']
    got = {'rows': len(rows), 'groups': len({r['source_group_id'] for r in rows}),
           'images': len({r['image_path'] for r in rows})}
    if got != {k: expect[k] for k in got} or any(r['split'] != 'test' or r['language'] != 'en' for r in rows):
        raise SystemExit(f'Test inputs differ: {got} vs {expect}')
    for r in rows:
        if digest(ROOT / r['image_path']) != r['image_sha256']:
            raise SystemExit('Image hash differs: ' + r['id'])
    for name, info in manifest['adapters'].items():
        if digest(ROOT / f's23_runs/{name}/best/adapter_model.safetensors') != info['sha256']:
            raise SystemExit('Adapter differs: ' + name)
    print(json.dumps({'bundle_files': len(manifest['files']), **got, 'adapters': sorted(manifest['adapters']),
                      'labels_in_bundle': False}, ensure_ascii=False))


if __name__ == '__main__':
    main()
