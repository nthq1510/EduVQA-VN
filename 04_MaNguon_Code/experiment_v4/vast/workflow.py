"""Đọc danh mục mã băm và bằng chứng môi trường để xác định pha thực nghiệm nào đủ điều kiện chạy."""
from __future__ import annotations
import argparse
import hashlib
import json
from pathlib import Path

UPSTREAM_COMMIT = '8491f1d333cce678b1230cb940fb249253f3ea4d'
SPEC_FILES = ['requirements-lavis.txt', 'lock-lavis.txt', 'reference_cpu.py', 'Dockerfile.reference-cpu']
ROOT = Path(__file__).resolve().parents[3]


def digest(path):
    """Đọc tệp theo khối để tính SHA-256 mà không cần nạp cả tệp vào bộ nhớ."""
    h = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for chunk in iter(lambda: stream.read(1024*1024), b''): h.update(chunk)
    return h.hexdigest()


def spec_hash(root):
    """Tính một mã băm chung từ tên và nội dung các tệp đặc tả môi trường."""
    folder = Path(root)/'04_MaNguon_Code/experiment_v4/vast'
    return hashlib.sha256(json.dumps({n: digest(folder/n) for n in SPEC_FILES},
                                    sort_keys=True).encode()).hexdigest()


def check_cpu_evidence(root=ROOT, evidence=None):
    """Đọc bằng chứng kiểm tra CPU và báo lỗi nếu thiếu, không đạt hoặc không còn khớp với đặc tả."""
    root = Path(root)
    report = json.loads(Path(evidence or root/'preparation_evidence/reference_cpu.json').read_text())
    if (report.get('passed') is not True or report.get('spec_sha256') != spec_hash(root)
        or report.get('platform') != 'linux' or report.get('machine') != 'x86_64'
        or report.get('upstream_commit') != UPSTREAM_COMMIT
        or report.get('weights_downloaded') is not False
        or any(report.get(k) is not True for k in
               ['imports_passed', 'tiny_t5_forward_passed', 'image_processor_passed', 'dependency_lock_verified', 'safetensors_roundtrip_passed'])):
        raise ValueError('Missing, failed or stale Linux CPU reference validation. Do not load weights.')
    return report


def check_parity(root=ROOT):
    """Kiểm tra kết quả đối chiếu GPU có đạt và có thuộc đúng gói cùng bản tham chiếu hay không."""
    root = Path(root)
    report = json.loads((root/'smoke_runs/parity.json').read_text())
    if (report.get('passed') is not True
        or report.get('manifest_sha256') != digest(root/'gpu_smoke_manifest.json')
        or report.get('reference_sha256') != digest(root/'smoke_runs/lavis_reference.pt')):
        raise ValueError('GPU parity is missing, failed or belongs to another bundle/reference.')
    return report


def check_manifest(root=ROOT):
    """Đối chiếu nội dung tệp trong gói với danh mục và trả về danh mục khi đạt."""
    root = Path(root).resolve()
    manifest = json.loads((root/'gpu_smoke_manifest.json').read_text())
    for name, expected in manifest['files'].items():
        path = (root/name).resolve()
        if not path.is_relative_to(root) or digest(path) != expected:
            raise ValueError('Packaged input changed: ' + name)
    return manifest


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('stage', choices=['cpu', 'parity'])
    args = parser.parse_args()
    check_manifest()
    (check_cpu_evidence if args.stage == 'cpu' else check_parity)()
    print(args.stage + ' evidence verified; this is not a benchmark.')
