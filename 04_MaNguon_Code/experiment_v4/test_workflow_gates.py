"""Dùng bằng chứng thiếu hoặc sai mã băm để kiểm tra chương trình dừng trước khi nạp trọng số."""
import json
from pathlib import Path
import sys
import tempfile
import unittest
import subprocess
import shutil
import os
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))


class WorkflowGates(unittest.TestCase):
    """Kiểm tra các điều kiện cần trước khi thiết lập môi trường và đối chiếu kết quả GPU."""
    def test_setup_stops_before_venv_or_cuda_download_without_evidence(self):
        """Thiếu bằng chứng chạy thử phải làm bước thiết lập dừng trước khi tạo môi trường GPU."""
        from experiment_v4.vast import workflow
        with tempfile.TemporaryDirectory() as d:
            root=Path(d)
            spec=root/'04_MaNguon_Code/experiment_v4/vast';spec.mkdir(parents=True)
            original=Path(workflow.__file__).parent
            for name in ['workflow.py','setup_remote.sh']:
                shutil.copyfile(original/name,spec/name)
            bin_dir=root/'bin';bin_dir.mkdir()
            wrapper=bin_dir/'python3.10'
            wrapper.write_text('#!/bin/sh\nexec "'+sys.executable+'" "$@"\n')
            wrapper.chmod(0o755)
            result=subprocess.run(['bash',str(spec/'setup_remote.sh'),'gpu'],
                env=dict(os.environ,PATH=str(bin_dir)+os.pathsep+os.environ['PATH']),
                capture_output=True,text=True,timeout=15)
            self.assertNotEqual(result.returncode,0)
            self.assertIn('gpu_smoke_manifest.json',result.stdout+result.stderr)
            self.assertFalse((root/'.venv-gpu').exists())

    def test_manifest_rejects_changed_packaged_code(self):
        """Sửa nội dung tệp đã đóng gói phải làm bước kiểm tra mã băm báo lỗi."""
        from experiment_v4.vast.workflow import check_manifest,digest
        with tempfile.TemporaryDirectory() as d:
            root=Path(d);file=root/'runner.py';file.write_text('original')
            (root/'gpu_smoke_manifest.json').write_text(json.dumps({'files':{'runner.py':digest(file)}}))
            check_manifest(root)
            file.write_text('edited')
            with self.assertRaises(ValueError):check_manifest(root)

    def test_reference_requires_actual_cpu_imports(self):
        """Bằng chứng CPU phải xác nhận việc nạp thư viện và khớp với tệp yêu cầu hiện tại."""
        from experiment_v4.vast.workflow import check_cpu_evidence
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            spec = root/'04_MaNguon_Code/experiment_v4/vast'
            spec.mkdir(parents=True)
            for name in ['requirements-lavis.txt', 'lock-lavis.txt', 'reference_cpu.py', 'Dockerfile.reference-cpu']:
                (spec/name).write_text(name)
            evidence = root/'preparation_evidence/reference_cpu.json'
            evidence.parent.mkdir()
            from experiment_v4.vast.workflow import spec_hash
            report = dict(passed=True, spec_sha256=spec_hash(root),
                          platform='linux', machine='x86_64',
                          upstream_commit='8491f1d333cce678b1230cb940fb249253f3ea4d',
                          weights_downloaded=False, imports_passed=False,
                          tiny_t5_forward_passed=True, image_processor_passed=True,
                          dependency_lock_verified=True, safetensors_roundtrip_passed=True)
            evidence.write_text(json.dumps(report))
            with self.assertRaises(ValueError): check_cpu_evidence(root)
            report['imports_passed'] = True
            evidence.write_text(json.dumps(report))
            check_cpu_evidence(root)
            (spec/'requirements-lavis.txt').write_text('changed')
            with self.assertRaises(ValueError): check_cpu_evidence(root)

    def test_parity_must_belong_to_current_bundle_and_reference(self):
        """Kết quả đối chiếu phải bị bác khi không còn khớp với gói hoặc tệp tham chiếu hiện tại."""
        from experiment_v4.vast.workflow import check_parity
        from hashlib import sha256
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            (root/'smoke_runs').mkdir()
            (root/'gpu_smoke_manifest.json').write_text('{}')
            (root/'smoke_runs/lavis_reference.pt').write_bytes(b'fixed reference')
            p = root/'smoke_runs/parity.json'
            p.write_text(json.dumps(dict(passed=True)))
            with self.assertRaises(ValueError): check_parity(root)
            report = dict(passed=True,
                manifest_sha256=sha256((root/'gpu_smoke_manifest.json').read_bytes()).hexdigest(),
                reference_sha256=sha256((root/'smoke_runs/lavis_reference.pt').read_bytes()).hexdigest())
            p.write_text(json.dumps(report));check_parity(root)
            (root/'smoke_runs/lavis_reference.pt').write_bytes(b'another reference')
            with self.assertRaises(ValueError): check_parity(root)


if __name__ == '__main__': unittest.main()
