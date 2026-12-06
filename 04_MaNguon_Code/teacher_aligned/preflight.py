"""Đọc cấu hình máy và các thư viện đang có rồi báo khả năng chạy mô hình."""
import json
import importlib.util
import sys
from model import environment

if __name__ == '__main__':
    report = environment()
    required = ['torch', 'transformers', 'peft', 'accelerate', 'bitsandbytes', 'PIL', 'sentencepiece']
    report['missing_packages'] = [x for x in required if importlib.util.find_spec(x) is None]
    report['readiness'] = 'gpu_smoke_test_required' if report['cuda'] and not report['missing_packages'] else 'not_ready_for_gpu_training'
    print(json.dumps(report, indent=2, ensure_ascii=False))
    sys.exit(0 if report['cuda'] and not report['missing_packages'] else 2)
