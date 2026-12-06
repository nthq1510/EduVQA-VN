"""Dùng lượt sinh thiếu hoặc hỏng để kiểm việc báo lỗi khi tổng hợp và so sánh Validation."""
import importlib.util
import hashlib
import json
import tempfile
import unittest
from pathlib import Path


SCRIPT = Path(__file__).resolve().parents[1] / 'teacher_aligned' / 'validation_summary.py'
SPEC = importlib.util.spec_from_file_location('validation_summary', SCRIPT)
MODULE = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(MODULE)


class ValidationSummaryTests(unittest.TestCase):
    """Kiểm tra tính đồng nhất và chất lượng dự đoán trong báo cáo xác thực."""
    def fixture(self, root, *, damage=None):
        """Ghi dự đoán và tệp chỉ số có mã băm tương ứng cho bốn cấu hình mẫu."""
        for name in ('S0', 'S1', 'S2', 'S3'):
            predictions = [{'id': 'v1', 'split': 'validation', 'error': None,
                            'raw_output': 'Answer: north', 'parsed_answer': 'north',
                            'potentially_truncated': False}]
            if name == damage:
                predictions[0]['parsed_answer'] = ''
            prediction_path = root / f'{name}_predictions_en.json'
            prediction_path.write_text(json.dumps(predictions))
            metrics = {'n': 1, 'failed_n': 0, 'dataset_sha256': 'dataset',
                       'split': 'validation', 'reference_language': 'en',
                       'prediction_sha256': hashlib.sha256(prediction_path.read_bytes()).hexdigest(),
                       'strict_em_pct': 0, 'token_f1_pct': 0}
            (root / f'{name}_metrics_en.json').write_text(json.dumps(metrics))

    def test_blank_answer_blocks_clean_comparison(self):
        """Một đáp án rỗng phải được đếm cho đúng cấu hình và làm báo cáo yêu cầu rà soát."""
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            self.fixture(root, damage='S2')
            summary = MODULE.summarize(root)
            self.assertEqual(summary['status'], 'needs_review')
            self.assertEqual(summary['quality']['S2']['blank_answer_n'], 1)

    def test_clean_runs_have_matching_scope(self):
        """Bốn cấu hình sạch có cùng phạm vi mẫu phải vượt qua các kiểm tra tự động."""
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            self.fixture(root)
            summary = MODULE.summarize(root)
            self.assertEqual(summary['status'], 'machine_checks_passed')

    def test_mismatched_prediction_ids_are_rejected(self):
        """Khác mã mẫu giữa các tệp dự đoán phải khiến bước tổng hợp báo lỗi."""
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            self.fixture(root)
            path = root / 'S3_predictions_en.json'
            predictions = json.loads(path.read_text())
            predictions[0]['id'] = 'another-id'
            path.write_text(json.dumps(predictions))
            with self.assertRaisesRegex(ValueError, 'IDs'):
                MODULE.summarize(root)

    def test_stale_metrics_are_rejected_by_prediction_hash(self):
        """Sửa tệp dự đoán sau khi tính chỉ số phải bị phát hiện qua mã băm."""
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            self.fixture(root)
            path = root / 'S1_predictions_en.json'
            path.write_text(path.read_text() + '\n')
            with self.assertRaisesRegex(ValueError, 'hash'):
                MODULE.summarize(root)


if __name__ == '__main__':
    unittest.main()
