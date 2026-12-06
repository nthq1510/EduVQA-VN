"""Dùng dự đoán giả để kiểm tra mốc so sánh và cách tổng hợp kết quả Validation."""
import csv
import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from experiment_v4 import diagnostics as dg

SCRIPT = Path(__file__).with_name('diagnostics.py')


def read_csv(path):
    """Đọc các dòng CSV thành danh sách từ điển, kể cả khi tệp có dấu BOM."""
    with open(path, newline='', encoding='utf-8-sig') as f: return list(csv.DictReader(f))


class DiagnosticsTests(unittest.TestCase):
    """Kiểm tra cách lập bảng và chấm dự đoán theo đáp án phổ biến nhất."""
    def setUp(self):
        """Tạo dữ liệu huấn luyện và xác thực trong thư mục tạm, kèm loại câu hỏi cho từng mã."""
        self.d = Path(tempfile.mkdtemp())
        types = ['reading', 'answerability', 'reading', 'calculation']
        rows = []
        # Dữ liệu Train giả có đáp án lặp lại để xác định đáp án phổ biến nhất.
        train = [('t1', 'reading', 'Upwards.'), ('t2', 'reading', 'Upwards.'), ('t3', 'reading', 'Downwards.'),
                 ('t4', 'answerability', 'Insufficient information.'), ('t5', 'answerability', 'Insufficient information.'),
                 ('t6', 'calculation', '3 V'), ('t7', 'calculation', '5 V')]          # Tạo hai đáp án tính toán có cùng tần suất.
        for i, (qid, t, ans) in enumerate(train):
            rows.append(dict(id=qid, dataset='eduvqa', split='train', language='en', scoring_contract='eduvqa-v4',
                             source_group_id=f'g{i}', answer_type='text', numeric=None, question='q?', answer=ans, explanation='e',
                             translation_reviewed=True))
        val = [('v1', 'reading', 'Upwards.'), ('v2', 'reading', 'Left.'), ('v3', 'answerability', 'Insufficient information.'),
               ('v4', 'calculation', '3 V')]
        for i, (qid, t, ans) in enumerate(val):
            rows.append(dict(id=qid, dataset='eduvqa', split='validation', language='en', scoring_contract='eduvqa-v4',
                             source_group_id=f'h{i % 2}', answer_type='text', numeric=None, question='q?', answer=ans, explanation='e',
                             translation_reviewed=True))
        self.types = {qid: t for qid, t, _ in train + val}
        (self.d / 'data.json').write_text(json.dumps(rows))
        (self.d / 'qa.json').write_text(json.dumps([{'id': k, 'question_type': v} for k, v in self.types.items()]))
        self.val = val

    def run_cli(self, *args):
        """Chạy công cụ chẩn đoán với các đối số đã cho và thu đầu ra cùng mã thoát."""
        return subprocess.run([sys.executable, '-B', str(SCRIPT), *args], capture_output=True, text=True)

    def test_majority_map_uses_train_only_and_breaks_ties_deterministically(self):
        """Khi đếm trên tập huấn luyện, đáp án phổ biến phải đúng số lần xuất hiện và trường hợp hòa phải có kết quả xác định."""
        rows = [r for r in json.loads((self.d / 'data.json').read_text()) if r['split'] == 'train']
        m = dg.majority_map(rows, self.types)
        self.assertEqual(m['reading']['answer'], 'Upwards.'); self.assertEqual(m['reading']['count'], 2)
        self.assertEqual(m['calculation']['answer'], '3 V'); self.assertEqual(len(m['calculation']['tied_with']), 1)

    def test_majority_cli_scores_validation_with_the_project_scorer(self):
        """Lệnh dự đoán theo đa số phải đạt 75% trên tập xác thực mẫu và từ chối ghi lại vào cùng đích."""
        r = self.run_cli('majority', '--data', str(self.d / 'data.json'), '--qa', str(self.d / 'qa.json'),
                         '--output', str(self.d / 'maj'))
        self.assertEqual(r.returncode, 0, r.stderr)
        metrics = json.loads((self.d / 'maj/metrics.json').read_text())
        # Ba câu đúng trong bốn câu giúp kiểm phép tính tỉ lệ.
        self.assertAlmostEqual(metrics['type_aware_accuracy_pct'], 75.0)
        self.assertEqual(metrics['reference_language'], 'en')
        self.assertNotEqual(self.run_cli('majority', '--data', str(self.d / 'data.json'), '--qa', str(self.d / 'qa.json'),
                                         '--output', str(self.d / 'maj')).returncode, 0)   # Kiểm tra việc từ chối ghi đè.

    def write_preds(self, name, right):
        """Ghi dự đoán xác thực với đáp án đúng ở các mã được chỉ định rồi trả về đường dẫn."""
        preds = [dict(id=qid, split='validation', error=None, parsed_answer=ans if qid in right else 'wrong', parsed_explanation='')
                 for qid, _, ans in self.val]
        p = self.d / f'{name}.json'; p.write_text(json.dumps(preds)); return p

    def test_table_aggregates_seeds_and_question_types(self):
        """Bảng tổng hợp phải tính đúng kết quả qua các hạt giống và tỉ lệ riêng của nhóm đọc thông tin."""
        a = self.write_preds('s42', {'v1', 'v2', 'v3'}); b = self.write_preds('s43', {'v1'}); c = self.write_preds('blank', set())
        r = self.run_cli('table', '--data', str(self.d / 'data.json'), '--qa', str(self.d / 'qa.json'), '--output', str(self.d / 'tab'),
                         '--run', f'S3@42={a}', '--run', f'S3@43={b}', '--run', f'S3-blank@42={c}')
        self.assertEqual(r.returncode, 0, r.stderr)
        t = {x['Điều kiện']: x for x in read_csv(self.d / 'tab/bang_5_3b.csv')}
        self.assertEqual(t['S3']['Số seed'], '2')
        self.assertEqual(t['S3']['Số câu đúng'], '3, 1 / 4')
        self.assertEqual(t['S3']['Độ đúng theo loại (%)'], '50,0 ± 35,4')      # Tính trung bình và độ lệch chuẩn mẫu từ hai seed.
        self.assertEqual(t['S3-blank']['Độ đúng theo loại (%)'], '0,0')         # Một seed chưa đủ để tính độ lệch chuẩn mẫu.
        c3 = {x['Loại câu hỏi']: x for x in read_csv(self.d / 'tab/bang_5_3c.csv')}
        self.assertEqual(c3['Đọc thông tin']['Số câu'], '2'); self.assertEqual(c3['Đọc thông tin']['S3'], '75,0')

    def test_validation_only(self):
        """Lệnh tính đáp án theo đa số phải báo lỗi khi được yêu cầu dùng tập Test."""
        r = self.run_cli('majority', '--data', str(self.d / 'data.json'), '--qa', str(self.d / 'qa.json'),
                         '--split', 'test', '--output', str(self.d / 'x'))
        self.assertNotEqual(r.returncode, 0)


if __name__ == '__main__':
    unittest.main()
