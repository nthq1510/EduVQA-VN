"""Kiểm tra cách chấm các mức A, B, C và xuất bảng từ dự đoán giả."""
import csv
import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from experiment_v4 import score_levels as sl

SCRIPT = Path(__file__).with_name('score_levels.py')


def read_csv(path):
    """Đọc bảng CSV dùng UTF-8 có thể có dấu BOM và trả về từng dòng theo tên cột."""
    with open(path, newline='', encoding='utf-8-sig') as f: return list(csv.DictReader(f))


class ScoreLevelsTests(unittest.TestCase):
    """Kiểm tra bảng điểm theo mức, so sánh theo cặp và cách điền kết quả vào báo cáo."""
    def setUp(self):
        """Dựng dữ liệu xác thực, dự đoán và tệp mô tả tương ứng trong thư mục tạm."""
        self.d = Path(tempfile.mkdtemp())
        types = ['reading', 'calculation', 'comparison']
        self.rows = [dict(id=f'q{i:02d}', dataset='eduvqa', split='validation', language='en', scoring_contract='eduvqa-v4',
                          source_group_id=f'g{i % 4}', question_type=types[i % 3], answer_type='text', numeric=None,
                          question=f'Question {i}?', question_vi=f'Câu {i}?', answer=f'answer {i}', answer_vi=f'đáp án {i}',
                          explanation='because', explanation_vi='vì', translation_reviewed=True) for i in range(12)]
        (self.d / 'data.json').write_text(json.dumps(self.rows, ensure_ascii=False))
        (self.d / 'pred').mkdir()
        # Tạo S2 trả lời đúng các câu đầu để có thể tính tay điểm theo từng mức.
        plan = {'S0_A': 0, 'S0_B': 0, 'S0_C': 0, 'S2_A': 9, 'S2_B': 8, 'S2_C': 5, 'S3_A': 6, 'S3_B': 6, 'S3_C': 6, 'S2_A_blank': 2, 'S3_A_blank': 1, 'S0b_A': 3}
        for name, k in plan.items():
            level = name.split('_')[1]
            preds = []
            for i, r in enumerate(self.rows):
                gold = r['answer'] if level == 'A' else r['answer_vi']
                p = dict(id=r['id'], split='validation', error=None, parsed_answer=gold if i < k else 'sai', parsed_explanation='vì')
                if name.startswith('S0') and i == 0:
                    p.update(error='ValueError: Output format requires exactly one initial Answer field.', error_stage='output_format',
                             parsed_answer='', parsed_explanation='')
                if level == 'C': p['question_machine_en'] = f'Machine {i}?'
                preds.append(p)
            (self.d / 'pred' / f'{name}.json').write_text(json.dumps(preds, ensure_ascii=False))
            self.write_sidecar(name)
        (self.d / 'pred' / 'notes.json').write_text('[]')

    def write_sidecar(self, name, **override):
        """Ghi thông tin nguồn và mã băm cho tệp dự đoán, cho phép thay từng trường để thử dữ liệu sai."""
        stage, _, level, blank = sl.parse_name(name)
        import hashlib
        side = dict(split='validation', image_condition='blank' if blank else 'original',
                    prompt_style='blip2_short' if stage == 'S0b' else 'thesis',
                    adapter=f'runs/{stage}/best' if stage in ('S1', 'S2', 'S3') else None,
                    to_vietnamese=level in 'BC',
                    question_translation_mode='machine_live' if level == 'C' else 'prepared_english',
                    data_sha256=hashlib.sha256((self.d / 'data.json').read_bytes()).hexdigest())
        side.update(override)
        (self.d / 'pred' / f'{name}.run.json').write_text(json.dumps(side))

    def run_score(self, *extra):
        """Chạy lệnh chấm trên dữ liệu mẫu với 200 lần lấy mẫu lại và thu kết quả."""
        return subprocess.run([sys.executable, '-B', str(SCRIPT), 'score', '--data', str(self.d / 'data.json'), '--split', 'validation',
                               '--predictions-dir', str(self.d / 'pred'), '--output', str(self.d / 'out'), '--resamples', '200', *extra],
                              capture_output=True, text=True)

    def test_levels_tables_two_by_two_and_bootstrap(self):
        """Các bảng điểm, so sánh theo cặp và phân loại lỗi phải khớp dữ liệu mẫu, đồng thời lệnh phải từ chối ghi đè."""
        r = self.run_score(); self.assertEqual(r.returncode, 0, r.stderr)
        out = self.d / 'out'
        overall = {x['config']: x for x in read_csv(out / 'overall.csv')}
        self.assertEqual(len(overall), 12)
        self.assertAlmostEqual(float(overall['S2_A']['canonical_em_pct']), 75.0)
        self.assertEqual(overall['S0_A']['failed_n'], '1'); self.assertEqual(overall['S0_A']['output_failed_n'], '1')
        # Hai mức có thể đạt điểm tối đa khi chấm đúng ngôn ngữ tham chiếu.
        self.assertEqual(json.loads((out / 'metrics/S2_A.json').read_text())['reference_language'], 'en')
        self.assertEqual(json.loads((out / 'metrics/S2_B.json').read_text())['reference_language'], 'vi')
        two = {x['stage']: x for x in read_csv(out / 'bang_2x2_B_C.csv')}
        self.assertEqual((two['S2']['B_dung_C_dung'], two['S2']['B_dung_C_sai'], two['S2']['B_sai_C_dung'], two['S2']['B_sai_C_sai']),
                         ('5', '3', '0', '4'))
        self.assertAlmostEqual(float(two['S2']['mcnemar_exact_p']), 0.25)
        comp = {(x['comparison'], x['metric']): x for x in read_csv(out / 'comparisons.csv')}
        c = comp[('S2_B − S3_B', 'canonical_em_difference_pp')]
        self.assertAlmostEqual(float(c['difference_pp']), 100 * 2 / 12)
        self.assertEqual(c['groups'], '4')
        self.assertIn(('S2_A − S2_A_blank', 'canonical_em_difference_pp'), comp)
        # Đối chiếu điểm theo loại đáp án và các cặp bất đồng của phép McNemar.
        t = comp[('S2_B − S3_B', 'type_aware_difference_pp')]
        self.assertAlmostEqual(float(t['difference_pp']), 100 * 2 / 12)
        self.assertEqual((t['discordant_left_only'], t['discordant_right_only']), ('2', '0'))
        self.assertAlmostEqual(float(t['mcnemar_exact_p']), 0.5)
        self.assertIn(('S2_A − S0b_A', 'type_aware_difference_pp'), comp)
        self.assertEqual(json.loads((out / 'manifest.json').read_text())['main_metric'], 'type_aware')
        manifest = json.loads((out / 'manifest.json').read_text())
        self.assertEqual(manifest['ignored_files'], ['notes.json'])
        self.assertIn('Người giải − S2_B', manifest['missing_comparisons'])
        t54 = {x['Cấu hình']: x for x in read_csv(out / 'bang_5_4_muc_B.csv')}
        self.assertEqual(t54['S2']['Đúng theo loại / n'], '8/12'); self.assertEqual(t54['S2']['Đúng theo loại (%)'], '66,7')
        self.assertEqual(t54['S2']['Canonical EM (%)'], '66,7')
        self.assertEqual(t54['S1']['EM (%)'], 'Chờ'); self.assertEqual(t54['Qwen2-VL-7B']['Canonical EM (%)'], 'Chờ')
        self.assertEqual({x['Cấu hình']: x for x in read_csv(out / 'bang_5_4_muc_A.csv')}['S0-b']['Đúng theo loại / n'], '2/12')
        self.assertEqual(t54['S2, ảnh trống']['EM (%)'], 'Chờ')       # Bộ dữ liệu thử chỉ có ảnh trắng ở mức A.
        self.assertEqual({x['Cấu hình']: x for x in read_csv(out / 'bang_5_4_muc_A.csv')}['S2, ảnh trống']['Canonical EM (%)'], '16,7')
        t57 = {x['So sánh']: x for x in read_csv(out / 'bang_5_7_muc_B.csv')}
        self.assertEqual(t57['S2 − S3']['Chênh lệch độ đúng theo loại (điểm %)'], '16,7')
        self.assertEqual(t57['S2 − S3']['McNemar p'], '0,500')
        per = read_csv(out / 'per_question.csv'); self.assertEqual(len(per), 12 * 12)
        self.assertEqual({x['question_used'] for x in per if x['config'] == 'S2_C'}, {f'Machine {i}?' for i in range(12)})
        ex = json.loads((out / 'examples.json').read_text())
        self.assertTrue(all(len(v['dung']) <= 2 and len(v['sai']) <= 2 for v in ex['S2_B'].values()))
        self.assertTrue((out / 'hinh_theo_loai_cau_hoi_muc_B.png').is_file())
        sheet = read_csv(out / 'phieu_gan_loi.csv')
        self.assertNotIn('S2_A_blank', {x['config'] for x in sheet})
        self.assertEqual([x['loai_loi'] for x in sheet if x['config'] == 'S0_A' and x['id'] == 'q00'], ['Định dạng / rỗng / cắt ngắn'])
        self.assertNotEqual(self.run_score().returncode, 0)            # Thư mục đầu ra đã tồn tại phải được giữ nguyên.

    def test_human_row_and_comparison(self):
        """Khi thêm đáp án người giải, báo cáo phải có dòng điểm và phép so sánh với cấu hình mô hình."""
        human = [dict(id=r['id'], split='validation', source_group_id=r['source_group_id'], question_type=r['question_type'],
                      exact_match=1, canonical_exact_match=1, token_f1=1.0, primary_correct=1, error=None,
                      human_answer=r['answer_vi'], label_answer=r['answer_vi']) for r in self.rows]
        human[0].update(exact_match=0, canonical_exact_match=0, token_f1=0.0, primary_correct=0)
        (self.d / 'human.json').write_text(json.dumps(human, ensure_ascii=False))
        r = self.run_score('--human', str(self.d / 'human.json')); self.assertEqual(r.returncode, 0, r.stderr)
        t54 = {x['Cấu hình']: x for x in read_csv(self.d / 'out/bang_5_4_muc_B.csv')}
        self.assertEqual(t54['Người giải (Test)']['Canonical EM (%)'], '91,7'); self.assertEqual(t54['Người giải (Test)']['Tổng số mẫu lỗi (n)'], '–')
        comp = {(x['comparison'], x['metric']) for x in read_csv(self.d / 'out/comparisons.csv')}
        self.assertIn(('Người giải − S2_C', 'canonical_em_difference_pp'), comp)

    def test_error_sheet_fills_table_5_8(self):
        """Phiếu gán loại lỗi phải điền đúng số liệu vào bảng 5.8 và dữ liệu không hợp lệ phải bị từ chối."""
        rows = [{'config': 'S2_B', 'id': 'q1', 'loai_loi': 'Đọc ảnh'}, {'config': 'S2_B', 'id': 'q2', 'loai_loi': 'Đọc ảnh'},
                {'config': 'S3_B', 'id': 'q1', 'loai_loi': 'Dịch đầu ra'}]
        sheet = self.d / 'sheet.csv'
        with open(sheet, 'w', newline='', encoding='utf-8-sig') as f:
            w = csv.DictWriter(f, ['config', 'id', 'loai_loi']); w.writeheader(); w.writerows(rows)
        r = subprocess.run([sys.executable, '-B', str(SCRIPT), 'errors', '--sheet', str(sheet), '--output', str(self.d / 't58.csv')],
                           capture_output=True, text=True)
        self.assertEqual(r.returncode, 0, r.stderr)
        t = {x['Loại lỗi cần rà']: x for x in read_csv(self.d / 't58.csv')}
        self.assertEqual(t['Đọc ảnh']['S2 (n)'], '2'); self.assertEqual(t['Đọc ảnh']['S3 (n)'], '0'); self.assertEqual(t['Đọc ảnh']['S0 (n)'], 'Chờ')
        rows[0]['loai_loi'] = 'khác'
        with open(sheet, 'w', newline='', encoding='utf-8-sig') as f:
            w = csv.DictWriter(f, ['config', 'id', 'loai_loi']); w.writeheader(); w.writerows(rows)
        r = subprocess.run([sys.executable, '-B', str(SCRIPT), 'errors', '--sheet', str(sheet), '--output', str(self.d / 't58b.csv')],
                           capture_output=True, text=True)
        self.assertNotEqual(r.returncode, 0)

    def test_word_loader_fills_only_pending_cells(self):
        """Khi nạp CSV vào Word, chỉ các ô chờ số liệu được điền và đích đã tồn tại phải bị từ chối."""
        import zipfile
        from experiment_v4 import nap_bang_word as nb
        cell = lambda s: f'<w:tc><w:p><w:r><w:rPr><w:b/></w:rPr><w:t>{s}</w:t></w:r></w:p></w:tc>'
        row = lambda *xs: '<w:tr>' + ''.join(cell(x) for x in xs) + '</w:tr>'
        xml = ('<?xml version="1.0" encoding="UTF-8" standalone="yes"?><w:document xmlns:w="http://schemas.openxmlformats.org/'
               'wordprocessingml/2006/main"><w:body><w:p><w:r><w:t>Bảng 5.4. Dự kiến…93</w:t></w:r></w:p><w:p/>'
               '<w:p><w:r><w:t>Bảng 5.4. Dự kiến so sánh.</w:t></w:r></w:p><w:tbl>'
               + row('Cấu hình', 'EM (%)', 'Canonical EM (%)') + row('S2', 'Chờ', 'Chờ') + row('S3', 'Chờ', '12,0')
               + '</w:tbl></w:body></w:document>')
        src = self.d / 'in.docx'
        with zipfile.ZipFile(src, 'w') as z: z.writestr('word/document.xml', xml); z.writestr('[Content_Types].xml', '<x/>')
        csv_path = self.d / 't.csv'
        with open(csv_path, 'w', newline='', encoding='utf-8-sig') as f:
            w = csv.writer(f); w.writerows([['Cấu hình', 'EM (%)', 'Canonical EM (%)'], ['S2', '66,7', '70,0'], ['S3', 'Chờ', '12,0']])
        log = nb.main([str(src), str(self.d / 'out.docx'), f'5.4={csv_path}'])
        self.assertEqual([(l[1], l[2], l[4]) for l in log], [('S2', 'EM (%)', '66,7'), ('S2', 'Canonical EM (%)', '70,0')])
        out = zipfile.ZipFile(self.d / 'out.docx').read('word/document.xml').decode()
        self.assertIn('<w:b/></w:rPr><w:t>66,7</w:t>', out)                # Kiểm tra định dạng của bảng sau khi điền số.
        with open(csv_path, 'w', newline='', encoding='utf-8-sig') as f:
            csv.writer(f).writerows([['Cấu hình', 'Canonical EM (%)'], ['S3', '99,9']])
        with self.assertRaisesRegex(ValueError, 'not overwriting'):
            nb.main([str(src), str(self.d / 'out2.docx'), f'5.4={csv_path}'])
        with self.assertRaises(SystemExit):                              # Giữ nguyên tệp đích nếu đã tồn tại.
            nb.main([str(src), str(self.d / 'out.docx'), f'5.4={csv_path}'])

    def seeded_copy(self, base, seeds, k_by_seed):
        """Thay bộ dự đoán gốc bằng các bản theo hạt giống với số câu đúng chỉ định cho mỗi bản."""
        for seed, k in zip(seeds, k_by_seed):
            name = base.replace('_', f'_seed{seed}_', 1)
            preds = json.loads((self.d / 'pred' / f'{base}.json').read_text())
            level = base.split('_')[1]
            for i, (p, r) in enumerate(zip(preds, self.rows)):
                p['parsed_answer'] = (r['answer'] if level == 'A' else r['answer_vi']) if i < k else 'sai'
            (self.d / 'pred' / f'{name}.json').write_text(json.dumps(preds, ensure_ascii=False))
            self.write_sidecar(name)
        (self.d / 'pred' / f'{base}.json').unlink(); (self.d / 'pred' / f'{base}.run.json').unlink()

    def test_three_seeds_are_scored_and_aggregated(self):
        """Điểm của ba hạt giống phải được tổng hợp đúng trong bảng theo mức và bảng chênh lệch."""
        self.seeded_copy('S2_A', [42, 43, 44], [9, 6, 3])
        self.seeded_copy('S3_A', [42, 43, 44], [6, 6, 6])
        r = self.run_score('--expected-seeds', '42,43,44'); self.assertEqual(r.returncode, 0, r.stderr)
        out = self.d / 'out'
        seeds = {x['config_key']: x for x in read_csv(out / 'seeds.csv')}
        self.assertEqual(json.loads(seeds['S2_A']['type_aware_correct_by_seed']), [9, 6, 3])
        self.assertAlmostEqual(float(seeds['S2_A']['type_aware_mean_pct']), 50.0)
        self.assertAlmostEqual(float(seeds['S2_A']['type_aware_sd_pct']), 25.0)
        comp = {(x['comparison'], x['metric']) for x in read_csv(out / 'comparisons.csv')}
        self.assertIn(('S2_seed43_A − S3_seed43_A', 'type_aware_difference_pp'), comp)
        self.assertNotIn(('S2_seed42_A − S3_seed43_A', 'type_aware_difference_pp'), comp)   # Chỉ ghép các lượt cùng seed.
        self.assertIn(('S2_seed44_A − S0b_A', 'type_aware_difference_pp'), comp)            # So nhiều seed với một lượt đối chứng.
        t54 = {x['Cấu hình']: x for x in read_csv(out / 'bang_5_4_muc_A.csv')}
        self.assertEqual(t54['S2']['Đúng theo loại (%)'], '50,0 ± 25,0')
        t57 = {x['So sánh'].split(' (')[0]: x for x in read_csv(out / 'bang_5_7_muc_A.csv')}
        self.assertEqual(t57['S2 − S3']['Chênh lệch độ đúng theo loại (điểm %)'], '0,0')

    def test_naming_seed_and_sidecar_errors_stop_before_scoring(self):
        """Sai quy ước tên, danh sách hạt giống hoặc thông tin đi kèm phải làm lệnh dừng trước khi ghi kết quả."""
        (self.d / 'pred' / 'S2_A_seed42.json').write_text('[]')               # Tên tệp có seed đặt sai vị trí.
        r = self.run_score(); self.assertNotEqual(r.returncode, 0); self.assertIn('S2_A_seed42.json', r.stderr)
        (self.d / 'pred' / 'S2_A_seed42.json').unlink()
        self.write_sidecar('S3_A_blank', image_condition='original')          # Tên tệp ghi ảnh trắng nhưng hồ sơ lượt chạy ghi ảnh thật.
        r = self.run_score(); self.assertNotEqual(r.returncode, 0); self.assertIn('image_condition', r.stderr)
        self.write_sidecar('S3_A_blank')
        (self.d / 'pred' / 'S0b_A.run.json').unlink()                          # Thiếu hồ sơ đi kèm dự đoán.
        r = self.run_score(); self.assertNotEqual(r.returncode, 0); self.assertIn('missing S0b_A.run.json', r.stderr)
        self.write_sidecar('S0b_A')
        self.seeded_copy('S2_A', [42, 43], [9, 6])
        r = self.run_score('--expected-seeds', '42,43,44'); self.assertNotEqual(r.returncode, 0)
        self.assertIn('differ from --expected-seeds', r.stderr)
        self.assertFalse((self.d / 'out').exists())

    def test_mcnemar_exact(self):
        """Kiểm định McNemar chính xác phải trả đúng xác suất cho bảng cân bằng và bảng lệch một phía."""
        self.assertEqual(sl.mcnemar_exact(0, 0), 1.0)
        self.assertAlmostEqual(sl.mcnemar_exact(3, 0), 0.25)
        self.assertAlmostEqual(sl.mcnemar_exact(5, 5), 1.0)


if __name__ == '__main__':
    unittest.main()
