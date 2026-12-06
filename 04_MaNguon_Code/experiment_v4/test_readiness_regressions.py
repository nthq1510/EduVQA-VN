"""Tái hiện các trường hợp biên trên CPU và đối chiếu với hành vi mong đợi trước khi chạy mô hình."""
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

ROOT=Path(__file__).resolve().parents[2]
sys.path[:0]=[str(ROOT/'04_MaNguon_Code'),str(ROOT/'04_MaNguon_Code/teacher_aligned')]
from experiment_v4.scoring import score_answer
from experiment_v4.metrics import score_rows
from experiment_v4 import text_metrics

class ReadinessRegressions(unittest.TestCase):
    """Kiểm tra cách chấm số, lời giải và dự đoán lỗi trước khi chạy đánh giá."""
    def test_explanation_metrics_can_preserve_case_and_nfc(self):
        """Phép so lời giải phải phân biệt hoa thường khi được yêu cầu nhưng coi hai dạng Unicode của cùng chữ là tương đương."""
        from experiment_v4.scoring import normalize_text
        tokens=lambda text:normalize_text(text).split()
        self.assertEqual(text_metrics.compute_corpus_bleu4(['alpha beta gamma delta'],['ALPHA BETA GAMMA DELTA'],tokenizer=tokens),0)
        self.assertEqual(text_metrics.compute_rouge_l('alpha beta','ALPHA BETA',tokenizer=tokens),0)
        self.assertEqual(text_metrics.compute_rouge_l('nhiệt','nhie\u0323\u0302t',tokenizer=tokens),1)
    def test_e_notation_and_explicit_units(self):
        """Số viết bằng kí hiệu e phải được chấm theo giá trị và đơn vị, còn đáp án chứa nhiều giá trị phải bị bác."""
        ref={'answer':'2 s','answer_type':'numeric','numeric':{'value':2,'unit':'s','absolute_tolerance':0}}
        for pred in ['2e3 ms','2E+3 ms','2e0 s']:
            with self.subTest(pred=pred):self.assertTrue(score_answer(pred,ref)['primary_correct'])
        for pred in ['-2e3 ms','2e3 mS','2e3','2e309 ms','2e3 ms or 3 s']:
            with self.subTest(pred=pred):self.assertFalse(score_answer(pred,ref)['primary_correct'])

    def test_failed_numeric_has_no_positive_diagnostic_judgment(self):
        """Dự đoán có lỗi phải nhận điểm số bằng 0 cả ở chỉ số tổng hợp lẫn kết quả từng mẫu."""
        ref={'id':'n','answer':'2 s','answer_type':'numeric','numeric':{'value':2,'unit':'s','absolute_tolerance':0}}
        result=score_rows([ref],[{'id':'n','parsed_answer':'2 s','error':'translation failure'}])
        self.assertEqual(result['numeric_accuracy'],0)
        self.assertFalse(result['scores'][0]['numeric']['correct'])

    def test_failed_prediction_cannot_earn_explanation_credit(self):
        """Dự đoán có cờ lỗi phải nhận 0 điểm BLEU và ROUGE cho lời giải."""
        with tempfile.TemporaryDirectory() as d:
            d=Path(d)
            (d/'rows.json').write_text(json.dumps([{'id':'x','split':'validation','dataset':'eduvqa',
                'source_group_id':'synthetic_group','image_id':'synthetic_image',
                'scoring_contract':'eduvqa-v4','answer':'x','answer_type':'text','explanation':'one two three four',
                'language':'en','translation_reviewed':True}]))
            (d/'pred.json').write_text(json.dumps([{'id':'x','parsed_answer':'x','parsed_explanation':'one two three four','error':'runtime failure'}]))
            p=subprocess.run([sys.executable,str(ROOT/'04_MaNguon_Code/teacher_aligned/evaluate.py'),
                '--data',str(d/'rows.json'),'--predictions',str(d/'pred.json'),'--split','validation',
                '--reference-language','en','--output',str(d/'score.json')],capture_output=True,text=True)
            self.assertEqual(p.returncode,0,p.stderr)
            result=json.loads((d/'score.json').read_text())
            self.assertEqual(result['strict_em_pct'],0)
            self.assertEqual(result['bleu4_explanation_pct'],0)
            self.assertEqual(result['rougeL_explanation_pct'],0)

    def test_perfect_explanation_is_reported_on_percent_scale(self):
        """Lời giải khớp hoàn toàn phải được báo cáo với BLEU-4 bằng 100 trên thang phần trăm."""
        with tempfile.TemporaryDirectory() as d:
            d=Path(d)
            (d/'rows.json').write_text(json.dumps([{'id':'x','split':'validation','dataset':'eduvqa',
                'source_group_id':'synthetic_group','image_id':'synthetic_image',
                'scoring_contract':'eduvqa-v4','answer':'x','answer_type':'text','explanation':'one two three four',
                'language':'en','translation_reviewed':True}]))
            (d/'pred.json').write_text(json.dumps([{'id':'x','parsed_answer':'x','parsed_explanation':'one two three four'}]))
            p=subprocess.run([sys.executable,str(ROOT/'04_MaNguon_Code/teacher_aligned/evaluate.py'),
                '--data',str(d/'rows.json'),'--predictions',str(d/'pred.json'),'--split','validation',
                '--reference-language','en','--output',str(d/'score.json')],capture_output=True,text=True)
            self.assertEqual(p.returncode,0,p.stderr)
            self.assertEqual(json.loads((d/'score.json').read_text())['bleu4_explanation_pct'],100)

if __name__=='__main__':unittest.main()
