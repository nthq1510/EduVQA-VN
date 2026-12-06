"""Dùng đầu ra giả để kiểm điều kiện đối chiếu mô hình, cách chấm đối tượng đếm và ngôn ngữ tham chiếu mức A."""
import hashlib
import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'teacher_aligned'))
sys.path.insert(0, str(ROOT))
import parity_stats as ps
from experiment_v4.scoring import (score_answer, LEGACY_SCORER, CANDIDATE_SCORER, R5_SCORER,
                                   CANDIDATE_V2_SCORER)

EVALUATE = ROOT / 'teacher_aligned' / 'evaluate.py'


def good_record(sample_id, seed=0):
    """Tạo một bản đối chiếu có nhiễu nhỏ và các điều kiện ảnh, bộ tách từ đều đạt."""
    g = torch.Generator().manual_seed(seed)
    reference = torch.randn(1, 32, 8, generator=g) * 10
    exact = reference + torch.randn(1, 32, 8, generator=g)
    prefix = reference + torch.randn(1, 32, 8, generator=g) * 0.02
    logits_ref = torch.randn(1, 1, 50, generator=g)
    record = ps.sample_record(sample_id, prefix, reference, exact, logits_ref + 0.001, logits_ref, [3, 4], [3, 4])
    record.update(pixel_check_passed=True, tokenizer_match=True)
    return record


class ParityGate(unittest.TestCase):
    """Kiểm tra quyết định chấp nhận kết quả đối chiếu mô hình."""
    def setUp(self):
        """Tạo năm bản đối chiếu đạt với các hạt giống khác nhau."""
        self.records = [good_record(f's{i}', seed=i) for i in range(5)]

    def decide(self, records, requested=5, mismatches=()):
        """Tổng hợp bản ghi và trả quyết định theo số mẫu yêu cầu cùng các mã bị lệch."""
        summary = ps.summarize(records) if records else None
        return ps.gate(summary, records, requested, list(mismatches))

    def test_all_checks_pass(self):
        """Đủ năm mẫu vượt qua mọi điều kiện phải cho kết quả đạt."""
        self.assertTrue(self.decide(self.records)['passed'])

    def test_prefix_pass_with_other_mismatches_fails(self):
        # Tỉ số của prefix đạt nhưng ảnh, token và dự đoán đầu không khớp nên cả lượt vẫn phải trượt.
        """Dù tiền tố đạt, lệch ảnh, bộ tách từ hoặc token đầu tiên vẫn phải khiến đối chiếu trượt."""
        bad = dict(self.records[0], pixel_check_passed=False, tokenizer_match=False, top1_match=False,
                   greedy_sequence_match=False)
        result = self.decide([bad] + self.records[1:])
        self.assertTrue(ps.verdict(ps.summarize([bad] + self.records[1:]))['passed'])
        self.assertFalse(result['passed'])
        self.assertFalse(result['checks']['pixels_match'])
        self.assertFalse(result['checks']['tokenizer_match'])
        self.assertFalse(result['checks']['first_token_match'])

    def test_missing_samples_or_identity_mismatch_fail(self):
        """Thiếu mẫu, không có mẫu hoặc sai mã nhận dạng đều phải khiến đối chiếu trượt."""
        self.assertFalse(self.decide(self.records[:4])['passed'])
        self.assertFalse(self.decide(self.records, mismatches=['s9'])['passed'])
        self.assertFalse(self.decide([], requested=5)['passed'])

    def test_greedy_divergence_is_reported_not_gated(self):
        """Sai khác ở chuỗi sinh tham lam phải được thống kê nhưng vẫn cho phép đạt nếu các điều kiện bắt buộc đều đúng."""
        drift = dict(self.records[1], greedy_sequence_match=False)
        result = self.decide([self.records[0], drift] + self.records[2:])
        self.assertTrue(result['passed'])
        self.assertEqual(result['greedy_sequence_match_reported']['k'], 4)


class CountedObject(unittest.TestCase):
    """Kiểm tra đáp án số đếm có kèm tên vật trong hai ngôn ngữ."""
    ref = {'answer': '2 quả nặng.', 'answer_type': 'numeric',
           'numeric': {'value': 2, 'unit': '1', 'absolute_tolerance': 0}}
    ref_en = {'answer': '2 weights.', 'answer_type': 'numeric',
              'numeric': {'value': 2, 'unit': '1', 'absolute_tolerance': 0}}

    def correct(self, text, ref, revision, language=None):
        """Trả về kết quả chấm một câu trả lời theo đáp án, phiên bản và ngôn ngữ chỉ định."""
        return score_answer(text, ref, scorer_revision=revision, reference_language=language)['primary_correct']

    def test_old_revisions_keep_their_behaviour(self):
        """Các bộ chấm cũ vẫn phải chấp nhận ví dụ đúng số lượng nhưng sai tên vật."""
        self.assertTrue(self.correct('2 neutron.', self.ref, LEGACY_SCORER))
        self.assertTrue(self.correct('2 neutron.', self.ref_en, CANDIDATE_SCORER, 'en'))

    def test_new_revisions_reject_the_wrong_object(self):
        """Bộ chấm mới phải bác tên vật sai dù con số đúng."""
        self.assertFalse(self.correct('2 neutron.', self.ref, R5_SCORER))
        self.assertFalse(self.correct('2 neutron.', self.ref_en, CANDIDATE_V2_SCORER, 'en'))
        self.assertFalse(self.correct('2 hạt.', self.ref, R5_SCORER))

    def test_new_revisions_keep_correct_answers(self):
        """Tên vật phù hợp và số lượng đúng phải được chấp nhận, còn sai số lượng phải bị bác."""
        self.assertTrue(self.correct('2 quả nặng.', self.ref, R5_SCORER))
        self.assertTrue(self.correct('2.', self.ref, R5_SCORER))
        self.assertTrue(self.correct('2 weights.', self.ref_en, CANDIDATE_V2_SCORER, 'en'))
        self.assertTrue(self.correct('2 weight.', self.ref_en, CANDIDATE_V2_SCORER, 'en'))
        self.assertFalse(self.correct('3 quả nặng.', self.ref, R5_SCORER))

    def test_bare_number_reference_still_accepts_a_count_noun(self):
        """Khi đáp án chuẩn chỉ ghi số, dự đoán có thể kèm danh từ đếm mà vẫn đúng."""
        bare = dict(self.ref, answer='2.')
        self.assertTrue(self.correct('2 neutron.', bare, R5_SCORER))


class LevelAReferences(unittest.TestCase):
    """Kiểm tra yêu cầu về đáp án tham chiếu tiếng Anh ở mức A."""
    def setUp(self):
        """Chuẩn bị dữ liệu xác thực và tệp dự đoán trùng đáp án trong thư mục tạm."""
        self.d = Path(tempfile.mkdtemp())
        self.rows = [dict(id=f'q{i}', dataset='eduvqa', split='validation', language='en', scoring_contract='eduvqa-v4',
                          source_group_id=f'g{i}', image_id=f'im{i}', answer_type='text', numeric=None,
                          question=f'Q{i}?', answer=f'Answer {i}.', answer_vi=f'Đáp án {i}.', explanation='e',
                          translation_reviewed=True) for i in range(3)]
        self.data = self.d / 'data.json'
        self.data.write_text(json.dumps(self.rows, ensure_ascii=False))
        self.pred = self.d / 'pred.json'
        self.pred.write_text(json.dumps([dict(id=r['id'], split='validation', error=None, parsed_answer=r['answer'],
                                              parsed_explanation='e') for r in self.rows]))

    def evaluate(self, *extra, output='out.json'):
        """Chạy lệnh đánh giá với tham chiếu tiếng Anh và các tùy chọn bổ sung."""
        return subprocess.run([sys.executable, '-B', str(EVALUATE), '--data', str(self.data), '--split', 'validation',
                               '--predictions', str(self.pred), '--output', str(self.d / output),
                               '--reference-language', 'en', *extra], capture_output=True, text=True)

    def test_reviewed_english_references_score(self):
        """Dùng đáp án tiếng Anh đã duyệt phải đạt độ đúng theo loại bằng 100% trên dữ liệu mẫu."""
        r = self.evaluate(); self.assertEqual(r.returncode, 0, r.stderr)
        self.assertEqual(json.loads((self.d / 'out.json').read_text())['type_aware_accuracy_pct'], 100.0)

    def test_vietnamese_reference_file_is_refused_at_level_a(self):
        """Lệnh chấm mức A phải báo lỗi khi nhận tệp đáp án tham chiếu tiếng Việt."""
        vi = [dict(id=r['id'], split='validation', answer=r['answer_vi']) for r in self.rows]
        (self.d / 'refs_vi.json').write_text(json.dumps(vi, ensure_ascii=False))
        r = self.evaluate('--references', str(self.d / 'refs_vi.json'))
        self.assertNotEqual(r.returncode, 0); self.assertIn('Level A', r.stderr)

    def test_unreviewed_english_rows_are_refused(self):
        """Mẫu tiếng Anh chưa được duyệt phải bị từ chối ở mức A."""
        self.data.write_text(json.dumps([dict(r, translation_reviewed=False) for r in self.rows], ensure_ascii=False))
        r = self.evaluate(); self.assertNotEqual(r.returncode, 0); self.assertIn('reviewed English', r.stderr)

    def test_reference_hash_pin(self):
        """Tệp tham chiếu chỉ được chấp nhận khi mã băm khớp giá trị đã chốt."""
        good = hashlib.sha256(self.data.read_bytes()).hexdigest()
        self.assertEqual(self.evaluate('--expected-references-sha256', good).returncode, 0)
        r = self.evaluate('--expected-references-sha256', '0' * 64, output='out2.json')
        self.assertNotEqual(r.returncode, 0); self.assertIn('pinned', r.stderr)


if __name__ == '__main__':
    unittest.main()
