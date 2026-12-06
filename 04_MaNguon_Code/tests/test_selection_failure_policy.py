"""Dùng lỗi đầu ra và lỗi thực thi giả để kiểm điểm EM và điều kiện được phép chọn checkpoint."""
import copy
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'teacher_aligned'))
from recovery import checkpoint_improves
from vietnamese_selection import score_translated_validation
from expert_review import validate_label_submission


class SelectionFailurePolicyTests(unittest.TestCase):
    """Kiểm tra lỗi nào làm mất điểm một câu và lỗi nào loại cả điểm lưu."""
    def rows(self):
        """Tạo ba câu xác thực có cùng đáp án hướng bắc bằng tiếng Anh và tiếng Việt."""
        return [dict(id=f'v{i}', dataset='eduvqa', split='validation',
                     scoring_contract='eduvqa-v4', answer_type='text', answer='North', answer_vi='Bắc')
                for i in range(3)]

    def translator(self, error=None):
        """Tạo bộ dịch giả có thể trả đáp án hoặc phát sinh ngoại lệ định trước."""
        class Fake:
            """Bộ dịch dùng để mô phỏng đầu ra hợp lệ và lỗi trong khi dịch."""
            def translate(self, text, target, kind='text'):
                """Trả về “Bắc” hoặc phát sinh ngoại lệ được cấu hình."""
                if error:
                    raise error
                return 'Bắc'
        return Fake()

    def score(self, bad):
        """Chấm hai dự đoán đúng cùng một dự đoán tùy chọn để đo ảnh hưởng của lỗi."""
        predictions=[dict(id='v0', raw_output='Answer: North'),
                     dict(id='v1', raw_output='Answer: North'), dict(id='v2', **bad)]
        return score_translated_validation(self.rows(), predictions, self.translator())

    def test_truncated_output_is_zero_but_does_not_disqualify_higher_em(self):
        """Đầu ra bị cắt phải nhận 0 điểm cho câu đó nhưng vẫn cho phép chọn điểm lưu có điểm chung cao hơn."""
        predictions, report=self.score(dict(raw_output='Answer: North', potentially_truncated=True))
        self.assertEqual(report['n'], 3)
        self.assertEqual(report['score'], 2/3)
        self.assertEqual(report['runtime_failed_n'], 0)
        self.assertEqual(report['output_failed_n'], 1)
        self.assertEqual(predictions[-1]['error_kind'], 'output')
        self.assertTrue(checkpoint_improves(report, .5, 1., 2., 1))

    def test_malformed_answer_is_zero_but_measurement_is_eligible(self):
        """Đáp án sai định dạng phải làm điểm còn hai phần ba và không bị tính là lỗi thực thi."""
        _, report=self.score(dict(raw_output='not the required format'))
        self.assertEqual(report['runtime_failed_n'], 0)
        self.assertEqual(report['score'], 2/3)
        self.assertTrue(checkpoint_improves(report, .5, 1., 2., 1))

    def test_upstream_runtime_failure_disqualifies_even_with_higher_em(self):
        """Lỗi thực thi từ bước trước phải loại điểm lưu dù điểm khớp chính xác cao hơn."""
        predictions, report=self.score(dict(error='CUDA out of memory', error_kind='runtime'))
        self.assertEqual(report['runtime_failed_n'], 1)
        self.assertEqual(predictions[-1]['error_kind'], 'runtime')
        self.assertFalse(checkpoint_improves(report, .5, 1., 2., 1))

    def test_unclassified_upstream_failure_is_not_silently_reclassified_as_output(self):
        """Lỗi cũ chưa phân loại phải được tính là lỗi thực thi và ngăn chọn điểm lưu."""
        _, report=self.score(dict(error='legacy failure'))
        self.assertEqual(report['runtime_failed_n'], 1)
        self.assertFalse(checkpoint_improves(report, .5, 1., 2., 1))

    def test_translation_content_rejection_is_output_failure(self):
        """Bản dịch bị bác vì nội dung phải được tính là lỗi đầu ra với điểm câu bằng 0."""
        _, report=score_translated_validation(self.rows()[:1],
            [dict(id='v0', raw_output='Answer: North')], self.translator(ValueError('changed protected symbol')))
        self.assertEqual(report['runtime_failed_n'], 0)
        self.assertEqual(report['output_failed_n'], 1)
        self.assertEqual(report['score'], 0)

    def test_translation_runtime_failure_is_not_an_ordinary_incorrect_answer(self):
        """Lỗi thực thi của bộ dịch phải được đếm riêng và loại điểm lưu."""
        _, report=score_translated_validation(self.rows()[:1],
            [dict(id='v0', raw_output='Answer: North')], self.translator(RuntimeError('CUDA out of memory')))
        self.assertEqual(report['runtime_failed_n'], 1)
        self.assertFalse(checkpoint_improves(report, -.1, 1., 2., 1))

    def test_generation_boundary_distinguishes_parser_failure_from_cuda_failure(self):
        """Sinh văn bản sai định dạng và gặp lỗi CUDA phải được ghi vào hai loại lỗi khác nhau."""
        from contextlib import nullcontext
        from tempfile import TemporaryDirectory
        from types import SimpleNamespace
        from unittest.mock import patch
        import torch
        from PIL import Image
        import validation
        class Movable:
            """Đối tượng giả có kích thước tensor và hỗ trợ thao tác chuyển thiết bị."""
            shape=(1,2)
            def to(self,*args,**kwargs):
                """Giữ nguyên đối tượng giả khi yêu cầu chuyển thiết bị."""
                return self
            def unsqueeze(self,*args):
                """Trả đối tượng hiện tại khi mã thử thêm một chiều."""
                return self
        class Tokenizer:
            """Bộ mã hóa giả dùng để tạo đầu ra sai định dạng."""
            eos_token_id=1
            def __call__(self,*args,**kwargs):
                """Trả một lô có mã token, mặt nạ và phương thức chuyển thiết bị giả."""
                return SimpleNamespace(input_ids=Movable(),attention_mask=Movable(),to=lambda *_:self(*args,**kwargs))
            def decode(self,*args,**kwargs):
                """Trả chuỗi sai định dạng để kích hoạt nhánh lỗi đọc đầu ra."""
                return 'malformed output'
        with TemporaryDirectory() as folder:
            image=Path(folder)/'fixture.png';Image.new('RGB',(2,2)).save(image)
            row=dict(self.rows()[0],image_path=str(image),image_sha256=validation.sha256(image),question='Question?')
            model=SimpleNamespace(eval=lambda:None,backbone=SimpleNamespace(t5_tokenizer=Tokenizer()),
                compute_dtype=torch.float32,processor=lambda _:Movable(),generate=lambda *a,**k:torch.tensor([[2,1]]))
            with patch.object(validation.torch,'autocast',return_value=nullcontext()):
                predictions,report=validation.generated_validation(model,[row])
                self.assertEqual(predictions[0]['error_kind'],'output')
                self.assertEqual(report['runtime_failed_n'],0)
                self.assertEqual(report['output_failed_n'],1)
                model.generate=lambda *a,**k: (_ for _ in ()).throw(RuntimeError('synthetic CUDA failure'))
                predictions,report=validation.generated_validation(model,[row])
                self.assertEqual(predictions[0]['error_kind'],'runtime')
                self.assertEqual(report['runtime_failed_n'],1)


class LabelDisclosureTests(unittest.TestCase):
    """Kiểm tra thông tin người duyệt phải khai khi nộp phiếu nhãn."""
    def template(self):
        """Tạo mẫu phiếu với mã kiểm tra, mã câu hỏi, nội dung câu hỏi và mã băm ảnh."""
        return dict(audit_id='fixture', qa_id='fixture', question='fixture', image_sha256='f'*64)

    def entry(self):
        """Tạo phiếu đã nộp có thông tin người duyệt và khai báo nguồn tham khảo."""
        return dict(self.template(), status='submitted', independent_answer='fixture',
            independent_reasoning='fixture', reviewer='fixture', reviewed_at='2026-10-29T12:00:00+07:00',
            prior_involvement_disclosed='Không tham gia tạo hoặc sửa nhãn các câu được giao.',
            source_consulted='Không tra cứu.')

    def test_submitted_review_requires_both_disclosures(self):
        """Phiếu đã nộp thiếu khai báo về việc tham gia trước đó hoặc nguồn tra cứu phải bị bác."""
        for key in ['prior_involvement_disclosed', 'source_consulted']:
            for value in [None, '', '   ', True]:
                entry=self.entry();entry[key]=value
                with self.subTest(key=key,value=value), self.assertRaises(ValueError):
                    validate_label_submission([entry], [self.template()])

    def test_disclosed_involvement_does_not_become_independence_certification(self):
        """Khai báo có tham gia trước đó không được coi là chứng nhận độc lập hay duyệt toàn bộ dữ liệu."""
        entry=self.entry();entry['prior_involvement_disclosed']='Có tham gia sửa nhãn; cần người quản lý xét vai trò.'
        report=validate_label_submission([entry], [self.template()])
        self.assertEqual(report['completed'], 1)
        self.assertFalse(report['reviewer_independence_verified_by_software'])
        self.assertFalse(report['approved_dataset'])

    def test_pending_packet_remains_untouched_and_does_not_require_answers(self):
        """Phiếu còn chờ phải giữ nguyên nội dung và chưa cần điền các trường trả lời."""
        entry=dict(self.template(),status='pending');before=copy.deepcopy(entry)
        report=validate_label_submission([entry],[self.template()])
        self.assertEqual(report['pending'],1)
        self.assertEqual(entry,before)


if __name__ == '__main__':
    unittest.main()
