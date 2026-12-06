"""Tạo dữ liệu và trạng thái học thử để tái hiện các lỗi đã gặp khi chuẩn bị hoặc phục hồi huấn luyện."""
import json
import sys
import tempfile
import unittest
from pathlib import Path

PACKAGE = Path(__file__).resolve().parents[1] / 'teacher_aligned'
sys.path.insert(0, str(PACKAGE))


class RecoveryTests(unittest.TestCase):
    """Kiểm tra dữ liệu dùng khi dịch, huấn luyện, duyệt và chấm dự đoán."""
    def contracts(self):
        """Nạp mô-đun chứa các quy tắc kiểm tra dữ liệu và khôi phục."""
        import recovery
        return recovery

    def row(self, split='train'):
        """Tạo một mẫu EduVQA tiếng Việt có ảnh, câu hỏi, đáp án và lời giải."""
        return {'id': 'q1', 'dataset': 'eduvqa', 'language': 'vi', 'split': split,
                'source_group_id': 'g1', 'image_path': 'x.png', 'image_sha256': 'abc',
                'question': 'Trong hình có mấy vật?', 'answer': '2',
                'explanation': 'Có hai vật trong hình.'}

    def test_question_translation_cannot_be_an_answer(self):
        """Dịch câu hỏi thời lượng thành một đáp án số phải bị từ chối."""
        r = self.contracts()
        with self.assertRaisesRegex(ValueError, 'question'):
            r.check_translation('Đoạn này dài bao nhiêu phút?', '3 minutes', 'English', 'question')

    def test_translation_rejects_changed_numbers_and_cjk(self):
        """Bản dịch đổi số hoặc chứa chữ tượng hình ngoài ngôn ngữ đích phải bị bác."""
        r = self.contracts()
        with self.assertRaisesRegex(ValueError, 'numbers'):
            r.check_translation('At t=3T, what remains?', 'Tại t=2T còn bao nhiêu?', 'Vietnamese', 'question')
        with self.assertRaisesRegex(ValueError, 'CJK'):
            r.check_translation('The arrow points left.', 'Mũi tên hướng 左.', 'Vietnamese', 'explanation')

    def test_output_is_parsed_before_translating_each_field(self):
        """Đầu ra có cấu trúc phải được tách thành đáp án và lời giải trước khi dịch từng trường."""
        class Translator:
            """Bộ dịch giả theo dõi nội dung và loại trường được chuyển đến."""
            def __init__(self):
                """Chuẩn bị danh sách lời gọi dịch theo thứ tự."""
                self.calls = []
            def translate(self, text, target, kind='text'):
                """Ghi nhận trường đầu vào và tra bản dịch tương ứng cho câu mẫu."""
                self.calls.append((text, kind))
                return {'North': 'Bắc', 'The arrow points north.': 'Mũi tên hướng bắc.'}[text]
        translator = Translator()
        value = self.contracts().translate_generated(
            'Answer: North Explanation: The arrow points north.', translator)
        self.assertEqual(value['parsed_answer'], 'Bắc')
        self.assertEqual(value['parsed_explanation'], 'Mũi tên hướng bắc.')
        self.assertEqual(translator.calls, [('North', 'answer'), ('The arrow points north.', 'explanation')])
        self.assertEqual(value['raw_answer'], 'North')

    def test_token_overflow_is_rejected_instead_of_truncated(self):
        """Đầu vào hoặc đáp án dài quá giới hạn phải báo lỗi kèm mã mẫu và trường bị vượt."""
        class Tokenizer:
            """Bộ mã hóa giả dùng độ dài văn bản làm số token."""
            def __call__(self, text, **kwargs):
                """Trả về một mã token cho mỗi kí tự của chuỗi đầu vào."""
                return type('Encoded', (), {'input_ids': [1] * len(text)})()
        with self.assertRaisesRegex(ValueError, 'q1.*target'):
            self.contracts().encode_training_row(self.row(), Tokenizer(), 1000, 3)

    def test_scienceqa_text_target_uses_option_not_letter(self):
        """Đáp án huấn luyện ScienceQA dạng chữ phải lấy nội dung phương án và giữ nguyên nhãn trong bản gốc."""
        row = {'dataset': 'scienceqa', 'id': 's1', 'question': 'Which?', 'answer': 'B',
               'choices': ['red', 'blue'], 'explanation': 'The object is blue.'}
        changed = self.contracts().training_row(row, 'text')
        self.assertEqual(changed['answer'], 'blue')
        self.assertEqual(row['answer'], 'B')

    def test_review_requires_names_and_content_digest(self):
        """Chỉ phiếu có người duyệt và mã băm khớp với nội dung hiện tại mới hợp lệ."""
        r = self.contracts()
        row = dict(self.row(), language='en', question_vi=self.row()['question'],
                   answer_vi='2', explanation_vi=self.row()['explanation'],
                   question='How many objects are in the image?', answer='2',
                   explanation='There are two objects in the image.', translation_reviewed=True)
        self.assertFalse(r.translation_review_valid(row))
        row['translation_review'] = {'status': 'approved', 'reviewer': 'Reviewer A',
            'reviewed_at': '2026-10-19T10:00:00+07:00', 'content_sha256': r.translation_digest(row)}
        self.assertTrue(r.translation_review_valid(row))
        row['answer'] = '3'
        self.assertFalse(r.translation_review_valid(row))

    def test_generation_score_accepts_scienceqa_text_and_penalizes_failures(self):
        """Chấm ScienceQA phải nhận nội dung lựa chọn và cho mẫu lỗi 0 điểm trong điểm trung bình."""
        r = self.contracts()
        rows = [{'id': 'a', 'dataset': 'scienceqa', 'answer': 'B', 'choices': ['red', 'blue']},
                {'id': 'b', 'dataset': 'scienceqa', 'answer': 'A', 'choices': ['up', 'down']}]
        predictions = [{'id': 'a', 'parsed_answer': 'blue', 'error': None},
                       {'id': 'b', 'parsed_answer': 'up', 'error': 'runtime failed'}]
        self.assertEqual(r.generation_score(rows, predictions)['score'], .5)

    def test_review_import_cannot_change_split_or_include_test(self):
        """Phiếu duyệt phải loại mẫu Test và từ chối nhập thông tin làm thay đổi cách chia tập."""
        from translation_review import prepare_sheet, apply_sheet
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            prepare_sheet([self.row(), self.row('test') | {'id': 'q2'}], root / 'review.tsv')
            text = (root / 'review.tsv').read_text()
            self.assertNotIn('q2', text)
            with self.assertRaises(ValueError):
                apply_sheet([self.row()], root / 'review.tsv')



class ExistingPipelineTests(unittest.TestCase):
    """Kiểm tra các ràng buộc dữ liệu trên đường dịch và huấn luyện thực tế."""
    def test_machine_translation_is_not_human_review(self):
        """Dữ liệu vừa dịch bằng máy phải mang trạng thái chưa được người duyệt xác nhận."""
        from unittest.mock import patch
        import translate
        class DraftTranslator:
            """Bộ dịch giả cung cấp bản nháp cố định cùng thông tin mô hình cho lệnh dịch."""
            model_id = 'fixture-translator'
            model = type('Model', (), {'config': type('Config', (), {'_commit_hash': 'fixture'})()})()
            def __init__(self, revision=None):
                """Lưu phiên bản mô hình do lệnh dịch yêu cầu."""
                self.revision = revision
            def execution_profile(self):
                """Khai báo đây là cấu hình thực thi dành cho dữ liệu thử."""
                return {'status':'fixture_only'}
            def translate(self, text, target, **kwargs):
                """Trả về cùng một bản nháp tiếng Anh cho mọi trường đầu vào."""
                return 'Draft translation.'
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            source = root/'source.json'
            source.write_text(json.dumps([{'id': 'q', 'split': 'train', 'language': 'vi',
                'question': 'Câu hỏi', 'answer': 'Đáp án', 'explanation': 'Giải thích'}]))
            dest = root/'draft.json'
            with patch.object(sys, 'argv', ['translate.py', '--data', str(source), '--output', str(dest), '--revision', 'a'*40]), \
                 patch.object(translate, 'Translator', DraftTranslator), \
                 patch.object(translate.torch.cuda, 'synchronize', lambda: None):
                translate.main()
            self.assertFalse(json.loads(dest.read_text())[0]['translation_reviewed'])

    def test_dataset_does_not_silently_cut_targets(self):
        """Khi lấy mẫu huấn luyện, đáp án vượt giới hạn token phải gây lỗi thay vì bị cắt."""
        from unittest.mock import patch
        import torch
        from PIL import Image
        import train
        import core
        class Tokenizer:
            """Bộ mã hóa giả mô phỏng tùy chọn cắt chuỗi theo độ dài tối đa."""
            def __call__(self, text, return_tensors='pt', max_length=None, truncation=False):
                """Tạo tensor theo độ dài văn bản và chỉ giới hạn độ dài nếu bật cắt chuỗi."""
                n = len(text)
                if truncation and max_length: n = min(n, max_length)
                return type('Encoded', (), {'input_ids': torch.ones((1, n), dtype=torch.long)})()
        with tempfile.TemporaryDirectory() as td:
            root = Path(td); image = root/'x.png'
            Image.new('RGB', (8, 8)).save(image)
            row = {'id': 'q', 'question': 'Which?', 'answer': 'A long answer.', 'image_path': str(image),
                   'image_sha256': core.sha256(image), 'explanation': 'A long explanation.'}
            model = type('Model', (), {'processor': lambda self, im: torch.zeros(3, 8, 8),
                'backbone': type('Backbone', (), {'t5_tokenizer': Tokenizer()})()})()
            dataset = train.VqaDataset([row], model, 1000, 3)
            with self.assertRaisesRegex(ValueError, 'target'):
                dataset[0]


class CheckpointTests(unittest.TestCase):
    """Kiểm tra chọn điểm lưu và tính hợp lệ của dữ liệu xác thực đã duyệt."""
    def test_lower_loss_cannot_select_worse_generated_answers(self):
        """Giảm hàm mất mát không được bù cho điểm đáp án sinh ra thấp hơn điểm tốt nhất."""
        from recovery import checkpoint_improves
        self.assertFalse(checkpoint_improves({'score': .2, 'failed_n': 0}, .6, .1, 2., 1))
        self.assertFalse(checkpoint_improves({'score': .9, 'failed_n': 1}, .6, .1, 2., 1))
        self.assertFalse(checkpoint_improves({'score': .6, 'failed_n': 0}, .6, .1, 2., 0))
        self.assertTrue(checkpoint_improves({'score': .7, 'failed_n': 0}, .6, 3., 2., 0))

    def test_generated_validation_rejects_test_before_inference(self):
        """Dòng Test phải bị loại trước khi hàm xác thực bắt đầu suy luận."""
        from validation import generated_validation
        with self.assertRaises(ValueError):
            generated_validation(None, [{'id': 't', 'split': 'test'}])

    def test_approved_sheet_round_trip_and_mutation_detection(self):
        """Phiếu đã duyệt phải nhập lại được và việc đổi đáp án nguồn sau đó phải bị phát hiện."""
        from translation_review import prepare_sheet, apply_sheet
        from recovery import translation_review_valid
        import csv
        row = RecoveryTests().row()
        with tempfile.TemporaryDirectory() as td:
            path = Path(td)/'review.tsv'
            prepare_sheet([row], path)
            with path.open(encoding='utf-8-sig', newline='') as stream:
                records = list(csv.DictReader(stream, delimiter='\t'))
            records[0].update(question_en='How many objects are in the image?', answer_en='2',
                explanation_en='There are two objects in the image.', status='approved',
                reviewer='Actual reviewer', reviewed_at='2026-10-19T10:00:00+07:00')
            with path.open('w', encoding='utf-8-sig', newline='') as stream:
                writer = csv.DictWriter(stream, fieldnames=list(records[0]), delimiter='\t')
                writer.writeheader(); writer.writerows(records)
            result = apply_sheet([row], path)
            self.assertTrue(translation_review_valid(result[0]))
            with self.assertRaisesRegex(ValueError, 'source'):
                apply_sheet([dict(row, answer='3')], path)



class GeneratedValidationTests(unittest.TestCase):
    """Kiểm tra thông tin mà mô hình nhận được khi sinh đáp án trên tập xác thực."""
    def test_generation_never_receives_reference_answer(self):
        """Lời nhắc và đối số sinh phải giấu đáp án tham chiếu cùng nhãn đích."""
        from unittest.mock import patch
        from contextlib import nullcontext
        from types import SimpleNamespace
        import torch
        from PIL import Image
        import validation
        from core import sha256
        class Inputs:
            """Lô token giả cung cấp mã và mặt nạ cố định cho hàm sinh."""
            input_ids = torch.tensor([[3, 1]])
            attention_mask = torch.tensor([[1, 1]])
            def to(self, device):
                """Trả lại lô token hiện tại khi mã thử yêu cầu chuyển thiết bị."""
                return self
        class Pixels:
            """Đối tượng ảnh giả hỗ trợ thao tác thêm chiều và chuyển thiết bị."""
            def unsqueeze(self, index):
                """Giữ nguyên ảnh giả khi thêm chiều lô."""
                return self
            def to(self, *args, **kwargs):
                """Trả lại ảnh giả khi chuyển thiết bị hoặc kiểu số."""
                return self
        class Tokenizer:
            """Bộ mã hóa giả thu lời nhắc rồi giải mã thành câu trả lời cố định."""
            eos_token_id = 1
            def __init__(self):
                """Tạo danh sách lưu các lời nhắc đã nhận."""
                self.prompts = []
            def __call__(self, prompt, **kwargs):
                """Lưu lời nhắc để kiểm tra nội dung và trả lô token giả."""
                self.prompts.append(prompt); return Inputs()
            def decode(self, ids, **kwargs):
                """Trả chuỗi có trường đáp án và lời giải cho bước tách đầu ra."""
                return 'Answer: yes Explanation: The object is visible.'
        class Model:
            """Mô hình giả ghi lại đối số sinh để kiểm tra rò rỉ đáp án."""
            compute_dtype = torch.float32
            def __init__(self):
                """Gắn bộ mã hóa giả và tạo danh sách các lần gọi sinh."""
                self.backbone = SimpleNamespace(t5_tokenizer=Tokenizer())
                self.calls = []
            def eval(self):
                """Trả về chính mô hình khi chuyển sang chế độ đánh giá."""
                return self
            def processor(self, image):
                """Trả đối tượng điểm ảnh giả cho đầu vào ảnh."""
                return Pixels()
            def generate(self, *args, **kwargs):
                """Lưu đối số gọi sinh và trả một chuỗi mã token cố định."""
                self.calls.append((args, kwargs)); return torch.tensor([[5, 1]])
        with tempfile.TemporaryDirectory() as td:
            image = Path(td)/'x.png'; Image.new('RGB',(8,8)).save(image)
            row = {'id':'v', 'dataset':'eduvqa', 'split':'validation', 'question':'Is an object visible?',
                   'answer':'SECRET_REFERENCE', 'explanation':'SECRET_EXPLANATION',
                   'image_path':str(image), 'image_sha256':sha256(image)}
            model = Model()
            with patch.object(validation.torch, 'autocast', lambda *args, **kwargs: nullcontext()):
                predictions, score = validation.generated_validation(model, [row])
            self.assertEqual(predictions[0]['raw_output'], 'Answer: yes Explanation: The object is visible.')
            self.assertEqual(score['score'], 0.)
            self.assertNotIn('SECRET', model.backbone.t5_tokenizer.prompts[0])
            self.assertNotIn('labels', model.calls[0][1])

if __name__ == '__main__': unittest.main()
