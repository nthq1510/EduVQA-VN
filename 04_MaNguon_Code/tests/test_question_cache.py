"""Dùng câu hỏi Validation để kiểm tệp bản dịch cố định, cách xác minh tệp và điều kiện loại nhãn."""
import copy
import sys
import unittest
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'teacher_aligned'))


class QuestionCacheTests(unittest.TestCase):
    """Kiểm tra cách đóng băng bản dịch câu hỏi và dùng lại khi chọn mô hình."""
    def rows(self):
        """Tạo mẫu xác thực có câu hỏi tiếng Việt, bản tiếng Anh đã duyệt và đáp án để phát hiện rò rỉ."""
        return [{'id':'v1','dataset':'eduvqa','split':'validation','scoring_contract':'eduvqa-v4',
          'image_sha256':'f'*64,'source_group_id':'g','question_vi':'Hướng nào?',
          'question':'APPROVED ENGLISH','answer':'SECRET GOLD','answer_vi':'Bắc',
          'explanation':'SECRET REASON','answer_type':'text'}]
    def translator(self,failed=False):
        """Tạo bộ dịch giả có thể trả kết quả cố định hoặc báo lỗi theo yêu cầu."""
        class Fake:
            """Bộ dịch giả ghi lại nội dung dịch và khai báo cấu hình thực thi cố định."""
            def __init__(self):
                """Khởi tạo danh sách lời gọi dịch."""
                self.calls=[]
            def execution_profile(self):
                """Trả về mã mô hình, phiên bản và trạng thái tắt lấy mẫu của bộ dịch giả."""
                return {'model_id':'fixture','resolved_revision':'a'*40,'do_sample':False}
            def translate(self,text,target,kind='text'):
                """Ghi lại lời gọi rồi trả câu hỏi tiếng Anh hoặc gây lỗi dịch mô phỏng."""
                self.calls.append((text,target,kind))
                if failed:raise ValueError('fixture translation error')
                return 'Which direction?'
        return Fake()
    def api(self):
        """Nạp mô-đun quản lí bản dịch câu hỏi đã lưu."""
        import question_cache;return question_cache

    def test_cache_build_only_sends_question_vi_and_contains_no_reference_fields(self):
        """Bước dựng bộ nhớ đệm chỉ được gửi câu hỏi tiếng Việt và phải loại các trường đáp án, lời giải và câu hỏi đã duyệt."""
        api=self.api();t=self.translator();cache=api.build_cache(self.rows(),t)
        self.assertEqual(t.calls,[('Hướng nào?','English','question')])
        import json
        self.assertNotIn('SECRET',json.dumps(cache))
        self.assertNotIn('APPROVED ENGLISH',json.dumps(cache))
        self.assertFalse(cache['translator_quality_certified'])

    def test_test_input_is_rejected_before_any_translator_call(self):
        """Dòng Test phải bị từ chối trước khi bộ dịch nhận bất kì lời gọi nào."""
        rows=self.rows();rows[0]['split']='test';t=self.translator()
        with self.assertRaises(ValueError):self.api().build_cache(rows,t)
        self.assertFalse(t.calls)

    def test_apply_uses_auto_question_instead_of_reviewed_english(self):
        """Áp dụng bộ nhớ đệm phải dùng câu hỏi dịch tự động và giữ nguyên câu hỏi đã duyệt trong dữ liệu gốc."""
        api=self.api();rows=self.rows();cache=api.build_cache(rows,self.translator())
        applied=api.apply_cache(rows,cache)
        self.assertEqual(applied[0]['question'],'Which direction?')
        self.assertEqual(rows[0]['question'],'APPROVED ENGLISH')
        self.assertEqual(applied[0]['_selection_input_mode'],'frozen_auto_vi')

    def test_changed_source_missing_extra_and_duplicate_ids_are_rejected(self):
        """Đổi câu nguồn hoặc thiếu, thừa hay trùng mã đều phải khiến bước áp dụng bộ nhớ đệm báo lỗi."""
        api=self.api();rows=self.rows();cache=api.build_cache(rows,self.translator())
        changed=copy.deepcopy(rows);changed[0]['question_vi']='Câu hỏi khác?'
        with self.assertRaises(ValueError):api.apply_cache(changed,cache)
        for entries in [[],cache['entries']*2,cache['entries']+[dict(cache['entries'][0],id='extra')]]:
            bad=copy.deepcopy(cache);bad['entries']=entries
            with self.assertRaises(ValueError):api.apply_cache(rows,bad)

    def test_failed_translation_is_retained_and_has_no_english_fallback(self):
        """Lỗi dịch phải giữ mẫu với câu hỏi rỗng và cờ lỗi riêng."""
        api=self.api();rows=self.rows();cache=api.build_cache(rows,self.translator(failed=True))
        applied=api.apply_cache(rows,cache)
        self.assertEqual(len(applied),1);self.assertEqual(applied[0]['question'],'')
        self.assertTrue(applied[0]['_input_translation_error'])

    def test_profile_change_is_rejected(self):
        """Đổi phiên bản bộ dịch phải làm bước đối chiếu cấu hình báo lỗi."""
        api=self.api();cache=api.build_cache(self.rows(),self.translator())
        wrong=self.translator().execution_profile();wrong['resolved_revision']='b'*40
        with self.assertRaises(ValueError):api.assert_profile(cache,wrong)

    def test_translation_mutating_its_profile_is_rejected(self):
        """Nếu cấu hình bộ dịch thay đổi ngay trong lúc dịch, bước dựng bộ nhớ đệm phải bị hủy."""
        api=self.api();t=self.translator();original=t.execution_profile
        t.calls=[]
        t.execution_profile=lambda:dict(original(),resolved_revision=('a' if not t.calls else 'b')*40)
        with self.assertRaises(ValueError):api.build_cache(self.rows(),t)

    def test_input_preparation_contains_validation_only_without_targets(self):
        """Chuẩn bị đầu vào phải chỉ giữ câu hỏi xác thực và bỏ đáp án cùng lời giải."""
        api=self.api();rows=self.rows()+[dict(self.rows()[0],id='train',split='train')]
        inputs=api.validation_questions(rows)
        self.assertEqual([x['id'] for x in inputs],['v1'])
        self.assertNotIn('answer',inputs[0]);self.assertNotIn('explanation',inputs[0])

    def test_full_pipeline_report_identifies_auto_input_scope(self):
        """Báo cáo chấm qua dịch phải nêu phạm vi câu hỏi tự động và ghi mã băm bộ nhớ đệm."""
        from vietnamese_selection import score_translated_validation
        api=self.api();rows=api.apply_cache(self.rows(),api.build_cache(self.rows(),self.translator()))
        class Output:
            """Bộ dịch đầu ra giả dùng một đáp án tiếng Việt cố định."""
            def translate(self,text,target,kind='text'):
                """Trả đáp án “Bắc” cho lời gọi dịch đầu ra."""
                return 'Bắc'
        _,report=score_translated_validation(rows,[{'id':'v1','raw_output':'Answer: North'}],Output())
        self.assertEqual(report['score'],1.)
        self.assertEqual(report['input_translation_scope'],'frozen_automatic_vietnamese_questions')
        self.assertIn('question_cache_sha256',report)


if __name__=='__main__':unittest.main()
