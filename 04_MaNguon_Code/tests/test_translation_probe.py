"""Kiểm dữ liệu gửi vào bộ dịch bằng các mẫu có đáp án, bảo đảm chỉ trường cần dịch được truyền đi."""
import sys
import unittest
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'teacher_aligned'))
from translation_probe import audit_suite, run_probe

class ProbeTests(unittest.TestCase):
    """Kiểm tra việc chạy bộ câu dịch mẫu và ghi nhận lỗi tự động."""
    def suite(self):
        """Tạo bộ thử có một câu hỏi chỉ hướng cùng tham chiếu riêng để phát hiện rò rỉ."""
        return {'cases':[dict(id='q1_question',row_id='q1',split='validation',kind='question',
                              source='Bên trái có gì?',target='English',reference='SECRET REFERENCE',risks=['direction'])]}
    def test_reference_never_sent(self):
        """Bộ dịch chỉ được nhận câu nguồn, ngôn ngữ đích và loại trường, còn kết quả phải ở trạng thái chờ người duyệt."""
        class T:
            """Bộ dịch giả ghi nhận đối số để kiểm tra dữ liệu gửi đi."""
            def translate(self, text, target, kind):
                """Lưu lời gọi và trả bản dịch tiếng Anh của câu hỏi về phía trái."""
                self.received=(text,target,kind)
                return 'What is on the left?'
        t=T(); result=run_probe(self.suite(),t)
        self.assertEqual(t.received,('Bên trái có gì?','English','question'))
        self.assertEqual(result[0]['semantic_review_status'],'pending')
        self.assertIsNone(result[0]['reviewer'])
    def test_test_rejected(self):
        """Bộ thử chứa mẫu Test phải bị từ chối khi rà soát."""
        s=self.suite();s['cases'][0]['split']='test'
        with self.assertRaises(ValueError):audit_suite(s)
    def test_duplicate_rejected(self):
        """Lặp cùng một trường hợp dịch phải làm bước rà soát báo lỗi."""
        s=self.suite();s['cases']*=2
        with self.assertRaises(ValueError):audit_suite(s)
    def test_failure_preserved(self):
        """Nếu bộ dịch gây ngoại lệ, kết quả vẫn phải giữ dòng đó cùng lỗi và trạng thái trượt."""
        class T:
            """Bộ dịch giả mô phỏng lỗi thực thi."""
            def translate(self,*args,**kwargs):
                """Gây ngoại lệ để thử cách ghi lỗi dịch vào kết quả."""
                raise RuntimeError('failed')
        result=run_probe(self.suite(),T())
        self.assertEqual(len(result),1)
        self.assertEqual(result[0]['automatic_checks'],'failed')
        self.assertIsNotNone(result[0]['error'])
    def test_damage_caught_even_if_translator_does_not_guard(self):
        """Bản dịch tự thêm một đại lượng phải trượt bước kiểm tra độc lập sau khi dịch."""
        class T:
            """Bộ dịch giả thêm số liệu ngoài câu nguồn."""
            def translate(self,*args,**kwargs):
                """Trả câu hỏi tiếng Anh có thêm mốc thời gian ba giây."""
                return 'What is on the left at 3 s?'
        result=run_probe(self.suite(),T())
        self.assertEqual(result[0]['automatic_checks'],'failed')

if __name__=='__main__':unittest.main()
