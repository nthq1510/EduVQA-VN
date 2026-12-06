"""Kiểm tra các điều kiện nhận dữ liệu và cách xử lí đầu vào không hợp lệ khi chuẩn bị huấn luyện."""
from copy import deepcopy
from pathlib import Path
import sys
import unittest
from unittest.mock import patch
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'teacher_aligned'))
from experiment_v4.metadata_review import apply_reviews, row_hash
from translate import translate_record


class PreparationGuards(unittest.TestCase):
    """Kiểm tra việc tách đáp án khỏi dữ liệu dịch và xác minh phiếu duyệt."""
    def test_test_translation_never_receives_targets(self):
        """Khi dịch mẫu Test, bộ dịch chỉ được nhận trường đầu vào và phải báo lỗi nếu mẫu chứa đáp án."""
        class Spy:
            """Bộ dịch giả ghi lại từng văn bản và loại trường nhận được."""
            def __init__(self):
                """Khởi tạo danh sách trống để theo dõi lời gọi dịch."""
                self.calls=[]
            def translate(self,text,target,kind):
                """Lưu nội dung lời gọi rồi trả về một câu hỏi tiếng Anh cố định."""
                self.calls.append((text,kind));return 'What is shown?'
        spy=Spy();row={'id':'t','split':'test','language':'vi','question':'Hình gì?'}
        result=translate_record(row,spy)
        self.assertEqual(spy.calls,[('Hình gì?','question')])
        self.assertFalse(set(result)&{'answer','answer_vi','explanation','explanation_vi'})
        with self.assertRaises(ValueError):translate_record(dict(row,answer='secret'),spy)

    def test_pending_metadata_cannot_become_approval(self):
        """Phiếu đang chờ duyệt hoặc mang mã băm nguồn đã bị sửa không được dùng để xác nhận bản dịch."""
        source={'id':'q','revision_events':[{'actor_type':'ai'}]}
        queue=[{'id':'q','source_row_sha256':row_hash(source),'human_status':'pending','reviewer':''}]
        with patch('experiment_v4.metadata_review.read',return_value=[source]):
            with self.assertRaises(ValueError):apply_reviews(queue)
            altered=deepcopy(queue);altered[0]['source_row_sha256']='0'*64
            with self.assertRaises(ValueError):apply_reviews(altered)


if __name__=='__main__':unittest.main()
