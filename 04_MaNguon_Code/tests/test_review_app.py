"""Kiểm thao tác duyệt bản dịch trên dữ liệu mẫu và đối chiếu trạng thái, quyết định đã lưu."""
import json
import sys
import tempfile
import unittest
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'teacher_aligned'))
from translation_review import prepare_sheet
from review_app import ReviewSession

class ReviewAppTests(unittest.TestCase):
    """Kiểm tra thao tác chỉnh sửa, duyệt và tiếp tục công việc trong ứng dụng duyệt bản dịch."""
    def fixture(self, root):
        """Tạo dữ liệu nguồn và phiếu TSV trong thư mục thử rồi mở phiên duyệt."""
        row={'id':'q','split':'train','dataset':'eduvqa','source_group_id':'g','image_sha256':'abc',
             'image_path':'03_DuLieu/raw_images/fixture.png','question':'Có mấy vật?',
             'answer':'2','explanation':'Có hai vật.'}
        source=root/'source.json';source.write_text(json.dumps([row]))
        sheet=root/'review.tsv';prepare_sheet([row],sheet)
        return ReviewSession(source,sheet)

    def test_approval_needs_reviewer_and_correct_numbers(self):
        """Thiếu tên người duyệt hoặc sai số liệu phải khiến phiếu còn chờ và chưa thể xuất."""
        with tempfile.TemporaryDirectory() as td:
            session=self.fixture(Path(td))
            with self.assertRaises(ValueError):
                session.save(0,'How many objects?','2','There are two objects.','','',True)
            with self.assertRaises(ValueError):
                session.save(0,'How many objects?','3','There are two objects.','Reviewer','',True)
            self.assertEqual(session.records[0]['status'],'pending')
            with self.assertRaises(ValueError): session.export()

    def test_explicit_approval_exports_and_edit_resets_approval(self):
        """Xác nhận tường minh cho phép xuất phiếu, còn sửa bản dịch phải đưa phiếu về trạng thái chờ."""
        with tempfile.TemporaryDirectory() as td:
            session=self.fixture(Path(td))
            session.save(0,'How many objects?','2','There are two objects.','Reviewer','Checked.',True)
            result=json.loads(Path(session.export()).read_text())
            self.assertEqual(len(result),1)
            self.assertEqual(result[0]['translation_review']['reviewer'],'Reviewer')
            session.save(0,'How many objects?','2','There are two objects.','Reviewer','Changed.',False)
            self.assertEqual(session.records[0]['reviewer'],'')
            self.assertEqual(session.records[0]['status'],'pending')
            with self.assertRaises(ValueError): session.export()

    def test_approval_moves_to_next_pending_and_resumes_after_reopen(self):
        """Sau khi duyệt phải chuyển tới dòng đang chờ và khi mở lại phải tiếp tục đúng vị trí."""
        with tempfile.TemporaryDirectory() as td:
            root=Path(td)
            session=self.fixture(root)
            first=json.loads(session.source.read_text())[0]
            rows=[dict(first,id='q'+str(i)) for i in range(3)]
            session.source.write_text(json.dumps(rows))
            session.sheet.unlink()
            prepare_sheet(rows,session.sheet)
            session=ReviewSession(session.source,session.sheet)
            session.save(1,'How many objects?','2','There are two objects.','Reviewer','',True)
            result=session.save(0,'How many objects?','2','There are two objects.','Reviewer','',True)
            self.assertEqual(result[0],2)
            reopened=ReviewSession(session.source,session.sheet)
            self.assertEqual([r['status'] for r in reopened.records],['approved','approved','pending'])
            result=reopened.save(2,'How many objects?','2','There are two objects.','Reviewer','',True)
            self.assertEqual(result[0],2)

    def test_draft_stays_on_current_row(self):
        """Lưu nháp phải giữ nguyên vị trí và trạng thái chờ duyệt."""
        with tempfile.TemporaryDirectory() as td:
            session=self.fixture(Path(td))
            result=session.save(0,'How many objects?','2','There are two objects.','','',False)
            self.assertEqual(result[0],0)
            self.assertEqual(session.records[0]['status'],'pending')

if __name__=='__main__':unittest.main()
