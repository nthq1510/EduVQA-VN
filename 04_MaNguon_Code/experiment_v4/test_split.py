"""Kiểm tra cách chia dữ liệu theo nhóm bằng các trường hợp có ràng buộc về số lượng và phân bố."""
from copy import deepcopy
import unittest
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from experiment_v4.validate import isolation_errors


class IsolationTests(unittest.TestCase):
    """Kiểm tra sự tách biệt giữa các tập theo ảnh, nguồn và mã câu hỏi."""
    def fixture(self):
        """Tạo hai câu hỏi cùng tập và thông tin ảnh, nhóm nguồn dùng để kiểm tra trùng lặp."""
        images=[{'image_id':'a','sha256':'same','source_group_id':'source'},
                {'image_id':'b','sha256':'same','source_group_id':'source'}]
        groups={'g':{'image_ids':['a','b'],'split':'train','excluded_from_new_test_reasons':[]}}
        rows=[{'id':'q1','image_id':'a','split':'train'}, {'id':'q2','image_id':'b','split':'train'}]
        return rows,images,groups

    def test_same_image_derivatives_may_not_cross(self):
        """Các bản ảnh cùng nguồn được nằm chung một tập nhưng phải báo lỗi khi bị tách sang tập khác."""
        rows,images,groups=self.fixture()
        self.assertEqual(isolation_errors(rows,images,groups),[])
        rows[1]['split']='test'
        self.assertTrue(isolation_errors(rows,images,groups))

    def test_development_group_may_not_be_rebranded_as_test(self):
        """Nhóm đã dùng để phát triển phải bị phát hiện dù toàn bộ câu hỏi được gán lại sang Test."""
        rows,images,groups=self.fixture()
        groups['g'].update(split='test',excluded_from_new_test_reasons=['known development'])
        for row in rows:row['split']='test'
        self.assertTrue(isolation_errors(rows,images,groups))

    def test_duplicate_qa_rejected(self):
        """Hai câu hỏi trùng mã phải làm phát sinh lỗi kiểm tra dữ liệu."""
        rows,images,groups=self.fixture();rows[1]['id']=rows[0]['id']
        self.assertTrue(isolation_errors(rows,images,groups))


if __name__=='__main__':unittest.main()
