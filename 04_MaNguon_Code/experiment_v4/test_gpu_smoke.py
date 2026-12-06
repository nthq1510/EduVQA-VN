"""Kiểm tra trên CPU các điều kiện dừng của lượt chạy thử GPU bằng đầu vào kiểm thử."""
import importlib.util
from copy import deepcopy
from pathlib import Path
import unittest

class SmokeBoundaryTests(unittest.TestCase):
    """Kiểm tra điều kiện nhận dữ liệu và so sánh kết quả của lần chạy thử GPU."""
    def module(self):
        """Nạp mô-đun chạy thử từ tệp cùng thư mục sau khi xác nhận tệp tồn tại."""
        path=Path(__file__).with_name('gpu_smoke.py')
        self.assertTrue(path.exists(),'GPU smoke runner must exist before remote execution.')
        spec=importlib.util.spec_from_file_location('gpu_smoke',path)
        mod=importlib.util.module_from_spec(spec);spec.loader.exec_module(mod)
        return mod

    def rows(self):
        """Tạo hai mẫu ScienceQA khác nguồn, một mẫu huấn luyện và một mẫu xác thực."""
        return [dict(id='s'+str(i),dataset='scienceqa',split=split,
                     source_group_id='g'+str(i),image_sha256=str(i))
                for i,split in enumerate(['train','validation'])]

    def test_accepts_train_validation_only(self):
        """Hai mẫu huấn luyện và xác thực khác nguồn phải vượt qua bước kiểm tra."""
        self.module().validate_rows(self.rows())

    def test_rejects_test_even_when_auditable(self):
        """Mẫu thuộc tập Test phải bị từ chối dù có đủ thông tin truy nguồn."""
        rows=self.rows();rows[1]['split']='test'
        with self.assertRaises(ValueError):self.module().validate_rows(rows)

    def test_rejects_cross_split_source(self):
        """Hai tập dùng chung một nhóm nguồn phải bị từ chối."""
        rows=self.rows();rows[1]['source_group_id']=rows[0]['source_group_id']
        with self.assertRaises(ValueError):self.module().validate_rows(rows)

    def test_eduvqa_needs_real_translation_approval(self):
        """Riêng cờ đã duyệt bản dịch chưa đủ để mẫu EduVQA vượt qua bước kiểm tra."""
        rows=self.rows()
        for r in rows:r['dataset']='eduvqa';r['translation_reviewed']=True
        with self.assertRaises(ValueError):self.module().validate_rows(rows)

    def test_tensor_comparison_rejects_shape_and_nonfinite(self):
        """Phép so sánh chỉ đạt với hai tensor giống nhau và phải phát hiện lệch kích thước hoặc giá trị NaN."""
        import torch
        mod=self.module()
        self.assertFalse(mod.compare_tensor(torch.ones(2),torch.ones(3),1e-5,1e-5)['passed'])
        self.assertFalse(mod.compare_tensor(torch.tensor([float('nan')]),torch.ones(1),1e-5,1e-5)['passed'])
        self.assertTrue(mod.compare_tensor(torch.ones(2),torch.ones(2),1e-5,1e-5)['passed'])

    def test_english_diagnostic_cannot_select_official_eduvqa_checkpoint(self):
        """Dữ liệu EduVQA tiếng Anh chỉ được dùng để chạy thử có giới hạn bước, không được chọn điểm lưu chính thức."""
        self.module()
        from recovery import require_official_selection
        rows=[{'dataset':'eduvqa','scoring_contract':'eduvqa-v4','language':'en'}]
        with self.assertRaises(ValueError):require_official_selection(rows,max_steps=0)
        require_official_selection(rows,max_steps=2)
        require_official_selection([{'dataset':'scienceqa'}],max_steps=0)

if __name__=='__main__':unittest.main()
