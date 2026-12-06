"""Dùng tệp cục bộ để kiểm tra việc lưu, phục hồi checkpoint và xác minh bản sao."""
from pathlib import Path
import json
import random
import sys
import tempfile
import unittest
from unittest.mock import patch
import torch

PACKAGE = Path(__file__).resolve().parents[1]/'teacher_aligned'
sys.path.insert(0,str(PACKAGE))


class CheckpointResumeTests(unittest.TestCase):
    """Kiểm tra việc lưu, khôi phục và sao lưu trạng thái huấn luyện."""
    def api(self):
        """Nạp mô-đun quản lí điểm lưu để dùng trong ca kiểm thử."""
        import checkpointing
        return checkpointing

    def fixture(self):
        """Tạo mô hình tuyến tính cùng bộ tối ưu và bộ điều chỉnh thang gradient cho dữ liệu thử."""
        model = torch.nn.Linear(2,1)
        optimizer = torch.optim.AdamW(model.parameters(),lr=.01)
        scaler = torch.amp.GradScaler('cuda',enabled=False)
        return model,optimizer,scaler

    def save(self,api,path,model,optimizer,scaler,progress=None):
        """Lưu trạng thái huấn luyện mẫu cùng trọng số và đánh dấu điểm lưu hiện tại là tốt nhất."""
        return api.save_checkpoint(path,{'data':'fixture','lr':.01},model,optimizer,scaler,
            progress or {'epoch':0,'next_batch':1,'optimizer_steps':1,'best_checkpoint':None},
            save_adapter=lambda p:torch.save(model.state_dict(),p/'weights.pt'),best_is_current=True)

    def test_checkpoint_contains_optimizer_and_rng_not_only_adapter(self):
        """Khôi phục điểm lưu phải lấy lại trạng thái bộ tối ưu và sinh tiếp đúng dãy ngẫu nhiên Python và PyTorch."""
        api=self.api()
        with tempfile.TemporaryDirectory() as d:
            m,opt,scaler=self.fixture();opt.zero_grad();m(torch.ones(1,2)).sum().backward();opt.step();opt.zero_grad(set_to_none=True)
            random.seed(9);torch.manual_seed(9)
            p=self.save(api,Path(d),m,opt,scaler)
            expected=(random.random(),torch.rand(3))
            found=api.latest_checkpoint(Path(d),{'data':'fixture','lr':.01})
            self.assertEqual(p,found['path']);self.assertTrue(found['state']['optimizer']['state'])
            api.restore_training_state(found,opt,scaler)
            self.assertEqual(random.random(),expected[0]);self.assertTrue(torch.equal(torch.rand(3),expected[1]))

    def test_enabled_scaler_state_is_preserved_on_cpu(self):
        """Trạng thái bộ điều chỉnh thang gradient đang bật phải khôi phục đầy đủ trên CPU."""
        api=self.api()
        with tempfile.TemporaryDirectory() as d:
            m,opt,_=self.fixture()
            scaler=torch.amp.GradScaler('cpu',init_scale=128.,growth_interval=1)
            scaler.scale(m(torch.ones(1,2)).sum()).backward()
            scaler.step(opt);scaler.update();opt.zero_grad(set_to_none=True)
            expected=scaler.state_dict()
            self.save(api,Path(d),m,opt,scaler)
            checkpoint=api.latest_checkpoint(Path(d),{'data':'fixture','lr':.01})
            fresh=torch.amp.GradScaler('cpu',init_scale=1.)
            api.restore_training_state(checkpoint,opt,fresh)
            self.assertEqual(fresh.state_dict(),expected)

    def test_partial_save_is_not_published_and_old_checkpoint_survives(self):
        """Nếu ghi bộ điều hợp bị ngắt, điểm lưu dở không được thay điểm lưu hợp lệ trước đó."""
        api=self.api()
        with tempfile.TemporaryDirectory() as d:
            root=Path(d);m,opt,scaler=self.fixture();first=self.save(api,root,m,opt,scaler)
            def fail(p):
                """Ghi một phần tệp rồi gây lỗi để mô phỏng ổ đĩa hết chỗ."""
                (p/'incomplete').write_text('partial');raise OSError('disk full fixture')
            with self.assertRaises(OSError):
                api.save_checkpoint(root,{'data':'fixture','lr':.01},m,opt,scaler,
                    {'epoch':0,'next_batch':2,'optimizer_steps':2,'best_checkpoint':first.name},save_adapter=fail)
            self.assertEqual(api.latest_checkpoint(root,{'data':'fixture','lr':.01})['path'],first)

    def test_corrupt_latest_falls_back_to_verified_previous_checkpoint(self):
        """Nếu điểm lưu mới nhất bị hỏng, quá trình khôi phục phải chọn bản trước đã xác minh và ghi nhận bản bị loại."""
        api=self.api()
        with tempfile.TemporaryDirectory() as d:
            root=Path(d);m,opt,scaler=self.fixture();first=self.save(api,root,m,opt,scaler)
            second=self.save(api,root,m,opt,scaler,{'epoch':0,'next_batch':2,'optimizer_steps':2,'best_checkpoint':first.name})
            (second/'state.pt').write_bytes(b'broken download')
            result=api.latest_checkpoint(root,{'data':'fixture','lr':.01})
            self.assertEqual(result['path'],first);self.assertTrue(result['rejected'])

    def test_changed_contract_is_rejected_instead_of_starting_fresh(self):
        """Đổi điều kiện huấn luyện phải làm bước tìm điểm lưu báo lỗi."""
        api=self.api()
        with tempfile.TemporaryDirectory() as d:
            m,opt,scaler=self.fixture();self.save(api,Path(d),m,opt,scaler)
            with self.assertRaisesRegex(ValueError,'contract'):
                api.latest_checkpoint(Path(d),{'data':'different','lr':.01})

    def test_checkpoint_rejects_unsaved_accumulated_gradients(self):
        """Lưu khi còn gradient tích lũy chưa được ghi phải bị từ chối."""
        api=self.api()
        with tempfile.TemporaryDirectory() as d:
            m,opt,scaler=self.fixture();m(torch.ones(1,2)).sum().backward()
            with self.assertRaisesRegex(ValueError,'gradient'):
                self.save(api,Path(d),m,opt,scaler)

    def test_epoch_order_does_not_consume_global_rng(self):
        """Tạo thứ tự mẫu cho một vòng huấn luyện phải giữ nguyên trạng thái ngẫu nhiên toàn cục."""
        api=self.api();random.seed(2);torch.manual_seed(3)
        py=random.getstate();pt=torch.get_rng_state().clone()
        self.assertEqual(api.epoch_order(20,42,3),api.epoch_order(20,42,3))
        self.assertNotEqual(api.epoch_order(20,42,3),api.epoch_order(20,42,4))
        self.assertEqual(random.getstate(),py);self.assertTrue(torch.equal(torch.get_rng_state(),pt))

    def test_console_log_captures_an_error_before_the_training_loop(self):
        """Nhật kí phải ghi được lỗi xảy ra trước khi bắt đầu vòng huấn luyện."""
        api=self.api()
        with tempfile.TemporaryDirectory() as d:
            with self.assertRaises(RuntimeError):
                with api.console_log(Path(d)):
                    raise RuntimeError('synthetic early load failure')
            logs=list(Path(d).glob('console-*.log'))
            self.assertIn('synthetic early load failure',logs[0].read_text())

    def test_backup_verification_rejects_missing_or_modified_file(self):
        """Sửa hoặc xóa tệp trong bản sao lưu phải làm bước xác minh báo lỗi."""
        import run_backup
        with tempfile.TemporaryDirectory() as d:
            root=Path(d);(root/'run.json').write_text('{}');(root/'state.pt').write_bytes(b'fixed')
            manifest=run_backup.seal(root)
            self.assertEqual(run_backup.verify(root,manifest)['files'],2)
            (root/'state.pt').write_bytes(b'changed')
            with self.assertRaises(ValueError):run_backup.verify(root,manifest)
            (root/'state.pt').unlink()
            with self.assertRaises(ValueError):run_backup.verify(root,manifest)

    def test_backup_rejects_paths_outside_the_run(self):
        """Đường dẫn trong danh mục sao lưu trỏ ra ngoài thư mục chạy phải bị bác."""
        import run_backup
        with tempfile.TemporaryDirectory() as d:
            root=Path(d);(root/'run.json').write_text('{}')
            bad={'format':'eduvqa-backup-v1','files':{'../outside':'0'*64}}
            with self.assertRaises(ValueError):run_backup.verify(root,bad)

    def test_backup_manifest_does_not_allow_a_symlink_escape(self):
        """Liên kết tượng trưng dẫn ra ngoài thư mục sao lưu phải bị từ chối khi lập danh mục."""
        import run_backup
        with tempfile.TemporaryDirectory() as d:
            root=Path(d);folder=root/'run';folder.mkdir();(root/'secret').write_text('fixture')
            (folder/'link').symlink_to(root/'secret')
            with self.assertRaises(ValueError):run_backup.seal(folder)

    def test_interrupted_backup_does_not_publish_a_destination(self):
        """Sao lưu bị ngắt phải để đích chưa công bố và lần thử lại phải tạo được bản hợp lệ."""
        import run_backup
        with tempfile.TemporaryDirectory() as d:
            root=Path(d);source=root/'run';source.mkdir();(source/'run.json').write_text('{}')
            destination=root/'download'
            with patch.object(run_backup.shutil,'copy2',side_effect=OSError('copy interrupted')):
                with self.assertRaises(OSError):run_backup.snapshot(source,destination)
            self.assertFalse(destination.exists())
            run_backup.snapshot(source,destination)
            self.assertEqual(run_backup.verify(destination)['files'],1)

    def test_backup_refuses_an_active_writer(self):
        """Thư mục đang có tiến trình ghi phải bị từ chối sao lưu."""
        import run_backup
        api=self.api()
        with tempfile.TemporaryDirectory() as d:
            source=Path(d)/'run';source.mkdir();(source/'run.json').write_text('{}')
            with api.run_lock(source):
                with self.assertRaisesRegex(ValueError,'writer'):
                    run_backup.snapshot(source,Path(d)/'copy')

    def test_training_exposes_explicit_resume_and_interval_controls(self):
        """Trợ giúp dòng lệnh phải liệt kê tùy chọn tiếp tục huấn luyện và khoảng cách giữa hai lần lưu."""
        import subprocess
        result=subprocess.run([sys.executable,'-B',str(PACKAGE/'train.py'),'--help'],capture_output=True,text=True)
        self.assertEqual(result.returncode,0,result.stderr)
        self.assertIn('--resume',result.stdout);self.assertIn('--save-every-steps',result.stdout)


if __name__=='__main__':unittest.main()
