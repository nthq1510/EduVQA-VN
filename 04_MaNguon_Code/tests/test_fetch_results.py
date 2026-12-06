"""Dùng bản sao cục bộ để kiểm việc tải lại và xác minh kết quả mà không cần kết nối SSH."""
from pathlib import Path
import json
import shutil
import sys
import tempfile
import unittest
from unittest.mock import patch

PACKAGE=Path(__file__).resolve().parents[1]/'teacher_aligned'
sys.path.insert(0,str(PACKAGE))


class FetchResultTests(unittest.TestCase):
    """Kiểm tra cách tải và xác minh kết quả từ máy chạy về thư mục đích."""
    def test_invalid_remote_arguments_never_start_a_process(self):
        """Đối số máy chủ hoặc đường dẫn từ xa sai phải bị bác trước khi khởi động tiến trình."""
        import fetch_results
        for host,project,run in [('bad;touch-x','/workspace/project','runs/S1'),
                                 ('host','/workspace/project;bad','runs/S1'),
                                 ('host','/workspace/project','../outside')]:
            with self.subTest(host=host,run=run), tempfile.TemporaryDirectory() as d:
                with patch.object(fetch_results.subprocess,'run') as process:
                    with self.assertRaises(ValueError):
                        fetch_results.fetch(host,22,project,run,Path(d)/'download')
                    process.assert_not_called()

    def test_failed_transfer_has_no_verified_receipt_and_is_retryable(self):
        """Truyền tệp lỗi phải để lần tải sau thử lại với cùng kế hoạch và chưa có biên nhận xác minh."""
        import fetch_results
        import subprocess
        with tempfile.TemporaryDirectory() as d:
            output=Path(d)/'download'
            with patch.object(fetch_results.subprocess,'run',side_effect=subprocess.CalledProcessError(255,['ssh'])):
                with self.assertRaises(subprocess.CalledProcessError):
                    fetch_results.fetch('host',22,'/workspace/project','runs/S1',output)
            self.assertTrue((output/'transfer_plan.json').is_file())
            self.assertFalse((output/'verified_receipt.json').exists())
            before=json.loads((output/'transfer_plan.json').read_text())
            with patch.object(fetch_results.subprocess,'run',side_effect=subprocess.CalledProcessError(255,['ssh'])):
                with self.assertRaises(subprocess.CalledProcessError):
                    fetch_results.fetch('host',22,'/workspace/project','runs/S1',output)
            self.assertEqual(json.loads((output/'transfer_plan.json').read_text()),before)

    def test_local_transport_fixture_verifies_files_and_uses_checksum_no_delete(self):
        """Tải qua bộ truyền giả phải xác minh được tệp, dùng mã kiểm và giữ cơ chế kiểm tra máy chủ."""
        import fetch_results,run_backup
        with tempfile.TemporaryDirectory() as d:
            root=Path(d);remote=root/'remote';remote.mkdir();(remote/'run.json').write_text('{}')
            manifest=run_backup.seal(remote);(remote/'backup_manifest.json').write_text(json.dumps(manifest))
            commands=[]
            def transport(command,**kwargs):
                """Ghi lại lệnh truyền và mô phỏng rsync bằng cách chép cây thư mục cục bộ."""
                commands.append(command)
                if command[0]=='rsync':shutil.copytree(remote,Path(command[-1]),dirs_exist_ok=True)
                return None
            with patch.object(fetch_results.subprocess,'run',side_effect=transport):
                receipt=fetch_results.fetch('host',22,'/workspace/project','runs/S1',root/'download')
            self.assertEqual(receipt['verification']['status'],'backup_bytes_verified')
            self.assertTrue((root/'download/verified_receipt.json').is_file())
            transfer=next(c for c in commands if c[0]=='rsync')
            self.assertIn('--checksum',transfer);self.assertIn('--partial',transfer)
            self.assertFalse(any(x.startswith('--delete') for x in transfer))
            self.assertFalse(any('StrictHostKeyChecking=no' in x for c in commands for x in c))

    def test_destination_cannot_be_reused_for_another_remote_run(self):
        """Thư mục đích đã gắn với một lượt chạy phải từ chối kết quả của lượt khác."""
        import fetch_results,subprocess
        with tempfile.TemporaryDirectory() as d:
            output=Path(d)/'download'
            with patch.object(fetch_results.subprocess,'run',side_effect=subprocess.CalledProcessError(255,['ssh'])):
                with self.assertRaises(subprocess.CalledProcessError):
                    fetch_results.fetch('host',22,'/workspace/project','runs/S1',output)
            with self.assertRaises(ValueError):
                fetch_results.fetch('host',22,'/workspace/project','runs/S2',output)

    def test_new_failed_attempt_does_not_leave_a_current_verified_receipt(self):
        """Lần tải mới bị lỗi phải lưu biên nhận cũ vào lịch sử và bỏ biên nhận hiện hành."""
        import fetch_results,subprocess
        with tempfile.TemporaryDirectory() as d:
            output=Path(d)/'download';output.mkdir()
            identity={'host':'host','port':22,'project':'/workspace/project','run':'runs/S1'}
            (output/'transfer_plan.json').write_text(json.dumps({'source':identity,
                'remote_snapshot':'/workspace/project/result_backups/'+'a'*32}))
            (output/'verified_receipt.json').write_text('{"old":"successful attempt"}')
            with patch.object(fetch_results.subprocess,'run',side_effect=subprocess.CalledProcessError(255,['ssh'])):
                with self.assertRaises(subprocess.CalledProcessError):
                    fetch_results.fetch('host',22,'/workspace/project','runs/S1',output)
            self.assertFalse((output/'verified_receipt.json').exists())
            self.assertTrue(list(output.glob('receipt-previous-*.json')))


if __name__=='__main__':unittest.main()
