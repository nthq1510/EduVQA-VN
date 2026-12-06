"""Đo thời gian từng pha và bộ nhớ khi chạy. Đồng bộ CUDA trước khi ghi số đo GPU."""
from contextlib import contextmanager
from datetime import datetime, timezone
import json
from pathlib import Path
import time
import torch

VERSION = 'synchronized-phase-v1'


def synchronize():
    """Chờ các phép tính CUDA hoàn tất trước khi ghi nhận thời gian."""
    if torch.cuda.is_available():
        torch.cuda.synchronize()


class PhaseRecorder:
    """Ghi thời gian và bộ nhớ GPU theo từng giai đoạn của một lần chạy."""
    def __init__(self, path, attempt):
        """Lưu đường dẫn nhật kí và số lần thử để nhận diện các bản ghi."""
        self.path = Path(path)
        self.attempt = attempt

    @contextmanager
    def phase(self, name, *, reset_peak=True, **tags):
        """Đo giai đoạn nằm trong khối lệnh và thêm kết quả cùng các nhãn vào nhật kí."""
        cuda = torch.cuda.is_available()
        synchronize()
        if cuda and reset_peak:
            torch.cuda.reset_peak_memory_stats()
        record = dict(format=VERSION, attempt=self.attempt, phase=name,
                      started_at=datetime.now(timezone.utc).isoformat(),
                      cuda_available=cuda, status='complete', **tags)
        start = time.perf_counter()
        try:
            yield record
        except BaseException as error:
            record.update(status='failed', error_type=type(error).__name__)
            raise
        finally:
            try:
                synchronize()
                record['peak_allocated_mb'] = (torch.cuda.max_memory_allocated()/2**20
                                                if cuda and reset_peak else None)
                record['peak_reserved_mb'] = (torch.cuda.max_memory_reserved()/2**20
                                               if cuda and reset_peak else None)
            finally:
                record['elapsed_ms'] = (time.perf_counter()-start)*1000
                record['memory_scope'] = ('phase_local_device_pytorch_allocator_including_resident_models'
                                          if cuda and reset_peak else 'not_measured')
                self.path.parent.mkdir(parents=True, exist_ok=True)
                with self.path.open('a', encoding='utf-8') as stream:
                    stream.write(json.dumps(record, ensure_ascii=False, allow_nan=False)+'\n')
