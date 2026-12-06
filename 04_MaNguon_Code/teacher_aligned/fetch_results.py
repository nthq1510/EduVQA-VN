"""Tạo bản chụp kết quả qua SSH, tải về và đối chiếu mã băm. Lần tải dở có thể dùng lại cùng bản chụp."""
from __future__ import annotations
import argparse
from datetime import datetime, timezone
import json
from pathlib import Path, PurePosixPath
import re
import shlex
import subprocess
import uuid
from checkpointing import atomic_json
from run_backup import verify


def fetch(host,port,project,run,destination):
    """Tải kết quả từ máy chạy qua SSH, xác minh nội dung và lưu biên nhận tại thư mục đích."""
    if not re.fullmatch(r'[A-Za-z0-9][A-Za-z0-9.-]*',host) or not 1<=port<=65535:
        raise ValueError('Invalid SSH host/port.')
    if not re.fullmatch(r'/workspace/[A-Za-z0-9_./-]+',project) or '..' in PurePosixPath(project).parts:
        raise ValueError('Use an absolute project path under /workspace without shell syntax.')
    if (not re.fullmatch(r'[A-Za-z0-9_./-]+',run) or PurePosixPath(run).is_absolute()
            or '..' in PurePosixPath(run).parts or run in {'.',''}):
        raise ValueError('Use a relative result directory without parent traversal.')
    destination=Path(destination).resolve()
    identity={'host':host,'port':port,'project':project.rstrip('/'),'run':run}
    plan_path=destination/'transfer_plan.json'
    if plan_path.is_file():
        plan=json.loads(plan_path.read_text())
        if plan['source']!=identity:raise ValueError('Destination already belongs to another remote run.')
        remote=plan['remote_snapshot']
        if not re.fullmatch(re.escape(identity['project'])+r'/result_backups/[a-f0-9]{32}',remote):
            raise ValueError('Unsafe saved transfer snapshot path.')
    else:
        if destination.exists() and any(destination.iterdir()):raise ValueError('Use a new destination or the same interrupted transfer plan.')
        destination.mkdir(parents=True,exist_ok=True)
        remote=identity['project']+'/result_backups/'+uuid.uuid4().hex
        plan={'format':'eduvqa-transfer-v1','source':identity,'remote_snapshot':remote}
        atomic_json(plan_path,plan)
    root=identity['project']
    previous_receipt=destination/'verified_receipt.json'
    if previous_receipt.exists():
        previous_receipt.replace(destination/('receipt-previous-'+uuid.uuid4().hex+'.json'))
    script=root+'/04_MaNguon_Code/teacher_aligned/run_backup.py'
    check=shlex.join(['python3',script,'verify',remote])
    make=shlex.join(['python3',script,'snapshot','--source',root+'/'+run,'--output',remote])
    command=f'if [ -d {shlex.quote(remote)} ]; then {check}; else {make}; fi'
    ssh=['ssh','-p',str(port),'-o','BatchMode=yes','-o','ConnectTimeout=15']
    subprocess.run([*ssh,'root@'+host,command],check=True)
    received=destination/'files';received.mkdir(exist_ok=True)
    # Đối chiếu mã băm để phát hiện cả tệp có đúng dung lượng nhưng sai nội dung.
    subprocess.run(['rsync','--archive','--partial','--checksum','-e',shlex.join(ssh),
                    'root@'+host+':'+remote+'/',str(received)+'/'],check=True)
    result=verify(received)
    receipt={'format':'eduvqa-transfer-receipt-v1','verified_at':datetime.now(timezone.utc).isoformat(),
             'source':identity,'remote_snapshot':remote,'local_files':str(received),
             'verification':result,'remote_deleted':False,'instance_stopped':False}
    atomic_json(destination/'verified_receipt.json',receipt)
    return receipt


def main():
    """Đọc thông tin kết nối và đường dẫn, tải kết quả rồi in biên nhận xác minh."""
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--host',required=True);p.add_argument('--port',type=int,required=True)
    p.add_argument('--remote-project',required=True);p.add_argument('--run-dir',required=True)
    p.add_argument('--destination',type=Path,required=True)
    a=p.parse_args()
    print(json.dumps(fetch(a.host,a.port,a.remote_project,a.run_dir,a.destination),ensure_ascii=False,indent=2))


if __name__=='__main__':main()
