"""Tạo bản chụp thư mục kết quả và kiểm lại bản sao bằng danh mục mã băm trước khi thu hồi máy chạy."""
from __future__ import annotations
import argparse
import json
from pathlib import Path
import shutil
import os
import uuid
from checkpointing import atomic_json, digest, run_lock, fsync_directory

MANIFEST='backup_manifest.json'


def _files(root):
    """Lập bảng mã băm theo đường dẫn tương đối của các tệp cần sao lưu."""
    root=Path(root).resolve();files={}
    for p in root.rglob('*'):
        rel=p.relative_to(root)
        if any(part.startswith('.pending-') for part in rel.parts) or p.name=='.run.lock' or rel.as_posix()==MANIFEST:
            continue
        if p.is_symlink():raise ValueError('Backup rejects symlinks: '+str(rel))
        if p.is_file():files[rel.as_posix()]=digest(p)
    return files


def seal(root):
    """Tạo danh mục sao lưu gồm phiên bản định dạng và mã băm từng tệp."""
    return {'format':'eduvqa-backup-v1','files':_files(root)}


def verify(root,manifest=None):
    """So nội dung thư mục với danh mục và báo lỗi khi có tệp thừa, thiếu hoặc đổi nội dung."""
    root=Path(root).resolve()
    manifest=manifest if manifest is not None else json.loads((root/MANIFEST).read_text())
    if manifest.get('format')!='eduvqa-backup-v1' or not manifest.get('files'):
        raise ValueError('Invalid/empty backup manifest.')
    for name,h in manifest['files'].items():
        p=root/name
        if Path(name).is_absolute() or not p.resolve().is_relative_to(root) or p.is_symlink():
            raise ValueError('Unsafe backup path: '+name)
        if not p.is_file() or digest(p)!=h:raise ValueError('Missing/changed backup file: '+name)
    if _files(root)!=manifest['files']:raise ValueError('Backup has missing, extra or changed files.')
    return {'status':'backup_bytes_verified','files':len(manifest['files']),
            'meaning':'All sealed files present with matching hashes; this is not GPU resume certification.'}


def snapshot(source,output):
    """Tạo bản sao của lượt huấn luyện và xác minh nội dung trước khi bàn giao thư mục đích."""
    source=Path(source).resolve();output=Path(output).resolve()
    if output.exists() or output.is_relative_to(source) or source.is_relative_to(output):
        raise ValueError('Use a new backup directory outside the source tree.')
    if not source.is_dir():raise ValueError('Backup source is not a directory.')
    with run_lock(source,write_owner=False):
        manifest=seal(source)
        if not manifest['files']:raise ValueError('No result files to back up.')
        output.parent.mkdir(parents=True,exist_ok=True)
        pending=output.parent/('.pending-backup-'+uuid.uuid4().hex)
        pending.mkdir()
        try:
            for name in manifest['files']:
                dest=pending/name;dest.parent.mkdir(parents=True,exist_ok=True);shutil.copy2(source/name,dest)
                with dest.open('rb') as stream:os.fsync(stream.fileno())
            if seal(source)!=manifest:raise ValueError('Source changed while copying; do not trust this backup.')
            atomic_json(pending/MANIFEST,manifest)
            result=verify(pending,manifest)
            if output.exists():raise ValueError('Backup destination appeared while copying.')
            os.replace(pending,output);fsync_directory(output.parent)
        except BaseException:
            # Giữ bản sao lỗi để xem lại. Chỉ xác nhận khi có danh mục hợp lệ.
            raise
    return result


def main():
    """Tạo bản sao hoặc kiểm tra bản sao có sẵn theo lệnh và in kết quả."""
    parser=argparse.ArgumentParser(description=__doc__)
    sub=parser.add_subparsers(dest='command',required=True)
    p=sub.add_parser('snapshot');p.add_argument('--source',type=Path,required=True);p.add_argument('--output',type=Path,required=True)
    p=sub.add_parser('verify');p.add_argument('directory',type=Path)
    args=parser.parse_args()
    print(json.dumps(snapshot(args.source,args.output) if args.command=='snapshot' else verify(args.directory),ensure_ascii=False))


if __name__=='__main__':main()
