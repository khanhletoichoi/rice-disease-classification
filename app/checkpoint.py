"""Local checkpoint or opt-in verified Drive download for cloud deployments."""
from pathlib import Path
import hashlib
import re
import tempfile
from threading import RLock

_LOCK = RLock()


def sha256(path):
    digest = hashlib.sha256()
    with open(path,'rb') as stream:
        for block in iter(lambda: stream.read(1024*1024), b''):
            digest.update(block)
    return digest.hexdigest()


def resolve_checkpoint(path, drive_id='', expected_hash=''):
    path = Path(path).expanduser()
    expected_hash = expected_hash.strip().lower()
    if expected_hash and not re.fullmatch(r'[0-9a-f]{64}',expected_hash):
        raise ValueError('SHA-256 không hợp lệ.')
    with _LOCK:
        if path.is_file():
            if expected_hash and sha256(path)!=expected_hash:
                raise ValueError('Checkpoint hiện tại không khớp SHA-256; không nạp.')
            return path
        if not drive_id:
            raise FileNotFoundError('Đặt best_model.pth trong checkpoints/ hoặc cấu hình RICE_DRIVE_FILE_ID.')
        if not re.fullmatch(r'[A-Za-z0-9_-]+',drive_id) or not expected_hash:
            raise ValueError('Tải từ Drive yêu cầu file ID và SHA-256 tin cậy.')
        import gdown
        path.parent.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(dir=path.parent) as temp:
            target = Path(temp)/'download.pth'
            result = gdown.download(id=drive_id,output=str(target),quiet=True)
            if not result or not target.is_file() or sha256(target)!=expected_hash:
                raise ValueError('Tải checkpoint thất bại hoặc sai SHA-256.')
            target.replace(path)
        return path
