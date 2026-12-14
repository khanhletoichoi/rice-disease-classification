"""Heuristic input screening, not a trained OOD or blur classifier."""
from io import BytesIO
import cv2
import numpy as np
from PIL import Image, ImageOps

MAX_BYTES = 10 * 1024 * 1024
MAX_PIXELS = 25_000_000


def decode_image(data):
    if not data or len(data)>MAX_BYTES:
        raise ValueError('Ảnh rỗng hoặc vượt 10 MB.')
    with Image.open(BytesIO(data)) as src:
        if src.format not in ('JPEG','PNG'):
            raise ValueError('Chỉ hỗ trợ JPG/JPEG/PNG thật.')
        if src.width * src.height > MAX_PIXELS:
            raise ValueError('Ảnh vượt 25 triệu pixel.')
        src.verify()
    with Image.open(BytesIO(data)) as src:
        return ImageOps.exif_transpose(src).convert('RGB')


def assess(image):
    w,h = image.size
    # Standardize scale without enlarging small inputs. No aspect-ratio distortion.
    sample = image.copy()
    sample.thumbnail((384,384), Image.Resampling.LANCZOS)
    gray = cv2.cvtColor(np.asarray(sample), cv2.COLOR_RGB2GRAY)
    brightness = float(gray.mean())
    sharpness = float(cv2.Laplacian(gray, cv2.CV_64F).var())
    contrast = float(gray.std())
    issues = []
    if min(w,h)<128: issues.append('Ảnh quá nhỏ (cạnh ngắn dưới 128 px).')
    if brightness<35: issues.append('Ảnh quá tối.')
    if brightness>225: issues.append('Ảnh quá sáng.')
    if contrast<12: issues.append('Ảnh có độ tương phản rất thấp.')
    if sharpness<25: issues.append('Ảnh có thể bị mờ hoặc thiếu chi tiết.')
    return dict(width=w,height=h,brightness=brightness,sharpness=sharpness,contrast=contrast,issues=issues,passed=not issues)


def decide(result, threshold=.70):
    if not 0 <= threshold <= 1:
        raise ValueError('Threshold must be in [0,1]')
    return float(result['confidence']) >= threshold
