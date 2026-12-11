"""Browse raw TIFFs in a dedicated S3 namespace, independent of projects."""
from __future__ import annotations
import hashlib
import os
from pathlib import Path, PurePosixPath
import re
import tempfile


def images_prefix(project_prefix):
    prefix = os.getenv('SPINETOOL_S3_IMAGES_PREFIX', 'images').strip().strip('/')
    project_prefix = project_prefix.strip('/')
    if not prefix or any(p in ('', '.', '..', '__spinetool-conflict-backups__') for p in prefix.split('/')) or '\\' in prefix:
        raise ValueError('Invalid SPINETOOL_S3_IMAGES_PREFIX')
    if prefix == project_prefix or prefix.startswith(project_prefix + '/') or project_prefix.startswith(prefix + '/'):
        raise ValueError('Image and project namespaces must not overlap')
    return prefix


def list_images(client, bucket, prefix):
    namespace = prefix.rstrip('/') + '/'
    result = []
    for page in client.get_paginator('list_objects_v2').paginate(Bucket=bucket, Prefix=namespace):
        for item in page.get('Contents', []):
            key = item['Key']
            if key.startswith(namespace) and key.lower().endswith(('.tif', '.tiff')):
                result.append({'key': key, 'size': int(item['Size']), 'etag': item['ETag']})
    return sorted(result, key=lambda item: item['key'])


def safe_default_name(key):
    name = PurePosixPath(key).name
    stem = name.split('.')[0].upper()
    reserved = {'CON', 'PRN', 'AUX', 'NUL', *(f'COM{i}' for i in range(1,10)), *(f'LPT{i}' for i in range(1,10))}
    if not name or stem in reserved or any(ord(c) < 32 or c in '<>:"\\|?*' for c in name):
        return 'image.tif'
    return name


def download_image(client, bucket, image, destination):
    target = Path(destination).absolute()
    if target.suffix.lower() not in ('.tif', '.tiff'):
        raise ValueError('Destination must be a TIFF file')
    if target.exists() or target.is_symlink():
        raise FileExistsError(str(target))
    if not target.parent.is_dir():
        raise FileNotFoundError(str(target.parent))
    # Match the listed object revision; ETag is opaque, not a SHA-256 digest.
    response = client.get_object(Bucket=bucket, Key=image['key'], IfMatch=image['etag'])
    body = response['Body']
    tmp = None
    try:
        expected = response.get('Metadata', {}).get('sha256')
        if expected is not None and not re.fullmatch(r'[0-9a-fA-F]{64}', expected):
            raise ValueError('Invalid SHA-256 metadata')
        digest = hashlib.sha256()
        size = 0
        with tempfile.NamedTemporaryFile(dir=target.parent, prefix='.spinetool-tiff-', delete=False) as file:
            tmp = Path(file.name)
            while True:
                data = body.read(8 * 1024 * 1024)
                if not data:
                    break
                file.write(data)
                digest.update(data)
                size += len(data)
        if size != int(response['ContentLength']) or size != image['size']:
            raise ValueError('TIFF size verification failed')
        actual = digest.hexdigest()
        if expected is not None and actual != expected.lower():
            raise ValueError('TIFF SHA-256 verification failed')
        # Atomic publication without replacing a pre-existing name (NTFS supports hard links).
        os.link(tmp, target)
        return {'operation': 'download-image', 'destination': str(target), 'bytes': size, 'sha256': actual, 'sha256_verified': expected is not None}
    finally:
        body.close()
        if tmp is not None:
            tmp.unlink(missing_ok=True)
