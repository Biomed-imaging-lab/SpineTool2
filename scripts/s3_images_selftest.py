"""Offline unit tests for TIFF selection and safe download (no server needed)."""
import hashlib
import io
from pathlib import Path
import sys
import tempfile
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
try:
    from utils.s3_images import list_images, download_image, images_prefix, safe_default_name
except ModuleNotFoundError as exc:
    if exc.name != 'utils':
        raise
    from s3_images import list_images, download_image, images_prefix, safe_default_name


class FakeClient:
    def __init__(self, data, metadata):
        self.data, self.metadata = data, metadata
        self.calls = 0

    def get_paginator(self, operation):
        assert operation == 'list_objects_v2'
        return self

    def paginate(self, **kwargs):
        assert kwargs == {'Bucket': 'test', 'Prefix': 'images/'}
        yield {'Contents': [{'Key': 'images/a.TIF', 'Size': len(self.data), 'ETag': '"a"'}, {'Key': 'images/a.json', 'Size': 1, 'ETag': '"b"'}]}
        yield {'Contents': [{'Key': 'images/sub/b.tiff', 'Size': len(self.data), 'ETag': '"a"'}]}

    def get_object(self, **kwargs):
        self.calls += 1
        assert kwargs == {'Bucket': 'test', 'Key': 'images/a.TIF', 'IfMatch': '"a"'}
        return {'Body': io.BytesIO(self.data), 'ContentLength': len(self.data), 'Metadata': self.metadata}


def rejects(error, callback):
    try:
        callback()
    except error:
        return
    raise AssertionError(f'Expected {error.__name__}')


def main():
    data = b'II*\x00test-payload'  # bytes for transfer test, not a decodable TIFF
    sha = hashlib.sha256(data).hexdigest()
    client = FakeClient(data, {'sha256': sha})
    with patch.dict('os.environ', {'SPINETOOL_S3_IMAGES_PREFIX': 'images'}):
        assert images_prefix('projects') == 'images'
        rejects(ValueError, lambda: images_prefix('images/sub'))
    assert safe_default_name('images/CON.tif') == 'image.tif'
    items = list_images(client, 'test', 'images')
    assert [i['key'] for i in items] == ['images/a.TIF', 'images/sub/b.tiff']
    with tempfile.TemporaryDirectory() as directory:
        root = Path(directory)
        target = root / 'a.tif'
        result = download_image(client, 'test', items[0], target)
        assert result['sha256_verified'] and target.read_bytes() == data
        rejects(FileExistsError, lambda: download_image(client, 'test', items[0], target))
        assert client.calls == 1 and target.read_bytes() == data
        client.metadata = {'sha256': '0' * 64}
        bad = root / 'bad.tif'
        rejects(ValueError, lambda: download_image(client, 'test', items[0], bad))
        assert not bad.exists()
        client.metadata = {}
        rejects(ValueError, lambda: download_image(client, 'test', {**items[0], 'size': 1}, bad))
        assert not bad.exists()
        result = download_image(client, 'test', items[0], root / 'nohash.tiff')
        assert not result['sha256_verified']
        assert set(p.name for p in root.iterdir()) == {'a.tif', 'nohash.tiff'}
    print('PASS: namespaces, listing, SHA-256, no overwrite, corruption, size, missing hash, cleanup')


if __name__ == '__main__':
    main()
