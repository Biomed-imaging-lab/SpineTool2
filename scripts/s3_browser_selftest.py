"""Offline regression tests for project discovery and verified download."""
import io
import sys
import tempfile
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from utils.s3_storage import S3Storage, S3Location, MANIFEST_NAME
from s3_resolution_selftest import FakeClient


class Pages:
    def __init__(self, client):
        self.client = client
    def paginate(self, Bucket, Prefix):
        items = [{'Key': k, 'Size': len(v)} for (b,k),v in self.client.objects.items() if b == Bucket and k.startswith(Prefix)]
        # Force two pages for small datasets as well.
        for i in range(0, len(items), 2):
            yield {'Contents': items[i:i+2]}

class Client(FakeClient):
    def get_paginator(self, name):
        assert name == 'list_objects_v2'
        return Pages(self)


def main():
    storage = object.__new__(S3Storage)
    storage.client = Client()
    loc = S3Location('test-bucket', 'projects/one')
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        source = root / 'source'
        source.mkdir()
        (source / 'project_description.json').write_text('{}')
        (source / 'a.tif').write_bytes(b'test data')
        assert storage.sync_up(source, loc)['files'] == 2
        storage.client.objects[(loc.bucket, '__spinetool-conflict-backups__/x/'+MANIFEST_NAME)] = b'{}'
        storage.client.objects[(loc.bucket, 'projects/raw/image.tif')] = b'raw'
        assert storage.list_projects(loc.bucket, 'projects') == ['projects/one']
        downloaded = root / 'download'
        result = storage.download_tree(loc, downloaded)
        assert result['verified_files'] == 2
        assert (downloaded/'a.tif').read_bytes() == b'test data'
        assert storage.sync_up(downloaded, loc)['files'] == 0
        try:
            storage.download_tree(loc, downloaded)
        except FileExistsError:
            pass
        else:
            raise AssertionError('Nonempty destination accepted')
        storage.client.objects[(loc.bucket, loc.key('a.tif'))] = b'BAD! data'
        try:
            storage.download_tree(loc, root/'bad')
        except ValueError as exc:
            assert 'verification failed' in str(exc)
        else:
            raise AssertionError('Corruption accepted')
        assert not (root/'bad'/MANIFEST_NAME).exists()
        storage.client.objects[(loc.bucket, 'raw/../escaped.txt')] = b'unsafe'
        try:
            storage.download_tree(S3Location(loc.bucket,'raw'), root/'unsafe')
        except ValueError as exc:
            assert 'Unsafe' in str(exc)
        else:
            raise AssertionError('Path traversal accepted')
        assert not (root/'escaped.txt').exists()
    print('PASS: listing, verified download, no-op, nonempty destination, corruption, unsafe path')

if __name__ == '__main__':
    main()
