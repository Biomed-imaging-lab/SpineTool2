"""Offline/in-memory regression checks for user-selected S3 conflict resolution.

Run from SpineTool2 repository root:
    python scripts/s3_resolution_selftest.py

No S3 writes, real credentials or project data are used.
"""
import io
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from utils.s3_storage import (
    MANIFEST_NAME, S3Location, S3Storage, S3SyncBlocked,
    save_manifest, build_manifest, _iter_files,
)


class FakeClient:
    def __init__(self):
        self.objects = {}

    def get_object(self, *, Bucket, Key):
        if (Bucket, Key) not in self.objects:
            class MissingKey(Exception):
                response = {"Error": {"Code": "NoSuchKey"}}
            raise MissingKey(Key)
        return {"Body": io.BytesIO(self.objects[(Bucket, Key)])}

    def put_object(self, *, Bucket, Key, Body, **kwargs):
        self.objects[(Bucket, Key)] = Body if isinstance(Body, bytes) else Body.read()

    def upload_file(self, path, bucket, key):
        self.objects[(bucket, key)] = Path(path).read_bytes()

    def download_file(self, bucket, key, path):
        Path(path).write_bytes(self.objects[(bucket, key)])

    def copy(self, source, bucket, key):
        self.objects[(bucket, key)] = self.objects[(source["Bucket"], source["Key"])]

    def list_objects_v2(self, *, Bucket, Prefix, MaxKeys=None):
        items = [k for b, k in self.objects if b == Bucket and k.startswith(Prefix)]
        if MaxKeys is not None:
            items = items[:MaxKeys]
        return {"KeyCount": len(items), "Contents": [{"Key": k} for k in items]}


def setup(tmpdir):
    root = Path(tmpdir)
    a, b = root / "A", root / "B"
    a.mkdir()
    b.mkdir()
    source = b"common-start"
    (a / "hello.txt").write_bytes(source)
    (b / "hello.txt").write_bytes(source)
    storage = object.__new__(S3Storage)
    storage.client = FakeClient()
    location = S3Location("test-bucket", "test-project")
    storage.sync_up(a, location)
    base = storage.load_remote_manifest(location)
    save_manifest(b / MANIFEST_NAME, base)
    (a / "hello.txt").write_bytes(b"cloud-A-new")
    storage.sync_up(a, location)
    (b / "hello.txt").write_bytes(b"local-B-new")
    try:
        storage.sync_up(b, location)
    except S3SyncBlocked as exc:
        assert exc.conflicts == ["hello.txt"], exc.conflicts
        expected = exc.fingerprints["hello.txt"]
    else:
        raise AssertionError("Expected sync conflict")
    return storage, location, a, b, expected


def tests():
    for choice in ("cloud", "both", "local"):
        with tempfile.TemporaryDirectory(prefix="spinetool-s3-test-") as t:
            storage, location, a, b, expected = setup(t)
            bucket = location.bucket
            key = location.key("hello.txt")
            pre_cloud = storage.client.objects[(bucket, key)]
            pre_local = (b / "hello.txt").read_bytes()
            assert pre_cloud != pre_local
            result = storage.resolve_conflict(
                b, location, "hello.txt", choice, expected=expected
            )
            assert result["result"] == "PASS"
            if choice in ("cloud", "both"):
                assert (b / "hello.txt").read_bytes() == pre_cloud
                assert storage.client.objects[(bucket, key)] == pre_cloud
                if choice == "cloud":
                    assert Path(result["local_backup"]).read_bytes() == pre_local
                else:
                    assert Path(result["retained_local"]).read_bytes() == pre_local
                    # The copy must stay outside the workspace and MUST NOT
                    # appear in a later automatic upload.
                    retained_path = Path(result["retained_local"])
                    assert not retained_path.is_relative_to(b), retained_path
                    assert ".spinetool-s3-backups" in retained_path.parts
                    assert [p.name for p in _iter_files(b)] == ["hello.txt"]
                    updated = storage.sync_up(b, location)
                    assert updated["files"] == 0, updated
                    assert updated["hashed_files"] == 0, updated
                    assert storage.client.objects[(bucket, key)] == pre_cloud
            else:
                assert storage.client.objects[(bucket, key)] == pre_local
                backup_uri = result["remote_backup"]
                backup_key = backup_uri[len("s3://" + bucket + "/"):]
                assert storage.client.objects[(bucket, backup_key)] == pre_cloud
                assert (b / "hello.txt").read_bytes() == pre_local
                assert storage.sync_up(b, location)["files"] == 0
            # Older generated backup files inside the workspace should also
            # be excluded from automatic manifests (without deleting them).
            legacy = b / "hello.local-copy-20261125T181833Z-c9207bd471a7.txt"
            legacy.write_bytes(b"old-backup")
            assert [p.name for p in _iter_files(b)] == ["hello.txt"]
            assert list(build_manifest(b)["files"]) == ["hello.txt"]
            updated = storage.sync_up(b, location)
            assert updated["files"] == 0, updated
            # Stale confirmation must be blocked before modifying cloud data.
            try:
                storage.resolve_conflict(
                    b, location, "hello.txt", choice, expected=expected
                )
            except S3SyncBlocked:
                pass
            else:
                raise AssertionError("Stale dialog accepted")
            print("PASS:", choice)
    print("S3_RESOLUTION_SELFTEST: PASS")


if __name__ == "__main__":
    tests()
