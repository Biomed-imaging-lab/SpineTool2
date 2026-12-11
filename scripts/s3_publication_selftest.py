"""Offline checks for preliminary-publication safeguards."""
import tempfile
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from utils.s3_storage import S3Storage, S3Location
from s3_resolution_selftest import FakeClient


def refused(call):
    try:
        call()
    except ValueError:
        return
    raise AssertionError("Unsafe upload accepted")


def main():
    storage = object.__new__(S3Storage)
    storage.client = FakeClient()
    loc = S3Location("test-bucket", "projects/publication-test")
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp) / "project"
        root.mkdir()
        (root / "a.txt").write_text("test", encoding="utf-8")
        config = root / ".env.local"
        config.write_text("TEST=not-a-secret", encoding="utf-8")
        refused(lambda: storage.sync_up(root, loc))
        assert not storage.client.objects
        refused(lambda: storage.upload_tree(root, loc, only=["a.txt", ".env.local"]))
        assert not storage.client.objects
        config.unlink()
        outside = root.parent / "outside.txt"
        outside.write_text("not project data", encoding="utf-8")
        link = root / "link.txt"
        try:
            link.symlink_to(outside)
        except OSError:
            print("SKIP: symlink creation unavailable on this system")
        else:
            refused(lambda: storage.sync_up(root, loc))
            assert not storage.client.objects
            link.unlink()
            print("PASS: symlink refusal")
        assert storage.sync_up(root, loc)["files"] == 1
        assert "root" not in storage.load_remote_manifest(loc)
        second = storage.sync_up(root, loc)
        assert second["files"] == second["hashed_files"] == 0
        print("PASS: configuration refusal, explicit upload guard, remote manifest privacy, no-op")


if __name__ == "__main__":
    main()
