"""Read-only three-way S3 conflict preflight for SpineTool2.

Compares the workspace, the last shared (base) manifest, and the remote
manifest. Does not upload, download, delete, or modify any project files.

Exit codes:
    0  No remote conflict detected.
    2  Conflict or remote-only changes detected; sync should be blocked.
    1  Configuration or runtime error.

IMPORTANT: This is a diagnostic preflight, not an atomic conflict guard.
The regular ``s3_baseline.py sync-up`` is not protected by running this script.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from utils.s3_storage import (  # noqa: E402
    S3Location,
    S3Storage,
    build_incremental_manifest,
    load_manifest,
)


def get_hash(manifest: dict, filename: str) -> str | None:
    item = manifest.get("files", {}).get(filename)
    return item.get("sha256") if item else None


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Read-only comparison of local, remote, and baseline S3 versions"
    )
    parser.add_argument("workspace", help="Path to the local project directory")
    parser.add_argument("s3_uri", help="S3 URI, e.g. s3://bucket/prefix/")
    parser.add_argument("--base", required=True, help="Saved common-base manifest JSON")
    parser.add_argument("--endpoint", required=True, help="S3 endpoint URL")
    parser.add_argument("--region", default="us-east-1")
    args = parser.parse_args()

    base = load_manifest(args.base)
    if base is None or not base.get("with_hash"):
        print("ERROR: Valid base manifest with SHA-256 hashes is required", file=sys.stderr)
        return 1

    storage = S3Storage(endpoint_url=args.endpoint, region_name=args.region)
    location = S3Location.parse(args.s3_uri)

    remote = storage.load_remote_manifest(location)
    if remote is None:
        print("ERROR: Remote manifest not found", file=sys.stderr)
        return 1

    local = build_incremental_manifest(args.workspace, base)
    filenames = sorted(set(base["files"]) | set(local["files"]) | set(remote["files"]))

    conflicts = []
    remote_only = []
    local_only = []
    other = []

    for name in filenames:
        original = get_hash(base, name)
        local_hash = get_hash(local, name)
        remote_hash = get_hash(remote, name)

        local_changed = local_hash != original
        remote_changed = remote_hash != original

        if local_changed and remote_changed and local_hash != remote_hash:
            conflicts.append(name)
        elif remote_changed and not local_changed:
            remote_only.append(name)
        elif local_changed and not remote_changed:
            local_only.append(name)
        else:
            other.append(name)

    print("CONFLICTS:", conflicts)
    print("REMOTE_ONLY_CHANGES:", remote_only)
    print("LOCAL_ONLY_CHANGES:", local_only)
    print("OTHER_FILES:", other)

    if conflicts or remote_only:
        print("SYNC_STATUS: BLOCKED")
        print("REMOTE_DATA_NOT_MODIFIED: TRUE")
        return 2

    print("SYNC_STATUS: NO_REMOTE_CONFLICT_DETECTED")
    print("REMOTE_DATA_NOT_MODIFIED: TRUE")
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except Exception as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        raise SystemExit(1) from exc
