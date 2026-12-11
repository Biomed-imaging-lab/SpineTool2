r"""SpineTool2 storage transfer/sync baseline CLI.

S3 commands use boto3.
local-* commands use a filesystem-backed object-storage baseline and are
explicitly NOT network/S3 throughput measurements.
"""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from utils.s3_storage import (
    MANIFEST_NAME,
    S3Location,
    S3Storage,
    S3SyncBlocked,
    build_incremental_manifest,
    build_manifest,
    load_manifest,
    save_manifest,
)
from utils.local_object_storage import LocalObjectStorage, verify_against_manifest


def _save_result(result: dict, output: str | None) -> None:
    print(json.dumps(result, ensure_ascii=False, indent=2))
    if output:
        path = Path(output)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(
            json.dumps(result, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )
        print(f"RESULT_JSON={path.resolve()}")


def _storage(args) -> S3Storage:
    return S3Storage(
        endpoint_url=args.endpoint or os.environ.get("SPINETOOL_S3_ENDPOINT"),
        region_name=args.region or os.environ.get("AWS_DEFAULT_REGION"),
    )


def cmd_scan(args):
    manifest = build_manifest(args.root, with_hash=not args.no_hash)
    result = {
        "operation": "scan",
        "root": manifest["root"],
        "with_hash": manifest["with_hash"],
        "files": manifest["file_count"],
        "bytes": manifest["total_bytes"],
        "mib": round(manifest["total_bytes"] / (1024 * 1024), 3),
        "seconds": round(manifest["scan_seconds"], 3),
        "scan_mib_per_second": round(
            (manifest["total_bytes"] / (1024 * 1024))
            / manifest["scan_seconds"], 3
        ) if manifest["scan_seconds"] else None,
    }
    _save_result(result, args.output)


def cmd_smart_scan(args):
    previous = load_manifest(args.manifest)
    manifest = build_incremental_manifest(args.root, previous)
    save_manifest(args.manifest, manifest)
    result = {
        "operation": "smart-scan",
        "root": manifest["root"],
        "previous_manifest": previous is not None,
        "files": manifest["file_count"],
        "mib": round(manifest["total_bytes"] / (1024 * 1024), 3),
        "seconds": round(manifest["scan_seconds"], 3),
        "hashed_files": manifest["hashed_files"],
        "hashed_mib": round(manifest["hashed_bytes"] / (1024 * 1024), 3),
        "reused_hashes": manifest["reused_hashes"],
        "manifest": str(Path(args.manifest).resolve()),
    }
    _save_result(result, args.output)


def cmd_local_upload(args):
    storage = LocalObjectStorage()
    result = storage.upload_tree(args.root, args.storage)
    # Use current dataset state for the remote manifest.
    previous = load_manifest(args.manifest)
    manifest = build_incremental_manifest(args.root, previous)
    save_manifest(args.manifest, manifest)
    save_manifest(Path(args.storage) / MANIFEST_NAME, manifest)
    result["storage"] = str(Path(args.storage).resolve())
    result["manifest_scan_seconds"] = round(manifest["scan_seconds"], 3)
    result["manifest_hashed_files"] = manifest["hashed_files"]
    result["manifest_reused_hashes"] = manifest["reused_hashes"]
    _save_result(result, args.output)


def cmd_local_download(args):
    result = LocalObjectStorage().download_tree(args.storage, args.destination)
    result["storage"] = str(Path(args.storage).resolve())
    result["destination"] = str(Path(args.destination).resolve())
    _save_result(result, args.output)


def cmd_local_sync(args):
    result = LocalObjectStorage().sync_up(
        args.root, args.storage, args.manifest,
        delete_remote=args.delete_remote,
    )
    result["storage"] = str(Path(args.storage).resolve())
    _save_result(result, args.output)


def cmd_verify(args):
    result = verify_against_manifest(args.root, args.manifest)
    result["root"] = str(Path(args.root).resolve())
    _save_result(result, args.output)


def cmd_check(args):
    location = S3Location.parse(args.s3_uri)
    started = time.perf_counter()
    _storage(args).check(location)
    _save_result({
        "operation": "check",
        "s3_uri": args.s3_uri,
        "seconds": round(time.perf_counter() - started, 3),
        "result": "PASS",
    }, args.output)


def cmd_upload(args):
    location = S3Location.parse(args.s3_uri)
    result = _storage(args).upload_tree(args.root, location)
    result["s3_uri"] = args.s3_uri
    _save_result(result, args.output)


def cmd_download(args):
    location = S3Location.parse(args.s3_uri)
    result = _storage(args).download_tree(location, args.destination)
    result["s3_uri"] = args.s3_uri
    _save_result(result, args.output)


def cmd_sync_up(args):
    location = S3Location.parse(args.s3_uri)
    try:
        result = _storage(args).sync_up(
            args.root, location, delete_remote=args.delete_remote
        )
    except S3SyncBlocked as exc:
        _save_result({
            "operation": "sync-up",
            "sync_status": "BLOCKED",
            "reason": str(exc),
            "conflicts": exc.conflicts,
            "remote_only_changes": exc.remote_only_changes,
            "remote_data_not_modified_by_this_attempt": True,
            "s3_uri": args.s3_uri,
        }, args.output)
        raise SystemExit(2)
    result["s3_uri"] = args.s3_uri
    _save_result(result, args.output)


def add_s3_options(p):
    p.add_argument("--endpoint")
    p.add_argument("--region")
    p.add_argument("--output")


def main():
    parser = argparse.ArgumentParser(description="SpineTool2 storage baseline")
    sub = parser.add_subparsers(dest="command", required=True)

    p = sub.add_parser("scan")
    p.add_argument("root")
    p.add_argument("--no-hash", action="store_true")
    p.add_argument("--output")
    p.set_defaults(func=cmd_scan)

    p = sub.add_parser("smart-scan")
    p.add_argument("root")
    p.add_argument("--manifest", required=True)
    p.add_argument("--output")
    p.set_defaults(func=cmd_smart_scan)

    p = sub.add_parser("local-upload")
    p.add_argument("root")
    p.add_argument("storage")
    p.add_argument("--manifest", required=True)
    p.add_argument("--output")
    p.set_defaults(func=cmd_local_upload)

    p = sub.add_parser("local-download")
    p.add_argument("storage")
    p.add_argument("destination")
    p.add_argument("--output")
    p.set_defaults(func=cmd_local_download)

    p = sub.add_parser("local-sync-up")
    p.add_argument("root")
    p.add_argument("storage")
    p.add_argument("--manifest", required=True)
    p.add_argument("--delete-remote", action="store_true")
    p.add_argument("--output")
    p.set_defaults(func=cmd_local_sync)

    p = sub.add_parser("verify")
    p.add_argument("root")
    p.add_argument("--manifest", required=True)
    p.add_argument("--output")
    p.set_defaults(func=cmd_verify)

    p = sub.add_parser("check")
    p.add_argument("s3_uri")
    add_s3_options(p)
    p.set_defaults(func=cmd_check)

    p = sub.add_parser("upload")
    p.add_argument("root")
    p.add_argument("s3_uri")
    add_s3_options(p)
    p.set_defaults(func=cmd_upload)

    p = sub.add_parser("download")
    p.add_argument("destination")
    p.add_argument("s3_uri")
    add_s3_options(p)
    p.set_defaults(func=cmd_download)

    p = sub.add_parser("sync-up")
    p.add_argument("root")
    p.add_argument("s3_uri")
    p.add_argument("--delete-remote", action="store_true")
    add_s3_options(p)
    p.set_defaults(func=cmd_sync_up)

    args = parser.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
