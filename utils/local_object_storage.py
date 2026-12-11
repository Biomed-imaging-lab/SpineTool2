"""Filesystem-backed object-storage baseline for SpineTool2.

This backend is intentionally local: it measures the lower bound of the
same project transfer/sync workflow without network latency. It is NOT an
S3 throughput measurement.
"""
from __future__ import annotations

import json
import os
from pathlib import Path
import shutil
import time
from typing import Iterable, Optional

from utils.s3_storage import (
    MANIFEST_NAME,
    _iter_files,
    build_incremental_manifest,
    build_manifest,
    compare_manifests,
    load_manifest,
    save_manifest,
)


def _metrics(operation: str, files: int, total_bytes: int, elapsed: float) -> dict:
    mib = total_bytes / (1024 * 1024)
    return {
        "operation": operation,
        "files": files,
        "bytes": total_bytes,
        "mib": round(mib, 3),
        "seconds": round(elapsed, 3),
        "mib_per_second": round(mib / elapsed, 3) if elapsed > 0 else None,
    }


class LocalObjectStorage:
    def upload_tree(
        self,
        source: str | os.PathLike,
        destination: str | os.PathLike,
        only: Optional[Iterable[str]] = None,
    ) -> dict:
        source = Path(source).resolve()
        destination = Path(destination).resolve()
        destination.mkdir(parents=True, exist_ok=True)

        relatives = list(only) if only is not None else [
            p.relative_to(source).as_posix() for p in _iter_files(source)
        ]

        total_bytes = 0
        started = time.perf_counter()
        for relative in relatives:
            src = source / Path(relative)
            dst = destination / Path(relative)
            dst.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(src, dst)
            total_bytes += src.stat().st_size

        return _metrics(
            "local-upload", len(relatives), total_bytes,
            time.perf_counter() - started,
        )

    def download_tree(
        self,
        source: str | os.PathLike,
        destination: str | os.PathLike,
    ) -> dict:
        source = Path(source).resolve()
        destination = Path(destination).resolve()
        destination.mkdir(parents=True, exist_ok=True)

        files = list(_iter_files(source))
        total_bytes = 0
        started = time.perf_counter()
        for src in files:
            relative = src.relative_to(source)
            dst = destination / relative
            dst.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(src, dst)
            total_bytes += src.stat().st_size

        return _metrics(
            "local-download", len(files), total_bytes,
            time.perf_counter() - started,
        )

    def sync_up(
        self,
        source: str | os.PathLike,
        destination: str | os.PathLike,
        local_manifest_path: str | os.PathLike,
        delete_remote: bool = False,
    ) -> dict:
        source = Path(source).resolve()
        destination = Path(destination).resolve()
        destination.mkdir(parents=True, exist_ok=True)
        remote_manifest_path = destination / MANIFEST_NAME

        previous_local = load_manifest(local_manifest_path)
        local_manifest = build_incremental_manifest(source, previous_local)
        remote_manifest = load_manifest(remote_manifest_path)
        diff = compare_manifests(local_manifest, remote_manifest)

        transfer = self.upload_tree(
            source, destination, only=diff["changed_or_new"]
        )

        if delete_remote:
            for relative in diff["deleted_local"]:
                target = destination / Path(relative)
                if target.exists():
                    target.unlink()

        save_manifest(local_manifest_path, local_manifest)
        save_manifest(remote_manifest_path, local_manifest)

        return {
            **transfer,
            "scan_seconds": round(local_manifest["scan_seconds"], 3),
            "hashed_files": local_manifest["hashed_files"],
            "hashed_mib": round(
                local_manifest["hashed_bytes"] / (1024 * 1024), 3
            ),
            "reused_hashes": local_manifest["reused_hashes"],
            "changed_or_new": len(diff["changed_or_new"]),
            "unchanged": len(diff["unchanged"]),
            "deleted_local": len(diff["deleted_local"]),
            "remote_delete_enabled": delete_remote,
        }


def verify_against_manifest(
    root: str | os.PathLike,
    expected_manifest_path: str | os.PathLike,
) -> dict:
    expected = load_manifest(expected_manifest_path)
    if expected is None:
        raise FileNotFoundError(expected_manifest_path)

    started = time.perf_counter()
    actual = build_manifest(root, with_hash=True)
    diff = compare_manifests(actual, expected)
    elapsed = time.perf_counter() - started

    ok = not diff["changed_or_new"] and not diff["deleted_local"]
    return {
        "operation": "verify",
        "result": "PASS" if ok else "FAIL",
        "files": actual["file_count"],
        "mib": round(actual["total_bytes"] / (1024 * 1024), 3),
        "seconds": round(elapsed, 3),
        "changed_or_new": len(diff["changed_or_new"]),
        "missing": len(diff["deleted_local"]),
    }
