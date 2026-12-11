"""SpineTool2: isolated S3 API vs. local disk transfer benchmark.

This is a *diagnostic experiment* and does not change the project's S3 sync
algorithm or its manifests. S3 API wall time includes service and client
processing and is NOT an independent measurement of Internet link bandwidth.
Disk timings can be affected by the OS file cache.

Example:
    python scripts/s3_transfer_benchmark.py \
        s3://spinetool-local/throughput-benchmark/ \
        --endpoint http://127.0.0.1:5000 --region us-east-1 \
        --workspace ./s3-test-throughput \
        --size-mib 32 --output ./s3-test-throughput/results.json
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from utils.s3_storage import S3Location, S3Storage

MIB = 1024 * 1024
CHUNK_SIZE = 4 * MIB


def measured(label: str, size: int, seconds: float) -> dict:
    return {
        "label": label,
        "seconds": round(seconds, 6),
        "mib_per_second": round(size / MIB / seconds, 3) if seconds > 0 else None,
    }


def ensure_test_file(path: Path, size: int) -> None:
    if path.exists():
        if not path.is_file() or path.stat().st_size != size:
            raise ValueError(f"Existing test file has unexpected size: {path}")
        return

    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("xb") as f:
        remaining = size
        while remaining:
            chunk = os.urandom(min(CHUNK_SIZE, remaining))
            f.write(chunk)
            remaining -= len(chunk)
        f.flush()
        os.fsync(f.fileno())


def run(args, client=None) -> dict:
    size = args.size_mib * MIB
    location = S3Location.parse(args.s3_uri)
    if not location.prefix:
        raise ValueError("Use a dedicated test prefix; a bucket root is not allowed")

    workspace = Path(args.workspace).resolve()
    workspace.mkdir(parents=True, exist_ok=True)
    source = workspace / f"probe_source_{args.size_mib}mib.bin"
    target = workspace / f"probe_download_{args.size_mib}mib.bin"
    key = location.key(f"probe_{args.size_mib}mib.bin")
    ensure_test_file(source, size)

    if client is None:
        client = S3Storage(endpoint_url=args.endpoint, region_name=args.region).client

    # Isolated disk read: read the entire source into RAM before the S3 call.
    t = time.perf_counter()
    payload = source.read_bytes()
    disk_read_s = time.perf_counter() - t
    if len(payload) != size:
        raise RuntimeError("Source size changed during benchmark")
    checksum = hashlib.sha256(payload).hexdigest()

    # Isolated S3 API upload: source bytes are ALREADY in RAM, no source disk read.
    t = time.perf_counter()
    client.put_object(
        Bucket=location.bucket,
        Key=key,
        Body=payload,
        ContentLength=size,
        ContentType="application/octet-stream",
    )
    api_upload_s = time.perf_counter() - t

    # Isolated S3 API download: collect response in RAM, do not write to disk.
    t = time.perf_counter()
    response = client.get_object(Bucket=location.bucket, Key=key)
    body = response["Body"]
    try:
        remote_bytes = body.read()
    finally:
        body.close()
    api_download_s = time.perf_counter() - t
    if len(remote_bytes) != size:
        raise RuntimeError("S3 returned incorrect object size")
    if hashlib.sha256(remote_bytes).hexdigest() != checksum:
        raise RuntimeError("S3 object SHA-256 mismatch")

    # Isolated local disk write: write already-downloaded bytes, then fsync.
    t = time.perf_counter()
    with target.open("wb") as f:
        f.write(remote_bytes)
        f.flush()
        os.fsync(f.fileno())
    disk_write_s = time.perf_counter() - t
    if target.stat().st_size != size:
        raise RuntimeError("Disk write size mismatch")
    if hashlib.sha256(target.read_bytes()).hexdigest() != checksum:
        raise RuntimeError("Written file SHA-256 mismatch")

    result = {
        "operation": "isolated-s3-disk-throughput-probe",
        "result": "PASS",
        "endpoint": args.endpoint or "boto3-default",
        "s3_uri": f"s3://{location.bucket}/{key}",
        "size_bytes": size,
        "size_mib": args.size_mib,
        "sha256": checksum,
        "source": str(source),
        "downloaded_file": str(target),
        "s3_api_upload": measured("S3 put_object (RAM to S3)", size, api_upload_s),
        "s3_api_download": measured("S3 get_object (S3 to RAM)", size, api_download_s),
        "local_disk_read": measured("Local file read into RAM (cache affected)", size, disk_read_s),
        "local_disk_write": measured("Local file write + fsync (cache affected)", size, disk_write_s),
        "notes": [
            "S3 API timing includes HTTP, boto3 and server overhead; not pure link bandwidth.",
            "With Moto on 127.0.0.1 this measures local loopback, not Internet throughput.",
            "Disk measurements are influenced by OS file cache and storage configuration.",
            "This benchmark stages a whole sample in RAM; not a streaming production sync.",
        ],
    }
    return result


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Isolated S3 API transfer and disk read/write benchmark"
    )
    parser.add_argument("s3_uri", help="S3 URI with dedicated benchmark prefix")
    parser.add_argument("--endpoint", help="S3-compatible endpoint, e.g. Moto")
    parser.add_argument("--region", default="us-east-1")
    parser.add_argument("--workspace", required=True, help="Dedicated benchmark folder")
    parser.add_argument("--size-mib", type=int, default=32)
    parser.add_argument("--output", help="Optional results JSON path")
    args = parser.parse_args()
    if not 1 <= args.size_mib <= 128:
        parser.error("--size-mib must be between 1 and 128 (RAM safety limit)")

    result = run(args)
    report = json.dumps(result, ensure_ascii=False, indent=2)
    print(report)
    if args.output:
        destination = Path(args.output)
        destination.parent.mkdir(parents=True, exist_ok=True)
        destination.write_text(report + "\n", encoding="utf-8")
        print("RESULT_JSON=" + str(destination.resolve()))


if __name__ == "__main__":
    main()
