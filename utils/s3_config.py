"""Machine-local S3 settings, independent of the GUI."""
import os
from dataclasses import dataclass
from pathlib import Path
from urllib.parse import urlsplit


@dataclass(frozen=True)
class S3Config:
    endpoint: str
    bucket: str
    prefix: str
    region: str

    @classmethod
    def load(cls):
        from dotenv import load_dotenv
        load_dotenv(Path(__file__).resolve().parents[1] / '.env', override=False)
        endpoint = os.getenv('SPINETOOL_S3_ENDPOINT', '').strip()
        bucket = os.getenv('SPINETOOL_S3_BUCKET', '').strip()
        prefix = os.getenv('SPINETOOL_S3_PREFIX', 'projects').strip().strip('/')
        region = os.getenv('AWS_DEFAULT_REGION', 'us-east-1').strip()
        url = urlsplit(endpoint)
        if not bucket or '/' in bucket or not prefix:
            raise ValueError('Set SPINETOOL_S3_BUCKET and SPINETOOL_S3_PREFIX in .env')
        if (url.scheme not in ('http', 'https') or not url.hostname or url.username or url.password or url.query or url.fragment):
            raise ValueError('Set a valid SPINETOOL_S3_ENDPOINT in .env')
        if url.scheme == 'http' and url.hostname not in ('localhost','127.0.0.1','::1'):
            raise ValueError('Remote S3 requires HTTPS; HTTP is allowed only on loopback')
        if any(p in ('', '.', '..', '__spinetool-conflict-backups__') for p in prefix.split('/')) or '\\' in prefix:
            raise ValueError('Invalid SPINETOOL_S3_PREFIX')
        return cls(endpoint, bucket, prefix, region)
