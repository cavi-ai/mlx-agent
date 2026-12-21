"""Private file credentials for explicitly protected serving endpoints."""
import hashlib
import hmac
import os
from pathlib import Path
import re
import secrets
import stat
import tempfile


def read_access_key(path, expected_digest=None):
    descriptor = os.open(path, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK)
    with os.fdopen(descriptor, 'rb') as source:
        metadata = os.fstat(source.fileno())
        if (not stat.S_ISREG(metadata.st_mode) or metadata.st_uid != os.getuid()
                or stat.S_IMODE(metadata.st_mode) & 0o077 or not 32 <= metadata.st_size <= 512):
            raise ValueError('The serving key requires an owned private regular file.')
        raw = source.read(513)
    return _parse_key(raw, expected_digest)


def access_key_digest(raw):
    """Fingerprint a URL-safe serving token using the CLI's api_key_sha256 contract."""
    if re.fullmatch(rb'[A-Za-z0-9._~-]{32,256}', raw) is None:
        raise ValueError('The serving key must contain 32–256 URL-safe ASCII characters.')
    return hashlib.sha256(raw).hexdigest()


def _parse_key(raw, expected_digest):
    if len(raw) > 512:
        raise ValueError('The serving key input exceeds 512 bytes.')
    try:
        key = raw.decode('ascii').strip()
    except UnicodeError:
        raise ValueError('Invalid serving key file.') from None
    digest = access_key_digest(key.encode('ascii'))
    if expected_digest is not None and not hmac.compare_digest(digest, expected_digest):
        raise ValueError('The serving key changed after review.')
    return key, digest


def create_access_key(path, *, source=None, expected_digest=None):
    """Publish a complete private key only if the selected name is free."""
    path = Path(path)
    if source is None:
        raw = secrets.token_urlsafe(32).encode('ascii')
    else:
        if source.isatty():
            raise ValueError('Pipe the serving key through standard input.')
        raw = source.read(513)
    key, digest = _parse_key(raw, expected_digest)
    with tempfile.NamedTemporaryFile(dir=path.parent, prefix='.mlx-key-') as staged:
        os.fchmod(staged.fileno(), 0o600)
        staged.write(key.encode('ascii') + b'\n')
        staged.flush()
        os.fsync(staged.fileno())
        os.link(staged.name, path, follow_symlinks=False)
    return digest
