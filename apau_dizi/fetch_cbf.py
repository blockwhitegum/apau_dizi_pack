"""Fetch selected, CRC-checked members without downloading the full archive."""

import http.client
import io
import os
import re
import tempfile
import time
import urllib.error
import urllib.request
import zipfile
import zlib
from pathlib import Path

from .u2_spec import required_assets

CBF_URL = "https://zenodo.org/records/5744336/files/CBFdataset.zip?download=1"
_CONTENT_RANGE = re.compile(r"bytes (\d+)-(\d+)/(\d+)", re.IGNORECASE)
_BLOCK_SIZE = 1 << 20


def _read_exact(response, size):
    """A network response can return fewer bytes than requested on each read."""
    result = bytearray()
    while len(result) < size:
        chunk = response.read(min(_BLOCK_SIZE, size - len(result)))
        if not chunk:
            raise EOFError(f"Range response ended at {len(result)} of {size} bytes")
        result.extend(chunk)
    return bytes(result)


class RangeZipReader(io.RawIOBase):
    """A seekable, one-block-cached stream backed by HTTP byte ranges."""

    def __init__(self, url=CBF_URL, *, block_size=_BLOCK_SIZE, attempts=4, timeout=30, backoff=0.5):
        super().__init__()
        if block_size < 1 or attempts < 1:
            raise ValueError("block_size and attempts must be positive")
        self.url = url
        self.block_size = block_size
        self.attempts = attempts
        self.timeout = timeout
        self.backoff = backoff
        self._position = 0
        self._cached_start = -1
        self._cached_data = b""
        _, self._size = self._fetch(0, 0)

    def _fetch(self, start, end):
        request = urllib.request.Request(
            self.url,
            headers={"Range": f"bytes={start}-{end}", "Accept-Encoding": "identity"},
        )
        for attempt in range(self.attempts):
            try:
                with urllib.request.urlopen(request, timeout=self.timeout) as response:
                    match = _CONTENT_RANGE.fullmatch(response.headers.get("Content-Range", ""))
                    if response.status != 206 or not match:
                        raise OSError("Expected HTTP 206 with a Content-Range header")
                    low, high, total = map(int, match.groups())
                    if (low, high) != (start, end) or not end < total:
                        raise OSError(f"Unexpected Content-Range {match[0]!r}")
                    size = getattr(self, "_size", total)
                    if size != total:
                        raise OSError("Archive size changed during download")
                    return _read_exact(response, end - start + 1), total
            except urllib.error.HTTPError as exc:
                exc.close()
                if (exc.code not in {408, 429} and not 500 <= exc.code < 600
                        or attempt + 1 == self.attempts):
                    raise
            except (OSError, EOFError, http.client.HTTPException):
                if attempt + 1 == self.attempts:
                    raise
            time.sleep(self.backoff * 2 ** attempt)

    def readable(self):
        return True

    def seekable(self):
        return True

    def tell(self):
        if self.closed:
            raise ValueError("I/O operation on closed range reader")
        return self._position

    def seek(self, offset, whence=io.SEEK_SET):
        origins = {io.SEEK_SET: 0, io.SEEK_CUR: self.tell(), io.SEEK_END: self._size}
        if whence not in origins:
            raise ValueError(f"Unknown seek origin {whence}")
        position = origins[whence] + offset
        if position < 0:
            raise ValueError("Cannot seek before the start of the archive")
        self._position = position
        return position

    def read(self, size=-1):
        position = self.tell()
        end = self._size if size is None or size < 0 else min(self._size, position + size)
        result = bytearray()
        while position < end:
            block_start = position // self.block_size * self.block_size
            if block_start != self._cached_start:
                block_end = min(self._size, block_start + self.block_size) - 1
                self._cached_data, _ = self._fetch(block_start, block_end)
                self._cached_start = block_start
            within_block = position - block_start
            stop = min(end - block_start, len(self._cached_data))
            result.extend(self._cached_data[within_block:stop])
            position = block_start + stop
        self._position = position
        return bytes(result)

    def readinto(self, buffer):
        result = self.read(len(buffer))
        buffer[:len(result)] = result
        return len(result)


def _member_for(archive, relative_path):
    try:
        return archive.getinfo(relative_path)
    except KeyError:
        matches = [member for member in archive.infolist()
                   if not member.is_dir() and member.filename.endswith("/" + relative_path)]
    if len(matches) != 1:
        raise ValueError(f"Expected one CBFdataset archive member for {relative_path}")
    return matches[0]


def _copy_crc(source, destination=None):
    crc, length = 0, 0
    while chunk := source.read(_BLOCK_SIZE):
        crc = zlib.crc32(chunk, crc)
        length += len(chunk)
        if destination is not None:
            destination.write(chunk)
    return crc, length


def _extract_member(archive, member, destination):
    expected = (member.CRC, member.file_size)
    if destination.is_file():
        with destination.open("rb") as existing:
            if _copy_crc(existing) == expected:
                return
    destination.parent.mkdir(parents=True, exist_ok=True)
    temporary = None
    try:
        with archive.open(member) as source, tempfile.NamedTemporaryFile(
            mode="wb", dir=destination.parent, suffix=".part", delete=False
        ) as output:
            temporary = Path(output.name)
            if _copy_crc(source, output) != expected:
                raise zipfile.BadZipFile(f"CRC32 or size mismatch for {member.filename}")
        os.replace(temporary, destination)
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)


def fetch_assets(source_root, *, url=CBF_URL):
    """Build staging_cbf with precisely the seven WAVs and 19 annotation CSVs."""
    root = Path(source_root)
    paths = required_assets()
    with RangeZipReader(url) as reader, zipfile.ZipFile(reader) as archive:
        members = [_member_for(archive, path) for path in paths]
        for path, member in zip(paths, members):
            _extract_member(archive, member, root / path)
    return paths
