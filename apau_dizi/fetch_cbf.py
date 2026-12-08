"""Fetch or verify locked archive members from all three Zenodo corpora."""

import http.client
import io
import json
import os
import re
import socket
import tempfile
import time
import urllib.error
import urllib.parse
import urllib.request
import zipfile
import zlib
from pathlib import Path

from .u2_spec import CBF, CTIS, ERHU, source_assets

CBF_URL = "https://zenodo.org/records/5744336/files/CBFdataset.zip?download=1"
RECORDS = {CBF: "5744336", CTIS: "5676893", ERHU: "4320991"}
_CONTENT_RANGE = re.compile(r"bytes (\d+)-(\d+)/(\d+)", re.IGNORECASE)
_BLOCK_SIZE = 1 << 20


def _connect_ipv4_first(address, timeout=socket._GLOBAL_DEFAULT_TIMEOUT, source_address=None):
    choices = sorted(socket.getaddrinfo(*address, type=socket.SOCK_STREAM),
                     key=lambda entry: entry[0] != socket.AF_INET)
    last_error = OSError("Name resolution returned no stream addresses")
    for family, kind, protocol, _, endpoint in choices:
        connection = None
        try:
            connection = socket.socket(family, kind, protocol)
            if timeout is not socket._GLOBAL_DEFAULT_TIMEOUT:
                connection.settimeout(timeout)
            if source_address:
                connection.bind(source_address)
            connection.connect(endpoint)
            return connection
        except OSError as exc:
            last_error = exc
            if connection is not None:
                connection.close()
    raise last_error


class _IPv4FirstConnection:
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self._create_connection = _connect_ipv4_first


class _HTTPConnection(_IPv4FirstConnection, http.client.HTTPConnection):
    pass


class _HTTPSConnection(_IPv4FirstConnection, http.client.HTTPSConnection):
    pass


class _HTTPHandler(urllib.request.HTTPHandler):
    def http_open(self, request):
        return self.do_open(_HTTPConnection, request)


class _HTTPSHandler(urllib.request.HTTPSHandler):
    def https_open(self, request):
        return self.do_open(_HTTPSConnection, request, context=self._context)


def _urlopen(request, timeout):
    opener = urllib.request.build_opener(_HTTPHandler(), _HTTPSHandler())
    return opener.open(request, timeout=timeout)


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
                with _urlopen(request, timeout=self.timeout) as response:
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


def _member_index(archive, paths):
    exact, suffixes = {}, {}
    remaining = set(paths)
    for member in archive.infolist():
        if member.is_dir():
            continue
        name = member.filename.replace("\\", "/")
        parts = name.split("/")
        for start in range(len(parts)):
            candidate = "/".join(parts[start:])
            if candidate in remaining:
                matches = exact if start == 0 else suffixes
                matches.setdefault(candidate, []).append(member)
    members = {}
    for path in paths:
        matches = exact.get(path, suffixes.get(path, []))
        if len(matches) > 1:
            raise ValueError(f"Ambiguous archive member for {path}")
        if matches:
            members[path] = matches[0]
    return members


def _copy_crc(source, destination=None):
    crc, length = 0, 0
    while chunk := source.read(_BLOCK_SIZE):
        crc = zlib.crc32(chunk, crc)
        length += len(chunk)
        if destination is not None:
            destination.write(chunk)
    return crc, length


def _extract_member(archive, member, destination, *, verify_only=False):
    expected = (member.CRC, member.file_size)
    if destination.is_file():
        with destination.open("rb") as existing:
            if _copy_crc(existing) == expected:
                return
    if verify_only:
        raise zipfile.BadZipFile(f"Missing staged data or CRC32/size mismatch for {member.filename}")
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


def _record_archives(corpus):
    if corpus == CBF:
        return [CBF_URL]
    record = RECORDS[corpus]
    with _urlopen(f"https://zenodo.org/api/records/{record}", timeout=30) as response:
        metadata = json.load(response)
    names = [entry["key"] for entry in metadata.get("files", []) if entry["key"].lower().endswith(".zip")]
    if not names:
        raise ValueError(f"Zenodo record {record} exposes no ZIP files. Supply a local corpus ZIP.")
    preferred = "sheng" if corpus == CTIS else "erhu"
    names.sort(key=lambda key: (preferred not in key.lower(), key))
    return [f"https://zenodo.org/records/{record}/files/{urllib.parse.quote(name, safe='')}?download=1" for name in names]


def _fetch_corpus(root, paths, archives, *, verify_only):
    remaining = list(paths)
    for location in archives:
        source = location.open("rb") if isinstance(location, Path) else RangeZipReader(location)
        with source, zipfile.ZipFile(source) as archive:
            matched = _member_index(archive, remaining)
            for name, member in matched.items():
                _extract_member(archive, member, root / name, verify_only=verify_only)
        remaining = [name for name in remaining if name not in matched]
        if not remaining:
            return paths
    raise ValueError("Archive members are missing: " + ", ".join(remaining))


def fetch_assets(source_root="staging_cbf", *, ctis_root="staging_ctis", erhu_root="staging_erhupt",
                 archives=None, verify_only=False):
    """Populate or check the selected members against remote or local ZIP CRC32 metadata."""
    local_archives = {} if archives is None else archives
    roots = {CBF: Path(source_root), CTIS: Path(ctis_root), ERHU: Path(erhu_root)}
    verified = {}
    for corpus, paths in source_assets().items():
        locations = [Path(local_archives[corpus])] if local_archives.get(corpus) else _record_archives(corpus)
        verified[corpus] = _fetch_corpus(roots[corpus], paths, locations, verify_only=verify_only)
    return verified
