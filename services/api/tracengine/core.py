"""Common report contract. Only explicit validation messages cross the worker boundary."""

import io
import re
import stat
import zipfile
from pathlib import PurePosixPath

MIB = 1024 * 1024
MAX_FILE = 15 * MIB


class Invalid(ValueError):
    pass


def require(ok, message):
    if not ok:
        raise Invalid(message)


def clean(value, limit=120):
    return re.sub(r"[\x00-\x1f\x7f\u202a-\u202e\u2066-\u2069]", "", str(value))[:limit].strip()


def report(kind, title, summary):
    return dict(
        schema=1,
        kind=kind,
        title=title,
        summary=summary,
        metrics=[],
        findings=[],
        limits=[],
        previews=[],
        rows=[],
    )


def archive(data):
    """Reject unsafe archives before reading members. Never extract to disk."""
    z = zipfile.ZipFile(io.BytesIO(data))
    require(len(z.infolist()) <= 4000, "Too many archive entries (limit 4,000).")
    seen = set()
    size = 0
    for item in z.infolist():
        path = PurePosixPath(item.filename)
        require(
            not path.is_absolute()
            and ".." not in path.parts
            and not stat.S_ISLNK(item.external_attr >> 16)
            and not item.flag_bits & 1
            and not re.search(r"[:\\\x00-\x1f]", item.orig_filename)
            and item.filename not in seen
            and len(item.filename) <= 512,
            "Unsafe, duplicate or encrypted archive entry.",
        )
        seen.add(item.filename)
        size += item.file_size
        require(
            item.compress_type in {0, 8} and size <= 48 * MIB and item.file_size <= 16 * MIB,
            "Archive exceeds unpacking limits or uses unsupported compression.",
        )
    return z


def utf8(data):
    try:
        text = data.decode("utf-8-sig")
    except UnicodeDecodeError:
        raise Invalid("Only UTF-8 text is supported.") from None
    require(
        not re.search(r"[\x00-\x08\x0e-\x1a]", text), "Binary files cannot be analyzed as text."
    )
    return text
