"""Read and write the observed numeric subset of Wolfram Data Exchange (WDX1)."""

import argparse
import csv
import hashlib
import io
import json
import math
import os
from pathlib import Path
import struct
from tempfile import NamedTemporaryFile


DEFAULT_PREFIX = b"WDX1\x01\x05" + bytes(10)
PDE_PREFIX = b"WDX1\x03\x01" + bytes(10)
PREFIXES = (DEFAULT_PREFIX, PDE_PREFIX)
I32 = struct.Struct("<i")
F64 = struct.Struct("<d")
U64 = struct.Struct("<Q")


class WDXError(ValueError):
    pass


def _digest(data):
    return hashlib.md5(data, usedforsecurity=False).digest()


class _Reader:
    def __init__(self, data, max_items):
        self.data = memoryview(data)
        self.pos = 0
        self.items_left = max_items

    def take(self, count):
        start = self.pos
        end = start + count
        if end > len(self.data):
            raise WDXError(f"Incomplete numeric payload at byte {start + 32}")
        self.pos = end
        return self.data[start:end]

    def byte(self):
        return self.take(1)[0]

    def count(self):
        size = self.byte()
        return U64.unpack(self.take(8))[0] if size == 255 else size

    def reserve(self, count):
        if count > self.items_left:
            raise WDXError("Expanded data exceed max_items")
        self.items_left -= count

    def scalar(self, tag):
        if tag == 0x10:
            return I32.unpack(self.take(4))[0]
        if tag == 0x11:
            value = F64.unpack(self.take(8))[0]
            if not math.isfinite(value):
                raise WDXError("A finite binary64 number is required")
            return value
        if tag == 0x20:
            size = self.byte()
            length = size & 0x7f
            if not 1 <= length <= 8:
                raise WDXError("Integer magnitude outside the supported 64-bit range")
            magnitude = int.from_bytes(self.take(length), "big")
            value = -magnitude if size & 0x80 else magnitude
            if not -(1 << 63) <= value < 1 << 63:
                raise WDXError("Integer outside the signed 64-bit range")
            return value
        raise WDXError(f"Unsupported numeric tag 0x{tag:02x} at byte {self.pos + 31}")

    def value(self):
        tag = self.byte()
        if tag == 0xa0:
            length = self.count()
            self.reserve(length)
            if length > len(self.data) - self.pos:
                raise WDXError("List length exceeds the remaining payload")
            return [self.value() for _ in range(length)]
        if tag == 0xa1:
            if self.count() != 2:
                raise WDXError("Only the observed two-dimensional matrix tag is supported")
            rows, columns = self.count(), self.count()
            self.reserve(rows + rows * columns)
            if rows * columns > len(self.data) - self.pos:
                raise WDXError("Matrix dimensions exceed the remaining payload")
            return [[self.scalar(self.byte()) for _ in range(columns)] for _ in range(rows)]
        return self.scalar(tag)


def loads(blob, *, max_items=10_000_000):
    """Decode numeric WDX into Python integers, floats and lists, checking the digest."""
    if len(blob) < 33 or blob[:16] not in PREFIXES:
        raise WDXError("Unrecognized WDX numeric header")
    body = memoryview(blob)[32:]
    if _digest(body) != blob[16:32]:
        raise WDXError("Stored WDX digest disagrees with the payload")
    reader = _Reader(body, max_items)
    value = reader.value()
    if reader.pos != len(body):
        raise WDXError("Unexpected bytes after the numeric value")
    return value


def _put_count(out, count):
    if count < 255:
        out.append(count)
    else:
        out.append(255)
        out.extend(U64.pack(count))


def _put_scalar(out, value):
    if type(value) is int:
        if not -(1 << 63) <= value < 1 << 63:
            raise WDXError("Integer outside the signed 64-bit range")
        if abs(value) <= 0x7fffffff:
            out.append(0x10)
            out.extend(I32.pack(value))
        else:
            magnitude = abs(value)
            size = (magnitude.bit_length() + 7) // 8
            out.extend((0x20, size | (0x80 if value < 0 else 0)))
            out.extend(magnitude.to_bytes(size, "big"))
    elif type(value) is float and math.isfinite(value):
        out.append(0x11)
        out.extend(F64.pack(value))
    else:
        raise WDXError("Expected a finite number or a list of numeric values")


def _matrix(value):
    if not isinstance(value, list) or not value or not isinstance(value[0], list):
        return False
    columns = len(value[0])
    return all(isinstance(row, list) and len(row) == columns
               and all(type(cell) in (int, float) for cell in row) for row in value)


def _put_value(out, value):
    if _matrix(value):
        out.extend((0xa1, 2))
        _put_count(out, len(value))
        _put_count(out, len(value[0]))
        for row in value:
            for cell in row:
                _put_scalar(out, cell)
    elif isinstance(value, list):
        out.append(0xa0)
        _put_count(out, len(value))
        for item in value:
            _put_value(out, item)
    else:
        _put_scalar(out, value)


def dumps(value, *, prefix=DEFAULT_PREFIX):
    """Encode numeric data, using the current exporter prefix unless one is supplied."""
    if prefix not in PREFIXES:
        raise WDXError("Unknown WDX header prefix")
    body = bytearray()
    _put_value(body, value)
    return prefix + _digest(body) + body


def _csv_number(text):
    try:
        return int(text)
    except ValueError:
        return float(text)


def _from_csv(source, has_header):
    rows = []
    columns = None
    with source.open(encoding="utf-8-sig", newline="") as handle:
        for index, row in enumerate(csv.reader(handle), start=1):
            if not row:
                continue
            if columns is None:
                columns = len(row)
                if has_header:
                    continue
            if len(row) != columns:
                raise WDXError(f"CSV row {index} has a different number of columns")
            try:
                rows.append([_csv_number(cell) for cell in row])
            except ValueError as error:
                raise WDXError(f"Expected numeric cells at CSV row {index}; use --header for column names") from error
    return rows


def _to_csv(value, indices):
    for index in indices:
        if not isinstance(value, list) or not 0 <= index < len(value):
            raise WDXError(f"No subtable with index {index}")
        value = value[index]
    if not _matrix(value) or not value[0]:
        raise WDXError("CSV output needs a rectangular numeric table with at least one cell")
    stream = io.StringIO(newline="")
    csv.writer(stream, lineterminator="\n").writerows(value)
    return stream.getvalue().encode("utf-8")


def _write_output(target, data):
    pending = None
    try:
        with NamedTemporaryFile(dir=target.parent, delete=False) as stream:
            pending = Path(stream.name)
            stream.write(data)
        os.replace(pending, target)
    finally:
        if pending is not None:
            pending.unlink(missing_ok=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    actions = parser.add_subparsers(dest="action", required=True)
    for action in ("to-json", "from-json", "to-csv", "from-csv"):
        sub = actions.add_parser(action)
        sub.add_argument("source", type=Path)
        sub.add_argument("output", type=Path)
        if action.startswith("from-"):
            sub.add_argument("--like", type=Path, help="keep the header variant of this numeric WDX file")
        if action == "to-csv":
            sub.add_argument("--index", type=int, action="append", default=[],
                             help="select a zero-based subtable, repeat for nested lists")
        if action == "from-csv":
            sub.add_argument("--header", action="store_true", help="skip the CSV column-name row")
    args = parser.parse_args()
    try:
        template = getattr(args, "like", None)
        inputs = [args.source] if template is None else [args.source, template]
        if any(p.resolve() == args.output.resolve() for p in inputs):
            raise WDXError("Choose an output path distinct from the input files")
        if args.action.startswith("from-"):
            prefix = DEFAULT_PREFIX
            if template is not None:
                original = template.read_bytes()
                loads(original)
                prefix = original[:16]
            value = (_from_csv(args.source, args.header) if args.action == "from-csv"
                     else json.loads(args.source.read_text(encoding="utf-8-sig")))
            output = dumps(value, prefix=prefix)
        else:
            value = loads(args.source.read_bytes())
            output = (_to_csv(value, args.index) if args.action == "to-csv"
                      else (json.dumps(value, allow_nan=False) + "\n").encode("utf-8"))
        _write_output(args.output, output)
    except (OSError, ValueError, RecursionError, csv.Error) as error:
        parser.exit(2, f"{error}\n")


if __name__ == "__main__":
    main()
