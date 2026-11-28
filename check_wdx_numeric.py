"""Replay numeric WDX recovery against Wolfram's exporter, importer and CFD data."""

import argparse
import csv
import hashlib
import io
import json
from pathlib import Path
import random
import shutil
import struct
import subprocess
import sys
from tempfile import TemporaryDirectory
import zlib

from wdx_numeric import WDXError, dumps, loads


NATIVE_END = "WDX_NATIVE_OK"
NAMES = {"uy": "LidDrivenCavityBenchmarkUY.wdx", "vx": "LidDrivenCavityBenchmarkVX.wdx"}
REYNOLDS = [100, 400, 1000, 3200, 5000, 7500, 10000]


def require(ok, message):
    if not ok:
        raise AssertionError(message)


def native(root, executable, name, script):
    path = root / (name + ".wls")
    path.write_text(script + '\nPrint["' + NATIVE_END + '"]; Exit[0];\n', encoding="utf-8")
    proc = subprocess.run([executable, "-file", str(path)], cwd=root, capture_output=True,
                          timeout=180, text=True, encoding="utf-8", errors="replace")
    if proc.returncode != 0 or NATIVE_END not in proc.stdout.splitlines():
        raise RuntimeError(f"Native {name} failed ({proc.returncode}): {proc.stdout[-1800:]} {proc.stderr[-800:]}")
    return [line for line in proc.stdout.splitlines() if line and line != NATIVE_END]


def fixture_set(seed, count):
    rng = random.Random(seed)

    def number():
        n = rng.randrange(-50000, 50000)
        return n if rng.randrange(4) == 0 else n / 128.

    def row(n):
        return [number() for _ in range(n)]

    cases = []
    for i in range(count):
        rows, cols = rng.randrange(2, 8), rng.randrange(2, 9)
        if i % 4 == 0:
            cases.append(row(cols))
        elif i % 4 == 1:
            cases.append([row(cols) for _ in range(rows)])
        elif i % 4 == 2:
            cases.append([[row(cols) for _ in range(rows)] for _ in range(2)])
        else:
            cases.append([row(cols), row(cols + 1), [number()]])
    return cases


def export_native(root, executable, train, held):
    for name, values in [("train", train), ("held", held)]:
        (root / (name + ".json")).write_text(json.dumps(values, allow_nan=False), encoding="ascii")
    script = '''
Print[$Version];
folder = FileNameJoin[{$InstallationDirectory,"SystemFiles","Components","PDEModels","SupportFiles"}];
Export["vendor-directory.txt", folder, "Text"];
Do[
 values = Import[batch <> ".json", "RawJSON"];
 Do[
  path = batch <> "-" <> IntegerString[i, 10, 3] <> ".wdx";
  If[Export[path, values[[i]], "WDX"] === $Failed, Exit[10]],
  {i, Length[values]}],
 {batch, {"train", "held"}}];
'''
    for line in native(root, executable, "native-export", script):
        print("Exporter:", line)
    return Path((root / "vendor-directory.txt").read_text(encoding="utf-8-sig").strip())


def crc32le(data):
    return zlib.crc32(data).to_bytes(4, "little")


def crc32be(data):
    return zlib.crc32(data).to_bytes(4, "big")


DIGESTS = {"CRC32-le": crc32le, "CRC32-be": crc32be,
           "Adler32-le": lambda x: zlib.adler32(x).to_bytes(4, "little"),
           "Adler32-be": lambda x: zlib.adler32(x).to_bytes(4, "big"),
           "MD5": lambda x: hashlib.md5(x, usedforsecurity=False).digest(),
           "SHA1": lambda x: hashlib.sha1(x, usedforsecurity=False).digest(),
           "SHA256": lambda x: hashlib.sha256(x).digest(),
           "BLAKE2s-128": lambda x: hashlib.blake2s(x, digest_size=16).digest()}


def covered(record, start, trim):
    return record[start:len(record) - trim]


def find_digests(training):
    """Search fields before the payload. All positions and coverages are zero-based."""
    first = training[0]
    survivors = []
    for name, digest in DIGESTS.items():
        for start in range(65):
            for trim in range(9):
                value = digest(covered(first, start, trim))
                end = min(start, 48)
                offset = first.find(value, 0, end)
                while offset >= 0:
                    fields = [r[offset:offset + len(value)] for r in training]
                    if len(set(fields)) > 1 and all(
                        len(r) >= start + trim and digest(covered(r, start, trim)) == field
                        for r, field in zip(training, fields)
                    ):
                        survivors.append((name, offset, start, trim))
                    offset = first.find(value, offset + 1, end)
    return survivors


def assert_digest(rule, record):
    name, offset, start, trim = rule
    actual = DIGESTS[name](covered(record, start, trim))
    require(record[offset:offset + len(actual)] == actual, "Frozen coverage rule failed")


def center(profile):
    values = [velocity for coordinate, velocity in profile if coordinate == 0.5]
    require(len(values) == 1, "Expected exactly one center point")
    return values[0]


def cli(*args, cwd):
    script = Path(__file__).with_name("wdx_numeric.py").resolve()
    subprocess.run([sys.executable, str(script), *map(str, args)], cwd=cwd, check=True)


def labeled_csv(columns, rows):
    stream = io.StringIO(newline="")
    writer = csv.writer(stream, lineterminator="\n")
    writer.writerow(columns)
    writer.writerows(rows)
    return stream.getvalue().encode("ascii")


def check_cli(root, source, raw, profiles, derived):
    cli("to-json", source, "stock.json", cwd=root)
    cli("from-json", "stock.json", "roundtrip.wdx", "--like", source, cwd=root)
    require((root / "roundtrip.wdx").read_bytes() == raw, "JSON round trip changed stock file")
    cli("to-csv", source, "first-profile.csv", "--index", "0", cwd=root)
    cli("from-csv", "first-profile.csv", "profile.wdx", cwd=root)
    require(loads((root / "profile.wdx").read_bytes()) == profiles[0], "CSV profile round trip")
    cli("to-csv", "python-centers.wdx", "centers-numeric.csv", cwd=root)
    cli("from-csv", "centers-numeric.csv", "centers-from-csv.wdx", cwd=root)
    require((root / "centers-from-csv.wdx").read_bytes() == derived, "CSV altered center table")


def verify_native(root, executable, held_count):
    script = '''
folder = Import["vendor-directory.txt", "Text"];
uy = Import[FileNameJoin[{folder, "LidDrivenCavityBenchmarkUY.wdx"}], "WDX"];
vx = Import[FileNameJoin[{folder, "LidDrivenCavityBenchmarkVX.wdx"}], "WDX"];
If[Dimensions[uy] =!= {7, 17, 2} || Dimensions[vx] =!= {7, 17, 2}, Exit[20]];
dump[name_, values_] := Module[{s = OpenWrite[name, BinaryFormat -> True]},
  BinaryWrite[s, Flatten[values], "Real64", ByteOrdering -> -1]; Close[s]];
dump["uy-native.f64", uy]; dump["vx-native.f64", vx];
Do[n = IntegerString[i, 10, 3];
  If[Import["python-" <> n <> ".wdx", "WDX"] =!= Import["held-" <> n <> ".wdx", "WDX"], Exit[21]],
  {i, HELD_COUNT}];
center[p_] := First[Select[p, First[#] == 0.5 &]][[2]];
reynolds = {100, 400, 1000, 3200, 5000, 7500, 10000};
centers = Transpose[{reynolds, center /@ uy, center /@ vx}];
scaled = Map[{#[[1]], 2.0 * #[[2]]} &, uy, {2}];
centersSI = ({#[[1]], 2.0 * #[[2]], 2.0 * #[[3]]} &) /@ centers;
If[Import["python-centers.wdx", "WDX"] =!= centers, Exit[22]];
If[Import["python-scaled.wdx", "WDX"] =!= scaled, Exit[23]];
If[Export["native-centers.wdx", centers, "WDX"] === $Failed, Exit[24]];
If[Export["native-scaled.wdx", scaled, "WDX"] === $Failed, Exit[25]];
If[Import["from-edited-csv.wdx", "WDX"] =!= centersSI, Exit[26]];
If[Export["native-centers-si.wdx", centersSI, "WDX"] === $Failed, Exit[27]];
Print["Native center before and after scaling: ", center[First[uy]], " -> ", center[First[scaled]]];
stale = Quiet[Check[Import["stale-control.wdx", "WDX"], $Failed]];
Print["Native default import returned the scaled values with the stale digest: ", SameQ[stale, scaled]];
'''.replace("HELD_COUNT", str(held_count))
    for line in native(root, executable, "native-readback", script):
        print(line)


def run(root, executable, output):
    train = fixture_set(71039, 16)
    held = fixture_set(84071, 48)
    held.extend([[], [[], []], 3.125, -2147483648, 2147483647, 2147483648,
                 -(1 << 63), (1 << 63) - 1, [[-2147483648, 0, 2147483648], [4.5, -0.5, 0.0]],
                 list(range(254)), list(range(255)), list(range(256)),
                 [[float(i), -i] for i in range(257)], [[float(i) for i in range(258)]]])
    vendor = export_native(root, executable, train, held)
    training = [p.read_bytes() for p in sorted(root.glob("train-*.wdx"))]
    validation = [p.read_bytes() for p in sorted(root.glob("held-*.wdx"))]
    require(len(training) == len(train) and len(validation) == len(held), "Native fixture count")
    require(len(set(training + validation)) == len(train) + len(held), "Repeated fixture across splits")
    rules = find_digests(training)
    require(rules == [("MD5", 16, 32, 0)], f"Digest search returned {rules}")
    print(f"Digest search: {len(DIGESTS)} digest/byte-order candidates on {len(train)} original-writer "
          f"training exports; one fit: {rules[0]}. No vendor data took part in fitting.")
    for i, (expected, blob) in enumerate(zip(held, validation), start=1):
        assert_digest(rules[0], blob)
        rebuilt = dumps(expected)
        require(rebuilt == blob, f"Python and native exports differ on held-out case {i}")
        require(dumps(loads(blob)) == rebuilt, f"Python parse/encode mismatch in case {i}")
        (root / f"python-{i:03}.wdx").write_bytes(rebuilt)
    print(f"Held-out files: {len(held)} original exports matched the frozen digest and Python's complete "
          "file bytes. Included lengths 254-258, empty and ragged lists, mixed tables and signed 64-bit limits.")

    stock = {}
    original_bytes = {}
    for key, name in NAMES.items():
        path = vendor / name
        original = path.read_bytes()
        require(original not in training + validation, "Vendor file overlaps generated fixtures")
        assert_digest(rules[0], original)
        profiles = loads(original)
        require(len(profiles) == 7 and all(len(p) == 17 and all(len(row) == 2 for row in p)
                                          for p in profiles), "Unexpected stock table dimensions")
        require(dumps(profiles, prefix=original[:16]) == original, "Stock bytes differ after round trip")
        print(f"Vendor {name}: 7 x 17 x 2, byte-exact round trip, SHA-256 {hashlib.sha256(original).hexdigest()}")
        stock[key], original_bytes[key] = profiles, original

    centers = [[re, center(u), center(v)] for re, u, v in zip(REYNOLDS, stock["uy"], stock["vx"])]
    scaled = [[[y, 2.0 * u] for y, u in profile] for profile in stock["uy"]]
    derived = dumps(centers)
    scale_file = dumps(scaled)
    (root / "python-centers.wdx").write_bytes(derived)
    (root / "python-scaled.wdx").write_bytes(scale_file)
    labeled = labeled_csv(["Reynolds_number", "u_over_lid_speed_at_center", "v_over_lid_speed_at_center"],
                          centers)
    (root / "centers-labeled.csv").write_bytes(labeled)
    cli("from-csv", "centers-labeled.csv", "from-labeled.wdx", "--header", cwd=root)
    require((root / "from-labeled.wdx").read_bytes() == derived, "Labeled CSV changed the numeric table")
    dimensional = [[re, 2.0 * u, 2.0 * v] for re, u, v in centers]
    (root / "edited.csv").write_bytes(labeled_csv(["Reynolds_number", "u_m_per_s", "v_m_per_s"], dimensional))
    cli("from-csv", "edited.csv", "from-edited-csv.wdx", "--header", cwd=root)
    stale = scale_file[:16] + original_bytes["uy"][16:32] + scale_file[32:]
    (root / "stale-control.wdx").write_bytes(stale)
    try:
        loads(stale)
    except WDXError as error:
        require("digest" in str(error), "Stale digest rejected for the wrong reason")
    else:
        raise AssertionError("Python accepted an incorrect digest")

    verify_native(root, executable, len(held))
    for key, profiles in stock.items():
        numbers = [v for profile in profiles for pair in profile for v in pair]
        binary = struct.pack(f"<{len(numbers)}d", *numbers)
        require(binary == (root / (key + "-native.f64")).read_bytes(), "Native floating-point bits disagree")
    for name, blob in [("centers", derived), ("scaled", scale_file)]:
        require((root / ("native-" + name + ".wdx")).read_bytes() == blob, "Native re-export mismatch")
    require((root / "from-edited-csv.wdx").read_bytes() == (root / "native-centers-si.wdx").read_bytes(),
            "Rebuilt WDX from the edited spreadsheet differs from Wolfram's own export")
    print(f"Native SameQ readback passed on all {len(held)} held-out Python files. Both stock files "
          "matched independent native decoding on all 476 binary64 values.")
    print("Fresh native exports match Python byte-for-byte for the 7-row center table and for all "
          "119 horizontal-velocity samples scaled by 2. Python independently rejected the stale digest.")
    check_cli(root, vendor / NAMES["uy"], original_bytes["uy"], stock["uy"], derived)
    print("CLI passed: vendor WDX -> JSON -> identical vendor WDX; selected profile -> CSV -> WDX; "
          "center table -> labeled CSV -> identical WDX. A second labeled CSV scaled both velocity columns "
          "to a 2 m/s lid speed; native import and byte-exact native re-export passed on all seven rows.")
    if output:
        output.mkdir(parents=True, exist_ok=True)
        (output / "cavity_center_velocities.wdx").write_bytes(derived)
        (output / "cavity_center_velocities.csv").write_bytes(labeled)
    print("All requested checks passed.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--wolframscript", default=shutil.which("wolframscript"))
    parser.add_argument("--output", type=Path, help="keep the derived center table as WDX and labeled CSV")
    args = parser.parse_args()
    if not args.wolframscript:
        parser.error("The verification requires wolframscript and its installed PDEModels examples")
    with TemporaryDirectory(prefix="wdx_numeric_") as folder:
        run(Path(folder), args.wolframscript, args.output)
