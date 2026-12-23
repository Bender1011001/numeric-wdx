import csv
import json
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
import unittest

from wdx_numeric import PDE_PREFIX, WDXError, dumps, loads


ROOT = Path(__file__).resolve().parents[1]
EXAMPLES = ROOT / "examples"
ROWS = [[i, (i ** 2 - 3) / 4] for i in range(5)]


class NumericWDXTests(unittest.TestCase):
    def setUp(self):
        scratch = TemporaryDirectory()
        self.addCleanup(scratch.cleanup)
        self.work = Path(scratch.name)

    def cli(self, *args):
        return subprocess.run([sys.executable, str(ROOT / "wdx_numeric.py"), *map(str, args)],
                              cwd=self.work, capture_output=True, text=True, timeout=30)

    def convert(self, *args):
        result = self.cli(*args)
        self.assertEqual(result.returncode, 0, result.stderr)

    def test_native_example_through_all_commands(self):
        source = EXAMPLES / "parabola.wdx"
        golden = source.read_bytes()
        self.assertEqual(loads(golden), ROWS)
        self.convert("to-json", source, "rows.json")
        self.assertEqual(json.loads((self.work / "rows.json").read_text()), ROWS)
        self.convert("from-json", "rows.json", "rebuilt.wdx", "--like", source)
        self.convert("from-csv", EXAMPLES / "parabola.csv", "from-csv.wdx", "--header")
        for name in ("rebuilt.wdx", "from-csv.wdx"):
            self.assertEqual((self.work / name).read_bytes(), golden)
        self.convert("to-csv", "from-csv.wdx", "rows.csv")
        with (self.work / "rows.csv").open(newline="") as inp:
            self.assertEqual(list(csv.reader(inp)), [[str(x), str(y)] for x, y in ROWS])

    def test_other_header_variant(self):
        sample = dumps(ROWS, prefix=PDE_PREFIX)
        (self.work / "reference.wdx").write_bytes(sample)
        self.convert("from-csv", EXAMPLES / "parabola.csv", "copy.wdx", "--like", "reference.wdx", "--header")
        self.assertEqual((self.work / "copy.wdx").read_bytes(), sample)

    def test_interchange_keeps_binary64_bits_and_integer_types(self):
        # Comparing values with == would miss a lost negative zero or a 1.0 stored as 1.
        rows = [[0, -0.0], [1, 1.0], [2, 5e-324], [3, sys.float_info.max],
                [(1 << 63) - 1, 1.0000000000000002]]
        original = dumps(rows)
        (self.work / "limits.wdx").write_bytes(original)
        for kind in ("csv", "json"):
            with self.subTest(kind=kind):
                data = "values." + kind
                output = "rebuilt-" + kind + ".wdx"
                self.convert("to-" + kind, "limits.wdx", data)
                self.convert("from-" + kind, data, output)
                self.assertEqual((self.work / output).read_bytes(), original)

    def test_nested_table_selection(self):
        tables = [[[[1, 2], [3, 4]], [[5, 6], [7, 8]]]]
        (self.work / "tables.json").write_text(json.dumps(tables), encoding="ascii")
        self.convert("from-json", "tables.json", "tables.wdx")
        self.convert("to-csv", "tables.wdx", "table.csv", "--index", "0", "--index", "1")
        self.assertEqual((self.work / "table.csv").read_bytes(), b"5,6\n7,8\n")

    def test_integer_limits_and_container_sizes(self):
        cases = [-(1 << 63), -(1 << 31), (1 << 31) - 1, 1 << 31, (1 << 63) - 1, -0.0,
                 [], [[], []], [[2], [4, 6]], [[1, 2.5], [-3.5, 4]]]
        cases += [list(range(n)) for n in (254, 255, 256)]
        for index, value in enumerate(cases):
            with self.subTest(case=index):
                encoded = dumps(value)
                decoded = loads(encoded)
                self.assertEqual(value, decoded)
                self.assertEqual(dumps(decoded), encoded)

    def test_invalid_values_and_item_limit(self):
        for value in (1 << 63, -(1 << 63) - 1, float("nan"), float("inf"), True, "symbol"):
            with self.subTest(value=value), self.assertRaises(WDXError):
                dumps(value)
        with self.assertRaisesRegex(WDXError, "max_items"):
            loads(dumps([1, 2, 3]), max_items=2)

    def test_stale_digest_preserves_existing_output(self):
        changed = bytearray((EXAMPLES / "parabola.wdx").read_bytes())
        changed[-1] ^= 1
        (self.work / "changed.wdx").write_bytes(changed)
        target = self.work / "existing.json"
        target.write_bytes(b"[42]\n")
        result = self.cli("to-json", "changed.wdx", target)
        self.assertNotEqual(result.returncode, 0)
        self.assertIn("digest", result.stderr)
        self.assertEqual(target.read_bytes(), b"[42]\n")


if __name__ == "__main__":
    unittest.main()
