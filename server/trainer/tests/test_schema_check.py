"""schema_check's compiled record check agrees with jsonschema on valid, realistic and broken records."""

from __future__ import annotations

import copy
import gzip
import json
import random
import unittest
from pathlib import Path
from typing import Any

from jsonschema import Draft202012Validator

from grad_trainer import parts, schema_check
from tests.test_segments import _random_records

FIXTURES = Path(__file__).resolve().parent / "fixtures" / "segments"

# Values that break one field or another: wrong types, bools posing as numbers, edge numbers.
ODD = [None, True, False, 0, 1, 1.0, 1.5, -3, "", "x", "user", [], [1], ["a"], {}, {"a": 1}, {"role": "user"}]


def _mutations(record: dict[str, Any], rng: random.Random, n: int) -> list[Any]:
    """Records with one value somewhere replaced, one key dropped, or one key added."""
    out: list[Any] = []
    paths: list[list[Any]] = []

    def walk(node: Any, path: list[Any]) -> None:
        paths.append(path)
        if isinstance(node, dict):
            for k, v in node.items():
                walk(v, [*path, k])
        elif isinstance(node, list):
            for i, v in enumerate(node):
                walk(v, [*path, i])

    walk(record, [])
    for _ in range(n):
        r = copy.deepcopy(record)
        path = rng.choice(paths[1:]) if len(paths) > 1 else []
        parent = r
        for step in path[:-1]:
            parent = parent[step]
        roll = rng.random()
        if not path:
            out.append(rng.choice(ODD))
            continue
        if roll < 0.6:
            parent[path[-1]] = rng.choice(ODD)
        elif roll < 0.8 and isinstance(parent, dict):
            del parent[path[-1]]
        elif isinstance(parent, dict):
            parent[rng.choice(["zz", "role", "content", "name", "type", "scores"])] = rng.choice(ODD)
        else:
            parent.append(rng.choice(ODD))
        out.append(r)
    return out


class SchemaCheckTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        schema = json.loads(parts.SCHEMA.read_text())
        cls.slow = Draft202012Validator(schema).is_valid
        cls.fast = staticmethod(schema_check.compile_schema(schema))

    def _agree(self, records: list[Any]) -> int:
        invalid = 0
        for r in records:
            want = self.slow(r)
            self.assertEqual(self.fast(r), want, json.dumps(r)[:400])
            invalid += not want
        return invalid

    def test_agrees_on_realistic_records_and_their_mutations(self) -> None:
        with gzip.open(FIXTURES / "py_realistic.json.gz", "rt") as fh:
            realistic = json.load(fh)
        records = realistic if isinstance(realistic, list) else realistic["records"]
        rng = random.Random(11)
        records = [*records, *_random_records(rng, 300, 100)]
        self.assertEqual(self._agree(records), 0, "the fixtures are valid records")
        broken = [m for r in records[:400] for m in _mutations(r, rng, 12)]
        invalid = self._agree(broken)
        self.assertGreater(invalid, len(broken) // 10, "the mutations break records")

    def test_json_type_rules(self) -> None:
        check = schema_check.compile_schema(
            {"type": "object", "properties": {"n": {"type": "integer"}, "x": {"type": "number"}, "e": {"enum": [1, "a", None]}}}
        )
        self.assertTrue(check({"n": 2, "x": 2.5, "e": 1.0}))
        self.assertTrue(check({"n": 2.0}))
        self.assertFalse(check({"n": True}))
        self.assertFalse(check({"x": False}))
        self.assertFalse(check({"e": True}))
        self.assertFalse(check({"n": 2.5}))

    def test_refuses_keywords_it_does_not_implement(self) -> None:
        with self.assertRaises(schema_check.UnsupportedSchema):
            schema_check.compile_schema({"type": "object", "properties": {"a": {"pattern": "^x"}}})
        with self.assertRaises(schema_check.UnsupportedSchema):
            schema_check.compile_schema({"$ref": "https://example.com/other"})

    def test_record_error_still_explains(self) -> None:
        self.assertIsNone(parts.record_error({"messages": [{"role": "user", "content": "hi"}]}))
        error = parts.record_error({"messages": [{"role": 3, "content": "hi"}]})
        self.assertIsNotNone(error)
        self.assertIn("messages/0", error or "")


if __name__ == "__main__":
    unittest.main()
