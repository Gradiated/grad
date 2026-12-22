"""Contracts: the shared fingerprint and JSON Schema fixtures every SDK checks (tests/fixtures/contracts)."""

from __future__ import annotations

import json
import unittest
from pathlib import Path

import _fakes  # noqa: F401  (puts the SDK on sys.path)

from grad.contracts import canonical_json, contract_from_version, fingerprint
from grad.schemas import DecisionSchemaError, decision_questions, local_fingerprint

FIXTURES = Path(__file__).resolve().parents[3] / "tests" / "fixtures" / "contracts"


class FingerprintFixtureTests(unittest.TestCase):
    def test_fingerprints(self) -> None:
        for case in json.loads((FIXTURES / "fingerprints.json").read_text())["cases"]:
            with self.subTest(kind=case["kind"]):
                self.assertEqual(canonical_json(case["structure"]), case["canonical"])
                self.assertEqual(fingerprint(case["kind"], case["structure"]), case["fingerprint"])

    def test_missing_encoder_metadata_preserves_keys(self) -> None:
        expected = {"base_model": None, "dimensions": None, "max_seq_length": None, "normalize": False, "pooling": None}
        version = {"adapter": {"format": "encoder_safetensors", "normalize": False}}
        encoder = contract_from_version(model="e", org="acme", version=version)
        self.assertEqual(encoder.to_json()["embedding"], expected)
        self.assertEqual(encoder.fingerprint, fingerprint("embedding", expected))

    def test_derived_contracts_match_the_fixture(self) -> None:
        cases = json.loads((FIXTURES / "fingerprints.json").read_text())["cases"]
        case = next(c for c in cases if c["kind"] == "embedding")
        adapter = dict(case["structure"], format="encoder_safetensors")
        version = {"id": "v", "name": "v1", "base_model_id": adapter.pop("base_model"), "adapter": adapter}
        for source in (version, {"contract": {"kind": "embedding", "embedding": case["structure"]}}):
            encoder = contract_from_version(model="e", org="acme", version=source)
            self.assertEqual((encoder.kind, encoder.input), ("embedding", "text"))
            self.assertEqual(encoder.to_json()["embedding"], case["structure"])
            self.assertEqual(encoder.fingerprint, case["fingerprint"])
        decision = contract_from_version(
            model="t",
            org="acme",
            version={"id": "v", "name": "v1", "adapter": {"format": "decision_bundle", "questions": {k: {**v} for k, v in cases[0]["structure"].items()}}},
        )
        self.assertEqual(decision.fingerprint, cases[0]["fingerprint"])
        router = contract_from_version(
            model="r",
            org="acme",
            version={"id": "v", "name": "v1", "adapter": {"format": "router_bundle", "candidates": ["openai/gpt-5.5", "anthropic/claude-sonnet-5-5", "openai/gpt-5-mini"], "fallback_model": "openai/gpt-5.5"}},
        )
        self.assertEqual(router.fingerprint, cases[2]["fingerprint"])
        chat = contract_from_version(model="c", org="acme", version={"id": "v", "name": "v1", "base_model_id": "qwen/qwen3-8b", "adapter": {"format": "peft_lora"}})
        self.assertEqual(chat.fingerprint, cases[3]["fingerprint"])
        self.assertEqual(chat.to_json()["chat"], {"base_model": "qwen/qwen3-8b"})
        self.assertEqual(router.to_json()["router"]["fallback"], "openai/gpt-5.5")
        # A server-sent contract is parsed, its fingerprint recomputed.
        sent = contract_from_version(model="r", org="acme", version={"id": "v", "name": "v1", "contract": {**router.to_json(), "fingerprint": "x"}})
        self.assertEqual(sent.fingerprint, router.fingerprint)
        sent = contract_from_version(model="t", org="acme", version={"id": "v", "name": "v1", "contract": decision.to_json()})
        self.assertEqual(sent.fingerprint, decision.fingerprint)
        sent = contract_from_version(model="c", org="acme", version={"id": "v", "name": "v1", "contract": chat.to_json()})
        self.assertEqual(sent.base_model, "qwen/qwen3-8b")


class SchemaFixtureTests(unittest.TestCase):
    def test_json_schemas_convert_as_every_sdk_does(self) -> None:
        for case in json.loads((FIXTURES / "schemas.json").read_text())["cases"]:
            with self.subTest(case=case["name"]):
                if "error_field" in case:
                    with self.assertRaises(DecisionSchemaError) as caught:
                        decision_questions(case["json_schema"])
                    self.assertEqual(caught.exception.field, case["error_field"])
                    continue
                questions = decision_questions(case["json_schema"])
                got = [
                    {"name": q.name, "kind": q.kind, "type": q.type, "options": list(q.options), "instructions": q.instructions, "criteria": q.criteria, "values": list(q.values)}
                    for q in questions
                ]
                self.assertEqual(got, case["questions"])
                self.assertEqual(local_fingerprint(questions), case["fingerprint"])

    def test_a_schema_must_be_an_object(self) -> None:
        with self.assertRaises(DecisionSchemaError):
            decision_questions({"type": "array"})
        with self.assertRaises(TypeError):
            decision_questions(3)


if __name__ == "__main__":
    unittest.main()
