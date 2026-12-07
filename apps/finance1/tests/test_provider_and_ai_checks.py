from __future__ import annotations

import unittest
import json
from unittest.mock import patch

from ollama_local import generate_local_memo, unverified_numeric_claims
from provider_key_check import _classify, _request_spec


class FakeResponse:
    def __init__(self, status_code: int, payload: object) -> None:
        self.status_code = status_code
        self.payload = payload
        self.text = str(payload)


class ProviderAndAIcheckTests(unittest.TestCase):
    def test_alpha_vantage_invalid_key_information_is_not_a_quota(self) -> None:
        result = _classify(
            "Alpha Vantage",
            FakeResponse(200, {"Information": "The parameter apikey is invalid or missing."}),
            {"Information": "The parameter apikey is invalid or missing."},
        )
        self.assertEqual(result["status"], "invalid")

    def test_ambiguous_alpha_vantage_information_is_not_called_valid(self) -> None:
        result = _classify(
            "Alpha Vantage",
            FakeResponse(200, {"Information": "This API call is not available."}),
            {"Information": "This API call is not available."},
        )
        self.assertEqual(result["status"], "unknown")

    def test_header_authentication_is_used_where_supported(self) -> None:
        fmp = _request_spec("Financial Modeling Prep", "secret-value")
        twelve = _request_spec("Twelve Data", "secret-value")
        self.assertNotIn("apikey", fmp[1])
        self.assertEqual(fmp[2]["apikey"], "secret-value")
        self.assertNotIn("apikey", twelve[1])
        self.assertEqual(twelve[2]["Authorization"], "apikey secret-value")

    def test_numeric_claim_guard_flags_numbers_absent_from_context(self) -> None:
        report = {"résumé": "La marge observée atteint 5.5 %. Le potentiel est de 20 %."}
        context = {"marge": 0.055}
        flagged = unverified_numeric_claims(report, context)
        self.assertEqual(len(flagged), 1)
        self.assertIn("20 %", flagged[0])

    def test_model_tag_without_latest_suffix_is_resolved(self) -> None:
        models = [{"name": "llama3:latest"}]
        report = {
            "orientation": "lecture équilibrée",
            "résumé": "Synthèse.",
            "scénario_haussier": "—",
            "scénario_central": "—",
            "scénario_baissier": "—",
            "arguments_favorables": [],
            "risques": [],
            "données_manquantes": [],
            "points_à_vérifier": [],
            "mémo": "Note.",
        }
        response = type("Response", (), {
            "status_code": 200,
            "raise_for_status": lambda self: None,
            "json": lambda self: {"message": {"content": json.dumps(report, ensure_ascii=False)}},
        })()
        with patch("ollama_local.list_local_models", return_value=models), patch(
            "ollama_local.requests.post", return_value=response
        ) as post:
            result = generate_local_memo("http://127.0.0.1:11434", "llama3", {}, timeout=30)
        self.assertEqual(post.call_args.kwargs["json"]["model"], "llama3:latest")
        self.assertEqual(result["chiffres_non_verifies"], [])


if __name__ == "__main__":
    unittest.main()
