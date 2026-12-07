"""Small, non-destructive authentication checks for configured data providers."""
from __future__ import annotations

from datetime import date, timedelta
from typing import Any

import requests


def _request_spec(provider: str, key: str) -> tuple[str, dict[str, Any], dict[str, str]]:
    recent = (date.today() - timedelta(days=7)).isoformat()
    if provider == "Alpha Vantage":
        return "https://www.alphavantage.co/query", {
            "function": "GLOBAL_QUOTE", "symbol": "IBM", "apikey": key,
        }, {}
    if provider == "Financial Modeling Prep":
        return "https://financialmodelingprep.com/stable/historical-price-eod/full", {
            "symbol": "AAPL", "from": recent,
        }, {"apikey": key}
    if provider == "Twelve Data":
        return "https://api.twelvedata.com/quote", {"symbol": "AAPL"}, {"Authorization": f"apikey {key}"}
    if provider == "Finnhub":
        return "https://finnhub.io/api/v1/stock/profile2", {"symbol": "AAPL", "token": key}, {}
    if provider == "Polygon.io":
        return "https://api.polygon.io/v3/reference/tickers/AAPL", {"apiKey": key}, {}
    if provider == "Marketstack":
        return "https://api.marketstack.com/v1/eod", {
            "symbols": "AAPL", "limit": 1, "access_key": key,
        }, {}
    if provider == "Tiingo":
        return "https://api.tiingo.com/api/test", {}, {"Authorization": f"Token {key}"}
    if provider == "EODHD":
        return "https://eodhd.com/api/eod/AAPL.US", {
            "api_token": key, "fmt": "json", "from": recent,
        }, {}
    raise ValueError("Ce fournisseur n'a pas de test de clé configuré.")


def _flatten_strings(value: Any) -> str:
    if isinstance(value, dict):
        return " ".join(_flatten_strings(item) for item in value.values()).casefold()
    if isinstance(value, (list, tuple)):
        return " ".join(_flatten_strings(item) for item in value).casefold()
    return str(value).casefold()


def _classify(provider: str, response: requests.Response, payload: Any) -> dict[str, str]:
    invalid_markers = (
        "invalid api key", "invalid api token", "invalid token", "api key is invalid",
        "api_token is invalid", "apikey is invalid", "parameter apikey is invalid",
        "api key is invalid or missing", "apikey is invalid or missing",
        "authentication failed", "not a valid api key",
    )
    limited_markers = (
        "rate limit", "limit reached", "quota", "subscription", "plan does not",
        "not available on your plan", "premium endpoint", "upgrade your plan",
        "access denied for this plan", "permission denied for this plan",
    )

    if response.status_code >= 400:
        details = _flatten_strings(payload) if payload is not None else response.text[:1000].casefold()
    elif isinstance(payload, dict):
        if str(payload.get("status", "")).casefold() == "error":
            details = _flatten_strings(payload)
        else:
            error_fields = {
                key: value for key, value in payload.items()
                if str(key).casefold() in {"error", "message", "note", "information", "error message"}
                and value not in (None, "", False)
            }
            details = _flatten_strings(error_fields) if error_fields else ""
    else:
        details = ""

    marketstack_https_issue = (
        provider == "Marketstack"
        and "https" in details
        and any(marker in details for marker in (
            "not supported", "not available", "not allowed", "http only",
            "subscription", "plan", "upgrade", "access restricted",
        ))
    )
    if marketstack_https_issue:
        return {
            "status": "limited",
            "message": (
                "Le forfait gratuit Marketstack ne prend pas en charge le test via HTTPS. "
                "Cette réponse ne signifie pas que la clé est invalide ; vérifiez les restrictions de votre forfait."
            ),
        }

    if any(marker in details for marker in invalid_markers) or (
        response.status_code == 401 and "unauthorized" in details
    ):
        return {"status": "invalid", "message": "Le fournisseur a refusé la clé. Vérifiez-la puis réessayez."}

    if provider == "Alpha Vantage" and isinstance(payload, dict):
        if payload.get("Information"):
            message = _flatten_strings(payload.get("Information"))
            if any(marker in message for marker in invalid_markers):
                return {"status": "invalid", "message": "Alpha Vantage indique que la clé est invalide."}
            if any(marker in message for marker in limited_markers) or "call frequency" in message:
                return {"status": "limited", "message": "Alpha Vantage signale une limite de quota, de fréquence ou de forfait."}
            return {"status": "unknown", "message": "Alpha Vantage a renvoyé une information d'accès ambiguë ; la clé n'est pas confirmée."}
        if payload.get("Note"):
            return {"status": "limited", "message": "Alpha Vantage signale une limite de fréquence ou de quota."}
        if payload.get("Error Message"):
            return {"status": "unknown", "message": "Le point de contrôle Alpha Vantage a renvoyé une erreur ; clé non confirmée."}

    if response.status_code == 429 or any(marker in details for marker in limited_markers):
        return {"status": "limited", "message": "Réponse compatible, mais quota, forfait ou accès à ce point de contrôle limité."}
    if response.status_code in {401, 403}:
        return {"status": "unknown", "message": "Accès refusé ; le fournisseur ne permet pas de distinguer la clé d'une restriction de forfait."}
    if response.status_code >= 500:
        return {"status": "error", "message": "Le service du fournisseur est momentanément indisponible."}
    if response.status_code >= 400:
        return {"status": "unknown", "message": f"Réponse HTTP {response.status_code} ; la validité de la clé n'est pas confirmée."}

    if isinstance(payload, dict) and (
        payload.get("status") == "error" or payload.get("error")
    ):
        return {"status": "unknown", "message": "Réponse d'erreur du fournisseur ; clé non confirmée."}
    return {
        "status": "accepted",
        "message": "Réponse reçue du point de contrôle. Cela ne confirme pas l'accès aux autres produits, symboles ou quotas utilisés par l'application.",
    }


def test_provider_key(provider: str, key: str, timeout: int = 10) -> dict[str, str]:
    """Check one key using a small read-only request; never return provider payloads."""
    if not key.strip():
        return {"status": "missing", "message": "Aucune clé enregistrée pour ce fournisseur."}
    try:
        url, params, headers = _request_spec(provider, key.strip())
        response = requests.get(
            url, params=params, headers=headers, timeout=max(3, min(int(timeout), 20)),
            allow_redirects=False,
        )
        try:
            payload = response.json()
        except ValueError:
            payload = None
        return _classify(provider, response, payload)
    except requests.Timeout:
        return {"status": "error", "message": "Délai dépassé ; vérifiez la connexion puis réessayez."}
    except requests.exceptions.SSLError:
        if provider == "Marketstack":
            return {
                "status": "unknown",
                "message": (
                    "Le test Marketstack utilise HTTPS, indisponible avec certains forfaits gratuits. "
                    "Cette erreur ne prouve pas que la clé est invalide ; vérifiez les restrictions de votre forfait."
                ),
            }
        return {"status": "error", "message": "La connexion sécurisée au fournisseur a échoué."}
    except requests.RequestException:
        return {"status": "error", "message": "Impossible de joindre le fournisseur depuis cet ordinateur."}
    except Exception:
        return {"status": "error", "message": "Le test n'a pas pu être effectué."}
