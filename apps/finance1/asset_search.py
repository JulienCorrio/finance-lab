"""Resolve the asset entered in the portal or in the advanced analysis."""
from __future__ import annotations

import re
import unicodedata
from dataclasses import dataclass
from difflib import SequenceMatcher

import yfinance as yf

from zen_europe.universe import BENCHMARKS, EUROPEAN_CORE_UNIVERSE, TICKER_ALIAS_MAP

MAX_ASSET_QUERY = 120
_SYMBOL = re.compile(r"[A-Z0-9^][A-Z0-9.^=_/-]{0,24}", re.ASCII)
_ISIN = re.compile(r"[A-Z]{2}[A-Z0-9]{9}[0-9]", re.ASCII)
_QUALIFIED_SYMBOL = re.compile(
    r"(?:\^[A-Z0-9.]+|[A-Z0-9][A-Z0-9._-]*\.[A-Z0-9]{1,5}|[A-Z0-9][A-Z0-9.-]*=[A-Z]|"
    r"[A-Z0-9]{1,8}-(?:[A-Z]|USD|EUR|GBP|JPY|CAD|CHF|AUD|USDT|USDC))",
    re.ASCII,
)
_LEGAL_SUFFIX = re.compile(r"\s+(?:S\.?A\.?|SE|AG|N\.?V\.?|PLC|A/S|S\.?P\.?A\.?)$", re.IGNORECASE)


@dataclass(frozen=True)
class AssetChoice:
    symbol: str
    name: str
    exchange: str = ""

    @property
    def label(self) -> str:
        venue = f" · {self.exchange}" if self.exchange else ""
        return f"{self.name} ({self.symbol}){venue}"


@dataclass(frozen=True)
class AssetSearchResult:
    matches: tuple[AssetChoice, ...] = ()
    automatic: bool = False
    provider_unavailable: bool = False


def is_market_symbol(value: str) -> bool:
    return bool(_SYMBOL.fullmatch(value.upper())) and not _ISIN.fullmatch(value.upper())


def _name_key(value: str) -> str:
    normalized = unicodedata.normalize("NFKD", value.casefold())
    return "".join(character for character in normalized if character.isalnum())


def _words(value: str) -> list[str]:
    normalized = unicodedata.normalize("NFKD", value.casefold())
    return re.findall(r"[a-z0-9]+", "".join(c for c in normalized if not unicodedata.combining(c)))


def _relevant_name(query: str, key: str, name: str) -> bool:
    name_key = _name_key(name)
    if name_key.startswith(key) or (len(key) >= 4 and key in name_key):
        return True
    terms = _words(query)
    if len(terms) > 1:
        words = _words(name)
        if all(any(word.startswith(term) for word in words) for term in terms):
            return True
    return len(key) >= 5 and SequenceMatcher(None, key, name_key).ratio() >= .85


def _local_entries() -> dict[AssetChoice, set[str]]:
    entries = {
        AssetChoice(stock.symbol, stock.name, stock.exchange): {
            stock.symbol, stock.name, _LEGAL_SUFFIX.sub("", stock.name), stock.isin, stock.symbol.split(".")[0],
        }
        for stock in EUROPEAN_CORE_UNIVERSE
    }
    entries.update({AssetChoice(index.symbol, index.name): {index.symbol, index.name} for index in BENCHMARKS.values()})
    for asset, names in entries.items():
        names.update(alias for alias, symbol in TICKER_ALIAS_MAP.items() if symbol == asset.symbol)
    return {asset: {_name_key(name) for name in names if name} for asset, names in entries.items()}


def search_assets(query: str) -> AssetSearchResult:
    query = query.strip()
    key = _name_key(query)
    if not key or len(query) > MAX_ASSET_QUERY:
        return AssetSearchResult()

    symbol = query.upper()
    entries = _local_entries()
    exact = tuple(asset for asset, names in entries.items() if key in names)
    bare_symbol = re.fullmatch(r"[A-Z0-9]{1,6}", symbol)
    could_be_other_listing = query == symbol and any(
        asset.symbol.startswith(f"{symbol}.") for asset in exact
    )
    if exact and not could_be_other_listing:
        return AssetSearchResult(exact, automatic=len(exact) == 1)

    # A qualified ticker identifies the listing directly, including offline.
    if is_market_symbol(query) and _QUALIFIED_SYMBOL.fullmatch(symbol):
        return AssetSearchResult((AssetChoice(symbol, symbol),), automatic=True)

    prefixes = tuple(asset for asset, names in entries.items() if len(key) >= 2 and any(
        name.startswith(key) for name in names
    ))
    if prefixes and not bare_symbol:
        return AssetSearchResult(prefixes[:8])

    try:
        quotes = yf.Search(
            query, max_results=12, news_count=0, lists_count=0,
            include_cb=False, recommended=0, enable_fuzzy_query=True, timeout=5,
        ).quotes
        provider_unavailable = False
    except Exception:
        quotes = []
        provider_unavailable = True

    results: dict[str, AssetChoice] = {}
    equities = set()
    for quote in quotes:
        candidate = str(quote.get("symbol") or "").upper()
        if not is_market_symbol(candidate):
            continue
        name = str(quote.get("longname") or quote.get("shortname") or candidate)
        venue = str(quote.get("exchDisp") or quote.get("exchange") or "")
        if candidate != symbol and not (
            candidate.replace(".", "").startswith(symbol) or _relevant_name(query, key, name)
        ):
            continue
        results.setdefault(candidate, AssetChoice(candidate, name, venue))
        if quote.get("quoteType") == "EQUITY":
            equities.add(candidate)
    if exact:
        matches = (*exact, results[symbol]) if symbol in results else exact
        return AssetSearchResult(matches, automatic=len(matches) == 1, provider_unavailable=provider_unavailable)
    if symbol in results:
        return AssetSearchResult((results[symbol],), automatic=True)
    if results:
        relevant = tuple(asset for ticker, asset in results.items() if not equities or ticker in equities)[:8]
        return AssetSearchResult(relevant, automatic=len(relevant) == 1)
    if prefixes:
        return AssetSearchResult(prefixes[:8], provider_unavailable=provider_unavailable)

    if provider_unavailable and query == symbol and is_market_symbol(query) and len(query) <= 6:
        return AssetSearchResult((AssetChoice(symbol, symbol),), automatic=True, provider_unavailable=True)
    if len(key) >= 4:
        ranked = sorted(
            ((max(SequenceMatcher(None, key, name).ratio() for name in names), asset) for asset, names in entries.items()),
            key=lambda match: match[0], reverse=True,
        )
        matches = tuple(asset for similarity, asset in ranked[:5] if similarity >= .78)
        return AssetSearchResult(matches, provider_unavailable=provider_unavailable)
    return AssetSearchResult(provider_unavailable=provider_unavailable)
