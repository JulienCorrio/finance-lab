from __future__ import annotations

import sys
import tempfile
import unittest
from pathlib import Path

import duckdb

from zen_integration import (
    ZEN_QUERY_TYPES,
    ZenIntegrationError,
    connect_zen_repository,
    query_zen_archive,
)


class ZenIntegrationTests(unittest.TestCase):
    def setUp(self) -> None:
        self.temporary_directory = tempfile.TemporaryDirectory(prefix="zen-connector-test-")
        self.root = Path(self.temporary_directory.name)
        (self.root / "zen").mkdir()
        (self.root / "data").mkdir()
        (self.root / "zen" / "__init__.py").write_text("", encoding="utf-8")
        (self.root / "zen" / "research_api.py").write_text(
            "from pathlib import Path\n"
            "DB = None\n"
            "def price_history(symbol, start=None, end=None):\n"
            "    return {'method': 'price_history', 'symbol': symbol, 'rows': [{'date': '2026-10-20', 'close': 123.4}], 'cwd': str(Path.cwd())}\n"
            "def __getattr__(name):\n"
            "    return lambda *args, **kwargs: {'method': name, 'args': args, 'kwargs': kwargs}\n",
            encoding="utf-8",
        )
        database = self.root / "data" / "zen.duckdb"
        connection = duckdb.connect(str(database))
        connection.execute(
            "CREATE TABLE prices(date DATE, symbol VARCHAR, open DOUBLE, high DOUBLE, "
            "low DOUBLE, close DOUBLE, volume BIGINT)"
        )
        connection.execute(
            "INSERT INTO prices VALUES ('2026-10-20', 'RELIANCE', 120, 125, 119, 123.4, 1000)"
        )
        connection.close()

    def tearDown(self) -> None:
        for module_name in tuple(sys.modules):
            if module_name == "zen" or module_name.startswith("zen."):
                del sys.modules[module_name]
        root_text = str(self.root)
        if root_text in sys.path:
            sys.path.remove(root_text)
        self.temporary_directory.cleanup()

    def test_connects_read_only_and_queries_the_local_api(self) -> None:
        archive = connect_zen_repository(self.root)
        result = query_zen_archive(
            archive,
            "Cours quotidiens",
            symbol="reliance",
            start="2026-10-01",
            end="2026-10-21",
        )
        self.assertEqual(archive.coverage["séances"], 1)
        self.assertEqual(archive.coverage["sociétés"], 1)
        self.assertEqual(result["symbol"], "RELIANCE")
        self.assertEqual(result["rows"][0]["close"], 123.4)
        self.assertEqual(result["cwd"], str(self.root.resolve()))

    def test_every_visible_query_routes_to_the_expected_zen_api(self) -> None:
        archive = connect_zen_repository(self.root)
        expected_methods = (
            "fundamentals",
            "quarterly_results",
            "balance_sheet",
            "cash_flow",
            "bank_results",
            "price_history",
            "filings",
            "shareholding",
            "corporate_actions",
            "pe_history",
            "upcoming_results",
            "market_on",
        )
        self.assertEqual(len(ZEN_QUERY_TYPES), len(expected_methods))
        for query_type, expected_method in zip(ZEN_QUERY_TYPES, expected_methods):
            result = query_zen_archive(
                archive,
                query_type,
                symbol="" if query_type == "Marché à une date" else "RELIANCE",
                as_of="2026-10-20",
                start="2026-10-01",
                end="2026-10-21",
            )
            self.assertEqual(result["method"], expected_method, query_type)

    def test_missing_database_has_a_rebuild_instruction(self) -> None:
        (self.root / "data" / "zen.duckdb").unlink()
        with self.assertRaisesRegex(ZenIntegrationError, "rebuild_db"):
            connect_zen_repository(self.root)


if __name__ == "__main__":
    unittest.main()
