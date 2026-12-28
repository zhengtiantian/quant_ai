"""The Stock Watch route: serves latest.json to this machine only (2026-12-26)."""
import json
import os
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from fastapi import FastAPI  # noqa: E402
from fastapi.testclient import TestClient  # noqa: E402

import stock_watch_api  # noqa: E402


class StockWatchApi(unittest.TestCase):
    def setUp(self):
        self.dir = tempfile.TemporaryDirectory()
        self.saved, stock_watch_api.LATEST = stock_watch_api.LATEST, Path(self.dir.name) / "latest.json"
        app = FastAPI()
        app.include_router(stock_watch_api.router)
        self.app = app

    def tearDown(self):
        stock_watch_api.LATEST = self.saved
        self.dir.cleanup()

    def get(self, host="127.0.0.1"):
        return TestClient(self.app, client=(host, 5000)).get("/api/stock-watch")

    def test_serves_the_file(self):
        stock_watch_api.LATEST.write_text(json.dumps({"targets": [{"id": "x"}]}))
        r = self.get()
        self.assertEqual((r.status_code, r.json()["targets"]), (200, [{"id": "x"}]))

    def test_missing_and_broken_files_are_errors(self):
        self.assertEqual(self.get().status_code, 404)
        stock_watch_api.LATEST.write_text("{")
        self.assertEqual(self.get().status_code, 500)

    def test_other_machines_are_refused(self):
        stock_watch_api.LATEST.write_text("{}")
        self.assertEqual(self.get("8.8.8.8").status_code, 403)
        self.assertEqual(self.get("192.168.1.9").status_code, 403)      # home network, but not signed in


if __name__ == "__main__":
    unittest.main()
