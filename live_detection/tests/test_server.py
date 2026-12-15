import json
import tempfile
import unittest
from pathlib import Path

from fastapi.testclient import TestClient

import live_detection.backend.server as server_module


class LiveDetectionApiTests(unittest.TestCase):
    def setUp(self):
        self.temp_dir = tempfile.TemporaryDirectory()
        self.orig_history_path = server_module.HISTORY_PATH
        self.orig_history = list(server_module.history)
        self.orig_settings = server_module.settings.copy()
        self.orig_data = {
            **server_module.data,
            "seen": set(server_module.data["seen"]),
        }

        server_module.HISTORY_PATH = Path(self.temp_dir.name) / "session_history.json"
        server_module.history.clear()
        server_module.settings.update({
            "confidence": 0.5,
            "show_boxes": True,
            "show_masks": True,
            "show_confidence": True,
            "show_ids": True,
        })
        server_module.data.update({
            "input": None,
            "sequence": 0,
            "jpeg": None,
            "current": 0,
            "total": 0,
            "seen": set(),
            "session": 1,
            "active": False,
            "started_at": None,
            "ended_at": None,
            "duration_minutes": None,
        })
        self.client = TestClient(server_module.app)

    def tearDown(self):
        server_module.HISTORY_PATH = self.orig_history_path
        server_module.history[:] = self.orig_history
        server_module.settings.update(self.orig_settings)
        server_module.data.update(self.orig_data)
        self.temp_dir.cleanup()

    def test_root_health_and_status(self):
        root_res = self.client.get("/")
        self.assertEqual(root_res.status_code, 200)

        health_res = self.client.get("/health")
        self.assertEqual(health_res.status_code, 200)
        self.assertEqual(health_res.json()["status"], "ok")

        status_res = self.client.get("/status")
        self.assertEqual(status_res.status_code, 200)
        self.assertEqual(status_res.headers.get("cache-control"), "no-store")
        self.assertEqual(
            set(status_res.json().keys()),
            {"current", "cumulative", "active", "started_at", "ended_at", "duration_minutes"},
        )

    def test_settings_validation_and_update(self):
        get_res = self.client.get("/settings")
        self.assertEqual(get_res.status_code, 200)
        self.assertEqual(get_res.json()["confidence"], 0.5)

        bad_conf = self.client.post(
            "/settings",
            json={
                "confidence": 1.5,
                "show_boxes": True,
                "show_masks": True,
                "show_confidence": True,
                "show_ids": True,
            },
        )
        self.assertEqual(bad_conf.status_code, 422)

        bad_bool = self.client.post(
            "/settings",
            json={
                "confidence": 0.5,
                "show_boxes": "yes",
                "show_masks": True,
                "show_confidence": True,
                "show_ids": True,
            },
        )
        self.assertEqual(bad_bool.status_code, 422)

        ok_res = self.client.post(
            "/settings",
            json={
                "confidence": 0.72,
                "show_boxes": False,
                "show_masks": True,
                "show_confidence": False,
                "show_ids": True,
            },
        )
        self.assertEqual(ok_res.status_code, 200)
        self.assertEqual(ok_res.json()["confidence"], 0.72)
        self.assertFalse(ok_res.json()["show_boxes"])

    def test_session_lifecycle_and_history_persistence(self):
        self.assertEqual(self.client.post("/reset-session").status_code, 409)
        self.assertEqual(self.client.post("/save-session").status_code, 409)

        start_res = self.client.post("/start-session")
        self.assertEqual(start_res.status_code, 200)
        self.assertTrue(start_res.json()["active"])
        self.assertEqual(self.client.post("/start-session").status_code, 409)

        reset_res = self.client.post("/reset-session")
        self.assertEqual(reset_res.status_code, 200)
        self.assertEqual(reset_res.json()["cumulative"], 0)
        self.assertEqual(self.client.get("/history").json(), [])

        self.assertEqual(self.client.post("/start-session").status_code, 200)
        with server_module.lock:
            server_module.data["seen"].update({10, 11})
            server_module.data["total"] = 2

        save_res = self.client.post("/save-session")
        self.assertEqual(save_res.status_code, 200)
        saved = save_res.json()
        self.assertEqual(saved["session_id"], 1)
        self.assertEqual(saved["total_cracks"], 2)

        persisted = json.loads(server_module.HISTORY_PATH.read_text())
        self.assertEqual(len(persisted), 1)
        self.assertEqual(self.client.get("/history").json(), persisted)


if __name__ == "__main__":
    unittest.main()
