import unittest
from pathlib import Path

import cv2
import numpy as np
from fastapi import HTTPException
from fastapi.testclient import TestClient

import static_detection.backend.app as app_module


class StaticDetectionApiTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.client = TestClient(app_module.app)

    def test_root_and_health(self):
        root_res = self.client.get("/")
        self.assertEqual(root_res.status_code, 200)

        health_res = self.client.get("/api/health")
        self.assertEqual(health_res.status_code, 200)
        body = health_res.json()
        self.assertEqual(body["status"], "ok")
        self.assertEqual(body["model_exists"], app_module.MODEL_PATH.exists())

    def test_validate_confidence_bounds(self):
        app_module.validate_confidence(0.01)
        app_module.validate_confidence(0.99)
        for bad in (0.0, 0.005, 1.0, 1.5):
            with self.assertRaises(HTTPException) as ctx:
                app_module.validate_confidence(bad)
            self.assertEqual(ctx.exception.status_code, 400)

    def test_image_upload_validation(self):
        res_type = self.client.post(
            "/api/detect/image",
            files={"file": ("notes.txt", b"hello", "text/plain")},
            data={"confidence": "0.5"},
        )
        self.assertEqual(res_type.status_code, 415)

        res_conf = self.client.post(
            "/api/detect/image",
            files={"file": ("sample.jpg", b"not-an-image", "image/jpeg")},
            data={"confidence": "1.5"},
        )
        self.assertEqual(res_conf.status_code, 400)

        res_corrupt = self.client.post(
            "/api/detect/image",
            files={"file": ("corrupt.jpg", b"not-an-image", "image/jpeg")},
            data={"confidence": "0.5"},
        )
        self.assertEqual(res_corrupt.status_code, 400)

    def test_video_upload_validation(self):
        res_type = self.client.post(
            "/api/detect/video",
            files={"file": ("notes.txt", b"hello", "text/plain")},
            data={"confidence": "0.5"},
        )
        self.assertEqual(res_type.status_code, 415)

        res_conf = self.client.post(
            "/api/detect/video",
            files={"file": ("clip.mp4", b"not-a-video", "video/mp4")},
            data={"confidence": "0.0"},
        )
        self.assertEqual(res_conf.status_code, 400)

    def test_image_inference_when_model_present(self):
        if not app_module.MODEL_PATH.exists():
            self.skipTest(f"Checkpoint not present at {app_module.MODEL_PATH}")

        blank = np.zeros((128, 128, 3), dtype=np.uint8)
        ok, encoded = cv2.imencode(".png", blank)
        self.assertTrue(ok)

        created_file = None
        try:
            res = self.client.post(
                "/api/detect/image",
                files={"file": ("blank.png", encoded.tobytes(), "image/png")},
                data={
                    "confidence": "0.5",
                    "show_boxes": "true",
                    "show_masks": "true",
                    "show_confidence": "false",
                    "show_ids": "true",
                },
            )
            self.assertEqual(res.status_code, 200, res.text)
            payload = res.json()
            self.assertEqual(payload["media_type"], "image")
            self.assertIsInstance(payload["crack_count"], int)
            self.assertTrue(payload["result_url"].startswith("/results/"))

            created_file = app_module.RESULTS_DIR / Path(payload["result_url"]).name
            self.assertTrue(created_file.exists())

            fetched = self.client.get(payload["result_url"])
            self.assertEqual(fetched.status_code, 200)
        finally:
            if created_file is not None:
                created_file.unlink(missing_ok=True)


if __name__ == "__main__":
    unittest.main()
