import os
import unittest
from concurrent.futures import ThreadPoolExecutor
from threading import Event
from unittest.mock import patch

from fastapi.testclient import TestClient

from healthpal_ai.app import create_app
from healthpal_ai.service import RecognitionService


PATH = "/internal/v1/recognition-profile"
TOKEN = "fixture-service-token-1234567890"
AUTH = {"Authorization": f"Bearer {TOKEN}"}
PREVIEW = {"release_profile": "main15-preview"}


def service(release_profile="main10"):
    return RecognitionService(lambda *_: object(), release_profile=release_profile)


@patch.dict(os.environ, {"HEALTHPAL_AI_ADMIN_TOKEN": TOKEN})
class AdminProfilesTests(unittest.TestCase):
    def test_only_the_service_credential_can_switch(self):
        app = create_app(service, release_factory=service)
        with TestClient(app) as client:
            self.assertEqual(client.get(PATH).status_code, 401)
            self.assertEqual(client.put(PATH, json=PREVIEW).status_code, 401)
            self.assertEqual(client.put(PATH, headers={"Authorization": "Bearer invalid"}, json=PREVIEW).status_code, 401)
            with patch.dict(os.environ, {"HEALTHPAL_AI_ADMIN_TOKEN": ""}):
                self.assertEqual(client.get(PATH, headers=AUTH).status_code, 503)
            self.assertEqual(client.get("/health/ready").json()["release_profile"], "main10")

    def test_backend_switches_both_ways(self):
        app = create_app(service, release_factory=service)
        with TestClient(app) as client:
            response = client.put(PATH, headers=AUTH, json=PREVIEW)
            self.assertEqual(response.status_code, 200)
            self.assertEqual(len(response.json()["target_labels"]), 15)
            self.assertEqual(client.get("/health/ready").json()["release_profile"], "main15-preview")
            self.assertEqual(client.get(PATH, headers=AUTH).json()["release_profile"], "main15-preview")
            response = client.put(PATH, headers=AUTH, json={"release_profile": "main10"})
            self.assertEqual(len(response.json()["target_labels"]), 10)
            self.assertEqual(client.get("/health/ready").json()["release_profile"], "main10")

    def test_failed_load_keeps_active_model_and_invalid_profile_is_rejected(self):
        def broken(*, release_profile):
            raise RuntimeError("fixture model cannot load")

        app = create_app(service, release_factory=broken)
        with TestClient(app) as client:
            bad = client.put(PATH, headers=AUTH, json={"release_profile": "protected95-preview"})
            self.assertEqual(bad.status_code, 422)
            with self.assertLogs("healthpal_ai", level="ERROR"):
                failed = client.put(PATH, headers=AUTH, json=PREVIEW)
            self.assertEqual(failed.status_code, 503)
            self.assertEqual(failed.json()["error"]["code"], "model_switch_failed")
            self.assertEqual(client.get("/health/ready").json()["release_profile"], "main10")

    def test_loading_leaves_the_previous_mode_active_and_rejects_overlapping_switches(self):
        started, finish = Event(), Event()

        def loading(*, release_profile):
            started.set()
            if not finish.wait(5):
                raise RuntimeError("fixture was not released")
            return service(release_profile)

        with TestClient(create_app(service, release_factory=loading)) as client, ThreadPoolExecutor() as pool:
            pending = pool.submit(client.put, PATH, headers=AUTH, json=PREVIEW)
            try:
                self.assertTrue(started.wait(5))
                self.assertEqual(client.get(PATH, headers=AUTH).json()["release_profile"], "main10")
                self.assertEqual(client.put(PATH, headers=AUTH, json=PREVIEW).status_code, 409)
            finally:
                finish.set()
            self.assertEqual(pending.result(5).json()["release_profile"], "main15-preview")
