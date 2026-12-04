"""Release compatibility checks; detector fixtures are not accuracy evidence."""
import os
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch
from fastapi.testclient import TestClient
from healthpal_ai.model_bundle import checkpoint_path
from healthpal_ai.releases import load_release, load_checkpoint_modules, verify_loader_artifacts
from tests.test_service import candidate, fixture, image_bytes


class ReleaseTests(unittest.TestCase):
    def test_default_is_preserved_main10(self):
        with patch.dict(os.environ):
            os.environ.pop("HEALTHPAL_RELEASE", None)
            profile, manifest, config = load_release()
        self.assertEqual(profile, "main10")
        self.assertEqual(manifest["native_output_count"], 92)
        self.assertEqual(config["target_class_ids"], list(range(80, 90)))
        self.assertEqual(manifest["sha256"], "c282c0654c589feb5fec8c6247e99a0ef92f0eefeabf08c5ce825ff7cfd08579")

    def test_preview_identity_and_loader_are_frozen(self):
        profile, manifest, config = load_release("protected95-preview")
        verify_loader_artifacts(manifest)
        self.assertEqual(manifest["native_output_count"], 95)
        self.assertEqual(manifest["names"][92:], ["Macarons", "Edamame", "Churros"])
        self.assertEqual(config["target_class_ids"], list(range(80, 90)) + [92, 93, 94])
        self.assertEqual(config["validation_status"], "uncalibrated_preview")
        self.assertFalse(config["expanded_catalogue_P1_P2_validated"])

    def test_main15_preview_uses_repaired_corn_and_all_five_additions(self):
        profile, manifest, config = load_release("main15-preview")
        verify_loader_artifacts(manifest)
        self.assertEqual(profile, "main15-preview")
        self.assertEqual(manifest["native_output_count"], 95)
        self.assertEqual(config["target_class_ids"], list(range(80, 95)))
        self.assertEqual(config["target_labels"][-5:], [
            "Fried_rice", "Ramen", "Corn_on_the_cob", "Edamame", "Churros",
        ])
        self.assertEqual(config["validation_status"], "uncalibrated_preview")
        self.assertFalse(config["expanded_catalogue_P1_P2_validated"])

    def test_main15_compare_accepts_each_added_id_and_marks_it_preview(self):
        with patch.dict(os.environ, {"HEALTHPAL_RELEASE": "main15-preview"}):
            for cid, label in enumerate(["Fried_rice", "Ramen", "Corn_on_the_cob", "Edamame", "Churros"], 90):
                with self.subTest(class_id=cid):
                    _, _, app = fixture([candidate(cid), candidate(cid)])
                    with TestClient(app) as client:
                        response = client.post("/v1/compare", files={"file": ("food.png", image_bytes(), "image/png")})
                    self.assertEqual(response.status_code, 200)
                    body = response.json()
                    self.assertEqual(body["release_profile"], "main15-preview")
                    self.assertEqual(body["policy_validation_status"], "uncalibrated_preview")
                    self.assertEqual(body["catalogue_version"], "main15-preview-v1")
                    self.assertEqual(len(body["results"]), 3)
                    for outcome in body["results"]:
                        self.assertEqual(outcome["suggestion"]["class_id"], cid)
                        self.assertEqual(outcome["suggestion"]["label"], label)

    def test_bundle_rejects_wrong_artifact_and_unsupported_release(self):
        with TemporaryDirectory() as temp:
            invalid = Path(temp) / "checkpoint.pt"
            invalid.write_bytes(b"not the released bundle")
            _, main10, _ = load_release("main10")
            with self.assertRaisesRegex(RuntimeError, "bundle missing or checksum mismatch"):
                with checkpoint_path(main10, invalid):
                    self.fail("An invalid artifact must not be opened")
            _, old_preview, _ = load_release("protected95-preview")
            with self.assertRaisesRegex(RuntimeError, "release is unavailable"):
                with checkpoint_path(old_preview, invalid):
                    self.fail("The older preview must not select a different checkpoint")

    def test_unknown_profile_and_changed_loader_fail_closed(self):
        with self.assertRaisesRegex(RuntimeError, "Unknown HEALTHPAL_RELEASE"):
            load_release("latest")
        _, manifest, _ = load_release("protected95-preview")
        changed = {**manifest, "loader_modules": [{**manifest["loader_modules"][0], "sha256": "0" * 64}]}
        with self.assertRaisesRegex(RuntimeError, "loader missing or checksum mismatch"):
            verify_loader_artifacts(changed)
        with patch("healthpal_ai.releases.importlib.util.find_spec", return_value=SimpleNamespace(origin="untrusted.py")):
            with self.assertRaisesRegex(RuntimeError, "shadowed"):
                load_checkpoint_modules(manifest)

    def test_new_ids_work_for_all_three_policies_and_are_marked_preview(self):
        with patch.dict(os.environ, {"HEALTHPAL_RELEASE": "protected95-preview"}):
            for cid, name in [(92, "Macarons"), (93, "Edamame"), (94, "Churros")]:
                for policy in ["P0", "P1", "P2"]:
                    with self.subTest(class_id=cid, policy=policy):
                        _, detector, app = fixture([candidate(cid), candidate(cid)])
                        with TestClient(app) as client:
                            response = client.post("/v1/recognize", data={"policy": policy},
                                                   files={"file": ("food.png", image_bytes(), "image/png")})
                            ready = client.get("/health/ready").json()
                        self.assertEqual(response.status_code, 200)
                        body = response.json()
                        self.assertEqual(body["suggestion"]["class_id"], cid)
                        self.assertEqual(body["suggestion"]["label"], name)
                        self.assertEqual(body["release_profile"], "protected95-preview")
                        self.assertEqual(body["policy_validation_status"], "uncalibrated_preview")
                        self.assertEqual(body["catalogue_version"], "main13-preview-v1")
                        self.assertTrue(body["user_confirmation_required"])
                        self.assertEqual(detector.calls, 2 if policy == "P2" else 1)
                        self.assertEqual(ready["native_output_count"], 95)

    def test_preview_compare_keeps_the_structured_contract(self):
        with patch.dict(os.environ, {"HEALTHPAL_RELEASE": "protected95-preview"}):
            _, _, app = fixture([candidate(94), candidate(94)])
            with TestClient(app) as client:
                body = client.post("/v1/compare", files={"file": ("food.png", image_bytes(), "image/png")}).json()
        self.assertEqual([r["policy"] for r in body["results"]], ["P0", "P1", "P2"])
        self.assertTrue(all(r["suggestion"]["class_id"] == 94 for r in body["results"]))

    def test_out_of_manifest_class_is_an_error_not_a_food_suggestion(self):
        with patch.dict(os.environ, {"HEALTHPAL_RELEASE": "protected95-preview"}):
            _, _, app = fixture([candidate(95)])
            with TestClient(app) as client, self.assertLogs("healthpal_ai", level="ERROR"):
                response = client.post("/v1/recognize", files={"file": ("food.png", image_bytes(), "image/png")})
        self.assertEqual(response.status_code, 500)
        self.assertEqual(response.json()["error"]["code"], "internal_error")


if __name__ == "__main__":
    unittest.main()
