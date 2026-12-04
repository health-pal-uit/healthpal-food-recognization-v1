# HealthPal AI service

This FastAPI service applies P0/P1/P2 to a versioned food detector. The default
`main10` profile preserves the measured 92-output release. The owner-selected
`protected95-preview` profile adds Macarons, Edamame and Churros for integration
testing. There is no training in the serving flow.

**Default decision, 27 November 2026:** keep the 92-output `main10` release until
expanded validation passes. A normal `python run.py` and the backend's existing
Compose setup continue using 92. The 95 preview requires an explicit selection;
its presence in this repository does not promote it to the default.

The source repository includes the frozen model manifest and policy configuration.
**A fresh clone needs the separate model artifact before recognition can run.**
See [installation](#install-on-another-computer) below. In the original HealthPal
workspace, the verified model is already at `models/healthpal-selected-92.pt`.

## Run the service

Open a terminal in this folder and run:

```powershell
python run.py
```

## One checkpoint file for both catalogues

Use `models/healthpal-main10-main15-v1.pt` with the bundled-model option. The
file contains the exact source checkpoint for each mode. The service verifies
the bundle and the selected checkpoint, then loads one mode at startup.

```powershell
python run.py --bundle models/healthpal-main10-main15-v1.pt --release main10
python run.py --bundle models/healthpal-main10-main15-v1.pt --release main15-preview
```

Run one command at a time on port 8001. The first command selects the measured
ten-food release. The second command selects the repaired
95-output detector and enables fried rice, ramen, corn on the cob, edamame and
churros alongside the thesis ten. The existing preview named
`protected95-preview` is available separately.

Both modes use the existing recognition and comparison routes. Check
`release_profile` and `policy_validation_status` at `/health/ready`. The
15-food mode is an **uncalibrated preview**. It uses the main10 threshold for
integration testing and requires separate validation for a release decision.
The bundle is a PyTorch archive designed for the HealthPal loader.

Verify either embedded checkpoint without running inference.

```powershell
python scripts/verify_release.py --bundle models/healthpal-main10-main15-v1.pt --release main10
python scripts/verify_release.py --bundle models/healthpal-main10-main15-v1.pt --release main15-preview
```

The artifact is separate from the source checkout. Its checksum and component
identities are in `models/dual-mode-bundle.json`. On 15 local CPU photo checks
per profile, both bundled modes exactly reproduced their source checkpoint
responses, excluding elapsed time. [Verification results](docs/dual-mode-verification.json)

## Admin model switching

The Admin Web uses the NestJS `GET` and `PUT /food-vision/admin/profile` routes.
NestJS verifies the admin session and calls `/internal/v1/recognition-profile`
with the shared `HEALTHPAL_AI_ADMIN_TOKEN`. Send `main10` or `main15-preview`
as `release_profile` in the PUT body.

Run the existing bundled-model command so both checkpoints are available.
Switching affects this worker until restart. The old model continues serving
until the replacement has been verified and warmed up. A failed load keeps
the current model active.

## Frozen 95-class integration preview

The owner selected the **protected full-data parent**, not the failed isolated
Macarons continuation. Its original 92 tensors and names match the deployed
92-class checkpoint exactly. Extra predictions can still change the highest
confidence candidate and therefore the P0/P1/P2 outcomes.

```powershell
python scripts/verify_release.py --release protected95-preview
python run.py --release protected95-preview
```

This starts the preview on the same `127.0.0.1:8001` port. Stop any previous AI
process before switching. The NestJS AI base URL needs no change. After a PC
restart, use the explicit `--release protected95-preview` command again.
These preview instructions are for the Python service on the host. The current
shared Compose image and model mount remain configured for the 92-class release.

| Item | Preview |
|---|---|
| Weights | `models/healthpal-protected-95-preview-v1.pt` |
| Identity and checksum | `models/protected95-manifest.json` |
| Custom loader | `healthpal_protected_head.py`, checksum-verified before loading |
| Serving catalogue | The ten Vietnamese target foods plus Macarons, Edamame and Churros |
| P1/P2 threshold | 0.36970099806785583, copied from main10 for integration only |
| Validation status | `uncalibrated_preview` — no 13-food P1/P2 quality claim |

All 95 detector outputs compete before the 13-food catalogue gate. `/health/ready`
identifies the active release; recognition responses include `release_profile`
and `policy_validation_status`. Confirmation/correction before saving remains
required. The copied threshold needs separate expanded-catalogue validation.
The earlier main10 accuracy, k6 and endurance results describe their original
92-class release; they are not measurements of this preview.

On a fresh clone, download the parent artifact linked in the preview manifest:

```powershell
python scripts/import_model.py --release protected95-preview --source "C:\path\to\best-qualified-95.pt"
```

The `.pt` remains outside ordinary Git commits. The checked loader and manifests
are part of the source repository. To switch back, stop the preview and run
`python run.py --release main10`. The original artifact, manifest, model card,
policy and recorded 600 policy decisions remain preserved.

Local checks on 27 November 2026: 21 AI regression tests, including the 600
historical decisions; 12 real HTTP checks using three deliberately selected
development photos; and all real response bodies accepted by the compiled
NestJS guard. NestJS's 27 adapter tests and build passed. These are compatibility
checks, not an accuracy study, authenticated backend HTTP run or Mobile E2E test.

## Try the API

Open **http://127.0.0.1:8001/docs**. Wait for model initialization to finish.

1. Expand **POST /v1/compare** and click **Try it out**.
2. Choose a food photograph and click **Execute**.
3. Read `results`: it contains the P0, P1 and P2 statuses for the same image.
4. Try **POST /v1/recognize** with `policy = P1` for the normal single-policy response.
5. `suggestion` contains an accepted candidate only. `candidate` is raw detector
   evidence and can remain present when the status is uncertain.

**Accepted does not mean verified correct.** The user must confirm or correct the
chosen food before the backend saves a nutrition record. Manual search can still
find foods outside the ten-food suggestion catalogue.

The regular request defaults to P1. The comparison endpoint is for research/demo
use. One original inference is shared; a brightened pass is added only if P1
accepts and P2 is requested. It does not run three separate models.

## Frozen inputs

- Checkpoint: `models/healthpal-selected-92.pt`.
- Model version, checksum and full 92-name list: `models/model-manifest.json`.
- Selection history, measured limits and final counts: `models/model-card.json`.
- Policy configuration: `config/policy-v1.json`.
- Candidate floor: 0.05; P1 threshold: 0.36970099806785583.
- P2: same label, predicted-box IoU at least 0.75, luminance multiplier 1.15.
- Native outputs all compete before the ten-food gate. No target-only filtering
  and no substitution of a lower-scoring target detection.

```powershell
python scripts/verify_release.py
```

The chosen checkpoint is the negative-margin epoch01 candidate. It is not the
latest training trial and did not meet every original experimental goal. The
authentic original has 90 outputs; E0 is an earlier already-trained 92-output
reference. Neither is silently substituted for the selected model.

## API and handover

- [API contract and frontend behavior](docs/api-contract.md)
- [Generated OpenAPI schema](docs/openapi.json)
- [Accepted example](docs/examples/accepted.json)
- [Uncertain example](docs/examples/uncertain.json)
- [Invalid-image example](docs/examples/invalid-image.json)

The example JSON files came from local API smoke checks. They illustrate the
contract and do not establish real-world accuracy or integrated application speed.

The inspected NestJS adapter forwards structured recognition/compare responses
through `POST /food-vision/recognize` and `POST /food-vision/compare`, using
`HEALTHPAL_AI_BASE_URL`. The legacy `/food-vision/analyze` keeps its separate
labels-only behavior; do not change `FOOD_VISION_URL` to activate this preview.
The approved compatibility update permits native class IDs 0–94. Frontend
food lookup/nutrition mapping, confirmation/correction and authenticated Mobile
E2E testing remain application integration checks.

## Tests

On a fresh development environment, install `requirements-dev.txt` first.

```powershell
python -m unittest discover -s tests -v
```

The tests cover accepted, uncertain, no detection, invalid/missing/oversized images,
invalid policies, EXIF orientation, readiness failure, shared inference and the
600 frozen policy decisions. Endpoint unit tests use explicit detector fixtures;
their fabricated scores are not model-quality measurements. Native model/API
smoke checks are recorded separately in `docs/local-verification.json`.

The saved prediction fixtures contain no photographs. They check implementation
parity with an existing result; they are not training data or a new final test.

## Install on another computer

Clone this repository and use Python 3.10 or 3.11 with the tested CPU dependency set:

```powershell
git clone https://github.com/health-pal-uit/healthpal-food-recognization-v1.git
cd healthpal-food-recognization-v1
python -m venv .venv
.venv\Scripts\python -m pip install -r requirements.txt
```

The `.pt` is excluded from ordinary Git commits. Download the selected checkpoint
from the artifact link in `models/model-manifest.json`, then import it:

```powershell
.venv\Scripts\python scripts/import_model.py --source "C:\path\to\candidate.pt"
.venv\Scripts\python scripts/verify_release.py
.venv\Scripts\python run.py
```

The script verifies the checkpoint checksum. A cloned repository needs this model
artifact before readiness can succeed. `HEALTHPAL_MODEL_PATH` can point to a
separately mounted, hash-matching artifact. CPU is the default execution device.
Artifact access is managed separately from access to this source repository.
For Linux/macOS, use `.venv/bin/python` in place of `.venv\Scripts\python`.

## Research scope and provenance

Sources: project-context `context/overview.md`, `context/source-policy.md`, and
`documentation/UIT_HCM_NCKH_SV_KhongHuynhNgocHan.pdf`, pp. 2 and 5. The fixed revised
thesis lists a Python/FastAPI AI service; the inherited fork is Flask-based.
This serving implementation occupies the AI-service role in that architecture.

Original project: https://github.com/lannguyen0910/food-recognition . Its checkpoint
source mapping is in `food-recognition/theseus/utilities/download.py` in the
workspace. A copy of its source-code license is retained in `third_party/` for
attribution; dependencies and model artifacts retain their own applicable terms.

The original final evaluation remains unchanged. Its target-food condition mix
was 70 standard / 3 low-light / 27 angle-or-occlusion rather than the planned
40/30/30. Formal E0/E1/E2 research requirements and the revised thesis's historical
training appendix differ; this API does not resolve that experimental-history
gap. Neither the thesis nor research proposal was edited to create this service.

The service skips the extra P2 pass when P1 already rejects. This preserves policy
decisions. The final benchmark always computed the bright view, so its timing
must not be relabelled as optimized service or backend/Mobile latency. Measure
actual integrated latency separately. No portions or calories are inferred from
the image by this API.
