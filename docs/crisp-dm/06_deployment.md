# 6. Deployment

**Status:** deployed on Google Cloud (2026-12-03): https://freshness-web-500935390613.us-west1.run.app

## Parts
| Part | Code | Role |
|---|---|---|
| Inference | `src/freshml/inference.py` | Check and orient the photo, predict, Grad-CAM, shelf-life lookup |
| Model packages | `src/freshml/registry.py` | `models/<version>/` with weights and `model.json` |
| API | `api/main.py` | `/predict`, `/metrics`, `/models`, `/health`, and the built pages |
| Pages | `web/` | Predict, Results, About |

How to run it: [README](../../README.md#run-the-web-app).

## Checks done
- **The app predicts what was evaluated:** all 881 test photos sent through the app's inference code gave the same stage and produce type as `reports/predictions/test.csv`; confidences differ by at most 0.00005 (rounding).
- **Time per photo:** median 125 ms, 95th percentile 146 ms from a decoded photo to the finished overlay (preprocessing, prediction, Grad-CAM); upload, decoding and image encoding are not counted (Apple M3 CPU, laptop). Not yet measured in the cloud.
- **Retrain path:** train (1 epoch), package and predict ran through.
- **Browser:** the three pages in Chrome at desktop and phone width, with a correct, an uncertain, a non-produce and a broken file.
- **Tests:** `tests/test_api.py` uses a tiny random model, so it runs without data or weights.

## Google Cloud (project region us-west1)
| Step | Result |
|---|---|
| Cloud Build | Both images built in 6 min 36 s |
| Retraining job (Cloud Run Job, 4 vCPU, 8 GB) | Succeeded in about 7 minutes; 5 epochs of about 70 s; validation macro-F1 0.669 with a frozen backbone; stored run, TensorBoard logs and model package in Cloud Storage |
| Web service (Cloud Run, 2 vCPU, 2 GB, 0 to 2 instances) | 60 random test photos: same stage, produce type and confidence as the evaluation; median 97 ms on the server |

Records: [`docs/cloud/`](../cloud/). The cloud-trained package (0.669 on validation) was **not** promoted; the service runs `v1` (0.711).

The local Docker images were also tried: the web container matched the evaluation on 60 photos, and the job ran one epoch end to end.

## Known limits
- The non-produce check was **one drawn shape**; it came out "uncertain", which says nothing general.
- No sign-in or rate limit. Set a maximum instance count before exposing it publicly.
- HEIC photos are rejected.
