# Containers and Google Cloud

| File | Purpose |
|---|---|
| `Dockerfile` | Web app: API and built pages, CPU only |
| `Dockerfile.train` | Retraining job image, pretrained weights included |
| `train_job.py` | Job steps: fetch data, train, evaluate on validation, package, store |
| `cloudbuild.yaml` | Builds both images in Cloud Build |
| `gcp.sh` | Setup, build, train, deploy, promote |
| `requirements.txt` | Runtime package versions |

## Run in Docker on your own machine

Package a model first (`models/v1`, see the main README). From the repository root:

```bash
docker build -f infra/Dockerfile -t freshness-web .
docker run --rm -p 8080:8080 freshness-web              # http://localhost:8080
```

The job reads and writes a folder that stands in for the bucket:

```bash
mkdir -p /tmp/bucket/data
cp data/raw/agrifreshnet/processed.zip /tmp/bucket/data/agrifreshnet-processed.zip
docker build -f infra/Dockerfile.train -t freshness-train .
docker run --rm -v /tmp/bucket:/mnt/bucket freshness-train --epochs 1   # drop --epochs for a full run
```

`processed.zip` is Mendeley's `Processed Data.zip`; the job checks its SHA-256.

## Run on Google Cloud

You need a project with billing enabled and the `gcloud` CLI, signed in (`gcloud auth login`).

```bash
export PROJECT_ID=your-project
infra/gcp.sh setup     # APIs, bucket, registry, job account, dataset upload
infra/gcp.sh build     # both images
infra/gcp.sh train     # retraining job (CPU; allow up to an hour or more, limit 3 h)
infra/gcp.sh deploy    # public web app; prints the URL
```

- **Cost:** these steps are billed. The service is limited to 2 instances and scales to zero when idle. Set a budget alert before deploying.
- **Public access:** `deploy` allows anyone with the URL to call the app. There is no sign-in or rate limit.
- **Which model is served:** the newest package in `models/` when the image is built. The cloud job trains only the two heads on a frozen backbone, which scored about 0.04 below full fine-tuning on validation. `infra/gcp.sh promote <run id>` downloads such a package; building afterwards would serve it instead of `v1`. Do not promote it unless you mean to.
- **Evaluation:** the job uses the validation split only. The test split was read once, for the recipe fixed beforehand.

For the report and video, save screenshots of the job execution, its logs, the bucket contents and the running service to `docs/cloud/`.

**Status:** setup, build, train and deploy ran on 2026-12-03. Records are in [`docs/cloud/`](../docs/cloud/).
