#!/usr/bin/env bash
# Google Cloud pipeline. Run from the repository root, one step at a time:
#
#   PROJECT_ID=my-project infra/gcp.sh setup     # APIs, bucket, registry, dataset upload
#   PROJECT_ID=my-project infra/gcp.sh build     # both container images, in Cloud Build
#   PROJECT_ID=my-project infra/gcp.sh train     # run the retraining job and wait
#   PROJECT_ID=my-project infra/gcp.sh deploy    # public web app on Cloud Run
#   PROJECT_ID=my-project infra/gcp.sh promote 20260101-120000   # fetch a trained package
#
# These steps cost money and "deploy" makes a public URL.
set -euo pipefail

: "${PROJECT_ID:?set PROJECT_ID to your Google Cloud project}"
REGION="${REGION:-us-west1}"
BUCKET="${BUCKET:-${PROJECT_ID}-freshness}"
REPO="${REGION}-docker.pkg.dev/${PROJECT_ID}/freshness"
JOB_ACCOUNT="freshness-train@${PROJECT_ID}.iam.gserviceaccount.com"
ARCHIVE="${ARCHIVE:-data/raw/agrifreshnet/processed.zip}"

gc() { gcloud --project "$PROJECT_ID" "$@"; }

case "${1:-}" in
  setup)
    # Safe to run again: things that already exist are left alone.
    gc services enable run.googleapis.com cloudbuild.googleapis.com \
      artifactregistry.googleapis.com storage.googleapis.com iam.googleapis.com
    gc storage buckets describe "gs://${BUCKET}" >/dev/null 2>&1 ||
      gc storage buckets create "gs://${BUCKET}" --location "$REGION" --uniform-bucket-level-access
    gc artifacts repositories describe freshness --location "$REGION" >/dev/null 2>&1 ||
      gc artifacts repositories create freshness --repository-format docker --location "$REGION"
    gc iam service-accounts describe "$JOB_ACCOUNT" >/dev/null 2>&1 ||
      gc iam service-accounts create freshness-train --display-name "Freshness retraining job"
    # A new account takes a little while to be known everywhere, so try a few times.
    for attempt in 1 2 3 4 5 6; do
      gc storage buckets add-iam-policy-binding "gs://${BUCKET}" \
        --member "serviceAccount:${JOB_ACCOUNT}" --role roles/storage.objectUser >/dev/null && break
      [ "$attempt" = 6 ] && exit 1
      sleep 10
    done
    gc storage objects describe "gs://${BUCKET}/data/agrifreshnet-processed.zip" >/dev/null 2>&1 ||
      gc storage cp "$ARCHIVE" "gs://${BUCKET}/data/agrifreshnet-processed.zip"
    ;;
  build)
    test -f models/v1/model.json || { echo "Package a model first (see README)."; exit 1; }
    gc builds submit . --config infra/cloudbuild.yaml --substitutions "_REPO=${REPO}"
    ;;
  train)
    gc run jobs deploy freshness-train --region "$REGION" --image "${REPO}/train:latest" \
      --service-account "$JOB_ACCOUNT" --cpu 4 --memory 8Gi --task-timeout 10800 --max-retries 0 \
      --set-env-vars OMP_NUM_THREADS=4 \
      --add-volume "mount-path=/mnt/bucket,type=cloud-storage,bucket=${BUCKET}"
    gc run jobs execute freshness-train --region "$REGION" --wait
    gc storage ls "gs://${BUCKET}/models/"
    ;;
  deploy)
    # A small instance limit caps the cost of a public, unauthenticated service.
    gc run deploy freshness-web --region "$REGION" --image "${REPO}/web:latest" \
      --allow-unauthenticated --cpu 2 --memory 2Gi --concurrency 8 \
      --min-instances 0 --max-instances 2
    ;;
  promote)
    version="${2:?give the run id, as listed under gs://BUCKET/models/}"
    mkdir -p models
    gc storage cp --recursive "gs://${BUCKET}/models/${version}" models/
    echo "Fetched models/${version}. Run 'build' and 'deploy' to serve it."
    ;;
  *)
    sed -n '2,11p' "$0"
    exit 1
    ;;
esac
