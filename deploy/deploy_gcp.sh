#!/usr/bin/env bash
# Re-deploy the demo on Google Cloud (project rag-517511, asia-south1). Run from Git Bash:
#   bash deploy/deploy_gcp.sh v3          # backend image tag
# One-time setup already done (see README "Deploying to Google Cloud"): Cloud SQL pdfsum-db,
# Artifact Registry repo pdfsum, service account pdfsum-run, secrets DATABASE_URL /
# DJANGO_SECRET_KEY / GEMINI_API_KEY, Firebase on the project.
set -euo pipefail
TAG=${1:?usage: deploy_gcp.sh TAG}
P=rag-517511; R=asia-south1
export CLOUDSDK_CONFIG=${CLOUDSDK_CONFIG:-'D:\PDF_summarizer\tools\gcloud-config'}
G=${GCLOUD:-/d/PDF_summarizer/tools/google-cloud-sdk/bin/gcloud.cmd}
F=${FIREBASE:-/d/PDF_summarizer/tools/firebase-cli/node_modules/.bin/firebase.cmd}
HERE=$(cd "$(dirname "$0")/.." && pwd)

# 1. Backend image, built by Cloud Build (no local Docker); .gcloudignore keeps .env out.
cd "$HERE"
$G builds submit --project=$P --region=$R --config deploy/cloudbuild.yaml --substitutions=_TAG=$TAG .

# 2. Cloud Run: one instance, CPU always on (summaries run in background threads).
$G run deploy pdfsum-api --project=$P --region=$R --image=$R-docker.pkg.dev/$P/pdfsum/api:$TAG \
  --service-account=pdfsum-run@$P.iam.gserviceaccount.com --allow-unauthenticated \
  --add-cloudsql-instances=$P:$R:pdfsum-db \
  --set-secrets=DATABASE_URL=DATABASE_URL:latest,DJANGO_SECRET_KEY=DJANGO_SECRET_KEY:latest,GEMINI_API_KEY=GEMINI_API_KEY:latest \
  --env-vars-file=deploy/env.cloudrun.yaml \
  --no-cpu-throttling --min-instances=0 --max-instances=1 --cpu=1 --memory=1Gi --timeout=300 --concurrency=20 --quiet

# 3. Frontend on Firebase Hosting (VITE_API_URL comes from frontend/.env.production).
cd "$HERE/../frontend"
npm run build
$F deploy --only hosting --project $P --non-interactive
