# PDF Summarizer: cloud operations guide

Website: https://rag-517511.web.app · API: https://pdfsum-api-985487081040.asia-south1.run.app · Google Cloud project `rag-517511` (asia-south1)

The PDF version with drawn diagrams: `D:\PDF_summarizer\docs\PDF_Summarizer_Operations_Guide.pdf`.

## What we used

| Service | What it does here | Name in this project |
|---|---|---|
| Cloud Run | Runs the backend API container | pdfsum-api (asia-south1) |
| Cloud SQL for PostgreSQL | Database with pgvector | pdfsum-db, database pdfsum |
| Secret Manager | Database URL, Django key, Gemini key | DATABASE_URL, DJANGO_SECRET_KEY, GEMINI_API_KEY |
| Artifact Registry | Stores container images | asia-south1-docker.pkg.dev/rag-517511/pdfsum/api |
| Cloud Build | Builds images in the cloud (manual releases) | deploy/cloudbuild.yaml |
| Firebase Hosting | Serves the website | rag-517511.web.app |
| Vertex AI Ranking API | Re-orders search results (reranker) | semantic-ranker-default |
| Vertex AI Check Grounding API | Fact-checks sentences and answers | default_grounding_config |
| IAM service accounts | Identities with only the rights they need | pdfsum-run (app), github-deployer (CI/CD) |
| Workload Identity Federation | GitHub signs in without a stored key | pool and provider: github |
| Cloud Logging | Request and app logs | Cloud Run > pdfsum-api > Logs |
| Billing budget | Spending alert | pdfsum-demo, Rs 2,000 a month |
| Gemini API (Google AI Studio) | Writing, answers, OCR, translation, embeddings, agents | GEMINI_API_KEY; billed by AI Studio, not the credit |

| Tool | Used for |
|---|---|
| gcloud CLI | Every Google Cloud command (D:\PDF_summarizer\tools\google-cloud-sdk) |
| firebase CLI | Publishing the website (D:\PDF_summarizer\tools\firebase-cli) |
| GitHub + GitHub Actions | Code, pull requests, CI (tests) and CD (deploys) |
| Docker (in Cloud Build / GitHub) | Building the container; never on this PC |
| uv, Django, gunicorn | Python packages, the API, the web server in the container |
| React, Vite, TypeScript | The website |
| PostgreSQL + pgvector | Data and vector search (locally on :5432, in the cloud on Cloud SQL) |
| Google ADK | The research agents |

## Architecture on Google Cloud

```mermaid
flowchart TB
  U([User's browser])
  subgraph GCP["Google Cloud project rag-517511 (asia-south1)"]
    FH["Firebase Hosting<br/>website files"]
    CR["Cloud Run: pdfsum-api<br/>Django, MODEL_MODE=cloud<br/>runs as pdfsum-run"]
    SQL[("Cloud SQL<br/>PostgreSQL 17 + pgvector")]
    SM["Secret Manager<br/>DATABASE_URL, DJANGO_SECRET_KEY, GEMINI_API_KEY"]
    VX["Vertex AI<br/>Ranking + Check Grounding"]
    LOG["Cloud Logging"]
  end
  GEM["Gemini API (Google AI Studio)<br/>writing, answers, OCR, embeddings, agents"]
  U -->|1. loads the website| FH
  U -->|2. API calls over HTTPS, CORS| CR
  CR -->|3. secrets at start| SM
  CR -->|4. Cloud SQL socket| SQL
  CR -->|5. rerank, fact-check| VX
  CR -->|6. API key| GEM
  CR --> LOG
```

## How a change reaches production (CI/CD)

```mermaid
flowchart LR
  DEV([Developer]) -->|push a branch, open a PR| CI["GitHub Actions: CI<br/>tests, evals, cloud image build"]
  CI -->|merge to main| DEP["Deploy backend<br/>CI again, then build"]
  DEP -->|Workload Identity Federation, no stored key| AR["Artifact Registry<br/>image tagged with the commit"]
  AR --> RUN["Cloud Run<br/>new revision"]
  RUN --> SMOKE["Smoke test<br/>/api/health, /api/config"]
  RB["Roll back workflow"] -.->|traffic to the previous revision| RUN
  FDEV([Frontend push to main]) --> FCI["tests, type check, build"] --> FH["Firebase Hosting"]
```

## The RAG pipeline

```mermaid
flowchart TB
  subgraph IDX["1. When a document is uploaded (once)"]
    D[Document] --> X["Read the text<br/>pdfium, pdfplumber, OCR"]
    X --> C["Clean, remove hidden text<br/>find headings and tables"]
    C --> P["Passages (chunks)<br/>one per section part or table row"]
    P --> Q["Generate the questions each passage answers (Gemini)"]
    Q --> E["Embed: gemini-embedding-2, 768 numbers"]
    E --> V[("pgvector: summarizer_app_chunk")]
  end
  subgraph ASK["2. When a question is asked (every time)"]
    QU[Question] --> SPLIT{"Several things asked?"}
    SPLIT -->|yes| SUB["Split into sub-questions"]
    SPLIT -->|no| ONE["One question"]
    SUB --> S1
    ONE --> S1
    S1["Keyword search (BM25)"] --> RRF["Merge rankings (RRF, k=60)"]
    S2["Vector search (pgvector, cosine)"] --> RRF
    RRF --> RR["Rerank top 20 (Vertex AI Ranking)"]
    RR --> ANS["Answer only from the best passages (Gemini)"]
    ANS --> CHK{"Supported? (Check Grounding)"}
    CHK -->|yes| OK["Answer with page citations"]
    CHK -->|no| NO["The document does not say"]
  end
  ONE --> S2
  SUB --> S2
  V -.-> S2
```

## Commands

### Before any command: open a terminal session

Every command below is for PowerShell. Run these lines once in each new terminal window; they point the tools at the login and the project on D:.

**Set up the session.** The gcloud and firebase tools and their logins live on D:.

```powershell
$env:CLOUDSDK_CONFIG = "D:\PDF_summarizer\tools\gcloud-config"
$env:Path = "D:\PDF_summarizer\tools\google-cloud-sdk\bin;" + `
            "D:\PDF_summarizer\tools\firebase-cli\node_modules\.bin;" + $env:Path
gcloud config set project rag-517511
gcloud config set run/region asia-south1
```

**Check you are logged in.** Shows the Google account in use. If it fails, log in again.

```powershell
gcloud auth list
gcloud auth login          # only if needed: opens the browser
firebase login             # only if firebase says you are logged out
```

### Bring the site up, take it down, check its state

The site was taken down with three switches: website, API access and database. Use them in this order.

**Bring the site up.** Start the database (2 to 5 minutes), open the API to the public, publish the website.

```powershell
gcloud sql instances patch pdfsum-db --activation-policy=ALWAYS
gcloud run services add-iam-policy-binding pdfsum-api --region asia-south1 `
    --member=allUsers --role=roles/run.invoker
cd D:\PDF_summarizer\frontend
npm run build
firebase deploy --only hosting --project rag-517511
curl.exe https://pdfsum-api-985487081040.asia-south1.run.app/api/health   # expect ok
```

**Take the site down.** Nothing is deleted. The stopped database costs only its storage.

```powershell
cd D:\PDF_summarizer\frontend
firebase hosting:disable --project rag-517511 --force
gcloud run services remove-iam-policy-binding pdfsum-api --region asia-south1 `
    --member=allUsers --role=roles/run.invoker
gcloud sql instances patch pdfsum-db --activation-policy=NEVER
```

**Check the state of everything.** Database state, the live API revision, and whether the API is public.

```powershell
gcloud sql instances describe pdfsum-db --format="value(state)"
gcloud run services describe pdfsum-api --region asia-south1 `
    --format="value(status.url,status.latestReadyRevisionName)"
gcloud run services get-iam-policy pdfsum-api --region asia-south1   # allUsers = public
```

### Change the code and release it (the normal way)

CI/CD does the work: a pull request runs the tests; merging into main deploys automatically. Bring the site up first: a deploy while the database is stopped fails (safely: the old version stays).

**Backend change.** Work on a branch, test, push, open a pull request on GitHub, merge it.

```powershell
cd D:\PDF_summarizer\pdf_summarizer_project
git checkout main
git pull
git checkout -b feat/my-change
# ... edit the code ...
uv run pytest -m "not slow" -q           # fast tests, about 15 s
git add -A
git commit -m "Describe the change"
git push -u origin feat/my-change
# GitHub: open a pull request -> CI runs -> merge -> 'Deploy backend' runs
```

**Frontend change.** The same flow in the frontend repo; merging into main publishes the website.

```powershell
cd D:\PDF_summarizer\frontend
npm test
npm run typecheck
git checkout -b feat/my-change
git add -A
git commit -m "Describe the change"
git push -u origin feat/my-change
```

**Watch a deploy.** GitHub: the repo's Actions tab. Each run lists its steps and the deployed revision.

**Database change (a new field or table).** Create the migration locally and commit it; the container applies migrations when it starts.

```powershell
uv run python manage.py makemigrations summarizer_app
uv run python manage.py migrate            # applies it to your local database
git add summarizer_app/migrations
git commit -m "Add migration"
```

### Release by hand (without GitHub)

For an urgent fix or when GitHub Actions is unavailable. The image is built in Cloud Build, not on this PC.

**Backend: build and deploy.** Pick a new tag each time (v5, v6, ...). Deploying only the image keeps every other setting of the service.

```powershell
cd D:\PDF_summarizer\pdf_summarizer_project
gcloud builds submit --region asia-south1 --config deploy/cloudbuild.yaml `
    --substitutions=_TAG=v5 .
gcloud run deploy pdfsum-api --region asia-south1 `
    --image asia-south1-docker.pkg.dev/rag-517511/pdfsum/api:v5
```

**Frontend: build and publish.** Uses VITE_API_URL from frontend\.env.production.

```powershell
cd D:\PDF_summarizer\frontend
npm run build
firebase deploy --only hosting --project rag-517511
```

**Everything in one go (Git Bash).** The script builds, deploys and publishes. Note: it also makes the API public again.

```powershell
bash deploy/deploy_gcp.sh v5
```

### Change a setting (environment variables)

Non-secret settings are in deploy/env.cloudrun.yaml. CI/CD deploys with that file, so always change the file (and commit it); a change made only on Cloud Run is undone by the next deploy.

**Apply the file.** Replaces all plain settings with the file's contents (secrets are not affected). Creates a new revision in about a minute.

```powershell
cd D:\PDF_summarizer\pdf_summarizer_project
gcloud run services update pdfsum-api --region asia-south1 `
    --env-vars-file deploy/env.cloudrun.yaml
```

**Example: switch back to the better Gemini model.** After the AI Studio key is on a paid tier: in deploy/env.cloudrun.yaml set GEMINI_MODEL: gemini-3.8-flash, then apply the file as above.

**Example: allow another website origin (CORS).** Add it to FRONTEND_ORIGINS in the file, comma-separated, then apply the file.

**See the current settings.** Plain settings and which secrets are mounted.

```powershell
gcloud run services describe pdfsum-api --region asia-south1 `
    --format="yaml(spec.template.spec.containers[0].env)"
```

### Secrets: view and rotate

Secrets live only in Secret Manager (cloud) and .env (this PC). The commands below never print a value unless you ask to view it. After changing a secret, start a new revision so the app reads it.

**View a secret (on your screen only).** Never paste the output into a chat or a document.

```powershell
gcloud secrets list
gcloud secrets versions access latest --secret=GEMINI_API_KEY
```

**Rotate the Gemini API key.** Create the new key in Google AI Studio first. Also put it in the local .env.

```powershell
$k = Read-Host "Paste the new Gemini key"
[IO.File]::WriteAllText("$env:TEMP\k.txt", $k.Trim())   # no trailing newline
gcloud secrets versions add GEMINI_API_KEY --data-file="$env:TEMP\k.txt"
Remove-Item "$env:TEMP\k.txt"
gcloud run services update pdfsum-api --region asia-south1 `
    --update-env-vars SECRETS_UPDATED=2026-12-13     # new revision reads it
```

**Rotate the database password.** Sets a new random password on the pdfsum user and the matching DATABASE_URL. The app reconnects with the new revision (a few seconds of errors).

```powershell
$b = New-Object byte[] 24
[Security.Cryptography.RNGCryptoServiceProvider]::Create().GetBytes($b)
$pw = -join ($b | ForEach-Object { $_.ToString("x2") })
gcloud sql users set-password pdfsum --instance pdfsum-db --password $pw
$url = "postgres://pdfsum:$pw@%2Fcloudsql%2Frag-517511%3Aasia-south1%3Apdfsum-db/pdfsum"
[IO.File]::WriteAllText("$env:TEMP\u.txt", $url)
gcloud secrets versions add DATABASE_URL --data-file="$env:TEMP\u.txt"
Remove-Item "$env:TEMP\u.txt"; $pw = $null; $url = $null
gcloud run services update pdfsum-api --region asia-south1 `
    --update-env-vars SECRETS_UPDATED=2026-12-13
```

**Rotate the Django secret key.** Safe at any time: the app uses no login sessions.

```powershell
$b = New-Object byte[] 48
[Security.Cryptography.RNGCryptoServiceProvider]::Create().GetBytes($b)
[IO.File]::WriteAllText("$env:TEMP\d.txt", [Convert]::ToBase64String($b))
gcloud secrets versions add DJANGO_SECRET_KEY --data-file="$env:TEMP\d.txt"
Remove-Item "$env:TEMP\d.txt"
gcloud run services update pdfsum-api --region asia-south1 `
    --update-env-vars SECRETS_UPDATED=2026-12-13
```

### Logs, health and roll back

Cloud Run has no SSH: you look at logs instead. In the browser: Cloud Console > Cloud Run > pdfsum-api > Logs.

**Health check.** Both should answer within a few seconds (about 10 s on the first call after idle).

```powershell
curl.exe https://pdfsum-api-985487081040.asia-south1.run.app/api/health
curl.exe https://pdfsum-api-985487081040.asia-south1.run.app/api/config
```

**Recent logs.** The app's own lines, then only warnings and errors from the last day.

```powershell
gcloud run services logs read pdfsum-api --region asia-south1 --limit 50
gcloud logging read "severity>=WARNING AND resource.labels.service_name=pdfsum-api" `
    --limit 20 --freshness 1d
```

**Roll back to an earlier version.** Instant: no rebuild. Or use GitHub: Actions > Roll back backend.

```powershell
gcloud run revisions list --service pdfsum-api --region asia-south1
gcloud run services update-traffic pdfsum-api --region asia-south1 `
    --to-revisions pdfsum-api-00004-z8r=100
gcloud run services update-traffic pdfsum-api --region asia-south1 --to-latest  # undo
```

### Database (Cloud SQL)

PostgreSQL 17 with pgvector, instance pdfsum-db, database and user pdfsum. Tables: summarizer_app_summary (one row per upload) and summarizer_app_chunk (passages and their vectors).

**Open a SQL prompt.** Uses psql from your local PostgreSQL install. It asks for the pdfsum password: the part of DATABASE_URL between 'pdfsum:' and '@'. Or use Cloud SQL Studio in the Cloud Console (no install).

```powershell
$env:Path = "D:\New folder (2)\bin;" + $env:Path
gcloud sql connect pdfsum-db --user=pdfsum --database=pdfsum
```

**Useful queries.**

```sql
SELECT count(*) FROM summarizer_app_summary;
SELECT summary_id, count(*) FROM summarizer_app_chunk GROUP BY 1;
SELECT extversion FROM pg_extension WHERE extname = 'vector';
```

**Backups.** Automatic backups are OFF (to save credit). Take one before risky changes, or turn them on (daily, small extra cost). Restoring overwrites the database.

```powershell
gcloud sql backups create --instance pdfsum-db
gcloud sql backups list --instance pdfsum-db
gcloud sql instances patch pdfsum-db --backup-start-time=21:00   # daily, 21:00 UTC
gcloud sql backups restore BACKUP_ID --restore-instance=pdfsum-db
```

### Scaling and cost

Defaults: 0 to 1 instance, 1 vCPU, 1 GiB, CPU always on while running. CI/CD redeploys with the values in .github/workflows/deploy.yml, so change them there too.

**No cold start (costs more).** Keeps one instance always running.

```powershell
gcloud run services update pdfsum-api --region asia-south1 --min-instances 1
```

**Back to scale-to-zero.**

```powershell
gcloud run services update pdfsum-api --region asia-south1 --min-instances 0
```

**Spending.** The budget alert emails at 50, 90 and 100% of Rs 2,000 a month. Details: Cloud Console > Billing > Reports.

```powershell
gcloud billing budgets list --billing-account=0168E0-35AF81-37F21F
```

### Run and test on this PC

Local mode uses the local models (or Gemini with the key in .env) and your local PostgreSQL.

**Backend and frontend.** Two terminals.

```powershell
cd D:\PDF_summarizer\pdf_summarizer_project
uv sync
uv run python manage.py migrate
uv run uvicorn app.main:app --reload        # http://127.0.0.1:8000/api/
# second terminal
cd D:\PDF_summarizer\frontend
npm install
npm run dev                                  # http://localhost:5173
```

**Try cloud mode locally.** No local models; Ranking and Check Grounding use your gcloud login.

```powershell
$env:MODEL_MODE = "cloud"
$env:GOOGLE_CLOUD_PROJECT = "rag-517511"
uv run uvicorn app.main:app --reload
```

**Tests and evals.**

```powershell
uv run pytest -m "not slow" -q              # backend, fake models
uv run pytest tests/test_cloud.py -q        # cloud mode only
npm test                                    # frontend (in the frontend folder)
uv run python -m evals.multipart_eval        # an example eval
```

**Add a Python package.** Keep uv.lock in step, then run the tests.

```powershell
uv add package-name
uv add --group local package-name    # only needed by the local models
```

## Troubleshooting

| What you see | Likely cause | Fix |
|---|---|---|
| Website shows "Site Not Found" | Firebase Hosting disabled | firebase deploy --only hosting --project rag-517511 |
| API answers 403 Forbidden | Public access removed (site down) | add-iam-policy-binding ... allUsers (see Bring the site up) |
| API 503 / new revision does not start | Database stopped, or a migration fails | Start the database; read the logs |
| 400 Bad Request | Host not in DJANGO_ALLOWED_HOSTS | Fix deploy/env.cloudrun.yaml, apply it |
| Browser: CORS error / "server could not be reached" | Origin not in FRONTEND_ORIGINS, or a network drop | Check FRONTEND_ORIGINS; check the request in DevTools > Network |
| "Gemini rate limit reached" | AI Studio free tier: 20 requests per model per day | Paid tier in AI Studio, or another GEMINI_MODEL |
| Fact-check fails with 403 | Service account lacks Discovery Engine Viewer | Grant roles/discoveryengine.viewer to pdfsum-run |
| First request takes ~10 s | Cold start after idle (scale to zero) | Normal; or --min-instances 1 |
| GitHub deploy fails at "auth" | Not main, or repo not trusted | Deploy from main; trust the repo (see notes) |
