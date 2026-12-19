# Smart Pitch — GPU Website

This branch adds a new web interface without replacing the current Streamlit app on \`main\`.

## What is included

- Responsive browser-based dashboard with match upload and pitch-corner calibration.
- Background GPU jobs instead of running a full match inside a browser request.
- The existing \`colab_engine.py\` pipeline, including YOLOv8m tiled detection, DeepSORT appearance tracking, KMeans team grouping, EasyOCR jersey reading, identity stitching, pitch mapping, heatmaps, ControlZone and reports.
- Progress updates, player metrics, annotated video and PDF/CSV/SQLite/ZIP downloads.
- Separate Modal Volumes for uploaded videos and generated results, plus Modal Dict for job state.

The original defaults are preserved: YOLOv8m, 1280 px tiles, confidence 0.25, 60-second analysis window, frame stride 2, and jersey OCR enabled. The website allows the user to choose a lighter YOLOv8n profile or change sampling settings.

## Deploy

You need a Modal account with GPU access and billing enabled. Modal charges for active compute; review current pricing and set a workspace spend limit before running match jobs.

1. Clone this repository and check out this branch:

   \`\`\`bash
   git clone https://github.com/SmartPitchProject/Smart--Pitch-.git
   cd Smart--Pitch-
   git checkout website-mvp
   \`\`\`

2. Install the deployment CLI (Python 3.11 recommended):

   \`\`\`bash
   python -m venv .venv
   # Windows PowerShell:
   .venv\\Scripts\\Activate.ps1
   # macOS / Linux:
   # source .venv/bin/activate
   pip install -r website/requirements.txt
   modal setup
   \`\`\`

3. Create a private access key. Generate a long random value, then create the Modal secret:

   \`\`\`bash
   modal secret create smart-pitch-auth SMARTPITCH_ACCESS_TOKEN="PASTE_A_LONG_RANDOM_SECRET_HERE"
   \`\`\`

4. Deploy the website and GPU worker:

   \`\`\`bash
   modal deploy website/modal_app.py
   \`\`\`

   Modal prints the public HTTPS URL for the website. Open it in a browser and paste the same access key into **Private workspace access** before submitting a match.

For a temporary development URL, use \`modal serve website/modal_app.py\` instead of \`modal deploy\`.

## Runtime design

- The web/API function receives uploads and writes them to a dedicated persistent upload Volume.
- It creates a job record and starts \`analysis_worker.spawn(...)\`, so the HTTP request does not wait for the match analysis.
- The worker runs on an NVIDIA A10G GPU, reads the upload Volume and writes results to a separate results Volume.
- The browser polls the job status endpoint and displays progress.
- One GPU worker container is configured at a time to control initial spend. Additional jobs wait until the worker is available.

## Endpoints

- \`GET /\` — web dashboard
- \`GET /api/health\` — service health
- \`POST /api/analyze\` — upload a match and start a job
- \`GET /api/jobs/{job_id}\` — progress and result summary
- \`GET /api/jobs/{job_id}/files/{filename}\` — download a completed artifact

## Notes before public launch

- This is the first deployable website milestone, not a completed production SaaS: it does not yet include user accounts, team workspaces, payment plans, permanent match ownership, or an administrator console.
- Job IDs are unguessable, and API routes require the configured access key. Keep the access key private.
- A 2 GB upload limit is enforced by the API. Real limits can also depend on your account and network.
- The A10G GPU, CPU, memory and execution time are billed by Modal. A first deployment also needs to build its Python image and download model weights.
- Validate output quality against the original Colab notebook using the same input video and calibration points before using reports for performance decisions.
- Keep the original \`main\` branch and Streamlit deployment available as a fallback until GPU results have been verified.

## Relevant references

- Modal Functions and asynchronous \`spawn\`: https://modal.com/docs/sdk/py/latest/Function
- Modal ASGI web apps: https://modal.com/docs/sdk/py/latest/asgi_app
- Modal Volumes: https://modal.com/docs/sdk/py/latest/Volume
- Modal pricing: https://modal.com/pricing


## Validation

The `website-check.yml` workflow checks Python syntax for the GPU worker and analysis engine, then extracts and checks the dashboard's inline JavaScript before changes are merged.
