---
title: Crowd Monitoring API
emoji: 👥
colorFrom: blue
colorTo: indigo
sdk: gradio
sdk_version: 4.44.0
app_file: app.py
pinned: false
---

# Crowd Monitoring Inference API (100% Free — No Docker Required)

FastAPI inference server running both:
- **Original Model** (`vscrowd.tar` from `wbshu/SR` CVPR 2026 release)
- **Improved Model** (`improved/weights/option_A_v2_best.pth`)

## Free Deployment on Hugging Face Spaces (NO Docker, NO credit card)
1. Go to <https://huggingface.co/new-space>.
2. Pick **SDK: Gradio** and **Hardware: CPU basic (2 vCPU, 16 GB RAM) — Free**.
3. Upload just **2 files** from `backend/` into the Space: `app.py` and `requirements.txt` (do NOT upload `Dockerfile`).
4. Wait ~2–3 minutes for packages to install. Visit `https://<your-username>-<space-name>.hf.space/health` — it should return `{"ok": true, "models": ["baseline", "improved"]}`.
5. Paste that Space URL into Vercel's `VITE_API_URL` environment variable (and `VITE_MOCK=0`).

## Run Locally (100% Free)
```bash
pip install -r backend/requirements.txt
python backend/app.py
```
Then create `frontend/.env.local` with:
```
VITE_API_URL=http://localhost:7860
VITE_MOCK=0
```
