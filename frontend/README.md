# Crowd Monitoring Demo Frontend

Interactive React + Vite web app comparing the **Original SR** (`vscrowd`, CVPR 2026) model against **Improved SR** (Option A v2).

## Features
- **Photo Compare:** Upload any crowd photo (or click a ready test example) to see Original SR vs Improved SR counts side by side, plus the true count when available.
- **Density Heatmaps:** Shared-scale density overlays showing where each model detects heads, with toggle and opacity controls.
- **Robustness Stress Sliders:** Apply Gaussian noise, blur, or darkening (using `failure_analysis/common.py`) and compare count drop vs clean.
- **Video & Crowd Alerts:** Stream counts across sampled frames of a short clip onto a live line chart with a configurable overcrowding alert threshold.
- **Results & Method Tab:** Clean test MAE table, interactive bar chart, challenging subsets, failure-analysis weaknesses, benchmark preservation, method diagram, and qualitative gallery.

## Local Development
```bash
cd frontend
npm install
npm run dev
```
Without `VITE_API_URL`, the app automatically runs in **Preview Mode (Mock API)** so you can test the UI without PyTorch.

To connect to the live backend:
```bash
cp .env.example .env.local
# set VITE_API_URL=https://<your-space>.hf.space and VITE_MOCK=0
npm run dev
```

## Replacing Example Images with Raw Unannotated Test JPEGs
`public/examples/shb_street.jpg` and `public/examples/brt_bus.jpg` are clean test frames. Before your live presentation on the real Hugging Face backend, optionally replace `public/examples/sha_dense.jpg` (`IMG_86`, GT 579) and `public/examples/ucf_extreme.jpg` (`31`, GT 1998) with the raw unannotated JPEGs from `SR_Part2/converted/` so ground-truth dots are not present in the CNN input.

## Deploying for Free (Hugging Face Spaces + Vercel)
1. **Deploy the Inference API (`backend/`)** to a free **Hugging Face Space** (Docker SDK, CPU basic — see `../backend/README.md`).
2. **Deploy the Frontend (`frontend/`)** to **Vercel**:
   - Import the GitHub repository in Vercel (after you push).
   - Set **Root Directory** to `frontend`.
   - Add environment variable: `VITE_API_URL = https://<your-space>.hf.space` (and `VITE_MOCK = 0`).
   - Click **Deploy**.
