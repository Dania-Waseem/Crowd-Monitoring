"""Inference API for the Crowd Monitoring demo (works on FREE Hugging Face ZeroGPU Spaces & locally).

Runs both:
  - Original SR (`vscrowd.tar` from wbshu/SR CVPR 2026 release)
  - Improved SR (`improved/weights/option_A_v2_best.pth`, Option A v2)

Endpoints exposed:
  GET  /health
  POST /predict   multipart: image, noise (0-50), blur (0-21), dark (0.15-1.0)
  POST /video     multipart: video, every (seconds), max_samples -> NDJSON stream
"""
import base64
import io
import json
import os
import subprocess
import sys
import tempfile
import threading
import time
import urllib.request
from pathlib import Path

os.environ.setdefault('MPLBACKEND', 'Agg')

REPO_URL = os.environ.get('REPO_URL', 'https://github.com/Dania-Waseem/Crowd-Monitoring.git')
VSCROWD_URL = 'https://github.com/wbshu/SR/releases/download/v1/vscrowd.tar'


def ensure_repo_and_weights():
    here = Path(__file__).resolve()
    candidates = [
        Path(os.environ['REPO_DIR']) if os.environ.get('REPO_DIR') else None,
        here.parents[1] if len(here.parents) > 1 else None,
        Path('/tmp/Crowd-Monitoring'),
    ]
    repo = next((p for p in candidates if p and (p / 'improved' / 'srplus').is_dir()), None)
    if repo is None:
        repo = Path('/tmp/Crowd-Monitoring')
        print(f'Cloning {REPO_URL} into {repo}...', flush=True)
        subprocess.run(['git', 'clone', '--depth', '1', REPO_URL, str(repo)], check=True)

    baseline_ckpt = Path(os.environ.get('BASELINE_CKPT', str(repo / 'backend' / 'weights' / 'vscrowd.tar')))
    if not baseline_ckpt.exists():
        baseline_ckpt.parent.mkdir(parents=True, exist_ok=True)
        print(f'Downloading vscrowd.tar to {baseline_ckpt}...', flush=True)
        urllib.request.urlretrieve(VSCROWD_URL, str(baseline_ckpt))

    improved_ckpt = Path(os.environ.get('IMPROVED_CKPT', str(repo / 'improved' / 'weights' / 'option_A_v2_best.pth')))
    return repo, baseline_ckpt, improved_ckpt


REPO, BASELINE_CKPT, IMPROVED_CKPT = ensure_repo_and_weights()
sys.path.insert(0, str(REPO / 'improved'))

import cv2  # noqa: E402
import numpy as np  # noqa: E402
import torch  # noqa: E402
from fastapi import APIRouter, FastAPI, File, Form, HTTPException, Response, UploadFile  # noqa: E402
from fastapi.middleware.cors import CORSMiddleware  # noqa: E402
from fastapi.responses import JSONResponse, StreamingResponse  # noqa: E402
from PIL import Image, ImageOps  # noqa: E402

from srplus import model as M  # noqa: E402
import common  # noqa: E402

MAX_SIDE = int(os.environ.get('MAX_SIDE', '1280'))
MAX_IMAGE_MB = float(os.environ.get('MAX_IMAGE_MB', '15'))
MAX_VIDEO_MB = float(os.environ.get('MAX_VIDEO_MB', '30'))
CORS_HEADERS = {
    'Access-Control-Allow-Origin': '*',
    'Access-Control-Allow-Methods': 'GET, POST, OPTIONS',
    'Access-Control-Allow-Headers': '*',
}

torch.set_num_threads(max(1, os.cpu_count() or 1))
LOCK = threading.Lock()
NETS = {}


def load_models():
    if NETS:
        return
    for name, path in (('baseline', BASELINE_CKPT), ('improved', IMPROVED_CKPT)):
        if not os.path.exists(path):
            raise RuntimeError(f'checkpoint for {name} not found: {path}')
        NETS[name] = M.load_model(str(path), 'cpu')
    print('models loaded:', list(NETS), flush=True)


def read_image(data: bytes) -> Image.Image:
    try:
        return ImageOps.exif_transpose(Image.open(io.BytesIO(data))).convert('RGB')
    except Exception:
        raise HTTPException(400, 'could not read the file as an image')


def limit_size(img: Image.Image):
    w, h = img.size
    s = MAX_SIDE / max(w, h)
    if s >= 1:
        return img, False
    return img.resize((round(w * s), round(h * s)), Image.LANCZOS), True


def damage(img: Image.Image, noise: float, blur: int, dark: float) -> Image.Image:
    if noise <= 0 and blur < 3 and dark >= 0.999:
        return img
    a = np.asarray(img)
    rng = np.random.default_rng(1234)
    if dark < 0.999:
        a = common.corrupt(a, 'brightness', float(np.clip(dark, 0.05, 1.0)), rng)
    if noise > 0:
        a = common.corrupt(a, 'noise', float(np.clip(noise, 0, 80)), rng)
    if blur >= 3:
        k = int(min(blur, 41)) | 1
        a = common.corrupt(a, 'blur', k, rng)
    return Image.fromarray(a)


def heat_png(dm: np.ndarray, vmax: float, size) -> str:
    w, h = size
    hm = cv2.resize(np.clip(dm, 0, None), (max(1, w // 2), max(1, h // 2)), interpolation=cv2.INTER_CUBIC)
    n = np.clip(hm / max(vmax, 1e-9), 0, 1)
    bgr = cv2.applyColorMap((n * 255).astype(np.uint8), cv2.COLORMAP_JET)
    alpha = (np.clip(n * 2.5, 0, 1) * 0.85 * 255).astype(np.uint8)
    _, buf = cv2.imencode('.png', np.dstack([bgr, alpha]))
    return 'data:image/png;base64,' + base64.b64encode(buf.tobytes()).decode()


def jpeg_url(img: Image.Image, quality=88) -> str:
    b = io.BytesIO()
    img.save(b, 'JPEG', quality=quality)
    return 'data:image/jpeg;base64,' + base64.b64encode(b.getvalue()).decode()


def run_both(img: Image.Image):
    load_models()
    out = {}
    with LOCK:
        for name, net in NETS.items():
            out[name] = M.predict(net, img, return_map=True)
    return out


router = APIRouter()


@router.options('/health')
@router.options('/predict')
@router.options('/video')
def cors_preflight():
    return Response(status_code=200, headers=CORS_HEADERS)


@router.get('/health')
def health():
    load_models()
    return JSONResponse(dict(ok=bool(NETS), models=list(NETS), max_side=MAX_SIDE), headers=CORS_HEADERS)


@router.post('/predict')
async def predict(image: UploadFile = File(...), noise: float = Form(0), blur: int = Form(0), dark: float = Form(1.0)):
    data = await image.read()
    if len(data) > MAX_IMAGE_MB * 2 ** 20:
        raise HTTPException(413, f'image larger than {MAX_IMAGE_MB:g} MB')
    img, resized = limit_size(read_image(data))
    shown = damage(img, noise, blur, dark)
    t0 = time.time()
    res = run_both(shown)
    vmax = float(max(np.percentile(m, 99.8) for _, m in res.values()))
    payload = dict(
        width=shown.width, height=shown.height, resized=resized, seconds=round(time.time() - t0, 2),
        image=jpeg_url(shown),
        baseline=dict(count=res['baseline'][0], heatmap=heat_png(res['baseline'][1], vmax, shown.size)),
        improved=dict(count=res['improved'][0], heatmap=heat_png(res['improved'][1], vmax, shown.size)),
    )
    return JSONResponse(payload, headers=CORS_HEADERS)


@router.post('/video')
async def video(video: UploadFile = File(...), every: float = Form(1.0), max_samples: int = Form(30)):
    data = await video.read()
    if len(data) > MAX_VIDEO_MB * 2 ** 20:
        raise HTTPException(413, f'video larger than {MAX_VIDEO_MB:g} MB')
    every, max_samples = float(np.clip(every, 0.2, 30)), int(np.clip(max_samples, 1, 60))
    tmp = tempfile.NamedTemporaryFile(suffix='.mp4', delete=False)
    tmp.write(data); tmp.close()
    cap = cv2.VideoCapture(tmp.name)
    if not cap.isOpened():
        os.unlink(tmp.name)
        raise HTTPException(400, 'could not read the file as a video')
    fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
    duration = total / fps if total else None

    def stream():
        try:
            yield json.dumps(dict(type='info', fps=fps, duration=duration)) + '\n'
            for k in range(max_samples):
                t = k * every
                cap.set(cv2.CAP_PROP_POS_MSEC, t * 1000)
                ok, frame = cap.read()
                if not ok:
                    break
                img, _ = limit_size(Image.fromarray(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)))
                res = run_both(img)
                yield json.dumps(dict(type='sample', t=round(t, 2), baseline=res['baseline'][0], improved=res['improved'][0])) + '\n'
            yield json.dumps(dict(type='done')) + '\n'
        finally:
            cap.release()
            os.unlink(tmp.name)

    return StreamingResponse(stream(), media_type='application/x-ndjson', headers=CORS_HEADERS)


# Standalone FastAPI app (for local `uvicorn backend.app:app --port 7860`)
app = FastAPI(title='Crowd Monitoring API', version='1.0')
app.add_middleware(CORSMiddleware, allow_origins=['*'], allow_credentials=False, allow_methods=['*'], allow_headers=['*'])
app.include_router(router)


if __name__ == '__main__':
    load_models()
    # On Hugging Face Gradio/ZeroGPU Spaces, register a @spaces.GPU handler (required by ZeroGPU startup),
    # disable Node SSR proxy so /health, /predict, /video hit FastAPI directly, and attach our API router.
    if os.environ.get('SPACE_ID'):
        import gradio as gr
        try:
            import spaces
            _gpu = spaces.GPU
        except Exception:
            _gpu = lambda fn: fn  # noqa: E731

        @_gpu
        def _gradio_count(pil_img):
            if pil_img is None:
                return 'Upload an image'
            res = run_both(pil_img.convert('RGB'))
            return f"Original: {res['baseline'][0]:.1f} | Improved: {res['improved'][0]:.1f}"

        with gr.Blocks(title='Crowd Monitoring API') as demo:
            gr.Markdown('# Crowd Monitoring Inference API\nLive endpoints: `GET /health`, `POST /predict`, `POST /video`.')
            inp = gr.Image(type='pil', label='Test image')
            out = gr.Textbox(label='Counts')
            gr.Button('Count').click(_gradio_count, inputs=inp, outputs=out)

        demo.launch(prevent_thread_lock=True, ssr_mode=False)
        g_app = getattr(demo, 'app', None) or getattr(getattr(demo, 'server', None), 'config', None).app
        g_app.include_router(router)
        print('API routes (/health, /predict, /video) attached to Gradio server', flush=True)
        demo.block_thread()
    else:
        import uvicorn
        uvicorn.run(app, host='0.0.0.0', port=int(os.environ.get('PORT', '7860')))
