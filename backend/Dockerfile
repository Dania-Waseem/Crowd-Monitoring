# Hugging Face Space (Docker SDK, free CPU). The Space repo only needs: Dockerfile, app.py, requirements.txt, README.md.
# The model code and the improved weights come from the project repository (must be public, or pass a token).
FROM python:3.11-slim

RUN apt-get update && apt-get install -y --no-install-recommends git curl libglib2.0-0 \
    && rm -rf /var/lib/apt/lists/*

ARG REPO_URL=https://github.com/Dania-Waseem/Crowd-Monitoring.git
RUN git clone --depth 1 ${REPO_URL} /repo \
    && mkdir -p /repo/backend/weights \
    && curl -fL -o /repo/backend/weights/vscrowd.tar https://github.com/wbshu/SR/releases/download/v1/vscrowd.tar

RUN pip install --no-cache-dir torch torchvision --index-url https://download.pytorch.org/whl/cpu
COPY requirements.txt app.py /repo/backend/
RUN pip install --no-cache-dir -r /repo/backend/requirements.txt

ENV REPO_DIR=/repo MPLBACKEND=Agg ALLOWED_ORIGINS=*
RUN useradd -m -u 1000 user && chown -R user /repo
USER user
WORKDIR /repo
EXPOSE 7860
CMD ["uvicorn", "backend.app:app", "--host", "0.0.0.0", "--port", "7860"]
