# App image: bot.py (default command), ingest.py, ask.py, agent.py
# Build: docker build -t rag-assistant .
FROM python:3.13-slim

ENV PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1

WORKDIR /app

# 1. Dependencies first: this layer is reused until requirements.txt changes
#    (same idea as COPY package*.json + npm ci before COPY . in Node)
COPY requirements.txt .
RUN pip install -r requirements.txt

# 2. Smoke test: if a library can't load on this platform, the BUILD fails — not the bot at 2 a.m.
RUN python -c "import pandas, pypdfium2, pymilvus, onnxruntime; \
from rapidocr import RapidOCR; RapidOCR(params={'Global.log_level': 'warning'}); print('imports OK')"

# 3. Run as a normal user, not root
RUN useradd --create-home --uid 1000 app

# 4. App code last: it changes most often, so only this layer is rebuilt after a code edit
COPY --chown=app:app *.py ./
COPY --chown=app:app interface/ ./interface/
USER app

# docs/ and data/ are mounted at run time; .env is passed at run time (never baked into the image)
CMD ["python", "interface/bot.py"]