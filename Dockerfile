FROM node:24-bookworm-slim AS web
WORKDIR /web
ARG SITE_URL=http://localhost:8000
ENV NEXT_PUBLIC_SITE_URL=${SITE_URL}
ENV NEXT_TELEMETRY_DISABLED=1
COPY apps/web/package*.json ./
RUN npm ci --no-fund --no-audit
COPY apps/web/ ./
RUN npm run build

FROM python:3.12-slim-bookworm
ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1
WORKDIR /app
RUN apt-get update && apt-get install -y --no-install-recommends libgomp1 libglib2.0-0 tesseract-ocr tesseract-ocr-eng && rm -rf /var/lib/apt/lists/*
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt && pip check
COPY services/api/tracengine/vision.py services/api/tracengine/vision.py
RUN python services/api/tracengine/vision.py
ARG TRACENGINE_V3=0
ARG TRACENGINE_V4=0
ARG TRACENGINE_V5=0
ARG TRACENGINE_V61=0
ARG TRACENGINE_V6=0
ENV TRACENGINE_V61=${TRACENGINE_V61} TRACENGINE_V6=${TRACENGINE_V6} TRACENGINE_V5=${TRACENGINE_V5} TRACENGINE_V3=${TRACENGINE_V3} TRACENGINE_V4=${TRACENGINE_V4}
COPY services/api/tracengine/dino.py services/api/tracengine/dino.py
RUN if [ "$TRACENGINE_V3" = 1 ] || [ "$TRACENGINE_V4" = 1 ] || [ "$TRACENGINE_V5" = 1 ] || [ "$TRACENGINE_V6" = 1 ] || [ "$TRACENGINE_V61" = 1 ]; then python services/api/tracengine/dino.py; fi
COPY services/api/tracengine/model.py services/api/tracengine/model.py
RUN if [ "$TRACENGINE_V5" = 1 ]; then python services/api/tracengine/model.py download; fi
COPY services/api/ services/api/
COPY --from=web /web/out apps/web/out
RUN install -d -o 10001 -g 10001 -m 0700 /app/data
USER 10001:10001
EXPOSE 8000
HEALTHCHECK --interval=30s --timeout=5s --start-period=10s CMD python -c "from urllib.request import urlopen; urlopen('http://127.0.0.1:8000/api/health', timeout=3)"
CMD ["python","-m","uvicorn","tracengine.main:app","--app-dir","services/api","--host","0.0.0.0","--port","8000"]
