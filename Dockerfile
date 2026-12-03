# Guardian Drive demo container: runs the full system in simulator mode.
#   docker build -t guardian-drive .
#   docker run -p 8443:8443 guardian-drive          # password is printed in the logs
#   docker run -p 8443:8443 -v gd-data:/app/data guardian-drive   # keep events between runs
FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 PIP_NO_CACHE_DIR=1
RUN apt-get update && apt-get install -y --no-install-recommends libgl1 libglib2.0-0 \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app
COPY pyproject.toml README.md LICENSE ./
COPY guardian_drive ./guardian_drive
COPY config ./config
COPY models/README.md ./models/README.md
RUN pip install . && guardian-drive download-model

# Unprivileged user; only /app/data is writable.
RUN useradd --create-home --uid 10001 guardian && mkdir -p /app/data && chown guardian:guardian /app/data
USER guardian

EXPOSE 8443
HEALTHCHECK --interval=30s --timeout=5s CMD python -c "import ssl,urllib.request;urllib.request.urlopen('https://127.0.0.1:8443/healthz',context=ssl._create_unverified_context())" || exit 1
CMD ["guardian-drive", "run", "--sim", "--host", "0.0.0.0", "--port", "8443"]
