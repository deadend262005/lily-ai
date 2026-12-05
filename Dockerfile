FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    LILY_DATABASE=/data/lily_history.db

WORKDIR /app
COPY pyproject.toml README.md LICENSE ./
COPY lily.py ./
RUN python -m pip install --no-cache-dir . \
    && groupadd --system lily \
    && useradd --system --gid lily --home-dir /app --no-create-home lily \
    && mkdir -p /data \
    && chown lily:lily /data

VOLUME ["/data"]
USER lily:lily
STOPSIGNAL SIGTERM

HEALTHCHECK --interval=30s --timeout=3s --start-period=5s --retries=3 \
  CMD python -c "import os, urllib.request; urllib.request.urlopen(os.getenv('LILY_OLLAMA_URL', 'http://ollama:11434/api/chat').rsplit('/api/', 1)[0] + '/api/tags', timeout=2)" || exit 1

ENTRYPOINT ["python", "-m", "lily"]
CMD ["--no-speech"]
