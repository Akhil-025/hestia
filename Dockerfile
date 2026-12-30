# Hestia as an always-on hub. The language model runs in its own container or on another computer (docker-compose.yml).
FROM python:3.12-slim
RUN apt-get update && apt-get install -y --no-install-recommends ffmpeg curl && rm -rf /var/lib/apt/lists/* \
 && useradd --create-home --uid 1000 hestia
WORKDIR /app
COPY requirements-hub.txt .
RUN pip install --no-cache-dir -r requirements-hub.txt
COPY --chown=hestia . .
RUN mkdir -p data logs && chown hestia data logs
USER hestia
RUN python -m pip check && python -c "from modules.pluto import PlutoEngine"
EXPOSE 5000
HEALTHCHECK --interval=60s --timeout=5s --start-period=90s CMD curl -fsS http://127.0.0.1:5000/api/auth/status || exit 1
CMD ["python", "main.py", "--headless"]
