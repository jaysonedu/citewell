FROM python:3.12-slim

WORKDIR /app

ENV PYTHONDONTWRITEBYTECODE=1
ENV PYTHONUNBUFFERED=1
ENV CITEWELL_EMBEDDER=hash

COPY pyproject.toml requirements.txt README.md LICENSE ./
COPY src ./src
COPY data ./data

RUN pip install --no-cache-dir -e ".[serve]"

EXPOSE 8000

HEALTHCHECK --interval=30s --timeout=5s --start-period=25s --retries=3 \
  CMD python -c "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8000/ready')"

CMD ["python", "-m", "citewell", "serve", "--host", "0.0.0.0", "--port", "8000"]
