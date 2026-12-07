FROM python:3.12-slim

WORKDIR /app

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PORT=7860

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY pyproject.toml .
COPY configs ./configs
COPY src ./src
COPY web ./web

RUN pip install --no-cache-dir --no-deps -e .

EXPOSE 7860

CMD ["uvicorn", "pet_triage.api.app:app", "--host", "0.0.0.0", "--port", "7860"]
