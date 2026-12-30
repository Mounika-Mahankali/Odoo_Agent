FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    RFP_DATA_DIR=/data \
    RFP_MAX_UPLOAD_MB=100 \
    API_PORT=8000

WORKDIR /app

# LibreOffice lays out the proposal to put page numbers in its table of contents and to give the PDF download.
# Carlito and Liberation have the same letter widths as Calibri and Arial, so the pages break as they do in Word.
RUN apt-get update \
    && apt-get install -y --no-install-recommends libreoffice-writer-nogui fonts-crosextra-carlito \
       fonts-crosextra-caladea fonts-liberation2 fonts-roboto fonts-dejavu-core \
    && rm -rf /var/lib/apt/lists/*

COPY requirements.txt ./
RUN pip install --no-cache-dir -r requirements.txt \
    && python -m spacy download en_core_web_sm \
    && useradd --create-home --uid 10001 appuser \
    && mkdir -p /data \
    && chown -R appuser:appuser /app /data

COPY --chown=appuser:appuser api ./api

USER appuser
EXPOSE 8000

HEALTHCHECK --interval=30s --timeout=5s --start-period=15s --retries=3 \
  CMD python -c "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8000/health', timeout=3)"

CMD ["uvicorn", "api.main:app", "--host", "0.0.0.0", "--port", "8000"]
