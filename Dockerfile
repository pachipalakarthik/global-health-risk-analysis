FROM python:3.12-slim
ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 HEALTH_LOG_PATH=/logs/predictions.csv
WORKDIR /app
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt \
    && useradd --uid 10001 --create-home appuser \
    && mkdir /logs && chown appuser /logs
COPY app.py .
COPY src/__init__.py src/inference.py ./src/
COPY .streamlit/config.toml ./.streamlit/config.toml
COPY models/best_pipeline.pkl models/input_schema.json ./models/
COPY reports/data_summary.json reports/metrics.json reports/model_comparison.csv ./reports/
COPY reports/figures/ ./reports/figures/
USER appuser
EXPOSE 8501
HEALTHCHECK --interval=30s --timeout=3s --start-period=15s CMD ["python", "-c", "from urllib.request import urlopen; urlopen('http://127.0.0.1:8501/_stcore/health', timeout=2).close()"]
CMD ["python", "-m", "streamlit", "run", "app.py", "--server.address=0.0.0.0", "--server.port=8501"]
