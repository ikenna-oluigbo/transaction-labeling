FROM python:3.12-slim
WORKDIR /app
COPY pyproject.toml README.md ./
COPY src ./src
RUN pip install --no-cache-dir .
COPY artifacts ./artifacts
ENV MODEL_PATH=/app/artifacts/model.joblib
USER nobody
EXPOSE 8000
CMD ["uvicorn", "labeling.api:app", "--host", "0.0.0.0", "--port", "8000"]
