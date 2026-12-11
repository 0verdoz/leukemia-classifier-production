# Leukaemia classifier API - Day 2 of the finish-two-projects-this-week plan.
# Only the API's dependencies (no Flask, TensorFlow, MLflow or xenaPython:
# the image serves the frozen artifact, it does not train or fit anything).
FROM python:3.12-slim
WORKDIR /app
COPY requirements-api.txt .
RUN pip install --no-cache-dir -r requirements-api.txt
COPY src/ ./src/
COPY models/ ./models/
COPY results/rahi_adaboost_smote_v3.json ./results/rahi_adaboost_smote_v3.json
COPY frontend/ ./frontend/
EXPOSE 8000
CMD ["python", "-m", "uvicorn", "src.api:app", "--host", "0.0.0.0", "--port", "8000"]
