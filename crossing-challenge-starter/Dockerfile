# Optimized Dockerfile for the Crossing Challenge.
# Architecture: Hybrid GRU + HGB Ensemble

FROM python:3.11-slim

WORKDIR /app

# libgomp1 is required for sklearn/numpy runtime on slim images
RUN apt-get update && apt-get install -y --no-install-recommends \
        libgomp1 \
    && rm -rf /var/lib/apt/lists/*

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# Copy prediction logic and trained weights
COPY predict.py grade.py ./
COPY model.pth intent_hgb.joblib ./

# Grader invokes: python grade.py <input.parquet> <output.csv>
ENTRYPOINT ["python", "grade.py"]
