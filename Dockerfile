FROM python:3.11-slim

WORKDIR /app

COPY requirements-api.txt .
RUN pip install --no-cache-dir --index-url https://download.pytorch.org/whl/cpu torch torchvision && \
    pip install --no-cache-dir -r requirements-api.txt

COPY model.py transform.py dataset.py split.py evaluate.py api.py ./
COPY web ./web
COPY best_model.pt ./best_model.pt
COPY training-progress.png ./training-progress.png

ENV PORT=7860
EXPOSE 7860

CMD ["uvicorn", "api:app", "--host", "0.0.0.0", "--port", "7860"]
