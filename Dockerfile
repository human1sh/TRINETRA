FROM python:3.11-slim

WORKDIR /app
COPY requirements.txt .
RUN pip install --no-cache-dir fastapi uvicorn onnxruntime numpy pydantic

COPY src/ ./src/
COPY configs/ ./configs/
ENV TRINETRA_ONNX_PATH=/app/models/trinetra_pinn_int8.onnx

EXPOSE 8000
CMD ["uvicorn", "src.deploy.api:app", "--host", "0.0.0.0", "--port", "8000"]
