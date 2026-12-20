FROM python:3.11-slim AS trainer
WORKDIR /app
COPY requirements-monitor.txt requirements.txt ./
RUN pip install --no-cache-dir -r requirements-monitor.txt
COPY ml ./ml
COPY data/processed ./data/processed
COPY dvc.yaml ./
RUN dvc init --no-scm && OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 dvc repro
COPY release /release
RUN if [ -f /release/model.int8.onnx ]; then test -f /release/metadata.json && cp /release/model.int8.onnx /release/metadata.json /app/models/b/; fi

FROM python:3.11-slim AS wheels
WORKDIR /app
RUN pip install --no-cache-dir --upgrade pip && \
    pip install --no-cache-dir --upgrade "setuptools>=78.1.1" "wheel>=0.46.2" && \
    pip wheel --no-cache-dir --wheel-dir=/wheels \
    numpy==1.26.4 onnxruntime==1.20.1 \
    fastapi==0.141.1 starlette==1.6.0 \
    uvicorn==0.34.0 prometheus-client==0.21.1

FROM python:3.11-slim AS runtime
WORKDIR /app
RUN pip install --no-cache-dir --upgrade pip && \
    pip install --no-cache-dir --upgrade "setuptools>=78.1.1" "wheel>=0.46.2"
COPY --from=wheels /wheels /wheels
RUN pip install --no-cache-dir --no-index --find-links=/wheels \
    numpy onnxruntime fastapi starlette==1.6.0 uvicorn prometheus-client \
    && rm -rf /wheels \
    && useradd --uid 10001 --create-home app
COPY backend ./backend
COPY --from=trainer /app/models/a/model.int8.onnx /app/models/a/model.onnx /app/models/a/metadata.json ./models/a/
COPY --from=trainer /app/models/b/model.int8.onnx /app/models/b/model.onnx /app/models/b/metadata.json ./models/b/
RUN pip uninstall -y pip || true
USER 10001
EXPOSE 8000
CMD ["uvicorn","backend.app:app","--host","0.0.0.0","--port","8000","--no-access-log"]