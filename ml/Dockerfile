# Pahara ML detector service (CPU). Models are mounted, not baked in:
#   docker build -f ml/Dockerfile -t pahara-ml .
#   docker run -p 8090:8090 -v $PWD/ml/models:/models:ro pahara-ml
FROM python:3.11-slim
RUN pip install --no-cache-dir torch --index-url https://download.pytorch.org/whl/cpu \
 && pip install --no-cache-dir "transformers>=4.44" onnxruntime numpy
WORKDIR /app
COPY ml/*.py /app/
RUN useradd -m pahara
USER pahara
EXPOSE 8090
ENTRYPOINT ["python", "serve.py", "--host", "0.0.0.0", "--port", "8090"]
# Default: the two pre-registered modes, using the ONNX int8 exports.
CMD ["--mode", "balanced=/models/ner-v4-muril-real-onnx@0.4", \
     "--mode", "high_recall=/models/ner-v4-muril-real-onnx,/models/ner-v3-muril-onnx@0.4"]
