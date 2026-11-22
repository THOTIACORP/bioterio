# Biotério Forte - API de análise
# docker build -t bioterio-api -f api/Dockerfile .
# docker run --gpus all -p 8000:8000 -v %cd%/api/model:/site/api/model bioterio-api
FROM pytorch/pytorch:2.4.1-cuda12.4-cudnn9-runtime
RUN apt-get update && apt-get install -y --no-install-recommends libgl1 libglib2.0-0 ffmpeg && rm -rf /var/lib/apt/lists/*
WORKDIR /site
COPY api/requirements.txt api/requirements.txt
RUN pip install --no-cache-dir -r api/requirements.txt
COPY . /site
WORKDIR /site/api
ENV PORT=8000 MODEL_DIR=/site/api/model
EXPOSE 8000
CMD ["python", "app.py"]
