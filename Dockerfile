# Training image for the multimodal emotion recognition project.
#   docker build -t mer .
#   docker run --rm --gpus all -v $PWD/data:/data -v $PWD/outputs:/outputs -v $PWD/.cache:/cache mer help
FROM pytorch/pytorch:2.6.0-cuda12.4-cudnn9-runtime

ENV PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    HF_HOME=/cache/huggingface \
    MER_DATA_DIR=/data \
    MER_OUT_DIR=/outputs

WORKDIR /app

# ffmpeg decodes the audio track of the MELD video clips
RUN apt-get update && apt-get install -y --no-install-recommends ffmpeg && rm -rf /var/lib/apt/lists/*

# torch already comes with the base image, so pip only adds the rest
COPY requirements.txt ./
RUN pip install -r requirements.txt openpyxl peft bitsandbytes

COPY pyproject.toml ./
COPY src ./src
COPY configs ./configs
COPY scripts ./scripts
RUN pip install --no-deps .

COPY docker/entrypoint.sh /usr/local/bin/mer
RUN chmod +x /usr/local/bin/mer

ENTRYPOINT ["mer"]
CMD ["help"]
