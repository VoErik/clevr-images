# Blender 5.x (bpy module) + clevr-hans. Cycles' CUDA/OptiX/HIP kernels ship
# with the bpy wheel; the host only needs a GPU driver (and the NVIDIA
# Container Toolkit for --gpus).
#
#   docker build -t clevr-hans -f docker/Dockerfile .
#   docker run --rm --gpus all -v "$PWD/output:/app/output" clevr-hans \
#       generate configs/clevr_hans3.yaml
#
# Your own configs: mount them, e.g. -v "$PWD/my_configs:/app/my_configs".

FROM python:3.13-slim

# X11/GL client libraries the bpy module links against (no display is needed).
RUN apt-get update && apt-get install -y --no-install-recommends \
        libx11-6 libxext6 libxrender1 libxfixes3 libxi6 libxkbcommon0 libsm6 libgl1 \
    && rm -rf /var/lib/apt/lists/*

# "graphics" exposes the driver's OptiX library to the container.
ENV NVIDIA_VISIBLE_DEVICES=all \
    NVIDIA_DRIVER_CAPABILITIES=compute,utility,graphics \
    PYTHONUNBUFFERED=1

WORKDIR /app
COPY pyproject.toml README.md ./
COPY src ./src
RUN pip install --no-cache-dir ".[bpy]"
COPY configs ./configs

ENTRYPOINT ["clevr-hans"]
CMD ["--help"]
