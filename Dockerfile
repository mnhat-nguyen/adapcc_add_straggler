# =============================================================================
# Dockerfile  --  ViT-B/16 on Tiny ImageNet with straggler injection
# =============================================================================
# Build:
#   docker build -t adapcc_vit:latest .
#
# Run on each node:
#   docker run --gpus all --network host --cap-add NET_ADMIN \
#       -e NODE_RANK=0 -e MASTER_ADDR=192.168.0.11 \
#       -e MODE=straggler \
#       -v /path/to/data:/app/data_cache -v /path/to/results:/app/results \
#       adapcc_vit:latest
# =============================================================================
FROM pytorch/pytorch:2.5.1-cuda12.4-cudnn9-runtime

WORKDIR /app

RUN apt-get update && apt-get install -y --no-install-recommends \
        iproute2 \
    && rm -rf /var/lib/apt/lists/*

RUN pip install --no-cache-dir \
        torchvision \
        "transformers>=4.35,<4.47" \
        datasets \
        numpy

COPY straggler_injector.py comp_sleep_injector.py \
     computation_detector.py gscm.py \
     config.py train_vit_ddp.py ./

COPY models/vit.py      models/vit.py
COPY models/__init__.py models/__init__.py
COPY data/vit_dataloader.py data/vit_dataloader.py
COPY data/__init__.py       data/__init__.py
COPY utils/ utils/

COPY entrypoint.sh .
RUN chmod +x entrypoint.sh

ENTRYPOINT ["./entrypoint.sh"]
