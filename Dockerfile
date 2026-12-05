# =============================================================================
# Dockerfile  --  BERT/SQuAD 1.1 with straggler injection (DDP, torchrun)
# =============================================================================
# Build:
#   docker build -t adapcc_bert:latest .
#
# Run on each node:
#   docker run --gpus all --network host --cap-add NET_ADMIN \
#       -e NODE_RANK=0 -e MASTER_ADDR=192.168.0.11 \
#       -e MODE=straggler \
#       -v /path/to/data:/app/data_cache -v /path/to/results:/app/results \
#       adapcc_bert:latest
# =============================================================================
FROM pytorch/pytorch:2.5.1-cuda12.4-cudnn9-runtime

WORKDIR /app

RUN apt-get update && apt-get install -y --no-install-recommends \
        iproute2 \
    && rm -rf /var/lib/apt/lists/*

COPY requirements_bert.txt .
RUN pip install --no-cache-dir -r requirements_bert.txt

COPY straggler_injector.py comp_sleep_injector.py \
     computation_detector.py gscm.py \
     config.py train_bert_ddp.py ./

COPY models/bert.py    models/bert.py
COPY models/__init__.py models/__init__.py
COPY data/text_dataloader.py data/text_dataloader.py
COPY data/__init__.py        data/__init__.py
COPY utils/ utils/

COPY entrypoint.sh .
RUN chmod +x entrypoint.sh

ENTRYPOINT ["./entrypoint.sh"]
