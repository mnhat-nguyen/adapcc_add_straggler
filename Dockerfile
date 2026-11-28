# =============================================================================
# Dockerfile  --  AdapCC ResNet101/CIFAR-10 with straggler injection
# =============================================================================
# AdapCC requires a pre-built communicator.so (compiled against the host's
# CUDA + OpenMPI + UCX). The existing communicator.so in the repo is included
# here — rebuild it if the target hardware differs.
#
# Build:
#   docker build -t adapcc_cifar10:latest .
#
# Run on each node (substitute NODE_RANK and MASTER_ADDR):
#   docker run --gpus all --network host --cap-add NET_ADMIN \
#       -e NODE_RANK=0 \
#       -e MASTER_ADDR=192.168.0.11 \
#       -e MASTER_PORT=20015 \
#       -e MODE=straggler \
#       -v /path/to/data:/app/data_cache \
#       -v /path/to/results:/app/results \
#       adapcc_cifar10:latest
# =============================================================================
FROM pytorch/pytorch:2.5.1-cuda12.4-cudnn9-runtime

WORKDIR /app

# System dependencies: iproute2 for tc, openmpi for mpirun
RUN apt-get update && apt-get install -y --no-install-recommends \
        iproute2 \
        net-tools \
        iputils-ping \
        procps \
        openssh-client \
        libopenmpi-dev \
        openmpi-bin \
    && rm -rf /var/lib/apt/lists/*

# Python dependencies
COPY requirements_cifar10.txt .
RUN pip install --no-cache-dir -r requirements_cifar10.txt

# AdapCC core
COPY adapcc.py commu.py dispatcher.py launcher.py __init__.py ./
COPY communicator.so ./
COPY topology/ topology/
COPY strategy/ strategy/
COPY proto/ proto/
COPY gurobi/ gurobi/

# Straggler injection + training
COPY straggler_injector.py comp_sleep_injector.py config.py train_cifar10.py ./
COPY models/ models/
COPY data/ data/
COPY utils/ utils/

# Launch entrypoint
COPY entrypoint.sh .
RUN chmod +x entrypoint.sh

ENTRYPOINT ["./entrypoint.sh"]
