FROM python:3.11-slim

ARG USERNAME=vscode
ARG USER_UID=1000
ARG USER_GID=$USER_UID

RUN groupadd --gid $USER_GID $USERNAME \
    && useradd --uid $USER_UID --gid $USER_GID -m -s /bin/bash $USERNAME

RUN apt-get update && apt-get install -y --no-install-recommends \
    git \
    openssh-client \
    && rm -rf /var/lib/apt/lists/*

# CPU-only torch (no GPU needed, avoids multi-GB CUDA wheels)
RUN pip install --no-cache-dir --index-url https://download.pytorch.org/whl/cpu \
    "torch==2.7.1"

RUN pip install --no-cache-dir \
    "stable_baselines3==2.3.2" \
    "gymnasium==0.29.1" \
    "numpy==2.2.6" \
    pandas \
    scipy \
    matplotlib \
    pyyaml \
    ipykernel

# Build-time smoke test: fails the build if the pinned stack is incompatible
RUN python -c "import torch, numpy, gymnasium as gym, stable_baselines3 as sb3; from stable_baselines3 import PPO, DQN; PPO('MlpPolicy','CartPole-v1'); DQN('MlpPolicy','CartPole-v1'); print('OK', torch.__version__, numpy.__version__, gym.__version__, sb3.__version__)"

WORKDIR /workspace
COPY --chown=$USERNAME:$USER_GID . /workspace
RUN mkdir -p /workspace/shared /workspace/results \
    && chown $USERNAME:$USER_GID /workspace /workspace/shared /workspace/results

USER $USERNAME

CMD ["sleep", "infinity"]