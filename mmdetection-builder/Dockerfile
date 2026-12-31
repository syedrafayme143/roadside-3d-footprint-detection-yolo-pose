# =============================================================================
# MMDetection3D — Source Install Dockerfile
# Mirrored from conda environment:
#
#   OS:           Ubuntu 24.04 (host) → Ubuntu 22.04 base + GCC 13
#   Python:       3.8.20
#   PyTorch:      2.4.1  (py3.8_cuda12.4_cudnn9.1.0_0)
#   torchvision:  0.20.0
#   CUDA:         12.4.1
#   cuDNN:        9.1.0
#   MMEngine:     0.10.7
#   MMCV:         2.1.0
#   MMDet:        3.2.0
#   MMDet3D:      1.4.0
#   spconv:       not used
#
# Build:
#   docker build -t mmdet3d:cu124-pt2.4.1 .
#
# Run:
#   docker run --gpus all --shm-size=16g -it \
#     -v /path/to/data:/mmdetection3d/data \
#     -v /path/to/checkpoints:/mmdetection3d/checkpoints \
#     mmdet3d:cu124-pt2.4.1
# =============================================================================

# CUDA 12.4 + cuDNN 9 devel — closest public image to your host setup
# ubuntu22.04 is used because NVIDIA has no cuda12.4 devel image for 24.04
FROM nvidia/cuda:12.4.1-cudnn-devel-ubuntu22.04

LABEL description="MMDetection3D 1.4.0 | PyTorch 2.4.1 | CUDA 12.4 | cuDNN 9.1"

# ---------------------------------------------------------------------------
# 1. System dependencies + GCC 13 (matches your host gcc 13.3.0)
# ---------------------------------------------------------------------------
ENV DEBIAN_FRONTEND=noninteractive

RUN apt-get update && apt-get install -y --no-install-recommends \
        software-properties-common \
    && add-apt-repository ppa:ubuntu-toolchain-r/test -y \
    && apt-get update && apt-get install -y --no-install-recommends \
        gcc-13 g++-13 \
        wget curl git ninja-build build-essential ca-certificates \
        ffmpeg libsm6 libxext6 libxrender-dev \
        libglib2.0-0 libgl1-mesa-glx \
        vim tmux \
    && update-alternatives --install /usr/bin/gcc gcc /usr/bin/gcc-13 100 \
    && update-alternatives --install /usr/bin/g++ g++ /usr/bin/g++-13 100 \
    && apt-get clean \
    && rm -rf /var/lib/apt/lists/*

# ---------------------------------------------------------------------------
# 2. Miniconda
# ---------------------------------------------------------------------------
ENV CONDA_DIR=/opt/conda
ENV PATH=${CONDA_DIR}/bin:${PATH}

RUN wget --quiet https://repo.anaconda.com/miniconda/Miniconda3-latest-Linux-x86_64.sh \
        -O /tmp/miniconda.sh \
    && bash /tmp/miniconda.sh -b -p ${CONDA_DIR} \
    && rm /tmp/miniconda.sh \
    && conda clean -afy

# ---------------------------------------------------------------------------
# 3. Python 3.8 environment
# ---------------------------------------------------------------------------
RUN conda create -n openmmlab python=3.8 -y \
    && conda clean -afy

SHELL ["conda", "run", "-n", "openmmlab", "/bin/bash", "-c"]
ENV PATH=${CONDA_DIR}/envs/openmmlab/bin:${PATH}

# ---------------------------------------------------------------------------
# 4. PyTorch 2.4.1 — exact build: py3.8_cuda12.4_cudnn9.1.0_0
# ---------------------------------------------------------------------------
RUN conda install \
        pytorch==2.4.1 \
        torchvision==0.20.0 \
        pytorch-cuda=12.4 \
        -c pytorch -c nvidia -y \
    && conda clean -afy

# Sanity check
RUN python -c "import torch; assert torch.__version__ == '2.4.1', torch.__version__; \
               assert torch.version.cuda == '12.4', torch.version.cuda; \
               print('PyTorch OK:', torch.__version__, '| CUDA:', torch.version.cuda)"

# ---------------------------------------------------------------------------
# 5. OpenMMLab stack — pinned to your exact versions
# ---------------------------------------------------------------------------
RUN pip install --no-cache-dir -U openmim \
    && mim install "mmengine==0.10.7" \
    && mim install "mmcv==2.1.0" \
    && mim install "mmdet==3.2.0"

# ---------------------------------------------------------------------------
# 6. MMDetection3D 1.4.0 — source install, pinned to tag v1.4.0
# ---------------------------------------------------------------------------
ENV FORCE_CUDA=1

RUN conda clean --all -y \
    && git clone https://github.com/open-mmlab/mmdetection3d.git \
        -b v1.4.0 /mmdetection3d \
    && cd /mmdetection3d \
    && pip install --no-cache-dir -v -e ".[optional]"

# ---------------------------------------------------------------------------
# 7. Pin numpy — numpy>=2.0 breaks mmdet3d 1.4.0
# ---------------------------------------------------------------------------
RUN pip install --no-cache-dir "numpy<2.0"

# ---------------------------------------------------------------------------
# 8. Optional but useful packages
# ---------------------------------------------------------------------------
RUN pip install --no-cache-dir \
        open3d \
        nuscenes-devkit \
        pandas plyfile trimesh \
        tensorboard

# ---------------------------------------------------------------------------
# 9. Final verification
# ---------------------------------------------------------------------------
RUN python -c "
import torch, mmcv, mmdet, mmdet3d, mmengine, numpy
print('=== Environment verification ===')
print('Python:     ', __import__('sys').version.split()[0])
print('PyTorch:    ', torch.__version__)
print('CUDA:       ', torch.version.cuda)
print('cuDNN:      ', torch.backends.cudnn.version())
print('numpy:      ', numpy.__version__)
print('MMEngine:   ', mmengine.__version__)
print('MMCV:       ', mmcv.__version__)
print('MMDet:      ', mmdet.__version__)
print('MMDet3D:    ', mmdet3d.__version__)
print('================================')
"

# ---------------------------------------------------------------------------
# 10. Workspace
# ---------------------------------------------------------------------------
WORKDIR /mmdetection3d

RUN mkdir -p data checkpoints work_dirs configs/custom

COPY entrypoint.sh /entrypoint.sh
RUN chmod +x /entrypoint.sh

ENTRYPOINT ["/entrypoint.sh"]
CMD ["/bin/bash"]
