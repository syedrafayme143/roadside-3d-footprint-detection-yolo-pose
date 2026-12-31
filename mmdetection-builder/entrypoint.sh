#!/bin/bash
# Activate the openmmlab conda environment for every session
source /opt/conda/etc/profile.d/conda.sh
conda activate openmmlab

# Verify install on first run
python -c "import mmdet3d; print(f'MMDetection3D {mmdet3d.__version__} ready.')" 2>/dev/null || true

exec "$@"
