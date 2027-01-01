# Build context: the YOAO-Plugins repository root, not the platform checkout.
FROM mirror.gcr.io/pytorch/pytorch:2.14.1-cuda13.2-cudnn9-runtime@sha256:c4ab67f95221a342dff0e8ca4543a7b8885f79f7a0029c0e2e39685d5eaf1722

ENV DEBIAN_FRONTEND=noninteractive PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1 \
    PIP_NO_CACHE_DIR=1 PIP_DISABLE_PIP_VERSION_CHECK=1 \
    YOLO_CONFIG_DIR=/app/.config/Ultralytics YOLO_AUTOINSTALL=false \
    OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 MKL_NUM_THREADS=4 \
    POLARS_MAX_THREADS=4 NUMEXPR_MAX_THREADS=4
RUN apt-get update && apt-get install -y --no-install-recommends \
    ca-certificates git libgl1 libglib2.0-0 fonts-dejavu-core python3.12-venv \
    && rm -rf /var/lib/apt/lists/*
RUN python -m venv --system-site-packages /opt/yolo-venv
ENV VIRTUAL_ENV=/opt/yolo-venv PATH=/opt/yolo-venv/bin:$PATH
WORKDIR /app
ARG YOAO_AUTO_PIP_MIRROR=1
ARG PIP_INDEX_URL
ARG PIP_EXTRA_INDEX_URL
ARG PIP_NO_INDEX
ARG PIP_FIND_LINKS
COPY scripts/sdk_wheels.py plugins/inference/ultralytics-yolo/requirements.lock /tmp/
RUN python /tmp/sdk_wheels.py pip install --require-hashes --no-deps -r /tmp/requirements.lock
COPY scripts/first-party-requirements.lock /tmp/
RUN python /tmp/sdk_wheels.py pip install --no-deps --require-hashes -r /tmp/first-party-requirements.lock
RUN python -m pip install --no-deps --no-build-isolation \
    "git+https://github.com/ultralytics/CLIP.git@7ffa84b3bfa40c42ecc1c77147a855e69cb2dd40"
COPY plugins/inference/ultralytics-yolo/ /tmp/ultralytics-yolo/
RUN python -m pip wheel --no-deps --no-build-isolation -w /tmp/wheels /tmp/ultralytics-yolo \
    && python -m pip install --no-deps /tmp/wheels/yoao_ultralytics_yolo_plugin-*.whl \
    && python -c "import torch,torchvision,ultralytics,pynvml; assert torch.__version__ == '2.14.1+cu132'; assert torchvision.__version__ == '0.29.1+cu132'; assert ultralytics.__version__ == '8.4.183'" \
    && rm -rf /tmp/ultralytics-yolo /tmp/wheels \
    && mkdir -p /app/checkpoints /app/.config/Ultralytics \
    && ln -sfn /app/checkpoints/weights /app/weights
ENV CUDA_VERSION=13.2
LABEL io.yoao.plugin.manifest='{"manifest_schema":"yoao-extension-manifest/v1","extension_point":"inference","plugin_id":"ultralytics-yolo","version":"1.1.0","display_name":"Ultralytics YOLO","description":"YOLO (Ultralytics) inference plugin for YOAO — det/seg/pose/obb multi-task, multi-series.","homepage":"https://github.com/YOAO-Labs/YOAO-Plugins/tree/main/plugins/inference/ultralytics-yolo","publisher":"YOAO Official","license":"AGPL-3.0-only","protocol_version":"yoao-inference/v2","entrypoint":["uvicorn","main:app","--host","0.0.0.0","--port","8003","--workers","1"],"capabilities":["inference","detection","segmentation","pose","obb","managed_models"],"resource":{"memory_mb":4096},"extension":{"execution_mode":"container","models":[{"id":"detect","task":"detect","is_interactive":false,"supported_prompts":["none"],"supported_inputs":["full_image","crop"],"supported_geometric_outputs":["bbox"]},{"id":"segment","task":"segment","is_interactive":false,"supported_prompts":["none"],"supported_inputs":["full_image","crop"],"supported_geometric_outputs":["polygon","mask_rle"]},{"id":"pose","task":"pose","is_interactive":false,"supported_prompts":["none"],"supported_inputs":["full_image","crop"],"supported_geometric_outputs":["keypoint"]},{"id":"obb","task":"obb","is_interactive":false,"supported_prompts":["none"],"supported_inputs":["full_image","crop"],"supported_geometric_outputs":["rotated_bbox"]}],"pools":{"models":{"cap":2}},"compute":{"device":"cuda","gpu_memory_mb":2048},"asset_manifest_sha256":"e8d9278a83750e4bc636d8a911cc9ec6f691eaf1f84b181a08f6defc5fa0cfc8","allowed_asset_sources":[],"managed_model_compatibility":[{"framework":"ultralytics","format":null,"runtime_device":"cuda"}]},"icon":"icon.svg"}'
LABEL io.yoao.plugin.icon='PHN2ZyBmaWxsPSIjZmZmZmZmIiByb2xlPSJpbWciIHZpZXdCb3g9IjAgMCAyNCAyNCIgeG1sbnM9Imh0dHA6Ly93d3cudzMub3JnLzIwMDAvc3ZnIj48dGl0bGU+VWx0cmFseXRpY3M8L3RpdGxlPjxwYXRoIGQ9Im0xMi43MzYgNy4zNDEtLjAwMiAyLjg5N2MuMDEyIDMuOTUzLTMuMTg4IDcuMTc3LTcuMDk4IDcuMTcxLTEuNTUzLS4wMDMtMi45NjctLjQ4LTQuMTEyLTEuMzEzIDIuMDU2IDMuNzI1IDUuOTk5IDYuMjQgMTAuNDggNi4yNDUgNi41MTEtLjAwMyAxMS44OTEtNS4zNDMgMTEuOTkyLTExLjkxbC0uMDAyLS4wMjdjLjAwNi0uMTUxIDAtMi45NTEuMDA2LTMuMDc1LS4wMS0zLjExNi0yLjUzOC01LjY3Ny01LjYzLTUuNjctMy4xMDUtLjAwNi01LjY0NSAyLjU0LTUuNjM0IDUuNjgzek01LjYyOSA0LjU3M0MyLjUyNSA0LjU3MyAwIDcuMTE4IDAgMTAuMjQ2czIuNTI1IDUuNjczIDUuNjMgNS42NzNjMy4xMDMgMCA1LjYyOS0yLjU0NSA1LjYyOS01LjY3M3MtMi41MjYtNS42NzMtNS42My01LjY3MyIvPjwvc3ZnPgo='
EXPOSE 8003
ENTRYPOINT ["uvicorn", "main:app", "--host", "0.0.0.0", "--port", "8003", "--workers", "1"]
