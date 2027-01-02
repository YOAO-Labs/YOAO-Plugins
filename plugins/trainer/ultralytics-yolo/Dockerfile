# Build context: the YOAO-Plugins repository root.
FROM mirror.gcr.io/pytorch/pytorch:2.14.1-cuda13.2-cudnn9-runtime@sha256:c4ab67f95221a342dff0e8ca4543a7b8885f79f7a0029c0e2e39685d5eaf1722

LABEL io.yoao.plugin.manifest='{"manifest_schema":"yoao-extension-manifest/v1","extension_point":"trainer","plugin_id":"yoao.trainer.ultralytics-yolo","version":"1.0.0","display_name":"Ultralytics YOLO Trainer","description":"Official Ultralytics YOLO 8.4.183 detection and instance segmentation trainer plugin for YOAO.","homepage":"https://github.com/YOAO-Labs/YOAO-Plugins","publisher":"YOAO Official","license":"AGPL-3.0-only","protocol_version":"yoao-trainer/v1","entrypoint":["yoao-trainer-ultralytics-yolo"],"capabilities":["train","evaluate","preview","export_weights"],"resource":{"memory_mb":8192},"extension":{"framework_id":"ultralytics","framework_version":"8.4.183","requires_gpu":true,"python_version":">=3.11,<3.14","lockfile":"uv.lock","lockfile_sha256":"b028a37b83d21313330736fc7ef2c54a68c87144f0f145b01af64c69eced2dc6","target_artifacts":[{"os":"linux","arch":"amd64","device":"cuda","execution_mode":"uv_venv","python_version":">=3.11,<3.14","lockfile":"uv.lock","lockfile_sha256":"b028a37b83d21313330736fc7ef2c54a68c87144f0f145b01af64c69eced2dc6","entrypoint":["yoao-trainer-ultralytics-yolo"]},{"os":"linux","arch":"amd64","device":"cpu","execution_mode":"uv_venv","python_version":">=3.11,<3.14","lockfile":"uv.lock","lockfile_sha256":"b028a37b83d21313330736fc7ef2c54a68c87144f0f145b01af64c69eced2dc6","entrypoint":["yoao-trainer-ultralytics-yolo"]}]},"icon":"icon.svg"}'
LABEL io.yoao.plugin.icon='PHN2ZyBmaWxsPSIjZmZmZmZmIiByb2xlPSJpbWciIHZpZXdCb3g9IjAgMCAyNCAyNCIgeG1sbnM9Imh0dHA6Ly93d3cudzMub3JnLzIwMDAvc3ZnIj48dGl0bGU+VWx0cmFseXRpY3M8L3RpdGxlPjxwYXRoIGQ9Im0xMi43MzYgNy4zNDEtLjAwMiAyLjg5N2MuMDEyIDMuOTUzLTMuMTg4IDcuMTc3LTcuMDk4IDcuMTcxLTEuNTUzLS4wMDMtMi45NjctLjQ4LTQuMTEyLTEuMzEzIDIuMDU2IDMuNzI1IDUuOTk5IDYuMjQgMTAuNDggNi4yNDUgNi41MTEtLjAwMyAxMS44OTEtNS4zNDMgMTEuOTkyLTExLjkxbC0uMDAyLS4wMjdjLjAwNi0uMTUxIDAtMi45NTEuMDA2LTMuMDc1LS4wMS0zLjExNi0yLjUzOC01LjY3Ny01LjYzLTUuNjctMy4xMDUtLjAwNi01LjY0NSAyLjU0LTUuNjM0IDUuNjgzek01LjYyOSA0LjU3M0MyLjUyNSA0LjU3MyAwIDcuMTE4IDAgMTAuMjQ2czIuNTI1IDUuNjczIDUuNjMgNS42NzNjMy4xMDMgMCA1LjYyOS0yLjU0NSA1LjYyOS01LjY3M3MtMi41MjYtNS42NzMtNS42My01LjY3MyIvPjwvc3ZnPgo='
ENV DEBIAN_FRONTEND=noninteractive PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1 \
    PIP_NO_CACHE_DIR=1 PIP_DISABLE_PIP_VERSION_CHECK=1 \
    HOME=/tmp YOLO_CONFIG_DIR=/tmp/ultralytics MPLCONFIGDIR=/tmp/matplotlib \
    YOLO_AUTOINSTALL=false YOLO_OFFLINE=1 \
    OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 MKL_NUM_THREADS=4 \
    POLARS_MAX_THREADS=4 NUMEXPR_MAX_THREADS=4 \
    CUDA_VERSION=13.2

RUN apt-get update && apt-get install -y --no-install-recommends \
    ca-certificates fonts-dejavu-core fonts-noto-cjk libgl1 libglib2.0-0 python3.12-venv \
    && rm -rf /var/lib/apt/lists/*

RUN python -m venv --system-site-packages /opt/trainer-venv
ENV VIRTUAL_ENV=/opt/trainer-venv PATH=/opt/trainer-venv/bin:$PATH

WORKDIR /app
ARG YOAO_AUTO_PIP_MIRROR=1
ARG PIP_INDEX_URL
ARG PIP_EXTRA_INDEX_URL
ARG PIP_NO_INDEX
ARG PIP_FIND_LINKS
COPY scripts/sdk_wheels.py plugins/trainer/ultralytics-yolo/requirements.lock /tmp/
RUN python /tmp/sdk_wheels.py pip install --require-hashes --no-deps -r /tmp/requirements.lock

COPY scripts/plugin-sdk-requirements.lock /tmp/
RUN python /tmp/sdk_wheels.py pip install --no-deps --require-hashes -r /tmp/plugin-sdk-requirements.lock

COPY plugins/trainer/ultralytics-yolo/ /tmp/ultralytics-yolo-trainer/
RUN python -m pip wheel --no-deps --no-build-isolation -w /tmp/wheels /tmp/ultralytics-yolo-trainer \
    && python -m pip install --no-deps /tmp/wheels/yoao_trainer_ultralytics_yolo-*.whl \
    && cp /tmp/ultralytics-yolo-trainer/manifest.json /tmp/ultralytics-yolo-trainer/icon.svg /app/ \
    && python -c "import torch, torchvision, ultralytics, yoao_plugin_sdk, yoao_trainer_ultralytics; assert torch.__version__ == '2.14.1+cu132'; assert torchvision.__version__ == '0.29.1+cu132'; assert ultralytics.__version__ == '8.4.183'" \
    && rm -rf /tmp/ultralytics-yolo-trainer /tmp/wheels /tmp/requirements.lock \
    && groupadd --gid 10001 yoao \
    && useradd --uid 10001 --gid 10001 --home-dir /tmp --no-create-home --shell /usr/sbin/nologin yoao \
    && mkdir -p /tmp/ultralytics /tmp/matplotlib \
    && chown -R 10001:10001 /tmp/ultralytics /tmp/matplotlib \
    && chmod -R a+rX /opt/trainer-venv /app

USER 10001:10001

ENTRYPOINT ["yoao-trainer-ultralytics-yolo"]
