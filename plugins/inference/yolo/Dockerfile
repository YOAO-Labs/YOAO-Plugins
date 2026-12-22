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
COPY plugins/inference/yolo/requirements.lock /tmp/
COPY scripts/fetch-contracts.py /tmp/fetch-contracts.py
RUN python -m pip install --require-hashes --no-deps -r /tmp/requirements.lock
# The named BuildKit context supplies local candidate artifacts; the manifest may
# alternatively be an explicit URL. Neither source implies a published release.
ARG CONTRACT_MANIFEST
ARG CONTRACT_MANIFEST_SHA256
ARG RUNTIME_WHEEL
ARG RUNTIME_SHA256
RUN --mount=type=bind,from=first-party-inputs,target=/first-party-inputs \
    test -n "$CONTRACT_MANIFEST" && test -n "$CONTRACT_MANIFEST_SHA256" \
    && test -n "$RUNTIME_WHEEL" && test -n "$RUNTIME_SHA256" \
    && python /tmp/fetch-contracts.py --manifest "$CONTRACT_MANIFEST" \
        --sha256 "$CONTRACT_MANIFEST_SHA256" --output /tmp/contracts \
        --package yoao-task-contract --package yoao-lifecycle-contract \
        --package yoao-protocol-v2 --package yoao-inference-contract \
        --package yoao-training-contract \
    && printf '%s  %s\n' "$RUNTIME_SHA256" "$RUNTIME_WHEEL" | sha256sum -c - \
    && python -m pip install --no-deps /tmp/contracts/*.whl "$RUNTIME_WHEEL" \
    && rm -rf /tmp/contracts
RUN python -m pip install --no-deps --no-build-isolation \
    "git+https://github.com/ultralytics/CLIP.git@7ffa84b3bfa40c42ecc1c77147a855e69cb2dd40"
COPY plugins/inference/yolo/ /tmp/yolo/
RUN python -m pip wheel --no-deps --no-build-isolation -w /tmp/wheels /tmp/yolo \
    && python -m pip install --no-deps /tmp/wheels/yoao_yolo_plugin-*.whl \
    && python -c "import torch,torchvision,ultralytics,pynvml; assert torch.__version__ == '2.14.1+cu132'; assert torchvision.__version__ == '0.29.1+cu132'; assert ultralytics.__version__ == '8.4.183'" \
    && rm -rf /tmp/yolo /tmp/wheels \
    && mkdir -p /app/checkpoints /app/.config/Ultralytics \
    && ln -sfn /app/checkpoints/weights /app/weights
ENV CUDA_VERSION=13.2
LABEL io.yoao.plugin.manifest='{"manifest_schema":"yoao-extension-manifest/v1","extension_point":"inference","plugin_id":"yolo","version":"0.1.0","display_name":"Ultralytics YOLO","description":"YOLO (Ultralytics) inference plugin for YOAO — det/seg/pose/obb multi-task, multi-series.","homepage":"https://github.com/YOAO-Labs/YOAO-Plugins/tree/main/plugins/inference/yolo","publisher":"YOAO Official","license":"AGPL-3.0-only","protocol_version":"yoao-inference/v2","entrypoint":["uvicorn","main:app","--host","0.0.0.0","--port","8003","--workers","1"],"capabilities":["inference","detection","segmentation","pose","obb","managed_models"],"resource":{"memory_mb":4096},"extension":{"execution_mode":"container","models":[{"id":"detect","task":"detect","is_interactive":false,"supported_prompts":["none"],"supported_inputs":["full_image","crop"],"supported_geometric_outputs":["bbox"]},{"id":"segment","task":"segment","is_interactive":false,"supported_prompts":["none"],"supported_inputs":["full_image","crop"],"supported_geometric_outputs":["polygon","mask_rle"]},{"id":"pose","task":"pose","is_interactive":false,"supported_prompts":["none"],"supported_inputs":["full_image","crop"],"supported_geometric_outputs":["keypoint"]},{"id":"obb","task":"obb","is_interactive":false,"supported_prompts":["none"],"supported_inputs":["full_image","crop"],"supported_geometric_outputs":["rotated_bbox"]}],"pools":{"models":{"cap":2}},"compute":{"device":"cuda","gpu_memory_mb":2048},"asset_manifest_sha256":"e8d9278a83750e4bc636d8a911cc9ec6f691eaf1f84b181a08f6defc5fa0cfc8","allowed_asset_sources":[],"managed_model_compatibility":[{"framework":"ultralytics","format":null,"runtime_device":"cuda"}]}}'
EXPOSE 8003
ENTRYPOINT ["uvicorn", "main:app", "--host", "0.0.0.0", "--port", "8003", "--workers", "1"]
