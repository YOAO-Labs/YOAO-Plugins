# syntax=docker/dockerfile:1
# CUDA 12.8 + cuDNN 9 runtime, no Torch dependency. Build context: repository root.
FROM nvidia/cuda:12.8.1-cudnn-runtime-ubuntu22.04

ENV DEBIAN_FRONTEND=noninteractive \
    PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1

WORKDIR /app
RUN apt-get update && apt-get install -y --no-install-recommends \
        python3 python3-pip git curl ca-certificates libglib2.0-0 \
    && rm -rf /var/lib/apt/lists/*

ARG YOAO_AUTO_PIP_MIRROR=1
ARG PIP_INDEX_URL
ARG PIP_EXTRA_INDEX_URL
ARG PIP_NO_INDEX
ARG PIP_FIND_LINKS
ARG PIP_TRUSTED_HOST
COPY scripts/sdk_wheels.py /build/
COPY plugins/inference/onnxtools/requirements-build.txt plugins/inference/onnxtools/requirements-runtime.txt \
     plugins/inference/onnxtools/requirements-vcs.txt plugins/inference/onnxtools/requirements-supervision.txt \
     plugins/inference/onnxtools/install-headless-supervision.py /build/
RUN python3 /build/sdk_wheels.py pip install --require-hashes --no-deps -r /build/requirements-build.txt \
    && python3 /build/sdk_wheels.py pip install --require-hashes --no-deps --no-build-isolation -r /build/requirements-runtime.txt \
    && python3 /build/install-headless-supervision.py \
    && python3 -m pip install --no-deps --no-build-isolation -r /build/requirements-vcs.txt

COPY scripts/first-party-requirements.lock /tmp/
RUN python3 /build/sdk_wheels.py pip install --no-deps --require-hashes -r /tmp/first-party-requirements.lock
COPY plugins/inference/onnxtools/pyproject.toml plugins/inference/onnxtools/LICENSE plugins/inference/onnxtools/main.py \
     plugins/inference/onnxtools/predictor.py plugins/inference/onnxtools/schemas.py plugins/inference/onnxtools/attribute_schema.py \
     plugins/inference/onnxtools/handle_pool.py /build/yoao-onnxtools-plugin/
COPY plugins/inference/onnxtools/manifest.json plugins/inference/onnxtools/icon.svg plugins/inference/onnxtools/pretrained-model-assets.json /build/yoao-onnxtools-plugin/
COPY plugins/inference/onnxtools/scripts/create_plugin_manifest.py /build/yoao-onnxtools-plugin/scripts/
COPY plugins/inference/onnxtools/scripts/validate_managed_lifecycle.py /build/yoao-onnxtools-plugin/scripts/
RUN python3 -m pip install --no-build-isolation --no-deps /build/yoao-onnxtools-plugin \
    && python3 -m pip check \
    && rm -rf /build
COPY plugins/inference/onnxtools/scripts/validate_managed_lifecycle.py /app/scripts/
RUN mkdir -p /app/models
LABEL io.yoao.plugin.manifest='{"manifest_schema":"yoao-extension-manifest/v1","extension_point":"inference","plugin_id":"onnxtools","version":"1.0.0","display_name":"ONNX Tools","description":"Two-stage vehicle detection and attribute classification inference plugin built on onnxtools and ONNX Runtime.","homepage":"https://github.com/YOAO-Labs/YOAO-Plugins/tree/main/plugins/inference/onnxtools","publisher":"YOAO Official","license":"MIT","protocol_version":"yoao-inference/v2","entrypoint":["python3","-m","uvicorn","main:app","--host","0.0.0.0","--port","8004","--workers","1"],"capabilities":["inference","detection","classification"],"resource":{"memory_mb":2048},"extension":{"execution_mode":"container","models":[{"id":"vehicle-attr","task":"detect","is_interactive":false,"supported_prompts":["none"],"supported_inputs":["full_image","crop"],"supported_geometric_outputs":["bbox"]},{"id":"vehicle-detect","task":"detect","is_interactive":false,"supported_prompts":["none"],"supported_inputs":["full_image","crop"],"supported_geometric_outputs":["bbox"]},{"id":"vehicle-attr-classify","task":"classify","is_interactive":false,"supported_prompts":["none"],"supported_inputs":["full_image","crop"],"supported_geometric_outputs":[]}],"pools":{"pipeline":{"cap":1},"detector":{"cap":1},"va":{"cap":1}},"compute":{"device":"cuda","gpu_memory_mb":2048},"asset_manifest_sha256":"5260902edaa46bbcde22dd3ac9f9d791d82a99d072501f41109236f563ff944c","allowed_asset_sources":[],"managed_model_compatibility":[]},"icon":"icon.svg"}'
LABEL io.yoao.plugin.icon='PHN2ZyBmaWxsPSIjOTNjNWZkIiByb2xlPSJpbWciIHZpZXdCb3g9IjAgMCAyNCAyNCIgeG1sbnM9Imh0dHA6Ly93d3cudzMub3JnLzIwMDAvc3ZnIj48dGl0bGU+T05OWDwvdGl0bGU+PHBhdGggZD0iTTIzLjAzMjUgMTEuMjk2M2MtLjA1MDMgMC0uMTAwNiAwLS4xNTA4LjAxMjZsLTQuMDIxLTcuNDM4N2MuMDc1NC0uMTM4My4xMTMxLS4yODkuMTEzMS0uNDUyNCAwLS41NDAzLS40Mzk4LS45Njc1LS45Njc1LS45Njc1LS4yNzY1IDAtLjUyNzguMTEzLS43MDM3LjMwMTVMOS4yODYgMS4xNTZDOS4yMzU3LjY3ODUgOC44MjEuMzAxNiA4LjMxODQuMzAxNmMtLjUyNzcgMC0uOTY3NS40Mzk4LS45Njc1Ljk2NzUgMCAuMTYzNC4wMzc3LjMxNDEuMTEzLjQ1MjRsLTYuMjQ1IDguOTU5MWMtLjA3NTMtLjAyNTEtLjE2MzMtLjAzNzctLjI1MTMtLjAzNzctLjU0MDMgMC0uOTY3NS40Mzk4LS45Njc1Ljk2NzYgMCAuNTQwMy40Mzk4Ljk2NzUuOTY3NS45Njc1aC4wMzc3bDMuMzY3NiA4LjMzMDljLS4wNTAzLjEyNTctLjA4OC4yNjM5LS4wODguNDAyIDAgLjU0MDQuNDM5OC45Njc2Ljk2NzYuOTY3Ni4yNzY0IDAgLjUyNzctLjExMy43MDM2LS4zMDE1bDEwLjExNTIuOTkyNmMuMTAwNS40MjczLjQ5LjcyODguOTQyNC43Mjg4LjU0MDMgMCAuOTY3Ni0uNDM5OC45Njc2LS45Njc1IDAtLjIzODgtLjA4OC0uNDY1LS4yMjYyLS42MjgzbDUuMTE0MS04Ljg3MTJjLjA1MDMuMDEyNi4xMDA1LjAxMjYuMTYzNC4wMTI2LjU0MDMgMCAuOTY3NS0uNDM5OC45Njc1LS45Njc2IDAtLjU0MDMtLjQyNzItLjk4LS45Njc1LS45OHpNMTcuMjI3MiA0LjAyMWMuMTEzMS4xNTA4LjI3NjUuMjY0LjQ1MjQuMzI2N2wtMS41MzMgMTEuNTcyOGMtLjEwMDUuMDI1Mi0uMTg4NS4wNTAzLS4yNzY0LjEwMDVMNy40NTEzIDguNzA4Yy4wMjUxLS4wNzU0LjAzNzctLjE2MzQuMDM3Ny0uMjUxNCAwLS4wNjI4LS4wMTI2LS4xMjU2LS4wMTI2LS4xODg0em00Ljg3NTQgOC41MDY4bC01LjE3NyAzLjU1NmExLjEwNSAxLjEwNSAwIDAgMC0uMTI1Ni0uMDc1M0wxOC4zNDU1IDQuMzM1aC4wMTI2bDMuOTQ1NiA3LjI4OGMtLjE1MDguMTc1OS0uMjM4OC4zODk1LS4yMzg4LjY0MDggMCAuMTAwNS4wMTI2LjE4ODUuMDM3Ny4yNjM4ek02LjM4MzIgNy41MDE2Yy0uNDY0OS4wNzU0LS44MjkzLjQ3NzUtLjgyOTMuOTU1di4wNjI4bC0zLjQ1NTUgMi4wNDgxIDUuMzc4LTcuNzAyNnptLjM1MTkgMS45MWMuMTI1Ni0uMDI1Mi4yNTEzLS4wODguMzUxOC0uMTYzNGw4LjM1NiA3LjI2MjhjLS4wMzc3LjExMy0uMDYyOC4yMjYyLS4wNjI4LjM1MTh2LjA1MDNsLTkuMzExIDMuODQ1Yy0uMTM4Mi0uMjAxLS4zNTE4LS4zNTE4LS42MDMxLS40MDJ6bTguODk2MyA4LjExNzJjLjEyNTcuMTM4Mi4zMDE2LjI1MTMuNTAyNi4yODlsLjQ2NSA0LjA0NmMtLjIwMS4xMDA2LS4zNTE5LjI2NC0uNDUyNC40NTI0bC05LjgxMzYtLjk1NXptMS4xNDM1LjIxMzZjLjMyNjctLjE2MzMuNTQwMy0uNDkuNTQwMy0uODY3IDAtLjA4OC0uMDEyNi0uMTYzNC0uMDM3Ny0uMjUxM2w0LjczNzItMy4yNTQ1LTQuOCA4LjMzMXptLjI1MTMtMTQuMzQ5N2wtOS44ODkgNC4zMS0uMTEzMS0uMDc1NSAxLjI1NjUtNS4zOTA2aC4wMzc3Yy4zMzkzIDAgLjY0MDktLjE3NTkuODE2OC0uNDM5N2w3Ljg5MSAxLjU3MDZ6TTEuOTM1IDExLjYxMDVjMC0uMDYyOS0uMDEyNi0uMTI1Ny0uMDEyNi0uMTg4NWwzLjkwNzktMi4yOTk1Yy4wNzU0LjA3NTQuMTYzMy4xNTA4LjI2MzguMjAxTDQuODI1MiAyMC4yNDNsLTMuMjA0My03LjkwMzZjLjE4ODUtLjE3Ni4zMTQyLS40Mzk4LjMxNDItLjcyODhaIi8+PC9zdmc+Cg=='
EXPOSE 8004
ENTRYPOINT ["python3", "-m", "uvicorn", "main:app", "--host", "0.0.0.0", "--port", "8004", "--workers", "1"]
