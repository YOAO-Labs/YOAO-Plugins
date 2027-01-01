# Build context: YOAO-Plugins repository root. Initialize the pinned submodule first.
FROM ghcr.io/astral-sh/uv:0.11.29@sha256:eb2843a1e56fd9e30c7276ce1a52cba86e64c7b385f5e3279a0e08e02dd058fc AS uv
FROM nvidia/cuda:12.8.0-cudnn-devel-ubuntu22.04@sha256:2a015be069bda4de48d677b6e3f271a2794560c7d788a39a18ecf218cae0751d

ARG USE_CUDA=1
ARG TORCH_ARCH="8.0;8.6;8.9;9.0"
ENV DEBIAN_FRONTEND=noninteractive PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1 \
    PIP_NO_CACHE_DIR=1 PIP_DISABLE_PIP_VERSION_CHECK=1 HF_HOME=/app/.cache/huggingface \
    AM_I_DOCKER=True BUILD_WITH_CUDA=${USE_CUDA} TORCH_CUDA_ARCH_LIST=${TORCH_ARCH} \
    MAX_JOBS=2 CMAKE_BUILD_PARALLEL_LEVEL=2 OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 \
    CUDA_HOME=/usr/local/cuda PATH=/opt/python/cpython-3.12.11-linux-x86_64-gnu/bin:${PATH}
WORKDIR /app
RUN printf '%s\n' \
    'deb https://snapshot.ubuntu.com/ubuntu/20250604T000000Z/ jammy main universe' \
    'deb https://snapshot.ubuntu.com/ubuntu/20250604T000000Z/ jammy-updates main universe' \
    > /tmp/ubuntu-snapshot.list \
    && apt-get -o Dir::Etc::sourcelist=/tmp/ubuntu-snapshot.list -o Dir::Etc::sourceparts=- -o Acquire::Check-Valid-Until=false update \
    && apt-get -o Dir::Etc::sourcelist=/tmp/ubuntu-snapshot.list -o Dir::Etc::sourceparts=- -o Acquire::Check-Valid-Until=false install -y --no-install-recommends \
    ca-certificates ninja-build gcc g++ patch libgl1 libglib2.0-0 \
    && rm -rf /var/lib/apt/lists/* /tmp/ubuntu-snapshot.list
COPY --from=uv /uv /usr/local/bin/uv
RUN uv python install --install-dir /opt/python --no-bin 3.12.11 \
    && python3.12 -m venv /opt/sam3-venv
ENV VIRTUAL_ENV=/opt/sam3-venv PATH=/opt/sam3-venv/bin:${PATH}
ARG YOAO_AUTO_PIP_MIRROR=1
ARG PIP_INDEX_URL
ARG PIP_EXTRA_INDEX_URL
ARG PIP_NO_INDEX
ARG PIP_FIND_LINKS
COPY scripts/sdk_wheels.py /tmp/
COPY plugins/inference/sam3/build-requirements.lock plugins/inference/sam3/cuda-requirements.lock \
     plugins/inference/sam3/requirements.lock plugins/inference/sam3/fairscale-requirements.lock /tmp/
RUN python3.12 /tmp/sdk_wheels.py pip install --no-deps --require-hashes -r /tmp/build-requirements.lock \
    && python3.12 /tmp/sdk_wheels.py pip install --no-deps --require-hashes -r /tmp/cuda-requirements.lock \
    && python3.12 /tmp/sdk_wheels.py pip install --no-build-isolation --no-deps --require-hashes -r /tmp/requirements.lock \
    && python3.12 /tmp/sdk_wheels.py pip install --no-build-isolation --no-deps --require-hashes -r /tmp/fairscale-requirements.lock
COPY scripts/first-party-requirements.lock /tmp/
RUN python3.12 /tmp/sdk_wheels.py pip install --no-deps --require-hashes -r /tmp/first-party-requirements.lock
COPY plugins/inference/sam3/ /tmp/sam3-plugin/
RUN test -f /tmp/sam3-plugin/vendor/sam3/pyproject.toml \
    && patch --batch --forward --fuzz=0 -d /tmp/sam3-plugin/vendor/sam3 -p1 < /tmp/sam3-plugin/patches/0001-request-scoped-autocast.patch \
    && python -m pip install --no-deps --no-build-isolation /tmp/sam3-plugin/vendor/sam3 \
    && python -m pip wheel --no-deps --no-build-isolation -w /tmp/wheels /tmp/sam3-plugin \
    && python -m pip install --no-deps /tmp/wheels/yoao_sam3_plugin-*.whl \
    && python -c "import sys,torch,torchvision; assert sys.version_info[:2] == (3, 12); assert torch.__version__.split('+')[0] == '2.7.1'; assert torchvision.__version__.split('+')[0] == '0.22.1'" \
    && mkdir -p /app/checkpoints /app/scripts \
    && cp /tmp/sam3-plugin/scripts/* /app/scripts/ \
    && rm -rf /tmp/sam3-plugin /tmp/wheels
ENV HOME=/tmp
LABEL io.yoao.plugin.manifest='{"manifest_schema":"yoao-extension-manifest/v1","extension_point":"inference","plugin_id":"sam3","version":"1.1.0","display_name":"SAM 3","description":"GPU-only SAM 3 and SAM 3.1 inference plugin for text detection, segmentation, interactive segmentation, and video tracking.","homepage":"https://github.com/YOAO-Labs/YOAO-Plugins/tree/main/plugins/inference/sam3","publisher":"YOAO Official","license":"MIT","protocol_version":"yoao-inference/v2","entrypoint":["uvicorn","main:app","--host","0.0.0.0","--port","8002","--workers","1"],"capabilities":["inference","detection","segmentation","interactive","video_tracking"],"resource":{"memory_mb":8192},"extension":{"execution_mode":"container","models":[{"id":"sam3-detection","task":"detect","is_interactive":false,"supported_prompts":["text"],"supported_inputs":["full_image","crop"],"supported_geometric_outputs":["bbox"]},{"id":"sam3-segmentation","task":"segment","is_interactive":false,"supported_prompts":["text"],"supported_inputs":["full_image","crop"],"supported_geometric_outputs":["bbox","polygon"]},{"id":"sam3-interactive-seg","task":"interactive_seg","is_interactive":true,"supported_prompts":["point","interactive_box","mask","scribble","exemplar"],"supported_inputs":["point_prompt","bbox_prompt","mask_prompt","scribble_prompt","full_image"],"supported_geometric_outputs":["polygon","mask"]},{"id":"sam3-video-tracker","task":"tracker","is_interactive":true,"supported_prompts":["text"],"supported_inputs":["video","bbox_prompt"],"supported_geometric_outputs":["bbox","polygon","mask"]},{"id":"sam3-video-interactive-tracker","task":"tracker","is_interactive":true,"supported_prompts":["point","interactive_box","correction_frame"],"supported_inputs":["video","point_prompt","bbox_prompt","mask_prompt"],"supported_geometric_outputs":["bbox","polygon","mask"]}],"pools":{"image":{"cap":1},"multiplex_video":{"cap":1},"pvs_video":{"cap":1}},"compute":{"device":"cuda","gpu_memory_mb":8192},"asset_manifest_sha256":"7304db5f590549d15a21cbe8676c19111ed950e9682287c4ef0b8261ef4611c5","allowed_asset_sources":[],"managed_model_compatibility":[]},"icon":"icon.svg"}'
LABEL io.yoao.plugin.icon='PHN2ZyBmaWxsPSIjYTc4YmZhIiByb2xlPSJpbWciIHZpZXdCb3g9IjAgMCAyNCAyNCIgeG1sbnM9Imh0dHA6Ly93d3cudzMub3JnLzIwMDAvc3ZnIj48dGl0bGU+TWV0YTwvdGl0bGU+PHBhdGggZD0iTTYuOTE1IDQuMDNjLTEuOTY4IDAtMy42ODMgMS4yOC00Ljg3MSAzLjExM0MuNzA0IDkuMjA4IDAgMTEuODgzIDAgMTQuNDQ5YzAgLjcwNi4wNyAxLjM2OS4yMSAxLjk3M2E2LjYyNCA2LjYyNCAwIDAgMCAuMjY1Ljg2IDUuMjk3IDUuMjk3IDAgMCAwIC4zNzEuNzYxYy42OTYgMS4xNTkgMS44MTggMS45MjcgMy41OTMgMS45MjcgMS40OTcgMCAyLjYzMy0uNjcxIDMuOTY1LTIuNDQ0Ljc2LTEuMDEyIDEuMTQ0LTEuNjI2IDIuNjYzLTQuMzJsLjc1Ni0xLjMzOS4xODYtLjMyNWMuMDYxLjEuMTIxLjE5Ni4xODMuM2wyLjE1MiAzLjU5NWMuNzI0IDEuMjEgMS42NjUgMi41NTYgMi40NyAzLjMxNCAxLjA0Ni45ODcgMS45OTIgMS4yMiAzLjA2IDEuMjIgMS4wNzUgMCAxLjg3Ni0uMzU1IDIuNDU1LS44NDNhMy43NDMgMy43NDMgMCAwIDAgLjgxLS45NzNjLjU0Mi0uOTM5Ljg2MS0yLjEyNy44NjEtMy43NDUgMC0yLjcyLS42ODEtNS4zNTctMi4wODQtNy40NS0xLjI4Mi0xLjkxMi0yLjk1Ny0yLjkzLTQuNzE2LTIuOTMtMS4wNDcgMC0yLjA4OC40NjctMy4wNTMgMS4zMDgtLjY1Mi41Ny0xLjI1NyAxLjI5LTEuODIgMi4wNS0uNjktLjg3NS0xLjMzNS0xLjU0Ny0xLjk1OC0yLjA1Ni0xLjE4Mi0uOTY2LTIuMzE1LTEuMzAzLTMuNDU0LTEuMzAzem0xMC4xNiAyLjA1M2MxLjE0NyAwIDIuMTg4Ljc1OCAyLjk5MiAxLjk5OSAxLjEzMiAxLjc0OCAxLjY0NyA0LjE5NSAxLjY0NyA2LjQgMCAxLjU0OC0uMzY4IDIuOS0xLjgzOSAyLjktLjU4IDAtMS4wMjctLjIzLTEuNjY0LTEuMDA0LS40OTYtLjYwMS0xLjM0My0xLjg3OC0yLjgzMi00LjM1OGwtLjYxNy0xLjAyOGE0NC45MDggNDQuOTA4IDAgMCAwLTEuMjU1LTEuOThjLjA3LS4xMDkuMTQxLS4yMjQuMjExLS4zMjcgMS4xMi0xLjY2NyAyLjExOC0yLjYwMiAzLjM1OC0yLjYwMnptLTEwLjIwMS41NTNjMS4yNjUgMCAyLjA1OC43OTEgMi42NzUgMS40NDYuMzA3LjMyNy43MzcuODcxIDEuMjM0IDEuNTc5bC0xLjAyIDEuNTY2Yy0uNzU3IDEuMTYzLTEuODgyIDMuMDE3LTIuODM3IDQuMzM4LTEuMTkxIDEuNjQ5LTEuODEgMS44MTctMi40ODYgMS44MTctLjUyNCAwLTEuMDM4LS4yMzctMS4zODMtLjc5NC0uMjYzLS40MjYtLjQ2NC0xLjEzLS40NjQtMi4wNDYgMC0yLjIyMS42My00LjUzNSAxLjY2LTYuMDg4LjQ1NC0uNjg3Ljk2NC0xLjIyNiAxLjUzMy0xLjUzM2EyLjI2NCAyLjI2NCAwIDAgMSAxLjA4OC0uMjg1eiIvPjwvc3ZnPgo='
EXPOSE 8002
ENTRYPOINT ["uvicorn", "main:app", "--host", "0.0.0.0", "--port", "8002", "--workers", "1"]
