# Modified for Assist Hybrid. Copyright 2026 Domenico Mattia Latrofa. Apache-2.0.
# Build llama-cpp-python separately to avoid rebuilding.
# We always compile from source to maximize optimizations.
FROM debian:trixie-slim AS llama

ARG TARGETARCH
ARG GGML_NATIVE=ON

SHELL ["/bin/bash", "-o", "pipefail", "-c"]

WORKDIR /usr/src

RUN \
    apt-get update \
    && apt-get install -y --no-install-recommends \
        python3 \
        python3-pip \
        ca-certificates python3-dev \
        python3-venv \
        build-essential \
        cmake \
        ninja-build

RUN \
    python3 -m venv .venv \
    && .venv/bin/pip install --no-cache-dir --upgrade \
        wheel setuptools

COPY requirements.llama.txt ./

RUN \
    llama_cmake_args="-DCMAKE_BUILD_TYPE=Release -DGGML_NATIVE=${GGML_NATIVE}" \
    && if [[ "${TARGETARCH}" == "arm64" ]]; then \
        llama_cmake_args='-DCMAKE_BUILD_TYPE=Release -DGGML_NATIVE=OFF -DGGML_CPU_ARM_ARCH=armv8.2-a+fp16+dotprod'; \
    fi \
    && CMAKE_BUILD_PARALLEL_LEVEL=3 CMAKE_ARGS="${llama_cmake_args}" \
    .venv/bin/pip install --no-cache-dir \
    -r ./requirements.llama.txt

# -----------------------------------------------------------------------------

FROM debian:trixie-slim AS runtime

# Set shell
SHELL ["/bin/bash", "-o", "pipefail", "-c"]

# Install
WORKDIR /usr/src

COPY --from=llama /usr/src/.venv/ ./.venv/

COPY requirements.txt ./

RUN \
    apt-get update \
    && apt-get install -y --no-install-recommends \
        ca-certificates curl \
        python3 \
        python3-pip \
        libgomp1 \
    && .venv/bin/pip install --no-cache-dir \
        -r ./requirements.txt \
    && rm -rf /var/lib/apt/lists/*

COPY src/*.py ./
COPY src/benchmark.yaml ./
COPY src/templates/ ./templates/

FROM runtime AS standalone

ARG SCRIPT_AGENT_UID=1000
ARG SCRIPT_AGENT_GID=1000
ARG SCRIPT_AGENT_WITH_PARAKEET=false

COPY requirements.parakeet.txt ./
RUN case "$SCRIPT_AGENT_WITH_PARAKEET" in \
      true) .venv/bin/pip install --no-cache-dir --only-binary=:all: \
                -c requirements.txt -r requirements.parakeet.txt \
            && .venv/bin/pip check \
            && .venv/bin/python -c 'from sherpa_onnx import OfflineRecognizer; assert callable(OfflineRecognizer.from_transducer)' ;; \
      false) ;; \
      *) echo "SCRIPT_AGENT_WITH_PARAKEET must be true or false" >&2; exit 2 ;; \
    esac

ENV \
    PYTHONUNBUFFERED=1 \
    HF_HOME=/data/cache \
    HOME=/data \
    SCRIPT_AGENT_URI=tcp://0.0.0.0:10500 \
    SCRIPT_AGENT_HTTP_HOST=0.0.0.0 \
    SCRIPT_AGENT_HTTP_PORT=5000 \
    SCRIPT_AGENT_HASS_API=http://homeassistant.local:8123/api \
    SCRIPT_AGENT_HF_REPO=bartowski/google_gemma-4-E2B-it-GGUF \
    SCRIPT_AGENT_HF_FILENAME=google_gemma-4-E2B-it-Q5_K_M.gguf \
    SCRIPT_AGENT_TOOL_CALL_CACHE_SIZE=100 \
    SCRIPT_AGENT_LLAMA_STATE=/data/llama_state.bin \
    SCRIPT_AGENT_N_CTX=0 \
    SCRIPT_AGENT_N_CTX_OVERHEAD=128 \
    SCRIPT_AGENT_N_THREADS=0 \
    SCRIPT_AGENT_N_GPU_LAYERS=0 \
    SCRIPT_AGENT_MAX_TOKENS=128 \
    SCRIPT_AGENT_FLASH_ATTENTION=true \
    SCRIPT_AGENT_BENCHMARK_FIXTURE="" \
    SCRIPT_AGENT_OVERRIDES=/data/overrides.yaml \
    SCRIPT_AGENT_DEBUG=false

RUN install -d -o "$SCRIPT_AGENT_UID" -g "$SCRIPT_AGENT_GID" -m 0700 /data
COPY data_backup.py ./
COPY --chmod=755 docker-entrypoint /usr/local/bin/docker-entrypoint
USER ${SCRIPT_AGENT_UID}:${SCRIPT_AGENT_GID}
EXPOSE 5000 10500
VOLUME ["/data"]
HEALTHCHECK --start-period=10m --interval=30s --timeout=5s --retries=3 \
    CMD curl --fail --silent "http://127.0.0.1:${SCRIPT_AGENT_HTTP_PORT}/health" >/dev/null \
    && .venv/bin/python -c 'from socket import create_connection; create_connection(("127.0.0.1", 10500), 2).close()'
ENTRYPOINT ["/usr/local/bin/docker-entrypoint"]
CMD []
