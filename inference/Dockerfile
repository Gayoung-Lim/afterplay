
# Stage 1: Build llama.cpp
FROM public.ecr.aws/lambda/python:3.12 AS builder

RUN dnf install -y \
    git \
    gcc \
    gcc-c++ \
    cmake \
    make \
    && dnf clean all

ARG LLAMA_CPP_REF=b9222

RUN git clone \
    --depth 1 \
    --branch ${LLAMA_CPP_REF} \
    https://github.com/ggml-org/llama.cpp.git \
    /build/llama.cpp

RUN cmake \
    -S /build/llama.cpp \
    -B /build/llama.cpp/build \
    -DCMAKE_BUILD_TYPE=Release \
    -DCMAKE_INSTALL_PREFIX=/opt/llama \
    -DBUILD_SHARED_LIBS=OFF \
    -DGGML_NATIVE=OFF \
    -DGGML_CUDA=OFF \
    -DGGML_BACKEND_DL=OFF \
    -DLLAMA_OPENSSL=OFF \
    -DLLAMA_BUILD_COMMON=ON \
    -DLLAMA_BUILD_SERVER=ON \
    -DLLAMA_BUILD_TOOLS=ON \
    -DLLAMA_BUILD_TESTS=OFF \
    -DLLAMA_BUILD_EXAMPLES=OFF \
    -DLLAMA_BUILD_UI=OFF \
    -DLLAMA_USE_PREBUILT_UI=OFF

RUN cmake --build /build/llama.cpp/build \
    --config Release \
    --target llama-server \
    -j 4


# Stage 2: Download model files
FROM public.ecr.aws/lambda/python:3.12 AS models

ENV HF_HOME=/tmp/huggingface

RUN pip install --no-cache-dir huggingface_hub

COPY download_models.py /tmp/download_models.py

RUN python /tmp/download_models.py \
    && rm -rf /opt/models/qwen/.cache \
              /opt/models/sentiment/.cache \
              /tmp/huggingface

# Stage 3: Lambda runtime
FROM public.ecr.aws/lambda/python:3.12

RUN dnf install -y libgomp libstdc++ \
    && dnf clean all

COPY --from=builder \
    /build/llama.cpp/build/bin/llama-server \
    /opt/llama/bin/llama-server

COPY --from=models /opt/models /opt/models

COPY requirements.txt ${LAMBDA_TASK_ROOT}/

RUN pip install --no-cache-dir \
    -r ${LAMBDA_TASK_ROOT}/requirements.txt \
    --target ${LAMBDA_TASK_ROOT}

COPY . ${LAMBDA_TASK_ROOT}/

RUN chmod -R a+rX /opt/models /opt/llama

ENV HF_HUB_OFFLINE=1
ENV TRANSFORMERS_OFFLINE=1
ENV HF_HOME=/tmp/huggingface
ENV TOKENIZERS_PARALLELISM=false

RUN python -m compileall -q ${LAMBDA_TASK_ROOT}

RUN /opt/llama/bin/llama-server --version

RUN test -f /opt/models/qwen/model.gguf \
    && test -f /opt/models/sentiment/config.json \
    && test -f /opt/models/sentiment/tokenizer.json \
    && test -f /opt/models/sentiment/onnx/model_quantized.onnx

RUN python -c "import onnxruntime, numpy, tokenizers, pydantic, requests, boto3"

CMD ["handler.lambda_handler"]

