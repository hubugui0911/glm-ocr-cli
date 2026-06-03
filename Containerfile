FROM docker.io/nvidia/cuda:13.0.0-devel-ubi9

WORKDIR /build

RUN dnf install -y git cmake gcc-c++ && dnf clean all

RUN git clone https://github.com/ggml-org/llama.cpp.git --depth 1 --branch b9010 .

RUN ln -sf /usr/local/cuda/lib64/stubs/libcuda.so /usr/lib64/libcuda.so.1

RUN cmake -B build \
    -DGGML_CUDA=ON \
    -DGGML_FLASH_ATTN=ON \
    -DCMAKE_BUILD_TYPE=Release \
    -DCMAKE_CUDA_ARCHITECTURES="120" \
  && cmake --build build --config Release -j$(nproc)

RUN mkdir -p /models

EXPOSE 8080

ENTRYPOINT ["/build/build/bin/llama-server"]
