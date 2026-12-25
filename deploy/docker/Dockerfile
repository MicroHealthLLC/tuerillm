# TueriLLM container image. No CUDA toolkit inside: the binary loads libcuda.so at
# runtime, which the NVIDIA Container Toolkit mounts from the host driver.
#   docker build -f deploy/docker/Dockerfile -t tuerillm .
#   docker run --gpus all -p 8080:8080 -v tllm-models:/models -e TLLM_API_KEYS=team:sk-... tuerillm

FROM rust:1-bookworm AS build
WORKDIR /src
COPY . .
RUN cargo build --release --locked -p tuerillm && cp target/release/tuerillm /tuerillm

FROM gcr.io/distroless/cc-debian12:nonroot
COPY --from=build /tuerillm /usr/local/bin/tuerillm
ENV TLLM_MODELS=/models \
    TLLM_HUB_CACHE_DIR=/models \
    TLLM_LOG_FORMAT=json \
    TLLM_SERVER_HOST=0.0.0.0 \
    NVIDIA_VISIBLE_DEVICES=all \
    NVIDIA_DRIVER_CAPABILITIES=compute,utility
VOLUME ["/models"]
EXPOSE 8080
USER nonroot:nonroot
ENTRYPOINT ["/usr/local/bin/tuerillm"]
CMD ["serve"]
