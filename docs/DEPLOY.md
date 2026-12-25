# Deployment

TueriLLM is one binary with no CUDA toolkit dependency. It needs an NVIDIA driver on the host, and in containers the NVIDIA Container Toolkit, which mounts `libcuda.so` into the container.

## Kubernetes (Helm)

```bash
helm install llm deploy/helm/tuerillm \
  --set gpus=2 \
  --set apiKeys[0]="team-a:$(openssl rand -hex 24)" \
  --set hfTokenSecret=hf-token            # only for gated repos
```

- Requests `nvidia.com/gpu` (NVIDIA device plugin or GPU Operator). Set `runtimeClassName: nvidia` if your cluster needs it.
- An init container runs `tuerillm serve --pull-only` to fill the model PVC before the server starts. With a ReadWriteMany storage class, replicas share one download.
- Config lives in a ConfigMap (`values.config`). Any key can be overridden with `env:` (`TLLM_ENGINE_MAX_SEQS`, ...).
- API keys come from a Secret mounted as `server.api_keys_file`. To rotate, update the Secret and roll the pods (or send SIGHUP).
- Probes: startup `/healthz` (allows long model loads), readiness `/readyz` (turns false the moment SIGTERM arrives, so traffic drains), liveness `/healthz`.
- Set `terminationGracePeriodSeconds` above `server.shutdown_grace_secs`.
- The Ingress disables proxy buffering so streams flow, and allows 15-minute requests.
- `serviceMonitor.enabled=true` turns on Prometheus Operator scraping.

## Docker

```bash
docker build -f deploy/docker/Dockerfile -t tuerillm .
docker run --gpus all -p 8080:8080 -v tllm-models:/models \
  -e TLLM_API_KEYS="team-a:sk-..." \
  tuerillm serve --model glimmer=unsloth/Muse-Glimmer-1.5-30B-GGUF:Q8_0
```

The image is distroless and runs as non-root. Logs are JSON by default. `/models` is a volume.

## VM / bare metal

```bash
sudo install -m 0755 target/release/tuerillm /usr/local/bin/
sudo useradd --system --home /var/lib/tuerillm --create-home tuerillm
sudo tuerillm -c /etc/tuerillm/config.toml setup
sudo cp deploy/systemd/tuerillm.service /etc/systemd/system/
sudo systemctl enable --now tuerillm
```

`systemctl reload tuerillm` re-reads the API key file. `LimitMEMLOCK=infinity` allows pinned host memory for expert offload.

## Air-gapped

Pull on a connected machine (`tuerillm pull ...`), copy `~/.tuerillm/models` to the target, and set `hub.offline = true`. Use `hub.endpoint` for an internal Hugging Face mirror.

## Sizing

Run `tuerillm plan <model> --simulate <gpus>` before buying or scheduling hardware. It reads only GGUF headers.
