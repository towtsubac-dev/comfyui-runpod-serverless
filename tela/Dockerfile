FROM python:3.12-slim-trixie AS runtime
RUN apt-get update && apt-get install -y --no-install-recommends ca-certificates curl ffmpeg libgomp1 && rm -rf /var/lib/apt/lists/*
RUN curl --retry 4 -fsSL https://github.com/sfumato-ai/tela/releases/download/v0.6.3/tela-linux-x86_64-cu128.tar.gz -o /tmp/t.tgz && echo "d96497dcbb8c9d11392de5737e4914a652366796f8f5e2db6816a799f9eef363  /tmp/t.tgz" | sha256sum -c - && mkdir /opt/tela-release && tar xzf /tmp/t.tgz -C /opt/tela-release && cp -a /opt/tela-release/. /usr/local/ && rm /tmp/t.tgz && tela --help >/dev/null
RUN pip install --no-cache-dir runpod==1.12.0 'huggingface_hub>=1.0,<2'
WORKDIR /app
ENV TELA_MODELS=/models HF_HOME=/cache PYTHONUNBUFFERED=1 NVIDIA_DRIVER_CAPABILITIES=compute,utility,video
FROM runtime AS standard
COPY . .
RUN python -m unittest
CMD ["python","worker.py"]

# Build with repository root as context. Requires a complete RunPod HF mount.
FROM runtime AS prism-cache
COPY bundle/offline/worker.py bundle/offline/prism.py bundle/offline/checkpoint.py bundle/offline/NOTICE tela/models.json lora_url_policy.py /app/
ENV TELA_PRISM_CACHE_REV=required
ENTRYPOINT ["python","-u","/app/prism.py"]
CMD []


# Keep the deployed cache worker, CRF16 encoder and checkpoint unchanged.
FROM ghcr.io/towtsubac-dev/tela-h3@sha256:f3689f9de47261aa6fdd1d46a3c8d06762407869c8292c8cb51d2bf4839128ba AS prism-upgrade
COPY --from=runtime /opt/tela-release/ /usr/local/
RUN tela --help && python -c "import prism,runpod,lora_url_policy,checkpoint; assert prism.w.PRISM_OUTPUT"
FROM standard AS default
