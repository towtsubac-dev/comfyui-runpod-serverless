FROM python:3.12-slim-trixie AS runtime
RUN apt-get update && apt-get install -y --no-install-recommends ca-certificates curl ffmpeg libgomp1 && rm -rf /var/lib/apt/lists/*
RUN curl --retry 4 -fsSL https://github.com/sfumato-ai/tela/releases/download/v0.5.25/tela-linux-x86_64-cu128.tar.gz -o /tmp/t.tgz && echo "5a637c0274550dbd05b4815f882a1ee868700a0629ec0570342f71ca720c411b  /tmp/t.tgz" | sha256sum -c - && tar xzf /tmp/t.tgz -C /usr/local && rm /tmp/t.tgz && tela --help >/dev/null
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

FROM standard AS default
