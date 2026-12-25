# Build from repository root with --target erosmax or --target prism.
FROM ghcr.io/towtsubac-dev/tela-h3@sha256:673ed2b85ac2fcad68c6fa6627c3843492ec666e9e5cc331a009e23a8036d809 AS erosmax
WORKDIR /app
COPY --link bundle/offline/worker.py tela/models.json /app/
ENTRYPOINT ["python","-u","/app/worker.py"]
CMD []

FROM erosmax AS prism
COPY --link bundle/offline/prism.py bundle/offline/checkpoint.py /app/
ENTRYPOINT ["python","-u","/app/prism.py"]
CMD []

# Split below the GHCR per-layer limit. Only verified parts reach the final image.
FROM prism AS weights
RUN mkdir /weights && python -c 'import checkpoint as c, worker as w; w.stream_model(c.URL,w.Path("/weights/prism"),c.SHA)' && \
    split -b 7500000000 -d -a 2 /weights/prism /weights/PRISM_DMAD_PDMD_int8.safetensors.part

FROM prism AS prism-bundled
COPY --link --from=weights /weights/*.part00 /opt/h3/diffusion_models/
COPY --link --from=weights /weights/*.part01 /opt/h3/diffusion_models/
COPY --link --from=weights /weights/*.part02 /opt/h3/diffusion_models/
ENV TELA_PRISM_SOURCE=bundle

FROM prism AS default
