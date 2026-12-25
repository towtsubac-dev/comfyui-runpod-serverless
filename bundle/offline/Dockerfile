# Build from repository root with --target erosmax or --target prism.
FROM ghcr.io/towtsubac-dev/tela-h3@sha256:673ed2b85ac2fcad68c6fa6627c3843492ec666e9e5cc331a009e23a8036d809 AS erosmax
WORKDIR /app
COPY --link bundle/offline/worker.py tela/models.json /app/
ENTRYPOINT ["python","-u","/app/worker.py"]
CMD []

FROM erosmax AS prism
COPY --link bundle/offline/prism.py /app/
ENTRYPOINT ["python","-u","/app/prism.py"]
CMD []
