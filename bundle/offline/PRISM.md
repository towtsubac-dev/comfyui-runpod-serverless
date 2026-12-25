# PRISM INT8 cold-start comparison

Run from the repository root with Python 3.11+ and BuildKit.

```sh
python -m unittest discover -s bundle/offline
docker build -f bundle/offline/Dockerfile --target prism -t tela:prism .
docker build -f bundle/offline/Dockerfile --target prism-bundled -t tela:prism-bundled .
```

Use a separate test endpoint with zero minimum workers. Keep the GPU, prompt,
seed, frame count, audio and adapters identical. Start each comparison with a
fresh worker and empty writable model directory. Warm jobs reuse verified files.
Do not publish weights without checking redistribution rights.

| Image | TELA_PRISM_SOURCE | RunPod cached model |
|---|---|---|
| prism | download | none |
| prism | cache | OliviaRossi/Minimax-h3_Singularity-x-10Eros-Max_PRISM |
| prism-bundled | bundle | none |

The default prism mode is auto (local verified file, RunPod HF cache, then
pinned download). Strict cache mode fails on a miss to avoid counting downloads
as hits. Check repository size before enabling caching of multiple variants.
The bundled build needs space for the base image, a 20.3 GB download, split
parts and output layers. The runtime assembles the parts under TELA_MODELS.

Log tela_timings.checkpoint_source, checkpoint_s, prepare_s and process_s.
Checkpoint time overlaps encoder and VAE preparation. Compare total billed
worker time separately from queue delay and image pull using RunPod records.

## Private cache

Build from repository root using BuildKit with
`docker build --target prism-cache -f tela/Dockerfile -t tela:prism-cache .`.
Select twsub/Tela-PRISM-INT8 in the RunPod Model field with read-only HF
access after all four weights are present. Set TELA_PRISM_CACHE_REV to the
40-character commit selected by RunPod. Leave the production endpoint unchanged
until a fresh worker reports private-cache and all four model_verify_s entries.
Missing or corrupt files stop the job without a network fallback.

TELA_PRISM_VERIFY defaults to full. For the pinned PRIVATE_REV only, header
checks exact file sizes, 8-byte length fields and SHA-256 of every safetensors
header. It cannot detect same-size payload corruption. Use only on a trusted
cache. For an independent full audit, start a fresh worker in full mode.
