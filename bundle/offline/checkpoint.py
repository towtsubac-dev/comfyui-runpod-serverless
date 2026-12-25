"""PRISM checkpoint sources. Never write into the RunPod mount."""
import hashlib
import json
import os
from pathlib import Path
import tempfile
import time

REPO="OliviaRossi/Minimax-h3_Singularity-x-10Eros-Max_PRISM"
REV="c3240ac4508f431899b663cb00062bfa49d4bdc6"
NAME="PRISM_DMAD_PDMD_int8.safetensors"
URL=f"https://huggingface.co/{REPO}/resolve/{REV}/{NAME}"
SHA="948e1d56621f5e76677d515939c716ebf85de8131e4e498013c87ec9e4edba46"

def cached_file():
    hub=Path(os.getenv("TELA_HF_HUB","/runpod-volume/huggingface-cache/hub"))
    repo=(hub/("models--"+REPO.replace("/","--"))).resolve()
    snapshots=repo/"snapshots"
    seen=set()
    for candidate in [repo/"blobs"/SHA,snapshots/REV/NAME,*snapshots.glob("*/"+NAME)]:
        try:
            path=candidate.resolve(strict=True)
            if path in seen or not path.is_relative_to(repo) or not path.is_file():
                continue
            seen.add(path)
            with path.open("rb") as f:
                if hashlib.file_digest(f,"sha256").hexdigest()==SHA:
                    return path
        except (OSError,RuntimeError):
            continue

def stage(w):
    dest=w.root/"diffusion_models"/NAME
    mode=os.getenv("TELA_PRISM_SOURCE","auto")
    if mode not in ("auto","download","cache","bundle"):
        raise ValueError("Invalid TELA_PRISM_SOURCE")
    started=time.monotonic()
    if mode=="bundle":
        state=w.prepare_file(("diffusion_models/"+NAME,SHA))
        source="bundle" if state!="cached" else "warm"
    elif verified(w,dest):
        source="warm"
    else:
        path=None if mode=="download" else cached_file()
        if path:
            with tempfile.TemporaryDirectory(dir=dest.parent) as directory:
                link=Path(directory)/NAME
                link.symlink_to(path)
                os.replace(link,dest)
            source="cache"
        elif mode=="cache":
            raise RuntimeError("Verified PRISM cache entry unavailable")
        else:
            w.stream_model(URL,dest,SHA)
            source="download"
        dest.with_suffix(".verified.json").write_text(json.dumps(w.identity(dest,SHA)))
    return dict(checkpoint=NAME,checkpoint_source=source,checkpoint_s=time.monotonic()-started)

def verified(w,dest):
    try:
        return json.loads(dest.with_suffix(".verified.json").read_text())==w.identity(dest,SHA)
    except (OSError,ValueError,RuntimeError):
        return False

# Exact file length, safetensors header length and header SHA-256 by full SHA.
# Only for the snapshot verified in full before enabling this mode.
PRIVATE_REV = "23756ac66e5ce8d2c298cf385cdba068c4b33469"
HEADERS = {
    "948e1d56621f5e76677d515939c716ebf85de8131e4e498013c87ec9e4edba46": (
        20284678584, 99312, "07d7f608e2d7d85be7dd26c83158401b8c5f55c1c71840cd6d92ba12918fbbca"),
    "bc2ced0fbea64757fa9acddccfc0b3f4819d1dcf1da6c124d690d368be283923": (
        27141342152, 181104, "dfe52485de6549d36206ddb18914072580d162f2e75c2dbd76b61e7a88875718"),
    "8e505d95dd1561d47abd43d4238fd40d9bb1ae9e147ed0a4cba778d76ae4db48": (
        605254808, 105520, "23fb27ab02c45d7c6f5dfe5c3255ef956a5a13853c869b784bf8de4a1537d06b"),
    "52a2c8c73583c86e4f41cdcce3a6ad0ea562987bc0bf3d60a0cef5f5c8e60c0e": (
        2811065184, 99512, "924832324df60052c8bca092f0e78d76fe82e9c6583d7fd1131c53e11876ff06"),
}

def verify_header(src, digest):
    if digest not in HEADERS:
        raise ValueError("Unrecognized PRISM weights")
    size, length, expected = HEADERS[digest]
    with src.open("rb") as f:
        if os.fstat(f.fileno()).st_size != size or f.read(8) != length.to_bytes(8,"little"):
            raise ValueError("Invalid safetensors size or header length")
        if hashlib.sha256(f.read(length)).hexdigest() != expected:
            raise ValueError("Invalid safetensors header")

def prepare_private(w, revision):
    """Use one immutable HF snapshot, including the encoder and both VAEs."""
    import re
    from concurrent.futures import ThreadPoolExecutor
    if not re.fullmatch("[0-9a-f]{40}",revision):
        raise ValueError("Expected pinned PRISM cache commit")
    mode=os.getenv("TELA_PRISM_VERIFY","full")
    if mode not in ("full","header") or (mode=="header" and revision!=PRIVATE_REV):
        raise ValueError("Unsupported PRISM verification mode or revision")
    hub=Path(os.getenv("TELA_HF_HUB","/runpod-volume/huggingface-cache/hub"))
    repo=(hub/"models--twsub--Tela-PRISM-INT8").resolve(strict=True)
    snapshot=repo/"snapshots"/revision
    name="diffusion_models/"+NAME
    pins={name:SHA,**{k:v for k,v in w.spec["pins"].items()
                      if k.startswith(("text_encoders/","vae/"))}}
    if len(pins)!=4:
        raise ValueError("Incomplete PRISM model manifest")
    w.root.mkdir(parents=True,exist_ok=True)
    os.environ.update(TELA_MODELS=str(w.root),HF_HUB_OFFLINE="1")
    print("Powered by MiniMax H3",flush=True)

    def verify(item):
        key,digest=item
        start=time.monotonic()
        src=(snapshot/key).resolve(strict=True)
        if not src.is_relative_to(repo) or not src.is_file():
            raise ValueError("Invalid cache path: "+key)
        dest=w.root/key
        marker=dest.with_suffix(".header.json" if mode=="header" else ".verified.json")
        before=w.identity(src,digest)
        try:
            if dest.is_symlink() and dest.samefile(src) and json.loads(marker.read_text())==before:
                return True,time.monotonic()-start
        except (ValueError,OSError):
            pass
        if mode=="header":
            verify_header(src,digest)
        else:
            with src.open("rb") as f:
                if hashlib.file_digest(f,"sha256").hexdigest()!=digest:
                    raise ValueError("Invalid cache digest: "+key)
        if before!=w.identity(src,digest):
            raise ValueError("Invalid cache digest: "+key)
        dest.parent.mkdir(parents=True,exist_ok=True)
        with tempfile.TemporaryDirectory(dir=dest.parent) as temp:
            link=Path(temp)/dest.name
            link.symlink_to(src)
            stamp=Path(temp)/marker.name
            stamp.write_text(json.dumps(before))
            os.replace(link,dest)
            os.replace(stamp,marker)
        return False,time.monotonic()-start

    with ThreadPoolExecutor(max_workers=3) as pool:
        results=dict(zip(pins,pool.map(verify,pins.items())))
    hits=sum(hit for hit,_ in results.values())
    metrics=dict(verification=mode,checkpoint_source="private-cache",checkpoint_s=results[name][1],
                 model_verify_s={k:t for k,(_,t) in results.items()})
    return hits,dict(checkpoint=NAME,metrics=metrics)
