"""Isolated PRISM INT8 Tela smoke-test worker."""
import worker as w

import checkpoint
from checkpoint import URL

original_command=w.command
original_prepare=w.prepare

def command(x,tmp):
    args=original_command(x,tmp)
    # PRISM distilled checkpoint, Euler, approximate beta(0.5,0.7) knots.
    args[args.index("--sampler"):args.index("--spark")]=[
        "--sampler","euler","--cfg","1.0","--shift","12/3","--steps","8",
        "--knots","1,0.8893981,0.7192856,0.5356855,0.3610839,0.2109082,0.0961767,0.024407,0"]
    return args

def prepare(ref,steps,quant,diagnostic,eros):
    assert eros and not ref and not diagnostic and quant=="int8" and steps==8
    revision=w.os.getenv("TELA_PRISM_CACHE_REV")
    if revision:
        return checkpoint.prepare_private(w,revision)
    # SHA-256 from the immutable Git LFS pointer at the pinned revision.
    w.EXTRA["eros"]=[URL,checkpoint.SHA]
    return original_prepare(ref,steps,quant,diagnostic,eros,stage_checkpoint=lambda: checkpoint.stage(w))

w.command=command
w.prepare=prepare

def handler(job):
    x=job["input"]
    if x.get("model")!="prism" or x.get("action") not in ("h3_generate","h3_t2v_generate","h3_first_last_generate","h3_extend_generate"):
        raise ValueError("Unsupported PRISM action")
    if x.get("continuation","i2v")!="i2v" or "reference_images" in x:
        raise ValueError("Ref2VA requires ComfyUI")
    # Reuse the merged-checkpoint path, without any Turbo adapter.
    result=w.handler({"input":dict(x,model="erosmax")})
    result["checkpoint"]=URL.split("/")[-1]
    return result

if __name__=="__main__":
    import runpod
    runpod.serverless.start({"handler":handler})
