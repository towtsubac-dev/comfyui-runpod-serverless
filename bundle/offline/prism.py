"""Isolated PRISM INT8 Tela smoke-test worker."""
import worker as w

import checkpoint
from checkpoint import URL

original_command=w.command
original_prepare=w.prepare

# Inverse beta(0.5, 0.7) at i/steps, descending. Precomputed to avoid scipy on GPU workers.
KNOTS={
    6:"1,0.8360718,0.596807,0.3610839,0.1682878,0.0432233,0",
    8:"1,0.8893981,0.7192856,0.5356855,0.3610839,0.2109082,0.0961767,0.024407,0",
    12:"1,0.9370904,0.8360718,0.7192856,0.596807,0.4756162,0.3610839,0.2574951,0.1682878,0.0961767,0.0432233,0.0108773,0",
}

def command(x,tmp):
    steps=x.get("steps",8)
    if type(steps)!=int or steps not in KNOTS:
        raise ValueError("PRISM requires 6, 8 or 12 steps")
    # The shared merged-checkpoint builder supplies its own fixed schedule.
    args=original_command(dict(x,steps=8),tmp)
    # PRISM distilled checkpoint, Euler, approximate beta(0.5,0.7) knots.
    args[args.index("--sampler"):args.index("--spark")]=[
        "--sampler","euler","--cfg","1.0","--shift","12/3","--steps",str(steps),
        "--knots",KNOTS[steps]]
    return args

def prepare(ref,steps,quant,diagnostic,eros):
    assert eros and not ref and not diagnostic and quant=="int8" and steps in KNOTS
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
