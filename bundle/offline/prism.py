"""Isolated PRISM INT8 Tela smoke-test worker."""
from pathlib import Path
import subprocess, re
import worker as w

URL="https://huggingface.co/OliviaRossi/Minimax-h3_Singularity-x-10Eros-Max_PRISM/resolve/c3240ac4508f431899b663cb00062bfa49d4bdc6/PRISM_DMAD_PDMD_int8.safetensors"
original_command=w.command
original_prepare=w.prepare

def command(x,tmp):
    args=original_command(x,tmp)
    # PRISM distilled checkpoint, Euler, approximate beta(0.5,0.7) knots.
    args[args.index("--sampler"):args.index("--frames")]=[
        "--sampler","euler","--cfg","1.0","--shift","12/3","--steps","8",
        "--knots","1,0.8893981,0.7192856,0.5356855,0.3610839,0.2109082,0.0961767,0.024407,0"]
    return args

def prepare(ref,steps,quant,diagnostic,eros):
    assert eros and not ref and not diagnostic and quant=="int8" and steps==8
    pointer=subprocess.check_output(["curl","-fsSL","--max-time","30","--retry","2",URL.replace("/resolve/","/raw/")],text=True)
    digest=re.search(r"oid sha256:([a-f0-9]{64})",pointer)
    if not digest or "size 20284678584" not in pointer: raise ValueError("PRISM pointer")
    w.EXTRA["eros"]=[URL,digest.group(1)]
    return original_prepare(ref,steps,quant,diagnostic,eros)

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
