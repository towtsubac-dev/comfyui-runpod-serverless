import base64, hashlib, json, os, re, subprocess, tempfile, time
from pathlib import Path
from urllib.parse import urlparse
from functools import lru_cache

spec=json.loads(Path(__file__).with_name("models.json").read_text())
root=Path(os.getenv("TELA_MODELS","/models"))
dit,turbo=[Path(p).name for p in spec["pins"] if p.startswith(("diffusion_models/","loras/"))]

@lru_cache(maxsize=1)
def prepare():
    from huggingface_hub import hf_hub_download
    for name,digest in spec["pins"].items():
        print("Loading",name)
        path=hf_hub_download("Comfy-Org/MiniMax-H3",name,revision=spec["rev"],local_dir=root)
        with open(path,"rb") as f:
            if hashlib.file_digest(f,"sha256").hexdigest()!=digest:
                raise ValueError("Model digest mismatch")

def storage_host(url):
    u=urlparse(url)
    if (u.scheme!="https" or u.port not in (None,443) or u.username is not None
            or "\\" in u.netloc or u.fragment or not u.hostname):
        raise ValueError("Unapproved storage")
    return u.hostname

def fetch(url,path,limit):
    import requests
    host=storage_host(url)
    hf=bool(re.fullmatch(r"[a-z0-9][a-z0-9-]{0,63}\.s3\.hf\.co",host))
    if hf:
        if (path.suffix!=".safetensors" or not re.fullmatch(
                r"/[a-z0-9][a-z0-9-]{0,63}/loras/library/[a-z0-9][a-z0-9_-]{0,63}\.safetensors",
                urlparse(url).path)):
            raise ValueError("Invalid Hugging Face LoRA path")
    elif not host.endswith((".r2.cloudflarestorage.com",".amazonaws.com",".runpod.io")):
        raise ValueError("Unapproved storage")
    try:
        for hop in range(4):
            with requests.get(url,stream=True,allow_redirects=False,timeout=(8,60)) as r:
                if hf and r.status_code in (301,302,303,307,308):
                    url=r.headers["Location"]
                    dest=storage_host(url)
                    if dest not in (host,"cas-bridge.xethub.hf.co","huggingface.co",
                                     "cdn-lfs.hf.co","cdn-lfs-us-1.hf.co","cdn-lfs-eu-1.hf.co"):
                        raise ValueError()
                    continue
                if r.status_code!=200: raise ValueError()
                with path.open("wb") as f:
                    for chunk in r.iter_content(1048576):
                        if f.tell()+len(chunk)>limit: raise ValueError()
                        f.write(chunk)
                return
        raise ValueError()
    except Exception:
        raise ValueError("Signed file download failed") from None

def command(x,tmp):
    action=x["action"]
    if action not in ("h3_t2v_generate","h3_generate","h3_first_last_generate"): raise ValueError("action")
    w,h,n,seed=(x[k] for k in ("width","height","length","seed"))
    if not all(type(v)==int for v in (w,h,n,seed)) or not all(256<=v<=1024 and v%16==0 for v in (w,h)) or w*h>786432 or not 0<=seed<2**32 or n not in (76,124) or x.get("steps",8)!=8: raise ValueError("settings")
    p=x["prompt"].strip()
    if not 0<len(p)<=4000: raise ValueError("prompt")
    prompt=tmp/"prompt.txt"
    prompt.write_text(p)
    args=["tela","render","--checkpoint",dit,"--quant","dit=int8","--quant","text=int8","--quant","vae-video-dec=int8",
          "--lora",turbo+":1.0:fold","--sampler","euler","--cfg","1.0","--shift","6/3","--steps","8",
          "--knots","1.0,0.976744,0.947368,0.909091,0.857143,0.782609,0.666667,0.461538,0.0",
          "--frames",str(n),"--size",f"{w}x{h}","--seed",str(seed),"--audio","generate","--prompt","@"+str(prompt),"-o",str(tmp/"clip.mp4")]
    if action!="h3_t2v_generate":
        for key,flag in [("image","first"),("last_frame","last")]:
            if flag=="last" and action!="h3_first_last_generate": break
            target=tmp/(flag+".png")
            url=x.get(flag+"_frame_url")
            if url: fetch(url,target,16000000)
            else:
                data=base64.b64decode(x[key].split(",")[-1],validate=True)
                if len(data)>16000000: raise ValueError("frame")
                target.write_bytes(data)
            args.extend(["--"+flag+"-frame",str(target)])
    items=x.get("loras",[])
    if len(items)>5: raise ValueError("LoRA count")
    for i,item in enumerate(items):
        meta=item["registered"]
        s=float(item["strength"])
        size=meta["size"]
        if not -1.5<=s<=1.5 or not 0<size<=2147483648 or not re.fullmatch("[0-9a-f]{64}",meta["sha256"]): raise ValueError("LoRA metadata")
        target=tmp/f"adapter{i}.safetensors"
        fetch(meta["url"],target,size)
        with target.open("rb") as f:
            if target.stat().st_size!=size or hashlib.file_digest(f,"sha256").hexdigest()!=meta["sha256"]: raise ValueError("LoRA digest")
        args.extend(["--lora",f"{target}:{s}:branch"])
    return args

def handler(job):
    with tempfile.TemporaryDirectory() as folder:
        tmp=Path(folder)
        args=command(job["input"],tmp)
        start=time.monotonic()
        prepare()
        ready=time.monotonic()
        r=subprocess.run(args,timeout=750)
        if r.returncode: raise RuntimeError(f"Tela render exit {r.returncode}")
        path=tmp/"clip.mp4"
        if path.stat().st_size>7000000: raise ValueError("Preview clip too large")
        probe=subprocess.check_output(["ffprobe","-v","error","-show_entries","stream=codec_type,width,height,nb_frames","-of","json",str(path)])
        return {"outputs":[{"type":"video","filename":path.name,"data":base64.b64encode(path.read_bytes()).decode()}],
                "streams":json.loads(probe)["streams"],"load_s":ready-start,"render_s":time.monotonic()-ready}

if __name__=="__main__":
    import runpod
    runpod.serverless.start({"handler":handler})
