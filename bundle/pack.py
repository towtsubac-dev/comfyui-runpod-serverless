"""Stream one pinned file at a time into bounded GHCR layers."""
import gzip, hashlib, json, os, subprocess, sys, tarfile, tempfile
from pathlib import Path
import requests

index=int(sys.argv[1])
spec=json.loads(Path("tela/models.json").read_text())
name,digest=list(spec["pins"].items())[index]
size=[20970379616,1956193000,27141342152,605254808,2811065184][index]
base=os.environ["BASE"]
image=base.split(":")[0]
prefix=image+":weights-"+os.environ["GITHUB_SHA"]+"-"+str(index)
url="https://huggingface.co/Comfy-Org/MiniMax-H3/resolve/"+spec["rev"]+"/"+name
chunk=7_500_000_000
sha=hashlib.sha256()
class Source:
    def read(self,n):
        data=resp.raw.read(n)
        sha.update(data)
        return data

with tempfile.TemporaryDirectory() as folder:
    layer=Path(folder)/"layer.tgz"
    for i,start in enumerate(range(0,size,chunk)):
        end=min(start+chunk,size)-1
        print("Packing",name,start,end,flush=True)
        headers={"Range":f"bytes={start}-{end}","Accept-Encoding":"identity"}
        with requests.get(url,headers=headers,stream=True,timeout=(30,180)) as resp:
            if resp.status_code==206:
                if resp.headers.get("Content-Range")!=f"bytes {start}-{end}/{size}":
                    raise RuntimeError("Unexpected byte range")
            elif resp.status_code!=200 or start!=0:
                raise RuntimeError(f"HF download HTTP {resp.status_code}")
            with layer.open("wb") as f,gzip.GzipFile(filename="",fileobj=f,mode="wb",compresslevel=1,mtime=0) as gz,tarfile.open(fileobj=gz,mode="w|",bufsize=1048576) as tar:
                info=tarfile.TarInfo(f"opt/h3/{name}.part{i:02d}" if size>chunk else "models/"+name)
                info.size=end-start+1
                tar.copybufsize=1048576
                tar.addfile(info,Source())
        final=end+1==size
        if final and sha.hexdigest()!=digest:
            raise RuntimeError("Invalid SHA256 for "+name)
        tag=prefix if final else prefix+"-part"+str(i)
        subprocess.run(["crane","append","--platform","linux/amd64","-b",base,"-f",str(layer),"-t",tag],check=True)
        base=tag
        layer.unlink()
print("SHA256 OK",name)
