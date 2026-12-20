import hashlib, tempfile, unittest
from pathlib import Path
from unittest.mock import patch
import worker

class Test(unittest.TestCase):
    def test_jobs(self):
        with tempfile.TemporaryDirectory() as d:
            x=dict(action="h3_t2v_generate",width=768,height=432,length=76,seed=42,prompt="hello")
            self.assertIn("768x432",worker.command(x,Path(d)))
            x.update(action="h3_generate",image="YWJj")
            self.assertIn("--first-frame",worker.command(x,Path(d)))
            x["loras"]=[dict(strength=.7,registered=dict(id="style_1",url="test",size=3,sha256=hashlib.sha256(b"abc").hexdigest()))]
            with patch.object(worker,"fetch",lambda url,p,size,lora_id:p.write_bytes(b"abc")):
                self.assertEqual(worker.command(x,Path(d)).count("--lora"),2)
                x["loras"][0]["registered"]["sha256"]="0"*64
                with self.assertRaises(ValueError): worker.command(x,Path(d))

    def test_hf_storage(self):
        from unittest.mock import MagicMock
        url="https://twsub.s3.hf.co/ai-studio-loras/loras/library/style_1.safetensors?X-Amz-Signature=test&X-Amz-Algorithm=AWS4-HMAC-SHA256&X-Amz-Expires=3600"
        with tempfile.TemporaryDirectory() as d, patch("requests.get") as get:
            target=Path(d)/"adapter.safetensors"
            ok=MagicMock(status_code=200)
            ok.__enter__.return_value=ok
            ok.iter_content.return_value=[b"abc"]
            move=MagicMock(status_code=307)
            move.__enter__.return_value=move
            move.headers={"Location":"https://us.aws.cdn.hf.co/file"}
            get.side_effect=[move,ok,ok,ok]
            for link in [url,url,url.replace("s3.hf.co","r2.cloudflarestorage.com")]:
                worker.fetch(link,target,3,"style_1")
                self.assertEqual(target.read_bytes(),b"abc")
            get.reset_mock()
            for bad in ["http://studio.s3.hf.co", "https://studio.s3.hf.co.invalid", "https://user@studio.s3.hf.co", "https://studio.s3.hf.co:8080"]:
                with self.assertRaises(ValueError):
                    worker.fetch(url.replace("https://twsub.s3.hf.co",bad),target,3,"style_1")
            get.assert_not_called()
            move.headers={"Location":"https://example.invalid/file"}
            get.side_effect=[move]
            with self.assertRaises(ValueError): worker.fetch(url,target,3,"style_1")
            self.assertEqual(get.call_count,1)

            get.side_effect=[move,ok]
            move.headers={"Location":"https://us.gcp.cdn.hf.co/file"}
            worker.fetch(url,target,3,"style_1")
            ok.status_code=403
            get.side_effect=[ok]
            with self.assertRaisesRegex(ValueError,r"^LoRA download failed \(HTTP 403\)$"):
                worker.fetch(url,target,3,"style_1")
            get.side_effect=__import__("requests").Timeout(url)
            with self.assertRaisesRegex(ValueError,"^LoRA huggingface download Timeout$"):
                worker.fetch(url,target,3,"style_1")

    def test_verified_cache(self):
        pins={f"vae/test{i}.safetensors":hashlib.sha256(b"abc").hexdigest() for i in range(3)}
        with tempfile.TemporaryDirectory() as d, patch.object(worker,"root",Path(d)), patch.dict(worker.spec,{"pins":pins}), patch.dict(worker.os.environ), patch("huggingface_hub.hf_hub_download") as download:
            def create(repo,name,local_dir,**kwargs):
                path=local_dir/name
                path.parent.mkdir(exist_ok=True)
                path.write_bytes(b"abc")
            download.side_effect=create
            self.assertEqual(worker.prepare(),0)
            self.assertEqual(worker.prepare(),3)
            self.assertEqual(download.call_count,3)
            path=Path(d)/next(iter(pins))
            path.write_bytes(b"xyz")
            self.assertEqual(worker.prepare(),2)
            self.assertEqual(path.read_bytes(),b"abc")
            path.unlink()
            self.assertEqual(worker.prepare(),2)
            path.with_suffix(".verified.json").write_text("broken")
            self.assertEqual(worker.prepare(),2)
            self.assertEqual(download.call_count,5)
            path.unlink()
            download.side_effect=lambda repo,name,**kwargs:path.write_bytes(b"bad")
            with self.assertRaisesRegex(ValueError,"digest mismatch"):
                worker.prepare()
