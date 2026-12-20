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
            x["loras"]=[dict(strength=.7,registered=dict(url="test",size=3,sha256=hashlib.sha256(b"abc").hexdigest()))]
            with patch.object(worker,"fetch",lambda url,p,size:p.write_bytes(b"abc")):
                self.assertEqual(worker.command(x,Path(d)).count("--lora"),2)
                x["loras"][0]["registered"]["sha256"]="0"*64
                with self.assertRaises(ValueError): worker.command(x,Path(d))

    def test_hf_storage(self):
        from unittest.mock import MagicMock
        url="https://studio-1.s3.hf.co/models/loras/library/style_1.safetensors?X-Amz-Signature=test"
        with tempfile.TemporaryDirectory() as d, patch("requests.get") as get:
            target=Path(d)/"adapter.safetensors"
            ok=MagicMock(status_code=200)
            ok.__enter__.return_value=ok
            ok.iter_content.return_value=[b"abc"]
            move=MagicMock(status_code=307)
            move.__enter__.return_value=move
            move.headers={"Location":"https://cas-bridge.xethub.hf.co/file"}
            get.side_effect=[move,ok,ok,ok]
            for link in [url,url,url.replace("s3.hf.co","r2.cloudflarestorage.com")]:
                worker.fetch(link,target,3)
                self.assertEqual(target.read_bytes(),b"abc")
            get.reset_mock()
            for bad in ["http://studio.s3.hf.co", "https://studio.s3.hf.co.invalid", "https://user@studio.s3.hf.co", "https://studio.s3.hf.co:8080"]:
                with self.assertRaises(ValueError):
                    worker.fetch(url.replace("https://studio-1.s3.hf.co",bad),target,3)
            get.assert_not_called()
            move.headers={"Location":"https://example.invalid/file"}
            get.side_effect=[move]
            with self.assertRaises(ValueError): worker.fetch(url,target,3)
            self.assertEqual(get.call_count,1)
