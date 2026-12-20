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
