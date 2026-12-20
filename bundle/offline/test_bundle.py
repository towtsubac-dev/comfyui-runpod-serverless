from pathlib import Path
import hashlib, tempfile, unittest
from unittest.mock import patch
import worker

class BundleTest(unittest.TestCase):
    def test_offline(self):
        with tempfile.TemporaryDirectory() as d, patch.object(worker,"parts_root",Path(d)/"parts"), patch.object(worker,"root",Path(d)/"models"):
            name="vae/test.safetensors"
            item=(name,hashlib.sha256(b"abcdef").hexdigest())
            target=worker.root/name
            first=worker.parts_root/(name+".part00")
            last=worker.parts_root/(name+".part01")
            first.parent.mkdir(parents=True)
            with self.assertRaises(RuntimeError):worker.prepare_file(item)
            first.write_bytes(b"abc")
            with self.assertRaises(ValueError):worker.prepare_file(item)
            self.assertFalse(target.exists())
            last.write_bytes(b"def")
            self.assertEqual(worker.prepare_file(item),"verified")
            self.assertEqual(target.read_bytes(),b"abcdef")
            self.assertEqual(worker.prepare_file(item),"cached")
            target.write_bytes(b"bad")
            self.assertEqual(worker.prepare_file(item),"verified")
            first.unlink()
            last.unlink()
            target.write_bytes(b"broken")
            with self.assertRaises(ValueError):worker.prepare_file(item)
            target.write_bytes(b"abcdef")
            self.assertEqual(worker.prepare_file(item),"verified")
