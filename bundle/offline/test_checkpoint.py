import hashlib
import os
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch
import checkpoint as c
import worker as w

class CheckpointTest(unittest.TestCase):
    def setUp(self):
        tmp=tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        base=Path(tmp.name)
        self.enterContext(patch.object(w,"root",base/"models"))
        self.enterContext(patch.object(w,"parts_root",base/"parts"))
        self.enterContext(patch.dict(os.environ,TELA_PRISM_SOURCE="auto",TELA_HF_HUB=str(base/"hub")))
        self.dest=w.root/"diffusion_models"/c.NAME
        self.dest.parent.mkdir(parents=True)
        self.file=base/"hub"/("models--"+c.REPO.replace("/","--"))/"snapshots"/"other"/c.NAME
        self.file.parent.mkdir(parents=True)
        self.enterContext(patch.object(c,"SHA",hashlib.sha256(b"abcd").hexdigest()))
        self.download=self.enterContext(patch.object(w,"stream_model",side_effect=lambda url,path,digest:path.write_bytes(b"abcd")))

    def test_cache_and_invalidation(self):
        self.file.write_bytes(b"abcd")
        self.assertEqual(c.stage(w)["checkpoint_source"],"cache")
        self.assertTrue(self.dest.samefile(self.file))
        self.assertEqual(c.stage(w)["checkpoint_source"],"warm")
        self.file.write_bytes(b"broken")
        with patch.dict(os.environ,TELA_PRISM_SOURCE="cache"), self.assertRaises(RuntimeError):
            c.stage(w)
        self.download.assert_not_called()

    def test_bad_snapshot_falls_back(self):
        self.file.write_bytes(b"bad")
        self.assertEqual(c.stage(w)["checkpoint_source"],"download")
        self.download.assert_called_once_with(c.URL,self.dest,c.SHA)
        self.assertEqual(self.file.read_bytes(),b"bad")

    def test_bundle(self):
        os.environ["TELA_PRISM_SOURCE"]="bundle"
        parts=w.parts_root/"diffusion_models"
        parts.mkdir(parents=True)
        (parts/(c.NAME+".part00")).write_bytes(b"ab")
        with self.assertRaises(ValueError):
            c.stage(w)
        self.assertFalse(self.dest.exists())
        (parts/(c.NAME+".part01")).write_bytes(b"cd")
        with patch.dict(w.spec,pins={}):
            _,models=w.prepare(eros=True,stage_checkpoint=lambda:c.stage(w))
        self.assertEqual(models["metrics"]["checkpoint_source"],"bundle")
        self.assertEqual(models["checkpoint"],c.NAME)
        self.assertEqual(self.dest.read_bytes(),b"abcd")
        self.assertEqual(c.stage(w)["checkpoint_source"],"warm")
        self.download.assert_not_called()

    def test_private_snapshot(self):
        rev="f"*40
        repo=Path(os.environ["TELA_HF_HUB"])/"models--twsub--Tela-PRISM-INT8"
        snapshot=repo/"snapshots"/rev
        pins={k:c.SHA for k in ("text_encoders/t","vae/a","vae/v")}
        with patch.dict(w.spec,pins=pins):
            with self.assertRaises(ValueError):
                c.prepare_private(w,"../main")
            for key in [*pins,"diffusion_models/"+c.NAME]:
                path=snapshot/key
                path.parent.mkdir(parents=True,exist_ok=True)
                path.write_bytes(b"abcd")
            self.assertEqual(c.prepare_private(w,rev)[0],0)
            self.assertEqual(c.prepare_private(w,rev)[0],4)
            for key in pins:
                self.assertTrue((w.root/key).samefile(snapshot/key))
            (snapshot/"vae/a").write_bytes(b"bad")
            with self.assertRaises(ValueError):
                c.prepare_private(w,rev)
            (snapshot/"vae/a").unlink()
            with self.assertRaises(FileNotFoundError):
                c.prepare_private(w,rev)
            self.download.assert_not_called()

    def test_header_mode(self):
        header=b'{"test":{}}'
        data=len(header).to_bytes(8,"little")+header+b"payload"
        record=(len(data),len(header),hashlib.sha256(header).hexdigest())
        with patch.dict(c.HEADERS,{c.SHA:record}):
            self.file.write_bytes(data)
            c.verify_header(self.file,c.SHA)
            for bad in [data[:-1],bytes(8)+data[8:],data[:8]+b"!"+data[9:]]:
                self.file.write_bytes(bad)
                with self.assertRaises(ValueError):
                    c.verify_header(self.file,c.SHA)
            with patch.dict(os.environ,TELA_PRISM_VERIFY="header"):
                with self.assertRaises(ValueError):
                    c.prepare_private(w,"e"*40)
                pins={k:c.SHA for k in ("text_encoders/t","vae/a","vae/v")}
                repo=Path(os.environ["TELA_HF_HUB"])/"models--twsub--Tela-PRISM-INT8"
                for key in [*pins,"diffusion_models/"+c.NAME]:
                    path=repo/"snapshots"/c.PRIVATE_REV/key
                    path.parent.mkdir(parents=True,exist_ok=True)
                    path.write_bytes(data)
                with patch.dict(w.spec,pins=pins):
                    with patch.object(hashlib,"file_digest",side_effect=AssertionError):
                        self.assertEqual(c.prepare_private(w,c.PRIVATE_REV)[0],0)
                        self.assertEqual(c.prepare_private(w,c.PRIVATE_REV)[0],4)
                    os.environ["TELA_PRISM_VERIFY"]="full"
                    with self.assertRaises(ValueError):
                        c.prepare_private(w,c.PRIVATE_REV)
