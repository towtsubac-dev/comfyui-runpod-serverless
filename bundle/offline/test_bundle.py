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

    def test_modes(self):
        with tempfile.TemporaryDirectory() as folder:
            x=dict(action="h3_t2v_generate",width=864,height=480,seed=123456,prompt="boat")
            for n in (76,124,196,244,362):
                self.assertIn(str(n),worker.command(dict(x,length=n),Path(folder)))
            for width,height in [(1280,736),(736,1280)]:
                hd=dict(x,width=width,height=height)
                for n in (76,124,196,244):
                    self.assertIn(str(n),worker.command(dict(hd,length=n),Path(folder)))
                with self.assertRaises(ValueError):worker.command(dict(hd,length=362),Path(folder))

    def test_branch_turbo(self):
        with tempfile.TemporaryDirectory() as folder:
            for mode in ("h3_generate","h3_t2v_generate","h3_first_last_generate"):
                x=dict(action=mode,width=864,height=480,length=76,seed=42,
                       prompt="boat",image="YWJj",last_frame="YWJj")
                args=worker.command(x,Path(folder))
                self.assertEqual(args[args.index("--lora")+1],worker.turbo+":1.0:branch")
                self.assertEqual(args[args.index("--steps")+1],"8")

    def test_ref_steps(self):
        with tempfile.TemporaryDirectory() as folder:
            x=dict(action="h3_ref2va_generate",width=864,height=480,length=73,seed=42,
                   prompt="boat",reference_images=[{"image":"YWJj"}]*2)
            for steps in (4,8):
                args=worker.command(dict(x,steps=steps),Path(folder))
                self.assertEqual(args.count("--ref"),2)
                self.assertEqual(len(args[args.index("--knots")+1].split(",")),steps+1)
            with self.assertRaises(ValueError): worker.command(dict(x,steps=6),Path(folder))

    def test_ref_preparation(self):
        def resolve(key,folder):
            self.assertTrue((worker.root/folder).is_dir())
            return key
        with tempfile.TemporaryDirectory() as d, patch.object(worker,"root",Path(d)), patch.object(worker,"extra_path",side_effect=resolve), patch.object(worker,"prepare_file",return_value="cached") as verify:
            for steps,quant in [(8,"int8"),(4,"int4")]:
                verify.reset_mock()
                hits,models=worker.prepare(True,steps,quant)
                self.assertEqual(models,{"checkpoint":quant,"turbo":"ref"+str(steps)})
                self.assertEqual({call.args[0][0] for call in verify.call_args_list},{k for k in worker.spec["pins"] if k.startswith(("vae/","text_encoders/"))})
            self.assertEqual(worker.prepare(),(len(worker.spec["pins"]),{}))

    def test_stream_model(self):
        with tempfile.TemporaryDirectory() as d, patch.object(worker.subprocess,"Popen") as start, patch.object(worker.time,"sleep"):
            dest=Path(d)/"ref.safetensors"
            proc=start.return_value.__enter__.return_value
            proc.stdout.read.side_effect=[b"partial",b"",b"ab",b"c",b"",b"bad",b""]
            proc.wait.side_effect=[18,0,0]
            digest=hashlib.sha256(b"abc").hexdigest()
            worker.stream_model("https://huggingface.co/test",dest,digest)
            self.assertEqual(dest.read_bytes(),b"abc")
            with self.assertRaises(ValueError):
                worker.stream_model("https://huggingface.co/test",dest,digest)
            self.assertEqual(dest.read_bytes(),b"abc")
            self.assertFalse(dest.with_suffix(".partial").exists())

    def test_lazy_fl_cache(self):
        with tempfile.TemporaryDirectory() as d, patch.object(worker,"root",Path(d)), patch.object(worker,"parts_root",Path(d)/"parts"):
            name="diffusion_models/"+worker.dit
            item=(name,worker.spec["pins"][name])
            def fake(url,path,digest):
                self.assertTrue(url.endswith(worker.spec["rev"]+"/"+name))
                path.write_bytes(b"cached")
            with patch.object(worker,"stream_model",side_effect=fake) as download:
                self.assertEqual(worker.prepare_file(item),"verified")
                self.assertEqual(worker.prepare_file(item),"cached")
                download.assert_called_once()
            with patch.object(worker,"prepare_file",return_value="cached") as verify:
                worker.prepare(False,4,"int4")
                self.assertEqual(verify.call_count,3)

    def test_eros_preview(self):
        with tempfile.TemporaryDirectory() as d:
            x=dict(model="erosmax",width=864,height=480,length=73,seed=42,steps=8,prompt="boat",image="YWJj")
            for action in ("h3_generate","h3_t2v_generate"):
                args=worker.command(dict(x,action=action),Path(d))
                self.assertNotIn("--lora",args)
                self.assertNotIn("--knots",args)
                self.assertIn("res_multistep",args)
                self.assertIn("12/3",args)
                self.assertEqual(args[args.index("--spark")+1],"on")
                self.assertEqual("--first-frame" in args,action=="h3_generate")
            with self.assertRaises(ValueError):worker.command(dict(x,action="h3_generate",steps=4),Path(d))

    def test_eros_signed_adapter(self):
        meta=dict(id="demo",size=3,url="mock",sha256=hashlib.sha256(b"abc").hexdigest())
        with tempfile.TemporaryDirectory() as d, patch.object(worker,"fetch",side_effect=lambda url,path,size,id:path.write_bytes(b"abc")):
            x=dict(action="h3_generate",model="erosmax",width=864,height=480,length=73,seed=42,prompt="boat",image="YWJj",loras=[dict(registered=meta,strength=1.8)])
            args=worker.command(x,Path(d))
            self.assertEqual(args.count("--lora"),1)
            self.assertTrue(args[args.index("--lora")+1].endswith(":1.8:fold"))
            with self.assertRaises(ValueError):worker.command(dict(x,loras=x["loras"]*6),Path(d))
            meta["sha256"]="0"*64
            with self.assertRaises(ValueError):worker.command(x,Path(d))
 
    def test_eros_first_last_and_extension(self):
        with tempfile.TemporaryDirectory() as d:
            x=dict(action="h3_first_last_generate",model="erosmax",width=864,height=480,length=73,seed=42,steps=8,prompt="boat",image="YWJj",last_frame="ZGVm")
            args=worker.command(x,Path(d))
            for flag in ("--first-frame","--last-frame","--spark","on"):
                self.assertIn(flag,args)
            with self.assertRaises(ValueError):worker.extension_input(dict(x,extend_seconds=3,continuation="ref2va"),Path(d))
            with patch.object(worker.subprocess,"check_output",return_value=b'{"streams":[{"codec_type":"video","duration":"3","width":864,"height":480}]}'), patch.object(worker,"media",side_effect=lambda *args:args[-1].write_bytes(b"abc")):
                for seconds,n in [(3,73),(5,124),(8,192),(10,243)]:
                    y,_=worker.extension_input(dict(x,action="h3_extend_generate",video="YWJj",extend_seconds=seconds),Path(d))
                    self.assertEqual((y["action"],y["length"]),("h3_generate",n))
                    self.assertIn("--first-frame",worker.command(y,Path(d)))
