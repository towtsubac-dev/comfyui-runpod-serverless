from pathlib import Path
from unittest.mock import patch
import importlib.util
import tempfile
import unittest
import hashlib
import worker

class RuntimeTest(unittest.TestCase):
    def test_prism_keeps_spark_and_distilled_schedule(self):
        # The PRISM entry point replaces worker functions when imported.
        spec=importlib.util.spec_from_file_location("prism_test",Path(__file__).with_name("prism.py"))
        prism=importlib.util.module_from_spec(spec)
        with patch.object(worker,"command",worker.command), patch.object(worker,"prepare",worker.prepare), tempfile.TemporaryDirectory() as d:
            spec.loader.exec_module(prism)
            x=dict(model="erosmax",width=864,height=480,length=124,seed=1,prompt="boat",image="YWJj",last_frame="ZGVm")
            for action in ("h3_generate","h3_t2v_generate","h3_first_last_generate"):
                args=prism.command(dict(x,action=action),Path(d))
                for flag,value in [("--sampler","euler"),("--spark","on"),("--steps","8"),("--frames","124"),("--shift","12/3")]:
                    self.assertEqual(args.count(flag),1)
                    self.assertEqual(args[args.index(flag)+1],value)
                self.assertEqual(len(args[args.index("--knots")+1].split(",")),9)
                self.assertNotIn("--lora",args)
                for steps in (6,8,12):
                    args=prism.command(dict(x,action=action,steps=steps),Path(d))
                    self.assertEqual(args[args.index("--steps")+1],str(steps))
                    knots=list(map(float,args[args.index("--knots")+1].split(",")))
                    self.assertEqual(len(knots),steps+1)
                    self.assertEqual((knots[0],knots[-1]),(1,0))
                    self.assertTrue(all(a>b for a,b in zip(knots,knots[1:])))
            for steps in (4,7,10,12.0,"6",None):
                with self.assertRaises(ValueError):
                    prism.command(dict(x,action="h3_generate",steps=steps),Path(d))
            with patch.object(prism,"original_prepare"),patch.dict(worker.EXTRA),patch.object(worker.subprocess,"check_output") as call:
                prism.prepare(False,8,"int8",False,True)
                call.assert_not_called()
                self.assertEqual(len(worker.EXTRA["eros"][1]),64)

    def test_perf_and_output(self):
        line=b"[tela:perf] streamed_blocks=4/48 load=1.23s enc=2.34s dit=44.88s vae=4.00s total=53.00s spark_fallback=dense"
        self.assertEqual(worker.perf_fields("untrusted dit=0.00s"),{})
        def render(args,**kwargs):
            kwargs["stdout"].write(line)
            Path(args[args.index("-o")+1]).write_bytes(b"test")
            return worker.subprocess.CompletedProcess(args,0)
        with patch.object(worker,"prepare",return_value=(3,{"checkpoint":"test"})),patch.object(worker.subprocess,"run",side_effect=render),patch.object(worker.subprocess,"check_output",return_value=b'{"streams":[]}'):
            result=worker.handler({"input":dict(model="erosmax",action="h3_t2v_generate",width=864,height=480,length=124,seed=1,prompt="boat")})
            t=result["tela_timings"]
            self.assertEqual(t["dit_s"],44.88)
            self.assertEqual(t["streamed_blocks"],4)
            self.assertTrue(t["dense_fallback"] and t["spark_requested"])
            self.assertEqual(result["outputs"][0]["data"],"dGVzdA==")

    def test_ordered_loras(self):
        def fetch(url,path,size,id):
            path.write_bytes(id.encode())
        def item(id,strength):
            return dict(registered=dict(id=id,size=1,url="mock",sha256=hashlib.sha256(id.encode()).hexdigest()),strength=strength)
        with tempfile.TemporaryDirectory() as d,patch.object(worker,"fetch",side_effect=fetch):
            x=dict(model="erosmax",action="h3_t2v_generate",width=864,height=480,length=124,seed=1,prompt="boat",loras=[item("z",-.5),item("a",.8)])
            args=worker.command(x,Path(d))
            self.assertEqual([Path(args[i+1]).name for i,arg in enumerate(args) if arg=="--lora"],["adapter0.safetensors:-0.5:fold","adapter1.safetensors:0.8:fold"])
