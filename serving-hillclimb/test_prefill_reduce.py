"""Offline checks for the exact weighted expert reduction."""
from pathlib import Path
import sys
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"speed/c"))
import prefill_reduce as trial


def comparison(pairs=5,stock=False):
    model, ref = trial.reference(stock)
    def row(mode):
        calls = [] if mode == "control" else [2048]*80+[198]*40
        seconds = 3 if mode == "control" else 1
        return dict(ref, mode=mode,calls=calls,chunks_s=[1,1,seconds,1])
    return dict(pairs=pairs,stock=stock,identity=model,inputs=trial.PROMPT,chunks=trial.CHUNKS,
                order={"198":1,"2048":1},deploy=False,
                warmup=[row(m) for m in trial.MODES] if pairs==5 else [],
                runs=[row(m) for i in range(pairs) for m in trial.MODES[::(-1 if i%2 else 1)]])


class ReduceTests(unittest.TestCase):
    def test_reverse_schedule(self):
        data = comparison()
        data["reverse"] = True
        data["warmup"].reverse()
        for i in range(0,10,2):
            data["runs"][i:i+2] = reversed(data["runs"][i:i+2])
        self.assertEqual(trial.summarize(data)["wins"],5)
        data["warmup"].reverse()
        with self.assertRaises(ValueError):
            trial.summarize(data)

    def test_compare_to_saved_results_on_both_models(self):
        for stock in (False,True):
            self.assertEqual(trial.summarize(comparison(1,stock)),dict(exact=True,correctness_only=True))
        data = comparison()
        data["warmup"][0]["chunks_s"][0]=100
        data["runs"][2]["chunks_s"][0]=5
        report = trial.summarize(data)
        self.assertEqual(report["wins"],4)
        self.assertEqual(report["pair_speedups"],[1.5,.75,1.5,1.5,1.5])
        self.assertEqual(report["reduce"]["tokens_per_second"],4295/4)

    def test_reject_incomplete_work_and_drift(self):
        for change in (lambda d: d.update(invalid="swap"),
                       lambda d: d.update(inputs="0"*64),
                       lambda d: d["identity"].update(sha256="0"*64),
                       lambda d: d["runs"][1]["calls"].pop(),
                       lambda d: d["runs"][0]["calls"].append(2048),
                       lambda d: d["runs"].reverse(),
                       lambda d: d["order"].update({"198":0}),
                       lambda d: d["warmup"].clear(),
                       lambda d: d["warmup"][1].update(hidden="0"*64),
                       lambda d: d["runs"][4].update(states="f"*64),
                       lambda d: d["runs"][2].update(logits="a"*64),
                       lambda d: d["runs"][2]["chunks_s"].pop(),
                       lambda d: d["runs"][2].update(peak_gib=float("nan"))):
            d = comparison()
            change(d)
            with self.assertRaises(ValueError):
                trial.summarize(d)

    def test_kernel_layout_and_four_adjacent_channels(self):
        mx = Mock()
        kernel = mx.fast.metal_kernel.return_value
        kernel.return_value = ["out"]
        reduce = trial.make_reduce(mx)
        inputs = [SimpleNamespace(shape=(16,1,2048),dtype=mx.bfloat16),
                  SimpleNamespace(shape=(16,),dtype=mx.uint32),
                  SimpleNamespace(shape=(1,2,8),dtype=mx.bfloat16)]
        self.assertEqual(reduce(*inputs,2),"out")
        kernel.assert_called_once_with(inputs=inputs, template=[("Parts",2)],grid=(512,2,1),
                                       threadgroup=(128,1,1),output_shapes=[(1,2,2048)],
                                       output_dtypes=[mx.bfloat16])
        for i in range(3):
            bad = list(inputs)
            bad[i] = SimpleNamespace(shape=(1,2,3),dtype=inputs[i].dtype)
            with self.assertRaises(ValueError):
                reduce(*bad,1)
        with self.assertRaises(ValueError):
            reduce(*inputs,0)
        self.assertEqual(kernel.call_count,1)

    def test_scatter_and_weight_preserve_original_order(self):
        try:
            import numpy as np
        except ModuleNotFoundError:
            self.skipTest("Run with NumPy")
        x = np.arange(2*4,dtype=np.float32).reshape(1,2,4)
        gates = np.array([[[1,8,2,7,3,6,9,4,5],[5,4,3,6,7,2,1,8,9]]],dtype=np.float32)
        mx = SimpleNamespace(softmax=lambda a,**kw:a,stop_gradient=lambda a:a,argpartition=np.argpartition,
                             take_along_axis=np.take_along_axis,expand_dims=np.expand_dims)
        inputs = []
        def gather(values,ids):
            order = np.argsort(ids.reshape(-1))
            rows = values.reshape(-1,1,4)[order//8]
            return rows,ids.reshape(-1)[order],np.argsort(order)
        def project(values,ids,*,sorted_indices):
            self.assertTrue(sorted_indices)
            self.assertTrue(np.all(ids[:-1] <= ids[1:]))
            inputs.append(values.shape)
            return values+ids[:,None,None].astype(np.float32)
        switch = SimpleNamespace(up_proj=project,gate_proj=project,activation=lambda a,b:a*b,down_proj=project)
        block = SimpleNamespace(switch_mlp=switch,gate=lambda x:gates,norm_topk_prob=True,
                                shared_expert=lambda x:x,_shared_expert_scale=lambda x:3)
        def reduce(values,undo,scores,parts):
            self.assertEqual(parts,1)
            return (values[undo].reshape(1,2,8,4)*scores[...,None]).sum(axis=-2)
        out = trial.fused_block(mx,gather,reduce,1,block,x)
        ids = np.argpartition(gates,-8,axis=-1)[...,-8:]
        scores = np.take_along_axis(gates,ids,axis=-1)
        scores = scores/scores.sum(axis=-1,keepdims=True)
        picked = ids[...,None].astype(np.float32)
        values = (x[:,:,None,:]+picked)**2+picked
        np.testing.assert_array_equal(out, (values*scores[...,None]).sum(axis=-2)+3*x)
        self.assertEqual(inputs,[(16,1,4)]*3)

    def test_calibration_rejects_an_unknown_reduction(self):
        from unittest.mock import MagicMock
        mx = MagicMock()
        reduce = Mock()
        with patch.object(trial,"digest",side_effect=["native","a","b","c"]):
            with self.assertRaisesRegex(ValueError,"Unknown MLX reduction order"):
                trial.calibrate(mx,reduce)
        self.assertEqual([c.args[-1] for c in reduce.call_args_list],[1,2,4])
        with patch.object(trial,"digest",side_effect=["native","wrong","native","ok","ok"]):
            self.assertEqual(trial.calibrate(mx,reduce),{"198":2,"2048":1})

    def test_patch_only_touches_prefill_and_restores_class(self):
        class Switch:
            num_experts = 256
        class Block:
            top_k, num_experts, training = 8,256,False
            switch_mlp = Switch()
            def __call__(self,x):
                return "native"
        modules = {"mlx_vlm.models.qwen4_exp.language":SimpleNamespace(Qwen4ExpSparseMoeBlock=Block),
                   "mlx_vlm.models.switch_layers":SimpleNamespace(SwitchGLU=Switch,_gather_sort=Mock())}
        layers = [SimpleNamespace(mlp=Block()) for _ in range(40)]
        lm = SimpleNamespace(model=SimpleNamespace(layers=layers))
        calls = []
        with patch.dict(sys.modules,modules),patch.object(trial,"fused_block",return_value="fused"):
            x = SimpleNamespace(shape=(1,2048,2048))
            with self.assertRaises(ValueError),trial.install(lm,None,None,{"2048":1},calls):
                self.assertEqual(layers[0].mlp(SimpleNamespace(shape=(1,1,2048))),"native")
                self.assertEqual(layers[0].mlp(x),"fused")
                layers[2].mlp(x)
            self.assertEqual(calls,[2048])
            self.assertEqual(layers[0].mlp(x),"native")
