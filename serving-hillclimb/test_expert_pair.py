"""Check expert pairing without loading MLX or model weights."""
from pathlib import Path
import sys
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "speed/c"))
from expert_pair import paired_experts


class Projection:
    mode, bits, group_size = "affine", 8, 64

    def __init__(self, return_value):
        self.run = Mock(return_value=return_value)

    def __call__(self, *args, **kwargs):
        return self.run(*args, **kwargs)


class Switch:
    num_experts = 256
    training = False

    def __init__(self):
        self.up_proj = Projection(return_value="up")
        self.gate_proj = Projection(return_value="gate")
        self.activation = Mock(return_value="mixed")
        self.down_proj = Projection(return_value="down")

    def __call__(self, x, indices, *args, **kwargs):
        return "native", args, kwargs


def inputs(batch=64, positions=2, routes=8):
    return (SimpleNamespace(ndim=3, dtype="bf16", shape=(batch, positions, 2048)),
            SimpleNamespace(shape=(batch, positions, routes)))


def model(*switches):
    layers = [SimpleNamespace(mlp=SimpleNamespace(switch_mlp=s)) for s in switches]
    return SimpleNamespace(model=SimpleNamespace(layers=layers))


class ExpertPairTests(unittest.TestCase):
    def setUp(self):
        core = SimpleNamespace(bfloat16="bf16", expand_dims=Mock(return_value="expanded"))
        self.gather = Mock(return_value=("rows", "selected", "undo"))
        self.scatter = Mock()
        self.scatter.return_value.squeeze.return_value = "paired"
        layers = SimpleNamespace(SwitchGLU=Switch, QuantizedSwitchLinear=Projection,
                                 _gather_sort=self.gather, _scatter_unsort=self.scatter)
        modules = patch.dict(sys.modules, {"mlx": SimpleNamespace(core=core), "mlx.core": core,
                                           "mlx_vlm.models.switch_layers": layers})
        modules.start()
        self.addCleanup(modules.stop)

    def test_dispatch_uses_one_position_and_restores_route_order(self):
        for batch, grouped in ((64, False), (127, False), (128, True), (384, True)):
            with self.subTest(batch=batch):
                switch = Switch()
                x, ids = inputs(batch)
                with paired_experts(model(SimpleNamespace(switch=switch))) as stats:
                    self.assertEqual(switch(x, ids), "paired")
                    self.assertEqual(stats, {"eligible": 1, "calls": 1})
                self.gather.assert_called_with("expanded", ids)
                for op in (switch.up_proj, switch.gate_proj):
                    op.run.assert_called_once_with("rows", "selected", sorted_indices=grouped)
                switch.activation.assert_called_once_with("up", "gate")
                switch.down_proj.run.assert_called_once_with("mixed", "selected", sorted_indices=grouped)
                self.scatter.assert_called_with("down", "undo", ids.shape)
                self.assertEqual(switch(x, ids)[0], "native")

    def test_unsupported_inputs_and_other_model_keep_native_call(self):
        selected, outside, training, low_bits = (Switch() for _ in range(4))
        training.training = True
        low_bits.gate_proj.bits = 4
        with paired_experts(model(selected, training, low_bits)) as stats:
            for switch in (outside, training, low_bits):
                self.assertEqual(switch(*inputs())[0], "native")
            for args in (inputs(positions=1), inputs(routes=4), inputs(7), inputs(513)):
                self.assertEqual(selected(*args)[0], "native")
            self.assertEqual(selected(*inputs(), 42, mode="test"), ("native", (42,), {"mode": "test"}))
            self.assertEqual(stats, {"eligible": 1, "calls": 0})
            self.gather.assert_not_called()

    def test_failure_restores_native_call(self):
        switch = Switch()
        original = Switch.__call__
        switch.down_proj.run.side_effect = RuntimeError("projection failed")
        with self.assertRaisesRegex(RuntimeError, "projection failed"):
            with paired_experts(model(switch)):
                switch(*inputs())
        self.assertIs(Switch.__call__, original)


if __name__ == "__main__":
    unittest.main()
