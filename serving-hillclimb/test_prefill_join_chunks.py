"""Offline checks for cache order and the cold text comparison."""
import json
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "speed/c"))
import prefill_join_chunks as trial


def report(pairs=5):
    def pair():
        return [dict(mode=name, joined_layers=count, stages_s=[1, 1, duration, 1],
                     peak_gib=37, hidden="a"*64, states="b"*64, logits="c"*64, positions="d"*64)
                for name, count, duration in (("control", 0, 3), ("joined", 40, 1))]
    return dict(pairs=pairs, chunks=list(trial.CHUNKS), layer_stops=list(trial.STOPS),
                inputs=trial.PROMPT, warmup=pair() if pairs > 1 else [],
                runs=[row for i in range(pairs) for row in pair()[::-1 if i % 2 else 1]])


class ChunkTests(unittest.TestCase):
    def test_positions_and_order_with_one_cache(self):
        try:
            import numpy as np
        except ImportError:
            self.skipTest("Use the speed environment for array checks")
        lm = SimpleNamespace(model=SimpleNamespace(
            fa_idx=3, ssm_idx=0, layers=list(range(40)), embed_tokens=lambda x: x[..., None],
            args=SimpleNamespace(hc_count=1)),
            get_rope_index=lambda x: (np.arange(x.shape[-1])[None, :], np.zeros((1, 1))))
        ids = np.arange(4295)[None, :]
        cache = [SimpleNamespace(state=0) for _ in range(40)]
        mx = SimpleNamespace(tile=np.tile, eval=Mock())
        language = SimpleNamespace(_create_qwen4_exp_attention_mask=Mock(return_value="causal"),
                                   _create_qwen3_5_ssm_mask=Mock(return_value=None))

        def advance(rows, i, layer):
            self.assertEqual(i, layer)
            self.assertEqual([x.inputs.shape[1] for x in rows], [2048, 2048, 198])
            for row in rows:
                self.assertIs(row.cache, cache)
                self.assertEqual(row.inputs[0, 0], cache[i].state)
                np.testing.assert_array_equal(row.positions, row.inputs)
                np.testing.assert_array_equal(row.x[..., 0], row.inputs + i)
                row.x += 1
                cache[i].state += row.inputs.shape[1]

        with patch.object(trial.prefill_routes, "advance", advance):
            outputs = list(trial.joined_prefix(lm, ids, cache, mx, language))
        self.assertEqual(len(outputs), 3)
        self.assertEqual([len(c.args[1]) for c in mx.eval.call_args_list], [14, 13, 13])
        self.assertTrue(all(entry.state == 4294 for entry in cache))
        self.assertEqual(ids[0, -1], 4294)
        np.testing.assert_array_equal(lm._position_ids, ids[:, :2048])
        language._create_qwen3_5_ssm_mask.return_value = True
        with self.assertRaisesRegex(ValueError, "unpadded"):
            trial.chunks(lm, ids, cache, mx, language)
        with self.assertRaisesRegex(ValueError, "complete prompt"):
            trial.chunks(lm, ids[:, :-1], cache, mx, language)

    def test_balanced_pairs_and_warmup(self):
        self.assertEqual(trial.summarize(report(1)), dict(exact=True, correctness_only=True))
        data = report()
        data["warmup"][0]["stages_s"][0] = 60
        data["runs"][2]["stages_s"][0] = 5
        result = trial.summarize(data)
        self.assertEqual(result["speedup"], 1.5)
        self.assertEqual(result["wins"], 4)
        self.assertEqual(result["pair_speedups"], [1.5, .75, 1.5, 1.5, 1.5])
        self.assertEqual(result["joined"]["tokens_per_second"], 4295 / 4)

    def test_require_real_joins_before_last_token_and_restore_on_failure(self):
        mx = Mock()
        mx.get_peak_memory.return_value = 37 * 1024**3
        fake = {"mlx": SimpleNamespace(core=mx), "mlx.core": mx,
                "bench": Mock(), "mlx_vlm.models.qwen4_exp": Mock()}
        lm = Mock()
        lm.model.layers = [Mock(is_linear=True) for _ in range(40)]
        lm.make_cache.return_value = [Mock() for _ in range(40)]
        lm.args.vocab_size = 100
        lm.return_value.hidden_states = [Mock(shape=(1, 1, 8))]
        lm.return_value.logits.shape = (1, 1, 100)
        hidden = [Mock(shape=(1, size, 8)) for size in trial.CHUNKS[:-1]]
        ids = Mock()
        ids.__getitem__ = Mock(return_value="last")
        real = Mock()
        skip = None

        def prefix(*args):
            for i, layer in enumerate(lm.model.layers):
                if i != skip:
                    trial.prefill_routes.routed_batch(layer.mlp.switch_mlp, hidden, [])
                if i + 1 in trial.STOPS:
                    yield list(hidden)

        with patch.dict(sys.modules, fake), patch.object(trial, "guard"), \
             patch.object(trial, "joined_prefix", prefix), patch.object(trial, "digest"), \
             patch.object(trial.prefill_routes, "routed_batch", real):
            row = trial.measure(lm, ids, None, "joined")
            self.assertEqual(row["joined_layers"], 40)
            self.assertEqual(real.call_count, 40)
            lm.assert_called_once_with("last", cache=lm.make_cache.return_value,
                                       return_hidden=True, logits_to_keep=1)
            skip = 7
            with self.assertRaisesRegex(ValueError, "Missing expert join"):
                trial.measure(lm, ids, None, "joined")
            self.assertIs(trial.prefill_routes.routed_batch, real)
            self.assertEqual(lm.call_count, 1)

    def test_reject_incomplete_or_drifting_runs(self):
        for mutate in (lambda d: d.update(invalid="interrupted"),
                       lambda d: d.update(inputs="0"*64),
                       lambda d: d["warmup"].clear(),
                       lambda d: d["runs"].pop(),
                       lambda d: d["chunks"].pop(),
                       lambda d: d["layer_stops"].pop(),
                       lambda d: d["runs"][2].update(mode="control"),
                       lambda d: d["runs"][1].update(joined_layers=39),
                       lambda d: d["runs"][1]["stages_s"].pop(),
                       lambda d: d["runs"][0]["stages_s"].__setitem__(1, float("nan")),
                       lambda d: d["runs"][2].update(peak_gib=0),
                       lambda d: d["warmup"][1].update(hidden="0"*64),
                       lambda d: d["runs"][4].update(states="1"*64),
                       lambda d: d["runs"][6].update(positions="2"*64),
                       lambda d: d["runs"][8].update(logits=None)):
            data = report()
            mutate(data)
            with self.assertRaises(ValueError):
                trial.summarize(data)

    def test_save_interrupt_and_do_not_overwrite(self):
        mx = Mock()
        fake = {"mlx": SimpleNamespace(core=mx), "mlx.core": mx, "bench": Mock()}
        with tempfile.TemporaryDirectory() as d:
            out = Path(d) / "result.json"
            with patch.dict(sys.modules, fake), patch.object(trial, "guard"), \
                 patch.object(trial, "load_model", side_effect=KeyboardInterrupt) as load, \
                 patch.object(sys, "argv", ["test", str(out), "--stock"]), \
                 patch.object(sys, "path", sys.path.copy()):
                with self.assertRaises(KeyboardInterrupt):
                    trial.main()
                self.assertEqual(json.loads(out.read_text())["invalid"], "KeyboardInterrupt")
                with self.assertRaises(FileExistsError):
                    trial.main()
                load.assert_called_once_with(True)


if __name__ == "__main__":
    unittest.main()
