"""Offline checks for layer-first prefill. No checkpoint or MLX runtime needed."""
import json
from pathlib import Path
import sys
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "speed/c"))
from prefill_grouped import forward, stage, summarize
from prefill_routes import route_groups


def mapped():
    projections = [{}, {}, {}]
    fields = [(op, key, object()) for op in projections for key in ("weight", "scales", "biases")]
    return SimpleNamespace(switch_mlp=SimpleNamespace(fields=fields, switch=object()))


def result(pairs=5, depth=4):
    def pair():
        return [dict(mode=name, seconds=seconds, states="a"*64, hidden="b"*64,
                     logits="c"*64 if depth == 40 else None)
                for name, seconds in (("mapped", 4), ("grouped", 2))]
    return dict(pairs=pairs, layers=depth, warmup=pair() if pairs > 1 else [],
                runs=[r for i in range(pairs) for r in pair()[::1 if i % 2 == 0 else -1]])


class PrefillTests(unittest.TestCase):
    def test_resident_join_matches_independent_full_prefill(self):
        results = Path(__file__).resolve().parents[1] / "results"
        ref = json.loads((results / "expo-prefill-grouped-full.json").read_text())
        trial = json.loads((results / "expo-prefill-join-40.json").read_text())
        self.assertTrue(trial["join"] and trial["resident"])
        self.assertEqual(summarize(trial),trial["summary"])
        for key in ("identity","inputs","lengths","layers","names"):
            self.assertEqual(trial[key],ref[key])
        for key in ("states","hidden","logits"):
            self.assertEqual(trial["runs"][0][key],ref["runs"][0][key])

    def test_prefill_dispatch_follows_each_prompt_length(self):
        self.assertEqual(route_groups([128,16,127,129,57]), [[1,2,4],[0,3]])
        self.assertEqual(route_groups([16,32]), [[0,1],[]])
        for invalid in ([],[1,16],[15,128]):
            with self.assertRaises(ValueError):
                route_groups(invalid)

    def test_different_prefill_controls_do_not_mix(self):
        data = result()
        data.update(resident=True,join=True)
        with self.assertRaisesRegex(ValueError,"Incomplete pairs"):
            summarize(data)
        for row in data["runs"] + data["warmup"]:
            row["mode"] = {"mapped":"resident","grouped":"joined"}[row["mode"]]
        self.assertEqual(summarize(data)["speedup"],2)

    def test_stage_full_projection_once_and_restore(self):
        mlp, mx = mapped(), Mock()
        original = mlp.switch_mlp
        with self.assertRaises(InterruptedError), stage(mlp, mx):
            self.assertIs(mlp.switch_mlp, original.switch)
            for op, key, _ in original.fields:
                self.assertIs(op[key], mx.array.return_value if key == "weight"
                              else mx.array.return_value.view.return_value)
            raise InterruptedError()
        self.assertEqual(mx.array.call_count, 9)
        self.assertEqual(mx.array.return_value.view.call_count, 6)
        self.assertIs(mlp.switch_mlp, original)
        self.assertTrue(all(not op for op, _, _ in original.fields))

    def test_partial_allocation_error_and_busy_projection(self):
        mlp, mx = mapped(), Mock()
        original = mlp.switch_mlp
        mx.array.side_effect = [object(), MemoryError()]
        with self.assertRaises(MemoryError), stage(mlp, mx):
            self.fail()
        self.assertIs(mlp.switch_mlp, original)
        self.assertTrue(all(not op for op, _, _ in original.fields))
        original.fields[0][0]["weight"] = 7
        with self.assertRaises(ValueError), stage(mlp, mx):
            self.fail()
        self.assertEqual(original.fields[0][0]["weight"], 7)

    def test_group_order_sync_and_restoration(self):
        mx = Mock()
        fake = {"mlx": SimpleNamespace(core=mx), "mlx.core": mx,
                "bench": Mock(), "mlx_vlm.models.base": Mock()}
        layers = [SimpleNamespace(mlp=mapped()) for _ in range(3)]
        switches = [layer.mlp.switch_mlp for layer in layers]
        lm = SimpleNamespace(model=SimpleNamespace(layers=layers), args=SimpleNamespace(tie_word_embeddings=False))
        events = []

        def row(_, tokens):
            def advance(i, layer):
                self.assertIs(layer.mlp.switch_mlp, switches[i].switch)
                events.append((i, tokens))
            return SimpleNamespace(cache=[Mock() for _ in layers], x=tokens, advance=advance)

        ids = [[1, 2], [3, 4, 5]]
        mx.eval.side_effect = lambda *_: events.append("sync")
        with patch.dict(sys.modules, fake), patch("prefill_grouped.Row", row):
            caches, hidden, logits = forward(lm, ids, None, 2, True)
            self.assertEqual(events, [(0, ids[0]), (0, ids[1]), "sync", (1, ids[0]), (1, ids[1]), "sync"])
            self.assertEqual(mx.array.call_count, 18)
            self.assertEqual([len(c) for c in caches], [2, 2])
            self.assertEqual((hidden, logits), (ids, []))
            self.assertEqual([layer.mlp.switch_mlp for layer in layers], switches)
            for bad_ids, depth in (([], 1), ([[1]], 1), (ids, 0), (ids, 4)):
                with self.assertRaises(ValueError):
                    forward(lm, bad_ids, None, depth, True)

    def test_saved_prefill_matches_custom_benchmark_inputs(self):
        results = Path(__file__).resolve().parents[1] / "results"
        control = json.loads((results / "expo-batch-05.json").read_text())
        for suffix, depth in (("", 1), ("-four", 4), ("-full", 40)):
            data = json.loads((results / f"expo-prefill-grouped{suffix}.json").read_text())
            self.assertEqual(data["layers"], depth)
            for key in ("identity", "inputs", "batch", "lengths", "names"):
                self.assertEqual(data[key], control[key])
            self.assertEqual(summarize(data), data["summary"])
            self.assertFalse(data["deploy"])

    def test_require_complete_balanced_pairs(self):
        self.assertEqual(summarize(result())["speedup"], 2)
        self.assertEqual(summarize(result(1)), dict(exact=True, correctness_only=True))
        for mutate in (lambda d: d["warmup"].clear(), lambda d: d["runs"].pop(),
                       lambda d: d.update(invalid="thermal"),
                       lambda d: d.update(layers=0),
                       lambda d: d["runs"][1].update(mode="mapped"),
                       lambda d: d["runs"][1].update(seconds=float("nan")),
                       lambda d: d["runs"][1].update(seconds=0),
                       lambda d: d["warmup"][0].update(states="e"*64),
                       lambda d: d["runs"][4].update(hidden="f"*64),
                       lambda d: d["runs"][-1].update(logits=None)):
            data = result(depth=40)
            mutate(data)
            with self.assertRaises(ValueError):
                summarize(data)


if __name__ == "__main__":
    unittest.main()
