"""Exact state forking (`llm_common/qwen35.py`): the split mirrors the runner's (`crates/ollaya-runner/src/fork.rs`),
and on a small random Qwen3.5 every forked row has the row form's hidden states."""
import importlib.util
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

HAVE_TORCH = all(importlib.util.find_spec(m) for m in ("torch", "transformers"))
PAD = 9


def row(shared, own, tag):
    return list(range(shared)) + [tag] * own


@unittest.skipUnless(HAVE_TORCH, "needs the convert environment (torch, transformers)")
class ForkTest(unittest.TestCase):
    def test_split_matches_the_runner(self):
        from ollaya_convert.families.llm_common.qwen35 import fork_rows

        # the cases of fork.rs's tests, with the same shapes
        p, b, j = fork_rows([row(150, 30, 1), row(150, 90, 2), row(150, 5, 3)], PAD)
        self.assertEqual((len(p), len(p[0]), len(b), len(b[0]), j), (1, 128, 3, 128, [0, 0, 0]))
        p, b, j = fork_rows([row(10, 120, 1), row(10, 200, 2), row(5, 20, 3)], PAD)
        self.assertEqual((len(p), len(p[0]), len(b[0]), j), (3, 192, 64, [0, 1, 2]))
        p, b, j = fork_rows([row(5, 20, 1), row(5, 50, 2)], PAD)
        self.assertEqual((len(p[0]), len(b[0])), (64, 64))
        self.assertTrue(all(t == PAD for x in b for t in x))
        p, b, j = fork_rows([row(128, 0, 0), row(128, 0, 0)], PAD)
        self.assertEqual((len(p), len(p[0]), len(b[0])), (1, 64, 64))

    def test_fork_is_the_row_form(self):
        import torch
        from transformers import Qwen3_5TextConfig, Qwen3_5TextModel

        from ollaya_convert.families.llm_common.qwen35 import CHUNK, Qwen35Trunk, fork_rows, gather_hidden

        torch.manual_seed(0)
        cfg = Qwen3_5TextConfig(vocab_size=500, hidden_size=64, intermediate_size=128, num_hidden_layers=4,
                                num_attention_heads=4, num_key_value_heads=2, head_dim=16,
                                layer_types=["linear_attention"] * 3 + ["full_attention"], linear_num_key_heads=2,
                                linear_num_value_heads=4, linear_key_head_dim=16, linear_value_head_dim=16)
        trunk = Qwen35Trunk(Qwen3_5TextModel(cfg).float().eval())
        g = torch.Generator().manual_seed(1)
        state = torch.randint(1, 500, (150,), generator=g).tolist()
        cases = {
            "fork": [state + torch.randint(1, 500, (n,), generator=g).tolist() for n in (30, 90, 5)],
            "own prefixes": [torch.randint(1, 500, (n,), generator=g).tolist() for n in (130, 210, 25)],
            "one chunk": [torch.randint(1, 500, (n,), generator=g).tolist() for n in (25, 50)],
        }
        for name, rows in cases.items():
            T = -(-max(map(len, rows)) // CHUNK) * CHUNK
            ids = torch.tensor([r + [PAD] * (T - len(r)) for r in rows])
            pos = torch.tensor([[0, len(r) // 2, len(r) - 1] for r in rows])
            with torch.no_grad():
                want = trunk(ids)[torch.arange(len(rows))[:, None], pos]
                prefixes, branches, job = map(torch.tensor, fork_rows(rows, PAD))
                hp, hb = trunk.fork(prefixes, branches, job)
                got = gather_hidden(hp, hb, job, pos)
            self.assertLess(float((got - want).abs().max()), 1e-5, name)

    def test_decider_check_asserts(self):
        """`check` of the decider export passes on a fork graph that matches the row trunk and fails on one that does not."""
        import types

        import torch
        from transformers import Qwen3_5TextConfig, Qwen3_5TextModel

        from ollaya_convert.families.decider import export

        class Tok:
            pad_token_id = 0

            def encode(self, text, add_special_tokens=False):
                return [1 + ord(c) % 499 for c in text]

        torch.manual_seed(0)
        cfg = Qwen3_5TextConfig(vocab_size=500, hidden_size=64, intermediate_size=128, num_hidden_layers=4,
                                num_attention_heads=4, num_key_value_heads=2, head_dim=16,
                                layer_types=["linear_attention"] * 3 + ["full_attention"], linear_num_key_heads=2,
                                linear_num_value_heads=4, linear_key_head_dim=16, linear_value_head_dim=16)
        graph = export.DeciderGraph(types.SimpleNamespace(model=Qwen3_5TextModel(cfg).float().eval()), list(range(5, 15)))
        self.assertLess(export.check(graph, Tok()), export.TOLERANCE)
        fork = graph.trunk.fork

        def broken(*args):
            hp, hb = fork(*args)
            return hp, hb * 1.1

        graph.trunk.fork = broken
        with self.assertRaises(AssertionError):
            export.check(graph, Tok())

        def nan(*args):
            hp, hb = fork(*args)
            return hp, hb * float("nan")

        graph.trunk.fork = nan
        with self.assertRaises(AssertionError):  # a NaN gap fails too
            export.check(graph, Tok())

    def test_kev_check_asserts(self):
        import contextlib
        import io

        import torch

        from ollaya_convert.families.kev import export

        want = [torch.tensor([1.0, 2.0, 3.0]), torch.tensor([0.5, -1.0])]  # max |score| 3: upstream limit 4e-5
        shift = lambda scores, d: [s + d for s in scores]
        pad = lambda scores: [torch.cat([s, torch.full((2,), 9.0)]) for s in scores]  # the graph pads each row to k

        def check(got, want, row, **kw):
            with contextlib.redirect_stdout(io.StringIO()):
                return export.check(got, want, row, **kw)

        self.assertEqual(check(pad(want), want, want), (0.0, 0.0))
        # the same graph in row form: 5e-6 passes, 2e-5 does not
        self.assertAlmostEqual(check(pad(want), want, shift(want, 5e-6))[0], 5e-6, places=7)
        with self.assertRaisesRegex(AssertionError, "row form"):
            check(pad(want), want, shift(want, 2e-5))
        # upstream's merged model: 3e-5 is inside 1e-5 * 3 + 1e-5, 6e-5 is not
        got = pad(shift(want, 3e-5))
        self.assertAlmostEqual(check(got, want, shift(want, 3e-5))[1], 3e-5, places=7)
        with self.assertRaisesRegex(AssertionError, "upstream"):
            check(pad(shift(want, 6e-5)), want, shift(want, 6e-5))
        # a NaN is a gap
        nan = pad(want)
        nan[0][0] = float("nan")
        with self.assertRaises(AssertionError):
            check(nan, want, want)
        # the fp16 tags have their own gate: they only print
        self.assertGreater(check(pad(shift(want, 6e-5)), want, shift(want, 6e-5), fp16=True)[1], 5e-5)

    def test_checks_survive_python_dash_o(self):
        """`python -O` drops `assert`, so the check of the kev export raises AssertionError itself (the decider check does too)."""
        import subprocess
        import sys

        code = (
            "import torch\n"
            "from ollaya_convert.families.kev import export as kev\n"
            "w = [torch.tensor([1.0, 2.0])]\n"
            "try:\n"
            "    kev.check([w[0] + 1], w, w)\n"
            "except AssertionError:\n"
            "    raise SystemExit(0)\n"
            "raise SystemExit(1)\n"
        )
        done = subprocess.run([sys.executable, "-O", "-c", code], cwd=Path(__file__).resolve().parent.parent,
                              capture_output=True)
        self.assertEqual(done.returncode, 0, done.stderr.decode()[-500:])

if __name__ == "__main__":
    unittest.main()
