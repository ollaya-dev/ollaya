"""Export jaredpalmer/kev-{0.8b,4b,9b} (Qwen3.5-Base + LoRA + pointer head) to a weightless ONNX graph.

    KEV_SRC=/path/to/kev uv run --with peft==0.21.0 --with pydantic==2.12.5 \
        python -m ollaya_convert.families.kev.export kev-0.8b --out out/kev-0.8b --run RUN --base BASE

Graph (layout `kev-pointer-v1`, see layout.py and docs/families/kev.md), in the fork form: a question's row is
its prefix followed by its branch, and every prefix runs once (`Qwen35Trunk.fork`, `qwen35.fork_rows`):
    inputs   prefix_ids  int64   [J, P]       shared prefixes; P a multiple of 64
             branch_ids  int64   [B, S]       one branch per question, right-padded; S a multiple of 64
             branch_job  int64   [B]          the prefix each branch continues
             decide_pos  int64   [B]          position of the row's <|fim_suffix|> (decide) token
             opt_pos     int64   [B, k]       positions of the option-closing <|box_end|> tokens (pad with 0)
    outputs  scores      float32 [B, k]       raw pointer-head scores (k(h_opt) . q(h_decide)) / 16
Positions count from the start of the row (prefix, then branch).

The LoRA is NOT merged: every adapted Linear runs as `x W^T + 2.0 * (x A^T) B^T`, so the graph keeps
the upstream files byte-referenced: the base shards `model.safetensors-0000i-of-0000n.safetensors` (BF16,
Qwen/Qwen3.5-*-Base), the adapter `adapter_model.safetensors` (F32) and the pointer head, which lives
in `head.pt` (a torch zip whose tensors are stored uncompressed, so they have byte offsets too).
"""
from __future__ import annotations

import argparse
import gc
import json
import os
import shutil

import torch

from ..llm_common import onnx_export as ox
from ..llm_common.qwen35 import CHUNK, Qwen35Trunk, fork_rows, fork_shapes, fork_trace, gather_hidden, half_trunk
from ...weightless_sharded import safetensors_source, torchzip_source
from . import ref
from .layout import MAX_OPTIONS, SPECIAL

INPUT_NAMES = ["prefix_ids", "branch_ids", "branch_job", "decide_pos", "opt_pos"]
OUTPUT_NAMES = ["scores"]
# fp32, eager, CPU. The fork graph against the same unmerged graph in row form: both run the same chunks, so only the order
# of the operations differs. Measured on kev-0.8b (scores up to 6): 6e-7 on the 164-token rows of this export, 7e-7 at 740
# tokens and 1e-6 on five short rows, but 1.4e-5 at 5,420 tokens, so the bound fits the export's own short rows only.
ROW_TOLERANCE = 1e-5
# The fork graph against upstream's merged model: gap <= REL_TOLERANCE * max|score| + ABS_TOLERANCE. The graph adds the
# LoRA after the matmul and upstream merges it into the weights, so the two differ by rounding, in proportion to the
# scores. Measured on kev-0.8b: 1.3e-5 at max|score| 4.1 (the limit is 5.1e-5), 1.1e-5 at 3.3, 1.7e-5 at 5.8 and 1.4e-5 at
# 6.0. The larger tags are not measured.
REL_TOLERANCE = 1e-5
ABS_TOLERANCE = 1e-5


class KevGraph(torch.nn.Module):
    def __init__(self, text_model, head):
        super().__init__()
        self.trunk = Qwen35Trunk(text_model)
        self.head = head

    def forward(self, prefix_ids, branch_ids, branch_job, decide_pos, opt_pos):
        hp, hb = self.trunk.fork(prefix_ids, branch_ids, branch_job)
        hd = gather_hidden(hp, hb, branch_job, decide_pos).float()   # [B, H]
        ho = gather_hidden(hp, hb, branch_job, opt_pos).float()      # [B, K, H]
        return self.score(hd, ho)

    def score(self, hd, ho):
        """The pointer head: hidden states of the decide token [B, H] and of the option tokens [B, K, H] -> [B, K]."""
        q = self.head.q(hd)                           # [B, P]
        k = self.head.k(ho)                           # [B, K, P]
        return (k @ q.unsqueeze(-1)).squeeze(-1) * self.head.scale


def row_scores(graph, rows, pad):
    """The graph's scores in row form, one [k] tensor per row ({"ids", "decide", "opts"}): the trunk over whole rows,
    padded to a multiple of CHUNK, and the same head."""
    T = -(-max(len(r["ids"]) for r in rows) // CHUNK) * CHUNK
    h = graph.trunk(torch.tensor([r["ids"] + [pad] * (T - len(r["ids"])) for r in rows]))
    return [graph.score(h[i, r["decide"]].float()[None], h[i, r["opts"]].float()[None])[0] for i, r in enumerate(rows)]


def gap(scores, other):
    """The largest absolute difference over the rows, on each row's first len(other) scores. A NaN counts as a gap."""
    return torch.stack([(s[:len(o)] - o).abs().max() for s, o in zip(scores, other)]).max().item()


def check(got, want, row, fp16=False):
    """The graph's scores against two references, one [k] tensor per row: `row`, the same graph in row form, and `want`,
    upstream's merged model. Raises AssertionError when the gap to `row` is over ROW_TOLERANCE, or the gap to `want` is
    over REL_TOLERANCE * max|score| + ABS_TOLERANCE. It is no `assert`, so `python -O` keeps it. The fp16 tags compute
    the trunk in half precision and have their own gate (ADR 0008), so they only print the gaps."""
    fork, merged = gap(got, row), gap(got, want)
    limit = REL_TOLERANCE * max(float(w.abs().max()) for w in want) + ABS_TOLERANCE
    print("eager fork graph vs the same graph in row form: %.2e (limit %.0e); vs upstream (unmerged vs merged LoRA): "
          "%.2e (limit %.2e)" % (fork, ROW_TOLERANCE, merged, limit))
    if not fp16:
        if not fork <= ROW_TOLERANCE:
            raise AssertionError("fork graph differs from its row form by %.2e (limit %.0e)" % (fork, ROW_TOLERANCE))
        if not merged <= limit:
            raise AssertionError("fork graph differs from upstream by %.2e (limit %.2e)" % (merged, limit))
    return fork, merged


def fork_args(rows, pad):
    """Graph inputs for upstream rows ({"ids", "decide", "opts"}), split as the runner splits them."""
    prefixes, branches, job = fork_rows([r["ids"] for r in rows], pad)
    k = max(len(r["opts"]) for r in rows)
    return (torch.tensor(prefixes), torch.tensor(branches), torch.tensor(job), torch.tensor([r["decide"] for r in rows]),
            torch.tensor([r["opts"] + [0] * (k - len(r["opts"])) for r in rows]))


def trace_args(vocab):
    """Made-up inputs for the export (`fork_trace`, and k 6), with reads in both prefix and branch."""
    opts = torch.tensor([[10, 200, 300, 400, 500, 575], [260, 261, 262, 263, 264, 265], [0, 255, 256, 257, 400, 575]])
    return (*fork_trace(vocab), torch.tensor([575, 300, 100]), opts)


def rename(name):
    """Graph initializer name -> checkpoint tensor names (base, adapter or head.pt)."""
    if name.startswith("trunk.m."):
        x = name[len("trunk.m."):]
        if ".lora_" in x:
            return ["base_model.model." + x.replace(".default", "")]
        return ["model.language_model." + x.replace(".base_layer", "")]
    return [name]


def export(slug, out_dir, run_dir, base_dir, fp16=False):
    meta = ref.MODELS[slug]
    ck, tok, m = ref.load(run_dir, base_dir, device="cpu", merge=False)
    if ck.upstream_base != (meta["base"], meta["base_revision"]):
        raise SystemExit("%s head.pt names the base %s@%s, not the pinned %s@%s"
                         % (slug, *ck.upstream_base, meta["base"], meta["base_revision"]))
    m.eval()
    temperature = float(ck.meta.temperature)
    lora_model = m.lm.base_model.model  # Qwen3_5TextModel with peft LoRA Linear wrappers
    graph = KevGraph(lora_model, m.head).eval()

    # two rows (128 / 192 tokens), three options each: every dynamic axis > 1
    enc, _ = ref.encode(tok, m, "The customer was charged twice for order A-104 and wants the duplicate refunded. " * 8,
                        {"a": {"type": "choice", "instructions": "Which team?", "criteria": {"billing": "charges", "tech": "bugs", "other": None}},
                         "b": {"type": "score", "instructions": "How upset?", "criteria": ["calm", "annoyed", "furious"]}})
    rws = ref.rows(enc)
    with torch.no_grad():
        want = [torch.tensor(z) for z in ref.forward(m, enc)]
    if fp16:
        half_trunk(graph.trunk)   # after the fp32 reference: the trunk shares upstream's modules; the head stays fp32
    with torch.no_grad():
        got = graph(*fork_args(rws, tok.pad_token_id))
        row = row_scores(graph, rws, tok.pad_token_id)
    check(got, want, row, fp16)

    dyn, B = fork_shapes()
    K = torch.export.Dim("options", min=1, max=MAX_OPTIONS)
    dyn |= {"decide_pos": {0: B}, "opt_pos": {0: B, 1: K}}
    tmp = ox.scratch_dir("kev-export-")
    args = trace_args(graph.trunk.m.embed_tokens.num_embeddings)
    secs = ox.export_graph(graph, args, INPUT_NAMES, OUTPUT_NAMES, dyn, os.path.join(tmp, "model.onnx"))
    print("exported in %.0fs" % secs)
    del graph, lora_model, m, want, got   # the fp32 model (36 GB for a 9B) is not needed for the rewrite
    gc.collect()

    base_ckpts = [os.path.join(base_dir, f) for f in meta["base_files"]]
    sources = [
        safetensors_source(f, p, repo=meta["base"], revision=meta["base_revision"], filename=f)
        for f, p in zip(meta["base_files"], base_ckpts)
    ] + [
        safetensors_source("adapter_model.safetensors", os.path.join(run_dir, "adapter_model.safetensors"),
                           repo=meta["repo"], revision=meta["revision"], filename="adapter_model.safetensors"),
        torchzip_source("head.pt", os.path.join(run_dir, "head.pt"), repo=meta["repo"], revision=meta["revision"], filename="head.pt"),
    ]
    report = ox.weightless(tmp, out_dir, sources, rename)
    ox.cleanup(tmp)
    shutil.copy(os.path.join(run_dir, "tokenizer.json"), os.path.join(out_dir, "tokenizer.json"))

    sp_ids = [tok.convert_tokens_to_ids(t) for t in SPECIAL]
    cfg = json.load(open(os.path.join(run_dir, "adapter_config.json"), encoding="utf-8"))
    decision = {
        "engine": "onnx",
        "family": "kev",
        "layout": "kev-pointer-v1",
        "upstream": {"repo": meta["repo"], "revision": meta["revision"], "base": meta["base"],
                     "base_revision": meta["base_revision"], "code": ref.KEV_GIT,
                     "lora": {"r": cfg["r"], "alpha": cfg["lora_alpha"], "scaling": cfg["lora_alpha"] / cfg["r"],
                              "merged": False}},
        "contract": {
            "form": "fork",
            "inputs": {
                "prefix_ids": {"dtype": "int64", "shape": ["jobs", "prefix"],
                               "note": "shared row prefixes; prefix a multiple of 64"},
                "branch_ids": {"dtype": "int64", "shape": ["rows", "seq"],
                               "note": "each question's row after its prefix; seq a multiple of 64; right-pad with any id (pad)"},
                "branch_job": {"dtype": "int64", "shape": ["rows"], "note": "the prefix each row continues"},
                "decide_pos": {"dtype": "int64", "shape": ["rows"], "note": "position of the decide token in the row"},
                "opt_pos": {"dtype": "int64", "shape": ["rows", "k"],
                            "note": "positions of each option's closing token in the row; rows with fewer options pad with 0"},
            },
            "outputs": {"scores": {"dtype": "float32", "shape": ["rows", "k"],
                                   "note": "raw pointer scores; the first k_row entries are the row's option logits"}},
            "seq_multiple": CHUNK,
            "positions": "0..prefix+seq-1, implicit: a row is its prefix, then its branch",
            "attention": "causal; no mask input (right padding cannot reach earlier positions)",
        },
        "max_state_tokens": 8192,
        "max_row_tokens": 8192,
        "min_options": 1,
        "max_options": MAX_OPTIONS,
        "special_tokens": {"state": sp_ids[0], "question": sp_ids[1], "option_open": sp_ids[2],
                           "option_close": sp_ids[3], "decide": sp_ids[4], "pad": tok.pad_token_id,
                           "texts": SPECIAL, "add_special_tokens": False},
        "user_text_escape": {"pattern": "<\\|([A-Za-z0-9_]+)\\|>", "replace": "<¦$1¦>"},
        "templates": {
            "row": "[state] user(render(state))[:max_state-1] [question] user(render(instructions)) "
                   "([option_open] user(option) [option_close])* [decide]",
            "choice_option": "{name} | {name}: {render(description)}",
            "noul_options": ["no | no: {render(false)}", "yes | yes: {render(true)}"],
            "score_option": "{render(level)}",
            "render": "kev.api.render: None->'', scalars->Python str(), list->'- item' lines, dict->'key: value' lines, 2-space nesting",
        },
        "option_logits": {"choice": "scores[row, :k]", "noul": "scores[row, :2] (0 = no = false, 1 = yes = true)",
                          "score": "scores[row, :levels]"},
        "opset": ox.OPSET,
        "precision": ox.FP16_PRECISION if fp16 else "fp32 compute; base weights BF16, widened by Cast (at load, or per forward pass with "
                     "weights_in_memory bf16); adapter and head F32",
        "weights_in_memory": ox.weights_in_memory(report),
    }
    calibration = {"temperature": [temperature] * 3, "temperature_by_options": {},
                   "source": "head.pt['temperature'] (fitted upstream on in-distribution development rows, scripts/calibrate_checkpoint.py)"}
    files = {
        "model": slug,
        "layers": [
            {"role": "graph", "path": "model.onnx", "hosted_by": "ollaya", "bytes": os.path.getsize(os.path.join(out_dir, "model.onnx")),
             "sha256": ox.sha256_file(os.path.join(out_dir, "model.onnx"))},
            *[ox.file_entry("weights/base", meta["base"], meta["base_revision"], f, p, location=f)
              for f, p in zip(meta["base_files"], base_ckpts)],
            ox.file_entry("weights/adapter", meta["repo"], meta["revision"], "adapter_model.safetensors",
                          os.path.join(run_dir, "adapter_model.safetensors"), location="adapter_model.safetensors"),
            ox.file_entry("weights/head", meta["repo"], meta["revision"], "head.pt", os.path.join(run_dir, "head.pt"), location="head.pt")
            | {"note": "torch zip; the pointer-head tensors are stored uncompressed and referenced by byte offset"},
            ox.file_entry("tokenizer", meta["repo"], meta["revision"], "tokenizer.json", os.path.join(run_dir, "tokenizer.json")),
            {"role": "decision", "path": "decision.json", "hosted_by": "ollaya"},
            {"role": "calibration", "path": "calibration.json", "hosted_by": "ollaya"},
            ox.file_entry("license", meta["repo"], meta["revision"], "README.md", os.path.join(run_dir, "README.md"), verify=False)
            | {"note": "Apache-2.0 per the model card (adapter + head); base %s is Apache-2.0 with a LICENSE file"
                       % meta["base"].split("/")[-1]},
        ],
        "weightless": {k: v for k, v in report.items() if k != "unused"},
        "unused_checkpoint_tensors": {k: len(v) for k, v in report["unused"].items()},
    }
    ox.write_json(os.path.join(out_dir, "decision.json"), decision)
    ox.write_json(os.path.join(out_dir, "calibration.json"), calibration)
    ox.write_json(os.path.join(out_dir, "files.json"), files)
    print(json.dumps(files["weightless"]["stats"]), "inline bytes", files["weightless"]["inline_bytes"],
          "graph MB %.1f" % (files["layers"][0]["bytes"] / 2**20), "unused", files["unused_checkpoint_tensors"])


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("model", choices=sorted(ref.MODELS))
    ap.add_argument("--out", required=True)
    ap.add_argument("--run", default=None, help="local snapshot of the kev repo")
    ap.add_argument("--base", default=None, help="local snapshot of the base repo at the pinned revision")
    ap.add_argument("--fp16", action="store_true", help="fp16 compute in the trunk (the -fp16 GPU tags)")
    a = ap.parse_args()
    run, base = (a.run, a.base) if a.run and a.base else ref.snapshot(a.model)
    export(a.model, a.out, run, base, fp16=a.fp16)


if __name__ == "__main__":
    main()
