# =====================================================================================================
#  RASHOMON CIRCUITS — complete project in ONE Kaggle cell  (GPU T4 x2, Internet ON, HF_TOKEN secret)
#  Same answer, different attribution graph under quantization (Gemma-2-2B + frozen Gemma Scope PLTs)
# =====================================================================================================
#  What this cell does, in order:
#    1. installs circuit-tracer 0.5.5 (+ bitsandbytes, statsmodels)      6. main run (both GPUs, resumable)
#    2. reads HF_TOKEN from Kaggle secrets                                7. prints report.md, shows figures
#    3. writes the rashomon_circuits package to /kaggle/working           8. zips everything for download
#    4. runs the unit tests
#    5. real-Gemma smoke run (all stages, tiny sizes) + timing benchmark -> auto-sizes the main run
#
#  GENERATED FILE: edit only the SETTINGS block below. The package source is embedded further down; to
#  change the code, edit rashomon_circuits/*.py in the repository and run `python build_kaggle_cell.py`.
# =====================================================================================================

# ----------------------------------------- SETTINGS (edit here) -------------------------------------
PRESET          = "course"        # "course" (one ~11h session) | "kaggle_smoke" (test only) | "full" |
                                  # "llama_course" | "qwen3_course" (untested) | "clt_course" (needs >=40 GB GPU)
RUN_SMOKE_FIRST = False            # strongly recommended: tests every stage on real Gemma first (~30 min)
SESSION_HOURS   = 11.5            # Kaggle GPU sessions stop at 12h; leave a margin for zipping
OUT             = "/kaggle/working/rc_out"
SMOKE_OUT       = "/kaggle/working/rc_smoke"
RESUME_FROM     = "/kaggle/input/YOUR-RC-OUT-DATASET/rc_out"              # e.g. "/kaggle/input/my-rc-run/rc_out" to continue a previous session
OVERRIDES       = {}              # any config key, e.g. {"n_agree_per_task": 30, "max_feature_nodes": 8192}
AUTO_SCALE      = True            # shrink prompt counts if the benchmark says the run will not fit
EXTENSION_ONLY  = False           # True: skip the main run; on the run in RESUME_FROM, trace the stability-
                                  # certificate extension (noise seeds 3-6, quantized+noise seeds, certified vs
                                  # uncertified ablations; ~2.5 h on T4 x2) and run stability.py
S4V2_ONLY       = False           # True: skip the main run; on the run in RESUME_FROM, run the pre-registered
                                  # causal test S4 v2 (10 certified vs 10 uncertified features per prompt, from
                                  # the committed list cert10_spec.json; FP32 readout; ~1 h on T4 x2)
FAITH_VARIANTS  = ['base', 'int4_rtn']              # e.g. ["base", "int4_rtn"]: skip the main run; on the run in RESUME_FROM, run the
                                  # faithfulness test (400 single + 4 group ablations per prompt from the committed
                                  # faith_spec.json; one variant per GPU, ~3.5 h each on a T4)
FAITH32         = False           # True: skip the main run; on the run in RESUME_FROM, redo the faithfulness
                                  # ablations in FP32 (same BF16 weights up-cast; F-A at full precision), prompts
                                  # split over both GPUs; writes faith/fp32 (~1 h on T4 x2)
# -----------------------------------------------------------------------------------------------------

import os, sys, subprocess, json, time, shutil, glob, textwrap
T0 = time.time()
os.environ["TF_CPP_MIN_LOG_LEVEL"] = "3"
os.environ["TOKENIZERS_PARALLELISM"] = "false"
os.environ["RC_CACHE"] = "/tmp/rc_cache"
SRC = "/kaggle/working/rashomon-circuits"

def sh(cmd, check=True):
    print("$", cmd, flush=True)
    r = subprocess.run(cmd, shell=True)
    if check and r.returncode:
        raise RuntimeError(f"command failed ({r.returncode}): {cmd}")
    return r.returncode

def stream(cmd, cwd=SRC):
    print("$", " ".join(cmd), flush=True)
    p = subprocess.Popen(cmd, cwd=cwd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, bufsize=1)
    for line in p.stdout:
        if "oneDNN" in line or "optree" in line or "warnings.warn" in line:
            continue
        print(line, end="", flush=True)
    return p.wait()

# ---------------------------------------------------------------- 1. install
sh(f"{sys.executable} -m pip install -q 'circuit-tracer==0.5.5' 'bitsandbytes>=0.45' statsmodels datasets pytest")

# ---------------------------------------------------------------- 2. HF token (Gemma-2 is gated)
if not os.environ.get("HF_TOKEN"):
    try:
        from kaggle_secrets import UserSecretsClient
        os.environ["HF_TOKEN"] = UserSecretsClient().get_secret("HF_TOKEN")
    except Exception as e:
        print("Could not read the HF_TOKEN secret:", e)
assert os.environ.get("HF_TOKEN"), ("Add a Kaggle secret named HF_TOKEN (Add-ons -> Secrets) holding a Hugging Face "
                                   "token whose account has accepted the google/gemma-2-2b licence.")
os.environ["HUGGING_FACE_HUB_TOKEN"] = os.environ["HF_TOKEN"]

# ---------------------------------------------------------------- 3. write the package
FILES = {
# ============================== rashomon_circuits/__init__.py ==============================
'rashomon_circuits/__init__.py': r'''"""Rashomon Circuits: quantized LLMs that agree on the answer can disagree on the mechanism.

Package layout
--------------
config.py        presets, variant registry, paths
prompts.py       six prompt families (two-hop, single-hop, addition, multilingual antonyms, IOI, acronyms)
quant.py         RTN / NF4 / GPTQ / matched-norm noise, applied as quantize->dequantize to TransformerLens weights
modeling.py      ReplacementModel loading, weight snapshot / variant switching, tokenisation helpers
graphs.py        attribution graphs -> compact, keyed summaries (nodes keyed by (layer, pos, feature))
metrics.py       edge / node / weighted Jaccard, error mass, multiplicity (ambiguity, discrepancy, M_eps_tau)
interventions.py BF16-derived ablation / steering transfer, random + consensus baselines, cross-precision matrix
fvu.py           transcoder reconstruction quality (FVU, L0) per layer per variant (mismatch control)
adapt.py         transcoder fine-tuning on quantized activations + feature alignment (Phase F)
kernel_check.py  real bitsandbytes NF4 kernel vs simulated NF4 spot-check (appendix)
stats.py         bootstrap, permutation tests, Holm, Spearman, mixed effects, grouped-CV AUROC, power
analysis.py      all tables, figures (F1-F8) and an auto-written report with hypothesis verdicts
worker.py        one process per GPU; runs one stage for a list of variants; resumable
run.py           orchestrator: stages, GPU assignment, deadlines, resume
"""

__version__ = "1.0.0"
''',
# ============================== rashomon_circuits/adapt.py ==============================
'rashomon_circuits/adapt.py': r'''"""Transcoder adaptation (Phase F of proposal #2; extension in proposal #1).

2x2 design:            original transcoder      adapted transcoder
   BF16 model          G(base)                  G(base+adapt)       <- control: adaptation alone
   INT4 model          G(int4_rtn)              G(int4_rtn+adapt)
Each adapted dictionary is initialised from the frozen Gemma Scope transcoder and fine-tuned on that
model's own MLP input/output pairs (threshold fixed; MSE + normalised L1). Because both start from the
same dictionary, feature i keeps its index unless it drifts. Drift is measured explicitly:
self-cosine of decoder rows, and for drifted features the best match among all original decoders
(one-to-many matches are counted, not forced to one-to-one).
"""
from __future__ import annotations

import numpy as np
import torch

from .fvu import _is_plt, collect_io, layer_fvu
from .quant import calibration_batches


def _jump(pre, thr):
    return pre * (pre > thr)


def finetune_layer(tc, x, y, cfg, seed=0):
    dev = x.device
    n = x.shape[0]
    g = torch.Generator(device="cpu").manual_seed(seed)
    perm = torch.randperm(n, generator=g)
    n_hold = max(1, n // 10)
    hold, train = perm[:n_hold].to(dev), perm[n_hold:].to(dev)
    before = layer_fvu(tc, x[hold], y[hold])
    W_enc = tc.W_enc.detach().float().clone().requires_grad_(True)
    b_enc = tc.b_enc.detach().float().clone().requires_grad_(True)
    W_dec = tc.W_dec.detach().float().clone().requires_grad_(True)
    b_dec = tc.b_dec.detach().float().clone().requires_grad_(True)
    W_dec0 = tc.W_dec.detach().float().clone()
    act_fn = tc.activation_function
    thr = act_fn.threshold.detach().float() if hasattr(act_fn, "threshold") else torch.zeros(1, device=dev)
    skip = tc.W_skip.detach().float() if getattr(tc, "W_skip", None) is not None else None
    opt = torch.optim.Adam([W_enc, b_enc, W_dec, b_dec], lr=cfg["adapt_lr"])
    yv = y[train].float()
    var = (yv - yv.mean(0)).pow(2).sum(-1).mean().clamp(min=1e-12)
    l1_0 = None
    bt = cfg["adapt_batch_tokens"]
    xh, yh = x[hold].float(), y[hold].float()
    vh = (yh - yh.mean(0)).pow(2).sum(-1).mean().clamp(min=1e-12)

    @torch.no_grad()
    def hold_fvu():
        f = _jump(xh @ W_enc.t() + b_enc, thr)
        rec = f @ W_dec + b_dec + (xh @ skip.t() if skip is not None else 0)
        return float((rec - yh).pow(2).sum(-1).mean() / vh)

    # early stop when held-out FVU has recovered (no >1% relative improvement over `adapt_patience` evals):
    # fewer steps = less feature drift, so feature i keeps meaning feature i
    every, patience = cfg.get("adapt_eval_every", 25), cfg.get("adapt_patience", 2)
    best, stall, steps_used = hold_fvu(), 0, cfg["adapt_steps"]
    for step in range(cfg["adapt_steps"]):
        if step and step % every == 0:
            cur = hold_fvu()
            if cur < best * 0.99:
                best, stall = cur, 0
            else:
                stall += 1
                if stall >= patience:
                    steps_used = step
                    break
        idx = train[torch.randint(0, len(train), (min(bt, len(train)),), generator=g).to(dev)]
        xb, yb = x[idx].float(), y[idx].float()
        f = _jump(xb @ W_enc.t() + b_enc, thr)
        rec = f @ W_dec + b_dec
        if skip is not None:
            rec = rec + xb @ skip.t()
        mse = (rec - yb).pow(2).sum(-1).mean() / var
        l1 = (f * W_dec.norm(dim=1)).sum(-1).mean()
        if l1_0 is None:
            l1_0 = l1.detach().clamp(min=1e-6)
        loss = mse + cfg["adapt_sparsity_coef"] * l1 / l1_0
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
    with torch.no_grad():
        tc.W_enc.data.copy_(W_enc.to(tc.W_enc.dtype))
        tc.b_enc.data.copy_(b_enc.to(tc.b_enc.dtype))
        tc.W_dec.data.copy_(W_dec.to(tc.W_dec.dtype))
        tc.b_dec.data.copy_(b_dec.to(tc.b_dec.dtype))
    after = layer_fvu(tc, x[hold], y[hold])
    align = alignment(W_dec0, tc.W_dec.detach().float())
    del W_enc, b_enc, W_dec, b_dec, opt
    return dict(fvu_before=before["fvu"], fvu_after=after["fvu"], l0_before=before["l0"], l0_after=after["l0"],
                steps_used=steps_used, **align)


@torch.no_grad()
def alignment(D0, D1, low=0.7, chunk=2048):
    n0 = D0 / D0.norm(dim=1, keepdim=True).clamp(min=1e-12)
    n1 = D1 / D1.norm(dim=1, keepdim=True).clamp(min=1e-12)
    self_cos = (n0 * n1).sum(1)
    drifted = torch.nonzero(self_cos < low).squeeze(1)
    best_not_self = 0
    hits = torch.zeros(D0.shape[0], dtype=torch.int32, device=D0.device)
    for i in range(0, len(drifted), chunk):
        ids = drifted[i:i + chunk]
        sims = n1[ids] @ n0.t()
        best = sims.argmax(1)
        best_not_self += int((best != ids).sum())
        hits.index_add_(0, best, torch.ones_like(best, dtype=torch.int32))
    return dict(self_cos_mean=float(self_cos.mean()), frac_cos_gt_0p9=float((self_cos > 0.9).float().mean()),
                frac_cos_gt_0p7=float((self_cos > 0.7).float().mean()), n_drifted=int(len(drifted)),
                n_drifted_best_match_other=best_not_self, n_one_to_many=int((hits > 1).sum()))


def adapt_transcoders(model, cfg, variant: str, log=print) -> list[dict]:
    if not _is_plt(model):
        log("[adapt] cross-layer transcoder: adaptation not implemented, skipped")
        return []
    calib = calibration_batches(model, cfg, cfg["adapt_nseq"], cfg["adapt_seqlen"], split="train",
                                seed=cfg["seed"] + 101)
    L = model.cfg.n_layers
    rows = []
    chunk = 4
    for s in range(0, L, chunk):
        layers = list(range(s, min(L, s + chunk)))
        io = collect_io(model, calib, layers)
        for l in layers:
            x, y = io[l]
            with torch.enable_grad():
                r = finetune_layer(model.transcoders[l], x, y, cfg, seed=cfg["seed"] + l)
            r.update(variant=variant, layer=l, n_tokens=int(x.shape[0]))
            rows.append(r)
            log(f"[adapt {variant}] L{l}: FVU {r['fvu_before']:.4f}->{r['fvu_after']:.4f} "
                f"L0 {r['l0_before']:.1f}->{r['l0_after']:.1f} selfcos {r['self_cos_mean']:.3f}")
        del io
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    return rows
''',
# ============================== rashomon_circuits/analysis.py ==============================
'rashomon_circuits/analysis.py': r'''"""All analyses, tables, figures and the auto-written report.

    python -m rashomon_circuits.analysis --out OUT

Outputs in OUT/results/: summary.json, report.md, tables/*.csv|.tex, figs/*.png|.pdf, distances.csv,
interventions.csv. Each section is independent: a missing input produces a note, not a crash.
"""
from __future__ import annotations

import argparse
import itertools
import json
import os
import traceback
from collections import defaultdict

import numpy as np
import pandas as pd

from . import metrics as M
from . import stats as S
from .config import load_config, paths
from .graphs import Summary, dec_key, grid_points
from .prompts import load_prompts

import matplotlib  # noqa: E402

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

# colour-blind-safe palette (Okabe-Ito) + greys for controls
PAL = ["#0072B2", "#D55E00", "#009E73", "#CC79A7", "#E69F00", "#56B4E9", "#F0E442", "#000000"]
plt.rcParams.update({"figure.dpi": 130, "savefig.bbox": "tight", "axes.spines.top": False,
                     "axes.spines.right": False, "font.size": 9, "axes.titlesize": 10})


_WORKER_A = None


def _worker_init(out):
    global _WORKER_A
    _WORKER_A = A(out)


def _worker_pid_rows(pid):
    return _WORKER_A._pid_rows(pid)


class A:
    def __init__(self, out):
        self.out = out
        self.cfg = load_config(out)
        self.P = paths(out)
        self.prompts = {p["id"]: p for p in load_prompts(self.P["prompts"])}
        self.sel = json.load(open(self.P["selection"]))
        self.V = self.cfg["variants"]
        self.dropped = set(self.sel.get("dropped", []))
        self.beh = {}
        for f in os.listdir(self.P["behavior"]):
            if f.endswith(".json"):
                d = json.load(open(os.path.join(self.P["behavior"], f)))
                self.beh[d["variant"]] = d
        self.top1 = {v: {r["id"]: r["top1"] for r in d["rows"]} for v, d in self.beh.items()}
        self.brow = {v: {r["id"]: r for r in d["rows"]} for v, d in self.beh.items()}
        self.fvu_v = self._load_fvu()
        self._cache = {}
        self._pair_memo = {}
        self.gi = grid_points(self.cfg).index(tuple(self.cfg["default_grid"]))
        self.grids = grid_points(self.cfg)
        self.summary = {}
        self.notes = []
        self.verdicts = []

    # -------------------------------------------------------------- io helpers
    def _load_fvu(self):
        rows = []
        if os.path.isdir(self.P["fvu"]):
            for f in os.listdir(self.P["fvu"]):
                if f.endswith(".json"):
                    rows += json.load(open(os.path.join(self.P["fvu"], f)))
        if not rows:
            return {}
        F = pd.DataFrame(rows)
        g = F.groupby("variant").fvu.mean()
        b = g.get("base", np.nan)
        return {v: dict(mean_fvu=float(x), d_fvu=float(x - b)) for v, x in g.items()}

    def cov(self, v, pid):
        """Behavioural covariates of (variant, prompt): KL(BF16||v), margins, FVU. NaN when unavailable."""
        r = self.brow.get(v, {}).get(pid, {})
        b = self.brow.get("base", {}).get(pid, {})
        nan = float("nan")
        out = dict(kl=r.get("kl_from_base", nan), tv=r.get("tv_from_base", nan),
                   bf16_margin=b.get("base_margin", nan),
                   q_margin=r.get("base_margin", nan))
        out["d_margin"] = out["q_margin"] - out["bf16_margin"] if out["q_margin"] == out["q_margin"] else nan
        f = self.fvu_v.get(v, {})
        out["d_fvu"] = f.get("d_fvu", nan)
        return out

    def S(self, v, pid):
        key = (v, pid)
        if key not in self._cache:
            p = os.path.join(self.P["graphs"], v, f"{pid}.npz")
            self._cache[key] = Summary(p) if os.path.exists(p) else None
            if len(self._cache) > 4000:
                self._cache.clear()
        return self._cache[key]

    def agrees(self, v, pid):
        t = self.top1.get(v, {})
        return pid in t and t[pid] == self.top1["base"][pid]

    def label(self, v):
        return self.V[v]["label"] if v in self.V else v

    def fig(self, name):
        for ext in ("png", "pdf"):
            plt.savefig(os.path.join(self.P["figs"], f"{name}.{ext}"))
        plt.close()

    def table(self, df, name, floatfmt="%.3f"):
        df.to_csv(os.path.join(self.P["tables"], f"{name}.csv"), index=False)
        try:
            with open(os.path.join(self.P["tables"], f"{name}.tex"), "w") as f:
                f.write(df.to_latex(index=False, float_format=lambda x: floatfmt % x, escape=True))
        except Exception:
            pass
        return df

    def quant_variants(self, roles=("main", "fragile")):
        return [v for v in self.cfg["variants_main"] if self.V[v]["role"] in roles and v not in self.dropped]

    def noise_variants(self, role):
        return [v for v in self.cfg["variants_main"] if self.V[v]["role"] == role]

    # -------------------------------------------------------------- distances
    def build_distances(self, reuse=False, workers=1):
        cache = os.path.join(self.P["results"], "distances.csv")
        if reuse and os.path.exists(cache):
            self.D = pd.read_csv(cache)
            print(f"[analysis] reused {len(self.D)} graph comparisons from distances.csv", flush=True)
            return
        main, flip, abl = self.sel["main"], self.sel["flip"], self.sel["ablation"]
        pids = list(dict.fromkeys(main + flip + abl))
        rows = []
        if workers > 1:
            from concurrent.futures import ProcessPoolExecutor
            with ProcessPoolExecutor(workers, initializer=_worker_init, initargs=(self.out,)) as ex:
                for n, r in enumerate(ex.map(_worker_pid_rows, pids)):
                    rows.extend(r)
                    if (n + 1) % 10 == 0:
                        print(f"[analysis] distances: {n + 1}/{len(pids)} prompts", flush=True)
        else:
            for pid in pids:
                rows.extend(self._pid_rows(pid))
        self._finish_distances(rows, main, cache)

    def _pid_rows(self, pid):
        rows = []
        main, flip = self.sel["main"], self.sel["flip"]
        allv = list(dict.fromkeys(self.cfg["variants_main"] + self.cfg["variants_ablation"]))
        allv = [v for v in allv if v != "base"]
        b = self.S("base", pid)
        if b is None:
            return rows
        setname = "main" if pid in main else ("flip" if pid in flip else "ablation")
        for v in allv:
            s = self.S(v, pid)
            if s is None:
                continue
            grids = range(len(self.grids)) if setname == "main" else [self.gi]
            cv = self.cov(v, pid)
            for g in grids:
                r = M.compare(b, s, g)
                r.update(pid=pid, variant=v, grid=g, set=setname, task=self.prompts[pid]["task"],
                         agree=int(self.agrees(v, pid)), group=self.prompts[pid]["group"], **cv)
                rows.append(r)
        # N1: re-pruning floor (reference at default grid vs reference at every other grid point)
        if setname == "main":
            for g in range(len(self.grids)):
                if g == self.gi:
                    continue
                r = M.compare(b, b, self.gi, gi_b=g)
                r.update(pid=pid, variant=f"N1:{self.grids[g][0]}/{self.grids[g][1]}", grid=self.gi, set="main",
                         task=self.prompts[pid]["task"], agree=1, group=self.prompts[pid]["group"])
                rows.append(r)
        # adapted transcoders (2x2 per adapted variant q): BF16|BF16+adapt, q|q+adapt, BF16+adapt|q+adapt
        for q in [x for x in self.cfg["adapt_variants"] if x != "base"]:
            for x, y, tag in (("base", "base+adapt", "base|base+adapt"), (q, f"{q}+adapt", f"{q}|{q}+adapt"),
                              ("base+adapt", f"{q}+adapt", f"base+adapt|{q}+adapt")):
                sx, sy = self.S(x, pid), self.S(y, pid)
                if sx is not None and sy is not None:
                    r = M.compare(sx, sy, self.gi)
                    r.update(pid=pid, variant=f"ADAPT:{tag}", grid=self.gi, set="adapt", adapt_q=q,
                             task=self.prompts[pid]["task"], agree=1, group=self.prompts[pid]["group"])
                    rows.append(r)
        return rows

    def _finish_distances(self, rows, main, cache):
        # positive control: BF16 graphs of two DIFFERENT prompts of the same task (a genuinely different
        # circuit). Gives the distance scale an upper anchor: "d_E = 0.4" is read against this ceiling.
        by_task = defaultdict(list)
        for pid in main:
            if self.S("base", pid) is not None:
                by_task[self.prompts[pid]["task"]].append(pid)
        for task, lst in by_task.items():
            for i, j in zip(lst, lst[1:] + lst[:1]):
                if i == j:
                    continue
                r = M.compare(self.S("base", i), self.S("base", j), self.gi)
                r.update(pid=i, variant="POS:other-prompt", grid=self.gi, set="posctrl", task=task, agree=1,
                         group=self.prompts[i]["group"])
                rows.append(r)
        self.D = pd.DataFrame(rows)
        self.D.to_csv(cache, index=False)
        print(f"[analysis] {len(self.D)} graph comparisons", flush=True)

    def dmain(self, metric="d_E", agree_only=True):
        d = self.D[(self.D.set == "main") & (self.D.grid == self.gi)]
        if agree_only:
            d = d[d.agree == 1]
        return d.pivot_table(index="pid", columns="variant", values=metric, aggfunc="first")

    # -------------------------------------------------------------- floors / RQ1
    def floors(self, metric="d_E"):
        piv = self.dmain(metric)
        fl = {}
        n1 = [c for c in piv.columns if c.startswith("N1:")]
        if n1:
            fl["N1"] = piv[n1].values.ravel()
        n2 = [v for v in self.noise_variants("noise_n2") if v in piv]
        if n2:
            fl["N2"] = piv[n2].values.ravel()
        n3 = [v for v in self.noise_variants("noise_n3") if v in piv]
        if n3:
            fl["N3"] = piv[n3].values.ravel()
        fl = {k: v[~np.isnan(v)] for k, v in fl.items()}
        fl = {k: v for k, v in fl.items() if len(v)}
        d0 = {k: float(np.quantile(v, 0.95)) for k, v in fl.items()}
        # N3 (matched-norm perturbation) is primary: it asks whether the STRUCTURE of quantization error matters
        # beyond its size. N2 (compute precision) is a sanity check: almost any weight change beats it.
        primary = next((k for k in ("N3", "N2", "N1") if k in d0 and d0[k] > 0), next(iter(d0), None))
        return piv, fl, d0, primary

    def rq1(self):
        nb = self.cfg["n_boot"]
        piv, fl, d0, primary = self.floors()
        self.delta0, self.primary_floor, self.floor_dists = d0, primary, fl
        self.summary["delta0"] = d0
        self.summary["primary_floor"] = primary
        qv = [v for v in self.quant_variants() if v in piv]
        n3 = [v for v in self.noise_variants("noise_n3") if v in piv]
        n2 = [v for v in self.noise_variants("noise_n2") if v in piv]
        rows, pvals = [], {}
        dm = self.D[(self.D.set == "main") & (self.D.grid == self.gi) & (self.D.agree == 1)]
        pc = self.D[self.D.set == "posctrl"].d_E
        self.pos_ceiling = float(pc.median()) if len(pc) else float("nan")
        self.summary["positive_control_median_dE"] = self.pos_ceiling
        for v in qv + n3 + n2:
            x = piv[v].dropna()
            med = S.bootstrap_ci(x.values, np.median, nb)
            dv_ = dm[dm.variant == v]
            fl_ = self.fvu_v.get(v, {})
            r = dict(variant=v, label=self.label(v), role=self.V[v]["role"], n=len(x),
                     median_dE=med[0], lo=med[1], hi=med[2],
                     # covariates shown next to every divergence (council review): output shift and lens misfit
                     median_KL=float(dv_.kl.median()) if "kl" in dv_ else np.nan,
                     median_abs_d_margin=float(dv_.d_margin.abs().median()) if "d_margin" in dv_ else np.nan,
                     d_FVU=fl_.get("d_fvu", np.nan), median_replacement=float(dv_.rep_b.median()) if "rep_b" in dv_ else np.nan,
                     # Jaccard moves with graph size alone: show sizes and the weighted distance beside d_E
                     median_dw=float(dv_.d_w.median()) if len(dv_) else np.nan,
                     median_edges_ratio=float((dv_.n_edges_b / dv_.n_edges_a.replace(0, np.nan)).median()) if len(dv_) else np.nan,
                     median_feat_ratio=float((dv_.n_feat_b / dv_.n_feat_a.replace(0, np.nan)).median()) if len(dv_) else np.nan,
                     dE_over_pos_ceiling=med[0] / self.pos_ceiling if self.pos_ceiling == self.pos_ceiling and self.pos_ceiling > 0 else np.nan)
            for k, dv in d0.items():
                fr = S.bootstrap_ci((x.values > dv).astype(float), np.mean, nb)
                r[f"frac>d0({k})"], r[f"frac>d0({k})_lo"], r[f"frac>d0({k})_hi"] = fr
            if n3 and v in qv:
                ref = piv.loc[x.index, n3].mean(axis=1)
                diff, p = S.perm_test_paired(x.values, ref.values, self.cfg["n_perm"])
                r["d_minus_N3"], r["p_vs_N3"] = diff, p
                pvals[(v, "all")] = p
                for task in sorted({self.prompts[i]["task"] for i in x.index}):
                    ii = [i for i in x.index if self.prompts[i]["task"] == task]
                    _, pt = S.perm_test_paired(x.loc[ii].values, ref.loc[ii].values, self.cfg["n_perm"])
                    pvals[(v, task)] = pt
            if n2 and v in qv:
                ref2 = piv.loc[x.index, n2].mean(axis=1)
                r["d_minus_N2"], r["p_vs_N2"] = S.perm_test_paired(x.values, ref2.values, self.cfg["n_perm"])
            rows.append(r)
        hol = S.holm({f"{k[0]}|{k[1]}": p for k, p in pvals.items()})
        for r in rows:
            r["p_vs_N3_holm"] = hol.get(f"{r['variant']}|all", float("nan"))
        T = self.table(pd.DataFrame(rows), "rq1_distance_vs_floors")
        # low-margin prompts can give unstable graphs with no quantization at all: H1 by BF16-margin tercile
        if "bf16_margin" in dm and dm.bf16_margin.notna().any() and primary:
            mm = dm.drop_duplicates("pid").set_index("pid").bf16_margin.dropna()
            if mm.nunique() >= 3:
                terc = pd.qcut(mm.rank(method="first"), 3, labels=["low", "mid", "high"])
                tr = []
                for v in qv + n3 + n2:
                    x = piv[v].dropna()
                    for t in ("low", "mid", "high"):
                        ii = [i for i in x.index if terc.get(i) == t]
                        if ii:
                            tr.append(dict(variant=v, margin_tercile=t, n=len(ii), median_dE=float(x.loc[ii].median()),
                                           frac_gt_d0=float((x.loc[ii] > d0[primary]).mean()), floor=primary))
                self.table(pd.DataFrame(tr), "rq1_by_bf16_margin_tercile")
        ph = pd.DataFrame([dict(variant=k.split("|")[0], task=k.split("|")[1], p_holm=p) for k, p in hol.items()])
        self.table(ph, "rq1_perm_tests_holm")
        self.summary["rq1"] = rows
        # H1 verdict (INT4 / NF4)
        if primary:
            for v in [x for x in ("int4_rtn", "nf4") if x in qv]:
                fr = float((piv[v].dropna() > d0[primary]).mean())
                ok = fr >= 0.30
                others = "; ".join(f"{float((piv[v].dropna() > dv).mean()):.0%} > δ0({k})={dv:.3f}"
                                   for k, dv in d0.items() if k != primary)
                pv = next((r_.get("p_vs_N3_holm") for r_ in rows if r_["variant"] == v), float("nan"))
                self.verdicts.append(("H1", f"{self.label(v)}: {fr:.0%} of agreeing prompts exceed δ0({primary})="
                                      f"{d0[primary]:.3f} (threshold 30%); paired test vs N3 Holm p={pv:.3g}; "
                                      f"sanity floors: {others}; positive-control ceiling d_E={self.pos_ceiling:.3f}",
                                      "SUPPORTED" if ok else "REFUTED"))
            for v in [x for x in qv if self.V[x]["bits"] == 8]:
                inside = float((piv[v].dropna() > d0[primary]).mean()) < 0.30
                self.verdicts.append(("H1 (control)", f"{self.label(v)} inside floor (expected): "
                                      f"{'yes' if inside else 'no'}", "AS EXPECTED" if inside else "UNEXPECTED"))
        # F1: CDF with floor bands
        plt.figure(figsize=(6.2, 4))
        cols = {k: c for k, c in zip(("N1", "N2", "N3"), ("#bbbbbb", "#88ccee", "#ddcc77"))}
        for k, vals in fl.items():
            lo, hi = np.quantile(vals, [0.05, 0.95])
            plt.axvspan(lo, hi, color=cols[k], alpha=0.35, label=f"{k} floor (5-95%)")
        for i, v in enumerate(qv):
            x = np.sort(piv[v].dropna().values)
            if len(x):
                plt.step(np.r_[x[0], x], np.r_[0, np.arange(1, len(x) + 1) / len(x)], where="post", color=PAL[i % len(PAL)],
                         lw=1.6, ls="--" if self.V[v]["role"] == "fragile" else "-", label=self.label(v))
        plt.xlabel("edge distance  d_E = 1 - Jaccard  (BF16 vs variant, agreeing prompts)")
        plt.ylabel("CDF over prompts")
        plt.title("F1  Graph distance vs noise floors")
        plt.legend(fontsize=7, frameon=False, loc="lower right")
        self.fig("F1_cdf_distance_floors")
        # all metrics robustness table (median per variant per metric)
        mets = ["d_E", "d_V", "d_w", "d_Vw", "d_S", "d_K100", "d_K500"]
        d = self.D[(self.D.set == "main") & (self.D.grid == self.gi) & (self.D.agree == 1)]
        rob = d.groupby("variant")[mets].median().reset_index()
        self.table(rob, "rq1_all_metrics_median")
        # per-grid sensitivity (distance at each threshold pair)
        dg = self.D[(self.D.set == "main") & (self.D.agree == 1) & (self.D.variant.isin(qv))]
        if len(dg):
            g = dg.groupby(["variant", "grid"]).d_E.median().unstack()
            g.columns = [f"tn={self.grids[c][0]},te={self.grids[c][1]}" for c in g.columns]
            self.table(g.reset_index(), "rq1_threshold_sensitivity")
        return T

    # -------------------------------------------------------------- multiplicity / RQ2
    def rq2(self):
        nb = self.cfg["n_boot"]
        piv, fl, d0, primary = self.floors()
        main_q = [v for v in self.quant_variants(("main",)) if v in piv]
        frag = [v for v in self.quant_variants(("fragile",)) if v in piv]
        rows = []
        tasks = sorted({self.prompts[i]["task"] for i in piv.index})
        for task in tasks + ["ALL"]:
            idx = [i for i in piv.index if task == "ALL" or self.prompts[i]["task"] == task]
            for setname, Q in (("main", main_q), ("main+fragile", main_q + frag)):
                if not Q:
                    continue
                X = piv.loc[idx, Q].values
                for k, dv in d0.items():
                    a = S.bootstrap_fn_ci(len(idx), lambda ii: M.ambiguity(X[ii], dv), nb)
                    dd = S.bootstrap_fn_ci(len(idx), lambda ii: M.discrepancy(X[ii], dv), nb)
                    rows.append(dict(task=task, set=setname, floor=k, delta0=dv, n=len(idx),
                                     ambiguity=a[0], amb_lo=a[1], amb_hi=a[2],
                                     discrepancy=dd[0], disc_lo=dd[1], disc_hi=dd[2]))
        T1 = self.table(pd.DataFrame(rows), "T1_ambiguity_discrepancy")
        self.summary["T1"] = rows
        # F2: alpha(delta) curves per bit-width
        bits_groups = defaultdict(list)
        for v in main_q + frag:
            bits_groups[self.V[v]["bits"]].append(v)
        xs = np.linspace(0, 1, 101)
        plt.figure(figsize=(6, 3.8))
        for i, (b, vs) in enumerate(sorted(bits_groups.items(), reverse=True)):
            X = piv[vs].values
            plt.plot(xs, [M.ambiguity(X, x) for x in xs], color=PAL[i], lw=1.8, label=f"{b}-bit ({', '.join(self.label(v) for v in vs)})")
        for k, dv in d0.items():
            plt.axvline(dv, color="grey", ls=":", lw=1)
            plt.text(dv, 1.01, f"δ0({k})", fontsize=7, rotation=90, va="bottom", ha="center")
        plt.xlabel("tolerance δ (edge distance)")
        plt.ylabel("circuit ambiguity α(δ)")
        plt.title("F2  Ambiguity vs tolerance by bit-width")
        plt.legend(fontsize=7, frameon=False)
        self.fig("F2_ambiguity_vs_delta")
        # H2: monotone in bits, GPTQ < RTN at equal bits. Computed on the COMMON-agreement set (prompts on which
        # every compared variant agrees with BF16): per-variant agreement filtering would compare INT3 on a
        # smaller, easier prompt subset than INT8 (survivorship bias).
        common_main = piv[main_q].dropna().index
        common = piv[main_q + frag].dropna().index
        h2_set = "main+fragile"
        if frag and (len(common) < 5 or len(common) < 0.7 * len(common_main)):
            # 3-bit variants would remove >30% of prompts: keep them out of the common set, report separately
            fr_rows = [dict(variant=v, n_own_agree=int(piv[v].notna().sum()),
                            median_dE_own_agree=float(piv[v].median())) for v in frag]
            self.table(pd.DataFrame(fr_rows), "rq2_fragile_separate")
            common, h2_set = common_main, (f"main only: 3-bit variants would cut the set from {len(common_main)} "
                                           f"to {len(common)} prompts; reported separately in rq2_fragile_separate")
            frag = []
        self.notes.append(f"H2 uses the common-agreement set: n={len(common)} prompts ({h2_set}).")
        piv = piv.loc[common]
        med = {v: float(np.nanmedian(piv[v])) if len(piv) else float("nan") for v in main_q + frag}
        fam = defaultdict(list)
        for v in main_q + frag:
            sp = self.V[v]
            if sp["kind"] in ("rtn", "gptq") and (sp["group"] == 128 or sp["bits"] == 8):
                fam[sp["kind"]].append((sp["bits"], med[v], v))
        mono = {}
        for k, lst in fam.items():
            lst.sort(key=lambda t: -t[0])
            meds = [m for _, m, _ in lst]
            mono[k] = dict(order=[(b, round(m, 4)) for b, m, _ in lst], monotone=bool(all(np.diff(meds) >= -1e-9)) if len(meds) > 1 else None)
        tests = []
        for b in (4, 3, 8):
            r_ = [v for v in main_q + frag if self.V[v]["kind"] == "rtn" and self.V[v]["bits"] == b and self.V[v]["group"] in (128, -1)]
            g_ = [v for v in main_q + frag if self.V[v]["kind"] == "gptq" and self.V[v]["bits"] == b and self.V[v]["group"] in (128, -1)]
            for rv in r_:
                for gv in g_:
                    if self.V[rv]["group"] != self.V[gv]["group"] and b != 8:
                        continue
                    ii = piv[[rv, gv]].dropna().index
                    diff, p = S.perm_test_paired(piv.loc[ii, gv].values, piv.loc[ii, rv].values, self.cfg["n_perm"], alternative="less")
                    tests.append(dict(bits=b, gptq=gv, rtn=rv, n=len(ii), median_gptq=float(piv.loc[ii, gv].median()),
                                      median_rtn=float(piv.loc[ii, rv].median()), mean_diff=diff, p_gptq_less=p))
            n_ = [v for v in main_q if self.V[v]["kind"] == "nf4" and self.V[v]["bits"] == b]
            for nv in n_:
                for rv in r_:
                    ii = piv[[rv, nv]].dropna().index
                    diff, p = S.perm_test_paired(piv.loc[ii, nv].values, piv.loc[ii, rv].values, self.cfg["n_perm"], alternative="two-sided")
                    tests.append(dict(bits=b, gptq=nv, rtn=rv, n=len(ii), median_gptq=float(piv.loc[ii, nv].median()),
                                      median_rtn=float(piv.loc[ii, rv].median()), mean_diff=diff, p_gptq_less=p))
        self.table(pd.DataFrame(tests), "rq2_quantizer_tests")
        # formal paired trend test (Kendall tau per prompt, bits descending, sign-flip permutation)
        trends = {}
        for k, lst in fam.items():
            if len(lst) > 1:
                order = [v for _, _, v in lst]
                trends[k] = S.trend_test(piv[order].values, order, self.cfg["n_perm"])
        if trends:
            self.table(pd.DataFrame([dict(family=k, **t) for k, t in trends.items()]), "rq2_trend_tests")
        self.summary["rq2"] = dict(medians=med, monotone=mono, tests=tests, trend=trends, n_common=len(common))
        all_mono = all(m["monotone"] for m in mono.values() if m["monotone"] is not None) if mono else None
        if trends:
            self.verdicts.append(("H2 (trend test)", "; ".join(
                f"{k}: mean Kendall τ={t['mean_tau']:.2f} (n={t['n']}, p={t['p']:.3g})" for k, t in trends.items()),
                "SUPPORTED" if all(t["p"] < 0.05 and t["mean_tau"] > 0 for t in trends.values()) else "NOT SUPPORTED"))
        g_less = [t for t in tests if "gptq" in t["gptq"] and t["bits"] in (4, 3)]
        g_ok = bool(g_less) and all(t["median_gptq"] <= t["median_rtn"] for t in g_less)
        g_sig = bool(g_less) and any(t["p_gptq_less"] < 0.05 for t in g_less)
        if all_mono is not None:
            self.verdicts.append(("H2", f"monotone medians in bits within families (n={len(common)} common prompts): {mono}",
                                  "SUPPORTED" if all_mono else "REFUTED"))
        if g_less:
            self.verdicts.append(("H2", "GPTQ < RTN at equal bits: " + "; ".join(
                f"{t['bits']}b {t['median_gptq']:.3f} vs {t['median_rtn']:.3f} (p={t['p_gptq_less']:.3g})" for t in g_less),
                "SUPPORTED" if (g_ok and g_sig) else ("WEAK (direction only)" if g_ok else "REFUTED")))
        return T1

    # -------------------------------------------------------------- behaviour / Rashomon set (doc 2)
    def rashomon(self):
        base = self.beh["base"]
        ids = [r["id"] for r in base["rows"]]
        piv, fl, d0, primary = self.floors()
        rows = []
        for v, d in self.beh.items():
            if v == "base":
                continue
            t1 = self.top1[v]
            agree = np.mean([t1[i] == self.top1["base"][i] for i in ids])
            acc = np.mean([r["correct"] for r in d["rows"]])
            dlp = np.mean([r["top1_lp"] for r in d["rows"]]) - np.mean([r["top1_lp"] for r in base["rows"]])
            rows.append(dict(variant=v, label=self.label(v), role=self.V[v]["role"], bits=self.V[v]["bits"],
                             rel_weight_error=d.get("rel_weight_error"), val_loss=d["val_loss"],
                             d_val_loss=d["val_loss"] - base["val_loss"], top1_agree=agree, flip_rate=1 - agree,
                             accuracy=acc, d_top1_logprob=dlp,
                             median_KL=float(np.nanmedian([r.get("kl_from_base", np.nan) for r in d["rows"]])),
                             median_TV=float(np.nanmedian([r.get("tv_from_base", np.nan) for r in d["rows"]])),
                             median_dE=float(np.nanmedian(piv[v])) if v in piv else np.nan))
        rows.insert(0, dict(variant="base", label="BF16", role="reference", bits=16, rel_weight_error=0, val_loss=base["val_loss"],
                            d_val_loss=0.0, top1_agree=1.0, flip_rate=0.0, accuracy=np.mean([r["correct"] for r in base["rows"]]),
                            d_top1_logprob=0.0, median_dE=0.0))
        B = self.table(pd.DataFrame(rows), "behavior_vs_circuit_fidelity")
        self.summary["behavior"] = rows
        # empirical Rashomon set R_eps and multiplicity
        cand = [v for v in self.quant_variants() if v in self.beh]
        out = []
        taus = sorted(set([round(x, 3) for x in d0.values()] + [0.3, 0.5, 0.7]))
        for eps in (0.005, 0.01, 0.02, 0.05, 0.1, 0.25, 1.0):
            R = [v for v in cand if self.beh[v]["val_loss"] <= base["val_loss"] + eps]
            preds = np.array([[self.top1[v][i] for v in R] for i in ids]) if R else np.zeros((len(ids), 0))
            ref = np.array([self.top1["base"][i] for i in ids])
            A_eps = M.predictive_ambiguity(preds, ref) if R else 0.0
            members = ["base"] + R
            S_ = [i for i in self.sel["main"] if all(self.agrees(v, i) for v in R) and self.S("base", i) is not None]
            pair_d = []
            for i in S_:
                ss = {v: self.S(v, i) for v in members}
                if any(s is None for s in ss.values()):
                    continue
                pd_ = []
                for a, b in itertools.combinations(members, 2):
                    if (i, a, b) not in self._pair_memo:
                        self._pair_memo[(i, a, b)] = M.compare(ss[a], ss[b], self.gi)["d_E"]
                    pd_.append(self._pair_memo[(i, a, b)])
                pair_d.append(pd_)
            PD = np.array(pair_d) if pair_d else np.zeros((0, 0))
            r = dict(eps=eps, R=",".join(R), n_R=len(R), A_eps=A_eps, n_S=len(PD))
            for tau in taus:
                r[f"M(tau={tau})"] = M.explanation_multiplicity(PD, tau) if len(PD) else np.nan
            out.append(r)
            if eps == 1.0:
                self._pd_full, self._members_full = PD, members
        self.table(pd.DataFrame(out), "rashomon_set_multiplicity")
        self.summary["rashomon"] = out
        # dependence on number of configurations
        if getattr(self, "_pd_full", None) is not None and len(self._pd_full) and primary:
            mem = self._members_full
            pairs = list(itertools.combinations(range(len(mem)), 2))
            res = []
            rng = np.random.default_rng(0)
            for m in range(2, len(mem) + 1):
                vals = []
                subsets = list(itertools.combinations(range(len(mem)), m))
                if len(subsets) > 60:
                    subsets = [tuple(sorted(rng.choice(len(mem), m, replace=False))) for _ in range(60)]
                for sub in subsets:
                    cols = [k for k, (a, b) in enumerate(pairs) if a in sub and b in sub]
                    vals.append(M.explanation_multiplicity(self._pd_full[:, cols], d0[primary]))
                res.append(dict(n_configs=m, M_mean=float(np.mean(vals)), M_min=float(np.min(vals)), M_max=float(np.max(vals))))
            R_ = pd.DataFrame(res)
            self.table(R_, "multiplicity_vs_n_configs")
            plt.figure(figsize=(4.5, 3.2))
            plt.plot(R_.n_configs, R_.M_mean, "o-", color=PAL[0])
            plt.fill_between(R_.n_configs, R_.M_min, R_.M_max, color=PAL[0], alpha=0.2)
            plt.xlabel("# configurations in Rashomon set (incl. BF16)")
            plt.ylabel(f"M(ε=all, τ=δ0({primary}))")
            plt.title("F7  Multiplicity grows with the deployment set")
            self.fig("F7_multiplicity_vs_nconfigs")
        # behavioural vs circuit fidelity figure (doc 2, Fig. 2)
        bb = B[(B.variant != "base") & B.median_dE.notna()]
        if len(bb):
            plt.figure(figsize=(5.2, 3.8))
            for i, (_, r) in enumerate(bb.iterrows()):
                c = "#999999" if r.role.startswith("noise") else PAL[i % len(PAL)]
                plt.scatter(r.top1_agree, 1 - r.median_dE, color=c, s=40, zorder=3)
                plt.annotate(r.label, (r.top1_agree, 1 - r.median_dE), fontsize=6, xytext=(3, 3), textcoords="offset points")
            plt.xlabel("behavioural fidelity: top-1 agreement with BF16")
            plt.ylabel("circuit fidelity: median edge Jaccard")
            plt.title("F6  Behaviour is preserved more than mechanism")
            self.fig("F6_behavior_vs_circuit_fidelity")
        return B

    # -------------------------------------------------------------- per-layer survival (F4)
    def layers(self):
        nL = self.cfg["n_layers"]
        vs = [v for v in self.quant_variants() + self.noise_variants("noise_n3") + self.noise_variants("noise_n2")]
        mat, labels = [], []
        for v in vs:
            acc = []
            for pid in self.sel["main"]:
                b, s = self.S("base", pid), self.S(v, pid)
                if b is None or s is None or not self.agrees(v, pid):
                    continue
                acc.append(M.layer_edge_survival(b, s, self.gi, nL))
            if acc:
                mat.append(np.nanmean(np.array(acc), axis=0))
                labels.append(self.label(v))
        if not mat:
            return
        Mx = np.array(mat)
        self.table(pd.DataFrame(Mx, columns=[f"L{l}" for l in range(nL)] + ["logit"], index=labels).reset_index(), "F4_layer_edge_survival")
        plt.figure(figsize=(8, 0.4 * len(labels) + 1.4))
        im = plt.imshow(Mx, aspect="auto", cmap="viridis", vmin=0, vmax=1)
        plt.colorbar(im, label="fraction of BF16 edges surviving")
        plt.yticks(range(len(labels)), labels, fontsize=7)
        plt.xticks(range(nL + 1), [str(l) for l in range(nL)] + ["logit"], fontsize=6)
        plt.xlabel("layer of the edge's target node")
        plt.title("F4  Edge survival by layer")
        self.fig("F4_layer_edge_survival_heatmap")

    # -------------------------------------------------------------- activation view (no gradients)
    def _acts(self, v, pid):
        f = os.path.join(self.P["graphs"], v, f"{pid}.acts.npz")
        if not os.path.exists(f):
            return None
        z = np.load(f)
        return z["keys"], z["vals"].astype(np.float32)

    def activations(self):
        """Does the same transcoder feature still FIRE (forward pass only), and does the graph change go
        with it? Graph change beyond the floor with activations inside theirs points at the attribution /
        pruning step (lens fragility); both beyond the floor points at a real change in the model."""
        vs = self.quant_variants() + self.noise_variants("noise_n3") + self.noise_variants("noise_n2")
        rows = []
        for pid in self.sel["main"]:
            b = self._acts("base", pid)
            if b is None:
                continue
            last = None
            sb = self.S("base", pid)
            if sb is not None:
                last = sb.meta["n_pos"] - 1
            for v in vs:
                if not self.agrees(v, pid):
                    continue
                a = self._acts(v, pid)
                if a is None:
                    continue
                r = M.act_distance(b[0], b[1], a[0], a[1], last_pos=last)
                r.update(pid=pid, variant=v, task=self.prompts[pid]["task"])
                rows.append(r)
        if not rows:
            self.notes.append("No feature-activation files (graphs/*/<pid>.acts.npz): activation view skipped.")
            return
        AD = pd.DataFrame(rows)
        dm = self.D[(self.D.set == "main") & (self.D.grid == self.gi) & (self.D.agree == 1)][["pid", "variant", "d_E", "d_w"]]
        AD = AD.merge(dm, on=["pid", "variant"], how="left")
        AD.to_csv(os.path.join(self.P["results"], "activation_distances.csv"), index=False)
        n3 = [v for v in self.noise_variants("noise_n3") if v in set(AD.variant)]
        n2 = [v for v in self.noise_variants("noise_n2") if v in set(AD.variant)]
        floor_vs, floor_name = (n3, "N3") if n3 else (n2, "N2")
        dA0 = float(np.quantile(AD[AD.variant.isin(floor_vs)].d_A, 0.95)) if floor_vs else float("nan")
        dE0 = getattr(self, "delta0", {}).get(floor_name, float("nan"))
        self.summary["activation_floor"] = dict(floor=floor_name, dA0=dA0, dE0=dE0)
        out = []
        for v in vs:
            x = AD[AD.variant == v]
            if not len(x):
                continue
            ga = x.d_A > dA0
            ge = x.d_E > dE0
            has_e = x.d_E.notna()
            rho = S.spearman_ci(x.d_A[has_e].values, x.d_E[has_e].values, n_boot=200)
            rho = (rho["rho"], rho["p"])
            out.append(dict(
                variant=v, label=self.label(v), role=self.V[v]["role"], n=len(x),
                median_dA=float(x.d_A.median()), median_dAw=float(x.d_Aw.median()),
                median_dA_last=float(x.d_A_last.median()) if "d_A_last" in x else np.nan,
                median_dE=float(x.d_E.median()) if has_e.any() else np.nan,
                frac_dA_gt_floor=float(ga.mean()), frac_dE_gt_floor=float(ge[has_e].mean()) if has_e.any() else np.nan,
                both=int((ga & ge & has_e).sum()), graph_only=int((~ga & ge & has_e).sum()),
                acts_only=int((ga & ~ge & has_e).sum()), neither=int((~ga & ~ge & has_e).sum()),
                spearman_dA_dE=rho[0], spearman_p=rho[1]))
        T = self.table(pd.DataFrame(out), "activation_vs_graph")
        self.summary["activations"] = out
        # F12: activation distance vs graph distance, per prompt, with both floors
        plt.figure(figsize=(5.6, 4.4))
        for i, v in enumerate(vs):
            x = AD[(AD.variant == v) & AD.d_E.notna()]
            if len(x):
                noise = self.V[v]["role"].startswith("noise")
                plt.scatter(x.d_A, x.d_E, s=14, alpha=0.75, marker="x" if noise else "o",
                            color="#999999" if noise else PAL[i % len(PAL)], label=self.label(v))
        if dA0 == dA0:
            plt.axvline(dA0, color="k", ls=":", lw=1)
        if dE0 == dE0:
            plt.axhline(dE0, color="k", ls=":", lw=1)
        plt.xlabel("activation distance d_A = 1 - Jaccard(active features)")
        plt.ylabel("graph distance d_E = 1 - Jaccard(edges)")
        plt.title(f"F12  Activations vs attribution graph (dotted: {floor_name} 95% floors)")
        plt.legend(fontsize=6, frameon=False, ncol=2)
        self.fig("F12_activation_vs_graph")
        return T

    # -------------------------------------------------------------- interventions / RQ3, RQ5, matrix
    def load_interventions(self):
        rows = []
        d = self.P["interventions"]
        for v in os.listdir(d):
            vd = os.path.join(d, v)
            if os.path.isdir(vd):
                for f in os.listdir(vd):
                    if f.endswith(".json"):
                        rows += json.load(open(os.path.join(vd, f)))
        self.I = pd.DataFrame(rows)
        if len(self.I):
            self.I.to_csv(os.path.join(self.P["results"], "interventions.csv"), index=False)
        return self.I

    def transfer_table(self, metric="dlogit_y"):
        I = self.I
        b = I[I.variant == "base"][["prompt_id", "intervention", metric, "flip"]].rename(
            columns={metric: "d0", "flip": "flip0"})
        q = I[I.variant != "base"].merge(b, on=["prompt_id", "intervention"], how="inner")
        q["dq"] = q[metric]
        eps = 0.1
        q["Tr"] = np.where(q.d0.abs() > eps, q.dq / q.d0, np.nan)
        q["T_clip"] = q["Tr"].clip(-3, 3)
        q["sign_agree"] = (np.sign(q.dq) == np.sign(q.d0)).astype(float)
        q["abs_diff"] = (q.dq - q.d0).abs()
        q["flip_transfer"] = ((q.flip == 1) & (q.flip0 == 1)).astype(float)
        cols = [c for c in ["pid", "variant", "d_E", "d_V", "d_w", "d_err", "kl", "d_fvu", "d_margin"] if c in self.D]
        dm = self.D[(self.D.set == "main") & (self.D.grid == self.gi)][cols]
        q = q.merge(dm.rename(columns={"pid": "prompt_id"}), on=["prompt_id", "variant"], how="left")
        return q

    def rq3(self):
        I = self.load_interventions()
        if not len(I):
            self.notes.append("No intervention results found (RQ3/RQ5 skipped).")
            return
        k = self.cfg["primary_k"]
        prim = f"top{k}_ablate"
        rows_all = []
        for metric in ("dlogit_y", "dld"):
            q = self.transfer_table(metric)
            qv = self.quant_variants()
            qq = q[(q.intervention == prim) & (q.variant.isin(qv))]
            sp = S.spearman_ci(qq["Tr"].values, qq["d_E"].values, self.cfg["n_boot"])  # rho(T, d)
            me = S.mixed_effects(qq.assign(Tc=qq["T_clip"]), "Tc", "d_E", "prompt_id")
            # same slope after controlling for output shift (KL), lens misfit (ΔFVU) and error-mass change:
            # if it vanishes, "transfer fails where graphs differ" is explained by the instrument, not the mechanism
            adj = S.mixed_effects_adjusted(qq.assign(Tc=qq["T_clip"]), "Tc", "d_E", ["kl", "d_fvu", "d_err"], "prompt_id")
            rows_all.append(dict(metric=metric, intervention=prim, **{f"spearman_{k_}": v for k_, v in sp.items()},
                                 **{f"mixed_{k_}": v for k_, v in me.items()},
                                 **{f"adjusted_{k_}": v for k_, v in adj.items()}))
            if metric == "dlogit_y":
                self.Q = q
                ok = sp["rho"] < -0.3 and sp["hi"] < 0
                null = abs(sp["rho"]) < 0.1 if sp["rho"] == sp["rho"] else None
                self.verdicts.append(("H3", f"Spearman rho(T, d_E) = {sp['rho']:.3f} [{sp['lo']:.3f}, {sp['hi']:.3f}], n={sp['n']}; "
                                      f"mixed-effects slope {me['slope']:.3f} (p={me['p']:.3g}); adjusted for "
                                      f"[{adj['covariates']}] slope {adj['slope']:.3f} (p={adj['p']:.3g})",
                                      "SUPPORTED" if ok else ("REFUTED (graph change cosmetic)" if null else "REFUTED")))
        self.table(pd.DataFrame(rows_all), "rq3_transfer_vs_distance")
        q = self.Q
        # per variant x intervention summary
        g = q.groupby(["variant", "intervention"]).agg(
            n=("Tr", "size"), median_T=("Tr", "median"), sign_agree=("sign_agree", "mean"),
            median_abs_diff=("abs_diff", "median"), flip_transfer=("flip_transfer", "mean"),
            p_flip_q=("flip", "mean"), p_flip_0=("flip0", "mean"), median_dE=("d_E", "median"),
            n_active=("n_active_here", "sum"), n_feats=("n_feats", "sum")).reset_index()
        g["active_frac"] = g.n_active / g.n_feats.replace(0, np.nan)
        self.table(g, "rq3_transfer_by_variant_intervention")
        self.summary["rq3_by_variant"] = g[g.intervention == prim].to_dict("records")
        # F3 scatter
        qv = self.quant_variants()
        qq = q[(q.intervention == prim) & (q.variant.isin(qv))].dropna(subset=["T_clip", "d_E"])
        if len(qq):
            plt.figure(figsize=(5.4, 3.9))
            tasks = sorted(qq.task.unique())
            for i, t in enumerate(tasks):
                s = qq[qq.task == t]
                plt.scatter(s.d_E, s.T_clip, s=14, alpha=0.7, color=PAL[i % len(PAL)], label=t)
            if qq.d_E.nunique() > 1:
                c = np.polyfit(qq.d_E, qq.T_clip, 1)
                xs = np.linspace(qq.d_E.min(), qq.d_E.max(), 50)
                plt.plot(xs, np.polyval(c, xs), color="black", lw=1.2, label=f"OLS slope {c[0]:.2f}")
            plt.axhline(1, color="grey", ls=":", lw=1)
            plt.xlabel("edge distance d_E (BF16 vs variant)")
            plt.ylabel(f"transfer ratio T = Δq/Δ0 ({prim}, clipped ±3)")
            plt.title("F3  Do BF16 interventions transfer when the graph changed?")
            plt.legend(fontsize=7, frameon=False)
            self.fig("F3_transfer_vs_distance")
        # RQ5: consensus vs fragile features; random baseline
        res5 = []
        cons, frag = f"cons{k}_ablate", f"frag{k}_ablate"
        qc = q[q.variant.isin(qv)]
        a = qc[qc.intervention == cons].set_index(["prompt_id", "variant"])
        b_ = qc[qc.intervention == frag].set_index(["prompt_id", "variant"])
        ii = a.index.intersection(b_.index)
        if len(ii):
            ea = (a.loc[ii, "T_clip"] - 1).abs()
            eb = (b_.loc[ii, "T_clip"] - 1).abs()
            m = ~(ea.isna() | eb.isna())
            diff, p = S.perm_test_paired(eb[m].values, ea[m].values, self.cfg["n_perm"])
            res5.append(dict(comparison="|T-1| fragile minus consensus", n=int(m.sum()), mean_diff=diff, p=p,
                             median_err_consensus=float(ea[m].median()), median_err_fragile=float(eb[m].median()),
                             sign_agree_consensus=float(a.loc[ii, "sign_agree"].mean()),
                             sign_agree_fragile=float(b_.loc[ii, "sign_agree"].mean())))
            self.verdicts.append(("RQ5", f"consensus features transfer better than fragile ones: median |T-1| "
                                  f"{float(ea[m].median()):.3f} vs {float(eb[m].median()):.3f} (p={p:.3g})",
                                  "SUPPORTED" if (p < 0.05 and diff > 0) else "NOT SUPPORTED"))
        base_rows = self.I[self.I.variant == "base"]
        for kk in self.cfg["topk"]:
            t_ = base_rows[base_rows.intervention == f"top{kk}_ablate"].set_index("prompt_id").dlogit_y.abs()
            r_ = base_rows[base_rows.intervention == f"rand{kk}_ablate"].set_index("prompt_id").dlogit_y.abs()
            jj = t_.index.intersection(r_.index)
            if len(jj):
                diff, p = S.perm_test_paired(t_.loc[jj].values, r_.loc[jj].values, self.cfg["n_perm"])
                res5.append(dict(comparison=f"BF16 |Δlogit| top{kk} minus random{kk} (graph validity)", n=len(jj),
                                 mean_diff=diff, p=p, median_err_consensus=float(t_.loc[jj].median()),
                                 median_err_fragile=float(r_.loc[jj].median())))
        self.table(pd.DataFrame(res5), "rq5_consensus_and_random_baselines")
        # cross-precision transfer matrix
        srcs = [v for v in self.cfg["cross_variants"]]
        Mx = np.full((len(srcs), len(srcs)), np.nan)
        I2 = self.I
        for i, s in enumerate(srcs):
            own = I2[(I2.variant == s) & (I2.intervention == f"src:{s}")].set_index("prompt_id").dlogit_y
            for j, t in enumerate(srcs):
                tgt = I2[(I2.variant == t) & (I2.intervention == f"src:{s}")].set_index("prompt_id").dlogit_y
                jj = own.index.intersection(tgt.index)
                if len(jj):
                    ok = own.loc[jj].abs() > 0.1
                    if ok.any():
                        Mx[i, j] = float(np.median((tgt.loc[jj][ok] / own.loc[jj][ok]).clip(-3, 3)))
        if np.isfinite(Mx).any():
            lab = [self.label(s) for s in srcs]
            self.table(pd.DataFrame(Mx, index=lab, columns=lab).reset_index(), "transfer_matrix")
            plt.figure(figsize=(5, 4.2))
            im = plt.imshow(Mx, cmap="viridis", vmin=0, vmax=1.5)
            plt.colorbar(im, label="median Δ_target / Δ_source")
            plt.xticks(range(len(lab)), lab, rotation=45, ha="right", fontsize=7)
            plt.yticks(range(len(lab)), lab, fontsize=7)
            for i in range(len(lab)):
                for j in range(len(lab)):
                    if np.isfinite(Mx[i, j]):
                        plt.text(j, i, f"{Mx[i, j]:.2f}", ha="center", va="center", fontsize=6, color="white")
            plt.xlabel("model intervened on")
            plt.ylabel("model whose graph chose the features")
            plt.title("F8  Cross-precision intervention transfer")
            self.fig("F8_transfer_matrix")
        # steering transfer by scale
        st = q[q.intervention.str.contains("steer") & q.variant.isin(qv)]
        if len(st):
            self.table(st.groupby(["intervention", "variant"]).agg(median_T=("Tr", "median"),
                                                                   sign_agree=("sign_agree", "mean")).reset_index(), "steering_transfer")

    # -------------------------------------------------------------- RQ4: error mass as flip signal
    def rq4(self):
        d = self.D[(self.D.grid == self.gi) & (self.D.set.isin(["main", "flip"]))]
        fv = [v for v in self.cfg["flip_variants"] if v not in self.dropped]
        d = d[d.variant.isin(fv)].copy()
        if not len(d):
            self.notes.append("RQ4 skipped: no flip-variant graphs.")
            return
        d["label"] = 1 - d.agree
        res = []
        # does error mass rise on agreeing prompts?
        for v in fv:
            x = d[(d.variant == v) & (d.agree == 1)].d_err.values
            if len(x):
                m, p = S.perm_test_paired(x, np.zeros_like(x), self.cfg["n_perm"])
                res.append(dict(analysis="error-mass change on agreeing prompts", variant=v, n=len(x), mean_d_err=m,
                                median_d_err=float(np.median(x)), p_greater_0=p))
        raw = S.raw_auroc(d.d_err.values, d.label.values)
        cv1 = S.grouped_cv_auroc(d[["d_err"]].values, d.label.values, d.group.values, self.cfg["cv_folds"])
        cv2 = S.grouped_cv_auroc(d[["d_err", "d_E"]].values, d.label.values, d.group.values, self.cfg["cv_folds"])
        cv3 = S.grouped_cv_auroc(d[["d_err", "err_a"]].values, d.label.values, d.group.values, self.cfg["cv_folds"])
        res.append(dict(analysis="AUROC raw Δε (no fitting)", variant="pooled", n=len(d), auroc=raw, n_pos=int(d.label.sum())))
        for name, cv in (("logistic [Δε] grouped-CV", cv1), ("logistic [Δε, d_E] grouped-CV", cv2), ("logistic [Δε, ε_BF16] grouped-CV", cv3)):
            res.append(dict(analysis=name, variant="pooled", n=cv["n"], n_pos=cv["n_pos"], auroc=cv["auroc"], lo=cv["lo"], hi=cv["hi"]))
        # baselines a reviewer will ask for: does Δε add anything beyond the output distribution itself?
        # (the variant's own margin is excluded: its sign IS the flip label)
        base_cv = {}
        dd = d.dropna(subset=["kl", "bf16_margin"]) if {"kl", "bf16_margin"} <= set(d.columns) else d.iloc[:0]
        if len(dd):
            for name, cols in (("baseline logistic [KL(BF16||q)] grouped-CV", ["kl"]),
                               ("baseline logistic [BF16 margin] grouped-CV", ["bf16_margin"]),
                               ("baseline logistic [KL, BF16 margin] grouped-CV", ["kl", "bf16_margin"]),
                               ("logistic [Δε, KL, BF16 margin] grouped-CV", ["d_err", "kl", "bf16_margin"])):
                cv = S.grouped_cv_auroc(dd[cols].values, dd.label.values, dd.group.values, self.cfg["cv_folds"])
                base_cv[name] = cv
                res.append(dict(analysis=name, variant="pooled", n=cv["n"], n_pos=cv["n_pos"], auroc=cv["auroc"], lo=cv["lo"], hi=cv["hi"]))
        for v in fv:
            dv = d[d.variant == v]
            res.append(dict(analysis="AUROC raw Δε", variant=v, n=len(dv), n_pos=int(dv.label.sum()),
                            auroc=S.raw_auroc(dv.d_err.values, dv.label.values)))
        self.table(pd.DataFrame(res), "rq4_error_mass_flip_prediction")
        self.summary["rq4"] = [{k: v for k, v in r.items()} for r in res]
        au = cv1["auroc"]
        if au == au:
            bl = base_cv.get("baseline logistic [KL, BF16 margin] grouped-CV", {}).get("auroc", float("nan"))
            fu = base_cv.get("logistic [Δε, KL, BF16 margin] grouped-CV", {}).get("auroc", float("nan"))
            self.verdicts.append(("H4", f"grouped-CV AUROC(Δε -> flip) = {au:.3f} [{cv1['lo']:.3f}, {cv1['hi']:.3f}] "
                                  f"(n={cv1['n']}, flips={cv1['n_pos']}); raw AUROC {raw:.3f}; "
                                  f"output-only baseline [KL, BF16 margin] {bl:.3f} -> with Δε {fu:.3f}",
                                  "SUPPORTED" if au > 0.65 else ("REFUTED" if au <= 0.55 else "INCONCLUSIVE")))
            if bl == bl and fu == fu:
                self.verdicts.append(("H4 (beyond output shift)", f"adding Δε to [KL, BF16 margin] changes AUROC by {fu - bl:+.3f}",
                                      "ADDS SIGNAL" if fu - bl > 0.02 else "NO ADDED SIGNAL"))
        else:
            self.verdicts.append(("H4", f"not enough flips to evaluate (n_pos={cv1['n_pos']})", "INCONCLUSIVE"))
        # F5 ROC
        from sklearn.metrics import roc_curve
        plt.figure(figsize=(4.2, 4))
        for name, cv, c in (("Δε", cv1, PAL[0]), ("Δε + d_E", cv2, PAL[1])):
            if cv["scores"] is not None:
                fpr, tpr, _ = roc_curve(d.label.values, cv["scores"])
                plt.plot(fpr, tpr, color=c, label=f"{name} (AUROC {cv['auroc']:.2f})")
        plt.plot([0, 1], [0, 1], color="grey", ls=":")
        plt.xlabel("false positive rate")
        plt.ylabel("true positive rate")
        plt.title("F5  Error-node mass predicts answer flips")
        plt.legend(fontsize=7, frameon=False)
        self.fig("F5_roc_error_mass")

    # -------------------------------------------------------------- ablations, FVU, adaptation, kernel
    def ablations(self):
        d = self.D[(self.D.set.isin(["main", "ablation"])) & (self.D.grid == self.gi) & (self.D.agree == 1)]
        ids = self.sel["ablation"]
        d = d[d.pid.isin(ids)]
        vs = ["int4_rtn"] + [v for v in self.cfg["variants_ablation"]]
        g = d[d.variant.isin(vs)].groupby("variant").agg(n=("d_E", "size"), median_dE=("d_E", "median"),
                                                         median_dV=("d_V", "median"), median_derr=("d_err", "median")).reindex(vs).reset_index()
        g["label"] = [self.label(v) for v in g.variant]
        self.table(g, "ablation_component_layer")
        if g.median_dE.notna().any():
            plt.figure(figsize=(5.5, 3))
            plt.barh(g.label, g.median_dE, color=[PAL[0]] + [PAL[2]] * (len(g) - 1))
            plt.xlabel("median d_E vs BF16 (ablation prompts)")
            plt.title("Which component / layers drive divergence (INT4-RTN applied partially)")
            self.fig("F9_ablation_component_layer")

    def fvu(self):
        rows = []
        for f in os.listdir(self.P["fvu"]):
            if f.endswith(".json"):
                rows += json.load(open(os.path.join(self.P["fvu"], f)))
        if not rows:
            self.notes.append("No FVU results.")
            return
        F = pd.DataFrame(rows)
        base = F[F.variant == "base"].set_index("layer")
        F["d_fvu"] = F.apply(lambda r: r.fvu - base.fvu.get(r.layer, np.nan), axis=1)
        self.table(F, "fvu_per_layer")
        g = F.groupby("variant").agg(mean_fvu=("fvu", "mean"), mean_d_fvu=("d_fvu", "mean"), mean_l0=("l0", "mean"),
                                     mean_cos=("cos", "mean")).reset_index()
        piv = self.dmain()
        g["median_dE"] = [float(np.nanmedian(piv[v])) if v in piv else np.nan for v in g.variant]
        g["label"] = [self.label(v) for v in g.variant]
        self.table(g, "fvu_summary_vs_graph_distance")
        self.summary["fvu"] = g.to_dict("records")
        sp = S.spearman_ci(g.mean_d_fvu.values, g.median_dE.values, 500)
        self.notes.append(f"Across variants, Spearman(ΔFVU, median d_E) = {sp['rho']:.2f} (n={sp['n']}). "
                          "Compare quantized variants with the N3 controls at the same perturbation norm: similar ΔFVU "
                          "but different d_E means the graph change is not just dictionary misfit.")
        plt.figure(figsize=(6, 3.6))
        show = [v for v in ["base", "int8_rtn", "int4_rtn", "nf4", "gptq4", "int3_rtn", "gptq3", "gauss_s0", "shuffle_s0"] if v in set(F.variant)]
        for i, v in enumerate(show):
            s = F[F.variant == v].sort_values("layer")
            plt.plot(s.layer, s.fvu, label=self.label(v), color="#999999" if self.V.get(v, {}).get("role", "").startswith("noise") else PAL[i % len(PAL)],
                     ls="--" if self.V.get(v, {}).get("role", "").startswith("noise") else "-")
        plt.xlabel("layer")
        plt.ylabel("transcoder FVU")
        plt.title("Frozen-transcoder fit under quantization (mismatch control)")
        plt.legend(fontsize=6, frameon=False, ncol=2)
        self.fig("F10_fvu_per_layer")

    def adapt(self):
        rows = []
        for f in os.listdir(self.P["adapt"]):
            if f.endswith(".json"):
                rows += json.load(open(os.path.join(self.P["adapt"], f)))
        if rows:
            Ad = pd.DataFrame(rows)
            self.table(Ad, "adapt_per_layer")
            self.table(Ad.groupby("variant").agg(fvu_before=("fvu_before", "mean"), fvu_after=("fvu_after", "mean"),
                                                 l0_before=("l0_before", "mean"), l0_after=("l0_after", "mean"),
                                                 self_cos=("self_cos_mean", "mean"), frac_cos_gt_0p9=("frac_cos_gt_0p9", "mean"),
                                                 n_drifted=("n_drifted", "sum"), n_one_to_many=("n_one_to_many", "sum")).reset_index(),
                       "adapt_alignment_summary")
            fc = float(Ad.frac_cos_gt_0p9.mean())
            self.verdicts.append(("Adaptation validity", f"mean fraction of features with decoder self-cosine > 0.9 "
                                  f"after adaptation = {fc:.1%}; mean steps used "
                                  f"{Ad.steps_used.mean() if 'steps_used' in Ad else float('nan'):.0f}",
                                  "FEATURE IDS PRESERVED" if fc >= 0.9 else "FEATURE DRIFT: interpret F11 with care"))
        d = self.D[self.D.set == "adapt"]
        ids = self.sel["adapt"]
        out, dec = [], []
        floor = self.delta0.get(self.primary_floor, np.nan) if getattr(self, "primary_floor", None) else np.nan
        for q in [x for x in self.cfg["adapt_variants"] if x != "base"]:
            orig = self.D[(self.D.set == "main") & (self.D.grid == self.gi) & (self.D.variant == q) & self.D.pid.isin(ids)]
            dq = d[d.adapt_q == q] if "adapt_q" in d.columns else d.iloc[:0]
            if len(orig):
                out.append(dict(variant=q, comparison=f"BF16 vs {q} (frozen BF16 transcoders)", n=len(orig),
                                median_dE=float(orig.d_E.median()), median_dErr=float(orig.d_err.median())))
            for tag, g in dq.groupby("variant"):
                out.append(dict(variant=q, comparison=tag.replace("ADAPT:", ""), n=len(g), median_dE=float(g.d_E.median()),
                                median_dErr=float(g.d_err.median())))
            # decomposition on paired prompts: total = d(BF16, q | frozen); model part = d(BF16+adapt, q+adapt)
            # (each model read with a dictionary fitted to it); lens part = total - model part
            tot = orig.set_index("pid").d_E
            mod = dq[dq.variant == f"ADAPT:base+adapt|{q}+adapt"].set_index("pid").d_E
            jj = tot.index.intersection(mod.index)
            if len(jj):
                T_, M_ = tot.loc[jj].values, mod.loc[jj].values
                frac = S.bootstrap_fn_ci(len(jj), lambda ii: float(np.median(M_[ii]) / max(np.median(T_[ii]), 1e-9)), self.cfg["n_boot"])
                dec.append(dict(variant=q, n=len(jj), total_dE=float(np.median(T_)), model_dE=float(np.median(M_)),
                                lens_dE=float(np.median(T_) - np.median(M_)), model_fraction=frac[0],
                                model_fraction_lo=frac[1], model_fraction_hi=frac[2], delta0=floor))
                self.verdicts.append((f"Model vs lens ({self.label(q)})",
                                      f"median d_E frozen {np.median(T_):.3f} -> adapted {np.median(M_):.3f}; model share "
                                      f"{frac[0]:.0%} [{frac[1]:.0%}, {frac[2]:.0%}] (n={len(jj)}, δ0={floor:.3f})",
                                      "NO CHANGE BEYOND FLOOR (frozen d_E <= δ0)" if not np.median(T_) > floor else
                                      ("CHANGE PERSISTS (mechanism)" if np.median(M_) > floor else "MOSTLY LENS MISFIT")))
        if out:
            self.table(pd.DataFrame(out), "adapt_2x2")
            self.summary["adapt_2x2"] = out
        if dec:
            self.table(pd.DataFrame(dec), "adapt_decomposition_model_vs_lens")
            self.summary["adapt_decomposition"] = dec
            Dd = pd.DataFrame(dec)
            plt.figure(figsize=(4.8, 0.5 * len(Dd) + 1.6))
            y = np.arange(len(Dd))
            plt.barh(y, Dd.model_dE, color=PAL[0], label="model change (adapted transcoders)")
            plt.barh(y, Dd.lens_dE, left=Dd.model_dE, color="#bbbbbb", label="transcoder misfit")
            if floor == floor:
                plt.axvline(floor, color="black", ls=":", lw=1, label=f"δ0({self.primary_floor})")
            plt.yticks(y, [self.label(v) for v in Dd.variant])
            plt.xlabel("median d_E vs BF16")
            plt.title("F11  How much of the graph change is the model vs the lens?")
            plt.legend(fontsize=7, frameon=False)
            self.fig("F11_model_vs_lens_decomposition")

    def kernel(self):
        p = os.path.join(self.P["kernel"], "result.json")
        if os.path.exists(p):
            k = json.load(open(p))
            self.summary["kernel_check"] = k
            self.table(pd.DataFrame([k]), "kernel_check")

    def timing(self):
        rows = []
        for f in os.listdir(self.P["timing"]):
            d = json.load(open(os.path.join(self.P["timing"], f)))
            rows.append(dict(job=f[:-5], mean_seconds=d["mean"], n=d["n"]))
        if rows:
            T = pd.DataFrame(rows)
            self.table(T, "timing_graphs")
            m = float(np.average(T.mean_seconds, weights=T.n))
            self.summary["timing"] = dict(mean_graph_seconds=m,
                                          proposal_scale_gpu_hours=6000 * m / 3600)

    def power(self):
        n = len(self.sel["main"])
        self.summary["power"] = dict(
            n_traced_main=n,
            power_n200_diff10_disc30=S.power_paired_proportions(200, 0.10, 0.30),
            power_actual_n_diff10_disc30=S.power_paired_proportions(max(n, 1), 0.10, 0.30),
        )

    # -------------------------------------------------------------- Figure 1: side-by-side graphs
    def figure1(self):
        ex = self.sel.get("examples") or self.sel["main"][:1]
        if not ex:
            return
        pid = ex[0]
        b, q = self.S("base", pid), self.S("int4_rtn", pid)
        if b is None or q is None:
            return
        toks = b.meta["input_tokens"]
        fig, axes = plt.subplots(1, 2, figsize=(11, 4.6), sharey=True)
        for ax, (s, other, title) in zip(axes, ((b, q, "BF16"), (q, b, "INT4-RTN g128"))):
            d_, s_, w_, _ = s.edges_at(self.gi)
            od, os_, _, _ = other.edges_at(self.gi)
            shared = set(zip(od.tolist(), os_.tolist()))
            nk, _ = s.nodes_at(self.gi)
            onk = set(other.nodes_at(self.gi)[0].tolist())

            def xy(k):
                t, l, p, f = dec_key(np.array([k]))
                t, l, p, f = int(t[0]), int(l[0]), int(p[0]), int(f[0])
                y = {0: l + 1, 1: l + 1, 2: 0, 3: self.cfg["n_layers"] + 1}[t]
                jitter = ((f * 2654435761) % 1000) / 1000 * 0.6 - 0.3 if t == 0 else (0.35 if t == 1 else 0)
                return p + jitter, y

            order = np.argsort(np.abs(w_))[-400:]
            for i in order:
                (x0, y0), (x1, y1) = xy(s_[i]), xy(d_[i])
                sh = (int(d_[i]), int(s_[i])) in shared
                ax.plot([x0, x1], [y0, y1], color="#bbbbbb" if sh else (PAL[0] if title == "BF16" else PAL[1]),
                        lw=0.4 if sh else 0.8, alpha=0.5 if sh else 0.8, zorder=1)
            for k in nk.tolist():
                x, y = xy(k)
                t = int(dec_key(np.array([k]))[0][0])
                mk = {0: "o", 1: "s", 2: "^", 3: "*"}[t]
                ax.scatter(x, y, s=10 if t < 2 else 30, marker=mk, zorder=2,
                           color="#555555" if k in onk else (PAL[0] if title == "BF16" else PAL[1]))
            ax.set_title(f"{title}: {s.meta['n_nodes_default']} nodes, {s.meta['n_edges_default']} edges, "
                         f"ε={s.meta['error_mass']:.2f}", fontsize=8)
            ax.set_xticks(range(len(toks)))
            ax.set_xticklabels([self._tok(t) for t in toks], rotation=60, fontsize=6)
            ax.set_xlabel("token position")
        axes[0].set_ylabel("layer (0 = embeddings, top = logit)")
        dd = M.compare(b, q, self.gi)
        fig.suptitle(f"F0  Same answer, different graph: '{self.prompts[pid]['prompt']}'  "
                     f"(edge Jaccard {dd['J_E']:.2f}; grey = shared, colour = unique)", fontsize=9)
        self.fig("F0_side_by_side_graphs")

    def _tok(self, t):
        if not hasattr(self, "_tokzr"):
            try:
                from transformers import AutoTokenizer
                self._tokzr = AutoTokenizer.from_pretrained(self.cfg["model_name"])
            except Exception:
                self._tokzr = None
        return self._tokzr.decode([t]) if self._tokzr else str(t)

    # -------------------------------------------------------------- report
    def report(self):
        L = []
        cfg = self.cfg
        L.append(f"# Rashomon Circuits — results ({cfg['preset']})\n")
        L.append(f"Model `{cfg['model_name']}` + frozen transcoders `{cfg['transcoder_set']}`, dtype {cfg['dtype']}. "
                 "Quantization is **simulated** (weights quantized, then dequantized back into the BF16 model).\n")
        L.append("**Question.** When a quantized model gives the same top-1 answer as BF16, does its attribution graph "
                 "(the features and edges that produce the answer) change by more than calibrated noise, and how much "
                 "of that change is the model itself versus the BF16-trained transcoders fitting it worse?\n")
        L.append("- **H1** graphs of agreeing INT4/NF4 variants differ beyond the primary noise floor (N3, matched-norm "
                 "perturbations) on at least 30% of prompts.\n"
                 "- **H2** divergence grows as bits shrink, and GPTQ < RTN at equal bits (common-agreement prompts).\n"
                 "- **H3** interventions chosen on the BF16 graph transfer worse where the graph changed more "
                 "(also after controlling for KL, ΔFVU and Δε).\n"
                 "- **H4** the error-node mass change Δε predicts answer flips, beyond output-only baselines "
                 "(KL, BF16 margin).\n"
                 "- **Model vs lens**: transcoders re-fitted to each model split the graph change into a model part "
                 "and a transcoder-misfit part.\n")
        ntask = defaultdict(int)
        for i in self.sel["main"]:
            ntask[self.prompts[i]["task"]] += 1
        L.append(f"Sample sizes actually traced: main {len(self.sel['main'])} agreeing prompts "
                 f"({', '.join(f'{t}={n}' for t, n in sorted(ntask.items()))}; requested {cfg['n_agree_per_task']}/task), "
                 f"{len(self.sel['flip'])} flip prompts, {len(self.sel['ablation'])} ablation prompts, "
                 f"{len(self.sel['adapt'])} adaptation prompts. Default pruning (τ_n, τ_e) = {tuple(cfg['default_grid'])}. "
                 f"Positive control (BF16 graphs of two different same-task prompts): median d_E = "
                 f"{getattr(self, 'pos_ceiling', float('nan')):.3f}; this is the scale of a genuinely different circuit.\n")
        L.append("## Hypothesis verdicts\n")
        L.append("| Hypothesis | Evidence | Verdict |\n|---|---|---|")
        for h, e, v in self.verdicts:
            L.append(f"| {h} | {e} | **{v}** |")
        L.append("\n## Noise floors (95th percentile of d_E)\n")
        for k, v in getattr(self, "delta0", {}).items():
            L.append(f"- {k}: δ0 = {v:.4f}  (n = {len(self.floor_dists[k])})")
        L.append(f"- primary floor for H1: {getattr(self, 'primary_floor', None)} (fixed order N3 > N2 > N1; a floor "
                 "is skipped only if it is missing or degenerate with δ0 = 0)\n")
        L.append("## Agreement and selection\n")
        L.append("| variant | top-1 agreement with BF16 |\n|---|---|")
        for v, r in sorted(self.sel["agree_rates"].items(), key=lambda kv: -kv[1]):
            L.append(f"| {self.label(v)} | {r:.3f} |")
        if self.sel.get("dropped"):
            L.append(f"\nDropped (agreement < {cfg['min_agree_rate']}): {self.sel['dropped']}\n")
        if self.summary.get("activations"):
            af = self.summary["activation_floor"]
            L.append(f"\n## Activations vs attribution graphs (forward pass only, no gradients)\n")
            L.append(f"d_A = 1 - Jaccard of all active transcoder features (layer, position, feature); floors are the 95th "
                     f"percentile under {af['floor']}: d_A0 = {af['dA0']:.3f}, d_E0 = {af['dE0']:.3f}. "
                     "'graph only' = the graph moved beyond its floor while the activations stayed inside theirs "
                     "(the change comes from the attribution/pruning step); 'both' = a change in the model itself.\n")
            L.append("| variant | n | median d_A | median d_E | both | graph only | acts only | neither | ρ(d_A, d_E) |\n"
                     "|---|---|---|---|---|---|---|---|---|")
            for r in self.summary["activations"]:
                L.append(f"| {r['label']} | {r['n']} | {r['median_dA']:.3f} | {r['median_dE']:.3f} | {r['both']} | "
                         f"{r['graph_only']} | {r['acts_only']} | {r['neither']} | {r['spearman_dA_dE']:.2f} |")
        if "timing" in self.summary:
            t = self.summary["timing"]
            L.append(f"\n## Compute\nMean attribution time per graph: {t['mean_graph_seconds']:.1f}s -> proposal scale "
                     f"(6,000 graphs) ≈ {t['proposal_scale_gpu_hours']:.0f} GPU-hours on this hardware.\n")
        if "power" in self.summary:
            p = self.summary["power"]
            L.append(f"Power (McNemar, 10-pt ambiguity difference, 30% discordance): n=200 -> {p['power_n200_diff10_disc30']:.2f}; "
                     f"this run (n={p['n_traced_main']}) -> {p['power_actual_n_diff10_disc30']:.2f}.\n")
        if "kernel_check" in self.summary:
            L.append("## Real-kernel spot check (NF4)\n```\n" + json.dumps(self.summary["kernel_check"], indent=1) + "\n```\n")
        L.append("## Notes\n")
        for n in self.notes:
            L.append(f"- {n}")
        L.append("\n## Files\n")
        L.append("Tables: `results/tables/` (CSV + LaTeX). Figures: `results/figs/` (PNG + PDF): F0 side-by-side graphs, "
                 "F1 distance CDF vs floors, F2 ambiguity vs δ, F3 transfer vs distance, F4 per-layer edge survival, "
                 "F5 ROC error mass, F6 behaviour vs circuit fidelity, F7 multiplicity vs #configs, "
                 "F8 cross-precision transfer matrix, F9 component/layer ablation, F10 FVU per layer, "
                 "F11 model-vs-lens decomposition, F12 activation vs graph distance. "
                 "Raw: `results/distances.csv`, `results/interventions.csv`; circuit-tracer JSON for the example "
                 "graphs in `graph_json/` (open with `circuit_tracer.frontend.local_server.serve`).")
        txt = "\n".join(L)
        open(os.path.join(self.P["results"], "report.md"), "w", encoding="utf-8").write(txt)
        self.summary["verdicts"] = self.verdicts
        self.summary["notes"] = self.notes
        json.dump(self.summary, open(os.path.join(self.P["results"], "summary.json"), "w"), indent=1, default=float)
        try:
            print(txt, flush=True)
        except UnicodeEncodeError:          # e.g. a cp1252 Windows console; the file itself is UTF-8
            print(txt.encode("ascii", "replace").decode(), flush=True)


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--reuse-distances", action="store_true", help="load results/distances.csv instead of recomputing")
    ap.add_argument("--workers", type=int, default=max(1, min(6, (os.cpu_count() or 2) - 2)))
    a = ap.parse_args(argv)
    an = A(a.out)
    an.build_distances(reuse=a.reuse_distances, workers=a.workers)
    for step in ("rq1", "rq2", "rashomon", "layers", "activations", "rq3", "rq4", "ablations", "fvu", "adapt", "kernel",
                 "timing", "power", "figure1"):
        try:
            getattr(an, step)()
        except Exception as e:
            an.notes.append(f"section `{step}` failed: {type(e).__name__}: {e}")
            traceback.print_exc()
    an.report()


if __name__ == "__main__":
    main()
''',
# ============================== rashomon_circuits/cert10_spec.json ==============================
'rashomon_circuits/cert10_spec.json': r'''{"_meta": {"k": 10, "seeds": ["gauss_s0", "gauss_s1", "gauss_s2", "gauss_s3", "gauss_s4", "gauss_s5", "gauss_s6"]}, "twohop-0031": {"cert10_ablate": [[0, 11, 3202, 0.0], [1, 4, 16200, 0.0], [1, 4, 11503, 0.0], [0, 11, 11612, 0.0], [0, 11, 12756, 0.0], [4, 11, 16170, 0.0], [0, 9, 10875, 0.0], [0, 6, 9379, 0.0], [0, 1, 5590, 0.0], [0, 3, 5057, 0.0]], "uncert10_ablate": [[19, 14, 8794, 0.0], [7, 14, 6844, 0.0], [9, 14, 1211, 0.0], [6, 14, 1467, 0.0], [7, 14, 14255, 0.0], [9, 14, 13447, 0.0], [9, 14, 15090, 0.0], [15, 14, 16322, 0.0], [6, 5, 5440, 0.0], [7, 14, 5480, 0.0]]}, "add-0045": {"cert10_ablate": [[1, 4, 12545, 0.0], [2, 1, 3631, 0.0], [18, 9, 14883, 0.0], [22, 9, 6702, 0.0], [6, 9, 10611, 0.0], [0, 5, 8090, 0.0], [15, 1, 851, 0.0], [0, 1, 2998, 0.0], [0, 9, 2449, 0.0], [10, 9, 16017, 0.0]], "uncert10_ablate": [[21, 9, 10088, 0.0], [24, 9, 1585, 0.0], [14, 9, 10141, 0.0], [24, 9, 261, 0.0], [23, 9, 11183, 0.0], [25, 9, 672, 0.0], [12, 9, 13146, 0.0], [15, 9, 13859, 0.0], [23, 9, 15764, 0.0], [24, 9, 2267, 0.0]]}, "antonym-0108": {"cert10_ablate": [[0, 2, 2368, 0.0], [1, 2, 6674, 0.0], [7, 2, 3099, 0.0], [7, 2, 2318, 0.0], [6, 3, 2368, 0.0], [7, 5, 5971, 0.0], [9, 1, 3569, 0.0], [0, 7, 13177, 0.0], [0, 5, 4383, 0.0], [2, 3, 10670, 0.0]], "uncert10_ablate": [[16, 8, 16175, 0.0], [14, 8, 2752, 0.0], [22, 8, 5565, 0.0], [16, 8, 3013, 0.0], [14, 8, 8203, 0.0], [12, 8, 4592, 0.0], [4, 5, 7409, 0.0], [7, 8, 9425, 0.0], [24, 8, 11316, 0.0], [12, 3, 4364, 0.0]]}, "twohop-0141": {"cert10_ablate": [[4, 2, 6028, 0.0], [0, 8, 8918, 0.0], [0, 2, 10935, 0.0], [2, 4, 9962, 0.0], [7, 5, 6650, 0.0], [4, 8, 6087, 0.0], [4, 2, 1898, 0.0], [0, 8, 6445, 0.0], [1, 4, 788, 0.0], [0, 1, 15455, 0.0]], "uncert10_ablate": [[25, 13, 3724, 0.0], [18, 13, 868, 0.0], [15, 13, 8853, 0.0], [15, 13, 15041, 0.0], [11, 13, 15102, 0.0], [17, 13, 7190, 0.0], [14, 13, 7492, 0.0], [16, 13, 13497, 0.0], [10, 13, 8977, 0.0], [3, 5, 12109, 0.0]]}, "add-0038": {"cert10_ablate": [[0, 1, 3314, 0.0], [0, 1, 3110, 0.0], [0, 1, 13548, 0.0], [6, 2, 7729, 0.0], [2, 9, 13760, 0.0], [7, 9, 10596, 0.0], [0, 9, 6347, 0.0], [0, 6, 4417, 0.0], [0, 8, 9582, 0.0], [3, 6, 8740, 0.0]], "uncert10_ablate": [[23, 9, 3280, 0.0], [23, 9, 11432, 0.0], [14, 9, 7947, 0.0], [19, 9, 10291, 0.0], [25, 9, 8573, 0.0], [7, 9, 4401, 0.0], [18, 9, 9552, 0.0], [17, 9, 13794, 0.0], [10, 9, 16373, 0.0], [10, 9, 4311, 0.0]]}, "antonym-0029": {"cert10_ablate": [[3, 5, 8948, 0.0], [3, 3, 13023, 0.0], [4, 3, 3644, 0.0], [13, 8, 12238, 0.0], [19, 8, 6885, 0.0], [0, 1, 16061, 0.0], [25, 8, 8276, 0.0], [1, 2, 7304, 0.0], [4, 1, 14592, 0.0], [10, 1, 7106, 0.0]], "uncert10_ablate": [[19, 8, 13068, 0.0], [17, 8, 16382, 0.0], [17, 8, 12220, 0.0], [25, 8, 13341, 0.0], [18, 7, 2893, 0.0], [22, 8, 5291, 0.0], [20, 8, 6379, 0.0], [23, 8, 11997, 0.0], [17, 8, 1534, 0.0], [19, 8, 5881, 0.0]]}, "twohop-0155": {"cert10_ablate": [[4, 11, 11157, 0.0], [3, 9, 11017, 0.0], [5, 9, 9025, 0.0], [0, 11, 4789, 0.0], [9, 5, 1924, 0.0], [4, 14, 8677, 0.0], [0, 1, 3636, 0.0], [0, 1, 6048, 0.0], [0, 11, 9936, 0.0], [0, 8, 9026, 0.0]], "uncert10_ablate": [[15, 11, 9538, 0.0], [25, 14, 3963, 0.0], [15, 14, 15041, 0.0], [5, 14, 5820, 0.0], [23, 14, 14344, 0.0], [14, 14, 15644, 0.0], [11, 14, 2067, 0.0], [11, 14, 5692, 0.0], [12, 13, 14663, 0.0], [9, 14, 14630, 0.0]]}, "add-0188": {"cert10_ablate": [[0, 2, 16200, 0.0], [0, 9, 2053, 0.0], [2, 5, 2246, 0.0], [0, 1, 13269, 0.0], [9, 9, 8101, 0.0], [4, 6, 7153, 0.0], [2, 5, 8275, 0.0], [0, 9, 5463, 0.0], [0, 1, 5194, 0.0], [25, 9, 7426, 0.0]], "uncert10_ablate": [[25, 9, 6324, 0.0], [22, 9, 14506, 0.0], [23, 9, 8967, 0.0], [14, 9, 10141, 0.0], [24, 9, 6063, 0.0], [24, 9, 9412, 0.0], [21, 9, 9006, 0.0], [15, 9, 8470, 0.0], [23, 9, 13877, 0.0], [6, 8, 2121, 0.0]]}, "antonym-0014": {"cert10_ablate": [[22, 8, 10372, 0.0], [2, 5, 14301, 0.0], [0, 2, 15236, 0.0], [0, 4, 651, 0.0], [0, 7, 2816, 0.0], [0, 5, 12303, 0.0], [0, 8, 1941, 0.0], [0, 1, 1131, 0.0], [1, 2, 15734, 0.0], [1, 2, 3135, 0.0]], "uncert10_ablate": [[21, 8, 13694, 0.0], [22, 8, 9779, 0.0], [18, 8, 3942, 0.0], [20, 8, 5333, 0.0], [12, 8, 9764, 0.0], [16, 8, 5378, 0.0], [17, 8, 1534, 0.0], [10, 6, 10514, 0.0], [4, 3, 2794, 0.0], [6, 8, 13851, 0.0]]}, "twohop-0064": {"cert10_ablate": [[18, 15, 3724, 0.0], [1, 4, 10831, 0.0], [0, 1, 1847, 0.0], [0, 4, 16209, 0.0], [0, 15, 2514, 0.0], [0, 1, 12186, 0.0], [0, 1, 2616, 0.0], [0, 6, 14300, 0.0], [10, 1, 6804, 0.0], [4, 15, 2866, 0.0]], "uncert10_ablate": [[24, 15, 273, 0.0], [15, 15, 15041, 0.0], [19, 15, 7210, 0.0], [25, 15, 5491, 0.0], [23, 15, 1939, 0.0], [23, 15, 10181, 0.0], [13, 15, 3542, 0.0], [14, 15, 1667, 0.0], [20, 15, 3325, 0.0], [25, 15, 10830, 0.0]]}, "add-0029": {"cert10_ablate": [[24, 9, 5999, 0.0], [9, 1, 3056, 0.0], [0, 1, 8489, 0.0], [0, 1, 1494, 0.0], [6, 5, 9865, 0.0], [21, 3, 8824, 0.0], [0, 2, 10351, 0.0], [2, 8, 3031, 0.0], [0, 1, 8446, 0.0], [6, 9, 3892, 0.0]], "uncert10_ablate": [[25, 9, 6324, 0.0], [23, 9, 6720, 0.0], [23, 9, 10088, 0.0], [20, 9, 8955, 0.0], [18, 9, 969, 0.0], [13, 9, 10280, 0.0], [11, 9, 10646, 0.0], [18, 9, 8757, 0.0], [12, 8, 5162, 0.0], [16, 9, 4068, 0.0]]}, "antonym-0024": {"cert10_ablate": [[0, 2, 3302, 0.0], [15, 5, 10306, 0.0], [4, 5, 14857, 0.0], [24, 8, 16149, 0.0], [2, 5, 4739, 0.0], [3, 3, 7123, 0.0], [3, 8, 4520, 0.0], [0, 5, 4682, 0.0], [1, 2, 12759, 0.0], [0, 5, 12380, 0.0]], "uncert10_ablate": [[19, 8, 15310, 0.0], [19, 8, 3417, 0.0], [24, 8, 4333, 0.0], [23, 8, 11516, 0.0], [15, 8, 12117, 0.0], [18, 8, 3900, 0.0], [2, 5, 14123, 0.0], [9, 8, 14877, 0.0], [6, 8, 4859, 0.0], [10, 6, 7213, 0.0]]}, "twohop-0065": {"cert10_ablate": [[1, 5, 4919, 0.0], [1, 9, 5766, 0.0], [4, 6, 6948, 0.0], [11, 12, 8375, 0.0], [0, 3, 9578, 0.0], [1, 1, 3135, 0.0], [6, 5, 3874, 0.0], [1, 4, 7826, 0.0], [0, 10, 11860, 0.0], [1, 5, 726, 0.0]], "uncert10_ablate": [[17, 13, 5862, 0.0], [12, 13, 1354, 0.0], [17, 13, 9249, 0.0], [16, 13, 12147, 0.0], [10, 10, 3107, 0.0], [9, 13, 9372, 0.0], [2, 5, 11629, 0.0], [14, 13, 1667, 0.0], [10, 13, 13744, 0.0], [1, 10, 8633, 0.0]]}, "add-0155": {"cert10_ablate": [[24, 9, 9949, 0.0], [3, 6, 14918, 0.0], [1, 2, 961, 0.0], [4, 9, 9653, 0.0], [0, 6, 12604, 0.0], [1, 1, 12410, 0.0], [4, 6, 7153, 0.0], [0, 8, 8090, 0.0], [0, 1, 14538, 0.0], [2, 6, 8212, 0.0]], "uncert10_ablate": [[23, 9, 14021, 0.0], [22, 9, 14506, 0.0], [22, 9, 7142, 0.0], [24, 9, 12552, 0.0], [25, 9, 1086, 0.0], [21, 9, 11550, 0.0], [24, 9, 77, 0.0], [22, 9, 11592, 0.0], [24, 9, 5241, 0.0], [24, 9, 202, 0.0]]}, "antonym-0106": {"cert10_ablate": [[21, 8, 13505, 0.0], [0, 1, 11406, 0.0], [20, 2, 5862, 0.0], [0, 3, 11406, 0.0], [17, 2, 10666, 0.0], [2, 3, 3418, 0.0], [0, 2, 3202, 0.0], [10, 7, 6642, 0.0], [4, 1, 7234, 0.0], [0, 6, 8597, 0.0]], "uncert10_ablate": [[19, 8, 13581, 0.0], [18, 8, 584, 0.0], [20, 8, 3141, 0.0], [20, 8, 11434, 0.0], [22, 8, 8109, 0.0], [13, 8, 2904, 0.0], [3, 3, 13296, 0.0], [20, 8, 7110, 0.0], [1, 3, 1806, 0.0], [7, 8, 2553, 0.0]]}, "twohop-0086": {"cert10_ablate": [[0, 3, 13096, 0.0], [0, 4, 10656, 0.0], [4, 9, 8047, 0.0], [0, 4, 15147, 0.0], [0, 8, 7968, 0.0], [0, 10, 9598, 0.0], [0, 8, 14555, 0.0], [23, 13, 276, 0.0], [0, 5, 4379, 0.0], [5, 13, 13917, 0.0]], "uncert10_ablate": [[17, 13, 3133, 0.0], [15, 13, 8853, 0.0], [25, 13, 5639, 0.0], [15, 13, 15041, 0.0], [14, 13, 11909, 0.0], [20, 13, 10897, 0.0], [14, 13, 10737, 0.0], [13, 13, 5411, 0.0], [19, 13, 7210, 0.0], [24, 13, 5888, 0.0]]}, "add-0021": {"cert10_ablate": [[9, 1, 2762, 0.0], [0, 7, 8131, 0.0], [0, 6, 14196, 0.0], [21, 9, 13224, 0.0], [2, 6, 6811, 0.0], [4, 2, 14857, 0.0], [0, 1, 10172, 0.0], [7, 8, 12103, 0.0], [4, 6, 15142, 0.0], [0, 4, 6306, 0.0]], "uncert10_ablate": [[23, 9, 6720, 0.0], [24, 9, 5778, 0.0], [22, 9, 27, 0.0], [18, 9, 9137, 0.0], [14, 9, 10141, 0.0], [16, 9, 6179, 0.0], [17, 9, 15386, 0.0], [11, 9, 10646, 0.0], [24, 9, 2291, 0.0], [17, 9, 14506, 0.0]]}, "antonym-0000": {"cert10_ablate": [[22, 8, 6976, 0.0], [0, 3, 13282, 0.0], [7, 5, 5303, 0.0], [2, 2, 12794, 0.0], [5, 3, 2853, 0.0], [3, 3, 5257, 0.0], [0, 5, 3960, 0.0], [0, 1, 6421, 0.0], [0, 5, 6734, 0.0], [0, 2, 6133, 0.0]], "uncert10_ablate": [[20, 8, 6829, 0.0], [22, 8, 8944, 0.0], [20, 8, 14564, 0.0], [13, 8, 12530, 0.0], [20, 8, 13504, 0.0], [12, 8, 9764, 0.0], [23, 8, 13400, 0.0], [24, 8, 11175, 0.0], [7, 8, 6329, 0.0], [4, 5, 4729, 0.0]]}, "twohop-0163": {"cert10_ablate": [[0, 4, 3826, 0.0], [0, 5, 3957, 0.0], [4, 4, 349, 0.0], [1, 10, 14137, 0.0], [6, 5, 15674, 0.0], [0, 4, 10591, 0.0], [21, 13, 5807, 0.0], [10, 5, 7399, 0.0], [0, 9, 12747, 0.0], [1, 1, 4199, 0.0]], "uncert10_ablate": [[15, 13, 15041, 0.0], [15, 13, 8853, 0.0], [18, 13, 11660, 0.0], [14, 13, 7492, 0.0], [15, 13, 2328, 0.0], [11, 13, 15102, 0.0], [15, 13, 16322, 0.0], [15, 13, 5255, 0.0], [4, 10, 13368, 0.0], [7, 9, 6884, 0.0]]}, "add-0055": {"cert10_ablate": [[15, 9, 15323, 0.0], [1, 1, 15250, 0.0], [15, 9, 2666, 0.0], [1, 1, 4143, 0.0], [4, 4, 8300, 0.0], [2, 1, 6441, 0.0], [5, 6, 15235, 0.0], [0, 1, 9165, 0.0], [2, 1, 15681, 0.0], [25, 9, 5868, 0.0]], "uncert10_ablate": [[25, 9, 6324, 0.0], [22, 9, 12670, 0.0], [21, 9, 10078, 0.0], [14, 9, 10141, 0.0], [23, 9, 8732, 0.0], [24, 9, 9591, 0.0], [24, 9, 261, 0.0], [19, 9, 2797, 0.0], [15, 9, 8470, 0.0], [24, 9, 15601, 0.0]]}, "antonym-0016": {"cert10_ablate": [[24, 8, 9017, 0.0], [0, 6, 15853, 0.0], [24, 8, 46, 0.0], [10, 1, 14174, 0.0], [1, 5, 13715, 0.0], [14, 7, 12066, 0.0], [1, 4, 11472, 0.0], [0, 1, 3523, 0.0], [0, 1, 7679, 0.0], [3, 6, 11218, 0.0]], "uncert10_ablate": [[22, 8, 13867, 0.0], [21, 8, 9347, 0.0], [22, 8, 12470, 0.0], [25, 8, 2159, 0.0], [14, 6, 5586, 0.0], [25, 8, 2011, 0.0], [13, 8, 12530, 0.0], [24, 8, 10637, 0.0], [10, 5, 14030, 0.0], [24, 8, 12197, 0.0]]}, "twohop-0003": {"cert10_ablate": [[4, 11, 5994, 0.0], [7, 11, 12788, 0.0], [1, 10, 2227, 0.0], [1, 11, 15896, 0.0], [0, 1, 6116, 0.0], [4, 9, 6271, 0.0], [0, 8, 6681, 0.0], [0, 1, 10345, 0.0], [0, 11, 13548, 0.0], [2, 11, 9080, 0.0]], "uncert10_ablate": [[23, 14, 15092, 0.0], [14, 14, 1667, 0.0], [25, 14, 9667, 0.0], [11, 14, 15102, 0.0], [24, 14, 12072, 0.0], [13, 14, 10038, 0.0], [24, 14, 237, 0.0], [9, 14, 13447, 0.0], [17, 14, 9249, 0.0], [8, 14, 11140, 0.0]]}, "add-0071": {"cert10_ablate": [[25, 9, 8520, 0.0], [4, 2, 13543, 0.0], [0, 7, 13578, 0.0], [15, 5, 15123, 0.0], [5, 8, 6611, 0.0], [25, 9, 12855, 0.0], [8, 9, 1590, 0.0], [20, 9, 4816, 0.0], [2, 6, 9053, 0.0], [1, 9, 14273, 0.0]], "uncert10_ablate": [[25, 9, 6324, 0.0], [22, 9, 12670, 0.0], [24, 9, 6063, 0.0], [24, 9, 2039, 0.0], [22, 9, 11592, 0.0], [19, 9, 6241, 0.0], [12, 9, 13146, 0.0], [19, 9, 14422, 0.0], [15, 9, 12697, 0.0], [12, 9, 1120, 0.0]]}, "antonym-0066": {"cert10_ablate": [[0, 5, 8400, 0.0], [5, 6, 4586, 0.0], [19, 9, 4951, 0.0], [2, 6, 3364, 0.0], [1, 4, 13789, 0.0], [6, 6, 11075, 0.0], [0, 4, 11621, 0.0], [0, 4, 13936, 0.0], [2, 4, 193, 0.0], [24, 9, 8955, 0.0]], "uncert10_ablate": [[19, 9, 486, 0.0], [24, 9, 2718, 0.0], [18, 9, 13586, 0.0], [20, 9, 4636, 0.0], [15, 9, 16330, 0.0], [18, 9, 4217, 0.0], [23, 9, 16355, 0.0], [18, 9, 3900, 0.0], [15, 9, 9851, 0.0], [24, 9, 12965, 0.0]]}, "twohop-0154": {"cert10_ablate": [[17, 13, 7767, 0.0], [0, 1, 6116, 0.0], [0, 4, 2375, 0.0], [0, 4, 5640, 0.0], [14, 10, 9327, 0.0], [4, 1, 6028, 0.0], [5, 2, 1687, 0.0], [6, 1, 4516, 0.0], [0, 1, 4993, 0.0], [4, 1, 5291, 0.0]], "uncert10_ablate": [[22, 13, 4673, 0.0], [18, 13, 15009, 0.0], [21, 13, 13483, 0.0], [19, 13, 2115, 0.0], [19, 13, 8794, 0.0], [14, 13, 4896, 0.0], [20, 13, 3634, 0.0], [14, 13, 1667, 0.0], [5, 13, 5820, 0.0], [5, 10, 2974, 0.0]]}, "add-0085": {"cert10_ablate": [[0, 1, 9397, 0.0], [18, 9, 12090, 0.0], [0, 9, 200, 0.0], [1, 1, 16339, 0.0], [1, 8, 11051, 0.0], [0, 9, 14570, 0.0], [0, 9, 6347, 0.0], [2, 1, 14703, 0.0], [1, 9, 14273, 0.0], [0, 1, 1896, 0.0]], "uncert10_ablate": [[23, 9, 11185, 0.0], [22, 9, 12670, 0.0], [21, 9, 2708, 0.0], [24, 9, 5668, 0.0], [18, 9, 9552, 0.0], [24, 9, 2267, 0.0], [16, 9, 9177, 0.0], [12, 9, 1120, 0.0], [17, 9, 13794, 0.0], [11, 9, 6859, 0.0]]}, "antonym-0079": {"cert10_ablate": [[2, 8, 1496, 0.0], [0, 6, 4052, 0.0], [0, 1, 12200, 0.0], [1, 3, 6727, 0.0], [0, 3, 8008, 0.0], [0, 2, 2187, 0.0], [4, 2, 81, 0.0], [1, 8, 16015, 0.0], [0, 3, 4929, 0.0], [3, 3, 13741, 0.0]], "uncert10_ablate": [[22, 8, 11195, 0.0], [19, 8, 6776, 0.0], [17, 8, 2718, 0.0], [23, 8, 11997, 0.0], [23, 8, 10567, 0.0], [16, 8, 3013, 0.0], [21, 8, 1582, 0.0], [19, 8, 28, 0.0], [17, 7, 2809, 0.0], [14, 8, 15770, 0.0]]}, "twohop-0030": {"cert10_ablate": [[5, 12, 10077, 0.0], [0, 11, 2115, 0.0], [6, 11, 4786, 0.0], [6, 16, 3078, 0.0], [0, 13, 189, 0.0], [2, 11, 7541, 0.0], [10, 1, 7106, 0.0], [0, 13, 4705, 0.0], [1, 9, 5766, 0.0], [1, 16, 9572, 0.0]], "uncert10_ablate": [[14, 11, 15658, 0.0], [25, 16, 4640, 0.0], [14, 16, 10737, 0.0], [15, 16, 5255, 0.0], [12, 16, 1354, 0.0], [25, 16, 15121, 0.0], [11, 16, 15102, 0.0], [15, 16, 11961, 0.0], [25, 16, 14342, 0.0], [22, 16, 1150, 0.0]]}, "add-0154": {"cert10_ablate": [[2, 1, 8552, 0.0], [0, 1, 4956, 0.0], [0, 6, 4539, 0.0], [0, 9, 12507, 0.0], [0, 1, 15504, 0.0], [2, 2, 11764, 0.0], [10, 9, 3190, 0.0], [4, 2, 6349, 0.0], [6, 2, 2267, 0.0], [3, 9, 6337, 0.0]], "uncert10_ablate": [[23, 9, 3280, 0.0], [14, 9, 10141, 0.0], [18, 9, 3478, 0.0], [25, 9, 4988, 0.0], [19, 9, 2797, 0.0], [21, 9, 2903, 0.0], [20, 9, 5030, 0.0], [25, 9, 9521, 0.0], [3, 8, 15048, 0.0], [4, 2, 14081, 0.0]]}, "antonym-0071": {"cert10_ablate": [[0, 7, 839, 0.0], [1, 1, 14189, 0.0], [3, 4, 10553, 0.0], [0, 4, 15665, 0.0], [0, 7, 11465, 0.0], [0, 5, 699, 0.0], [9, 7, 7669, 0.0], [9, 7, 10444, 0.0], [0, 2, 4385, 0.0], [0, 7, 4888, 0.0]], "uncert10_ablate": [[22, 8, 15435, 0.0], [1, 5, 7545, 0.0], [25, 8, 4190, 0.0], [1, 8, 15222, 0.0], [9, 5, 3397, 0.0], [4, 3, 4011, 0.0], [1, 8, 4070, 0.0], [13, 8, 13159, 0.0], [10, 5, 1230, 0.0], [1, 5, 10618, 0.0]]}, "twohop-0127": {"cert10_ablate": [[6, 5, 11380, 0.0], [0, 4, 138, 0.0], [7, 1, 6756, 0.0], [2, 10, 9627, 0.0], [4, 9, 5905, 0.0], [2, 9, 2290, 0.0], [4, 1, 6028, 0.0], [10, 1, 10933, 0.0], [5, 3, 9509, 0.0], [0, 12, 16026, 0.0]], "uncert10_ablate": [[18, 13, 11660, 0.0], [24, 13, 394, 0.0], [15, 13, 16322, 0.0], [20, 13, 13850, 0.0], [23, 13, 4857, 0.0], [14, 13, 1667, 0.0], [2, 10, 9770, 0.0], [20, 13, 3325, 0.0], [12, 12, 14663, 0.0], [23, 13, 7464, 0.0]]}, "add-0053": {"cert10_ablate": [[2, 6, 16244, 0.0], [17, 9, 10088, 0.0], [14, 9, 4963, 0.0], [0, 1, 15038, 0.0], [10, 1, 10933, 0.0], [3, 8, 11700, 0.0], [2, 1, 14870, 0.0], [0, 1, 6766, 0.0], [0, 6, 9099, 0.0], [1, 1, 1861, 0.0]], "uncert10_ablate": [[22, 9, 7767, 0.0], [23, 9, 11185, 0.0], [17, 9, 7088, 0.0], [25, 9, 13367, 0.0], [14, 9, 11295, 0.0], [21, 9, 1467, 0.0], [17, 9, 13794, 0.0], [25, 9, 780, 0.0], [23, 9, 13014, 0.0], [8, 2, 14791, 0.0]]}, "antonym-0096": {"cert10_ablate": [[1, 4, 1235, 0.0], [4, 1, 9757, 0.0], [15, 8, 12765, 0.0], [0, 5, 8211, 0.0], [6, 8, 4859, 0.0], [2, 5, 15221, 0.0], [3, 4, 14694, 0.0], [0, 5, 13548, 0.0], [0, 4, 13840, 0.0], [0, 2, 885, 0.0]], "uncert10_ablate": [[24, 8, 10293, 0.0], [16, 8, 16175, 0.0], [11, 8, 11774, 0.0], [24, 8, 5378, 0.0], [13, 8, 13159, 0.0], [19, 8, 3119, 0.0], [4, 5, 7409, 0.0], [5, 3, 15562, 0.0], [7, 7, 7319, 0.0], [24, 8, 10221, 0.0]]}, "twohop-0116": {"cert10_ablate": [[0, 4, 3801, 0.0], [3, 9, 11017, 0.0], [0, 8, 15423, 0.0], [7, 13, 1460, 0.0], [0, 13, 1448, 0.0], [3, 2, 6473, 0.0], [3, 2, 5998, 0.0], [0, 5, 4379, 0.0], [2, 13, 4319, 0.0], [4, 2, 13937, 0.0]], "uncert10_ablate": [[24, 13, 15694, 0.0], [25, 13, 1676, 0.0], [15, 13, 7164, 0.0], [14, 13, 7492, 0.0], [20, 13, 12526, 0.0], [15, 13, 5255, 0.0], [13, 13, 2315, 0.0], [8, 13, 5119, 0.0], [13, 13, 5411, 0.0], [5, 13, 5820, 0.0]]}, "add-0037": {"cert10_ablate": [[0, 5, 4380, 0.0], [0, 1, 5788, 0.0], [0, 1, 4823, 0.0], [15, 8, 14065, 0.0], [0, 9, 2449, 0.0], [14, 1, 6940, 0.0], [0, 1, 14497, 0.0], [9, 6, 3610, 0.0], [0, 9, 9312, 0.0], [0, 2, 4965, 0.0]], "uncert10_ablate": [[23, 9, 3280, 0.0], [20, 9, 10358, 0.0], [14, 9, 10141, 0.0], [25, 9, 11718, 0.0], [23, 9, 4057, 0.0], [20, 9, 1185, 0.0], [23, 9, 5978, 0.0], [16, 9, 6390, 0.0], [5, 2, 2671, 0.0], [6, 9, 11724, 0.0]]}, "antonym-0013": {"cert10_ablate": [[23, 8, 7188, 0.0], [5, 5, 4746, 0.0], [0, 2, 11802, 0.0], [0, 5, 12524, 0.0], [0, 2, 16176, 0.0], [0, 2, 3934, 0.0], [0, 1, 2514, 0.0], [1, 2, 1608, 0.0], [8, 1, 3815, 0.0], [3, 2, 13424, 0.0]], "uncert10_ablate": [[20, 8, 5659, 0.0], [17, 5, 15506, 0.0], [24, 8, 9144, 0.0], [25, 8, 7906, 0.0], [8, 5, 3181, 0.0], [15, 8, 6450, 0.0], [16, 7, 906, 0.0], [4, 5, 13892, 0.0], [7, 5, 3644, 0.0], [10, 5, 2663, 0.0]]}, "twohop-0156": {"cert10_ablate": [[0, 10, 4687, 0.0], [0, 1, 10317, 0.0], [0, 5, 9026, 0.0], [0, 5, 3549, 0.0], [1, 3, 15751, 0.0], [0, 5, 11426, 0.0], [1, 1, 4199, 0.0], [2, 3, 14895, 0.0], [0, 1, 2647, 0.0], [5, 2, 14302, 0.0]], "uncert10_ablate": [[15, 13, 15041, 0.0], [23, 13, 4074, 0.0], [24, 13, 14745, 0.0], [8, 13, 15207, 0.0], [14, 13, 588, 0.0], [12, 12, 14663, 0.0], [15, 13, 11961, 0.0], [1, 5, 2579, 0.0], [4, 10, 4367, 0.0], [7, 9, 6884, 0.0]]}, "add-0169": {"cert10_ablate": [[0, 1, 9793, 0.0], [8, 9, 11145, 0.0], [1, 1, 6510, 0.0], [0, 1, 14968, 0.0], [0, 4, 9083, 0.0], [0, 9, 4866, 0.0], [1, 9, 14273, 0.0], [0, 1, 8446, 0.0], [0, 4, 1577, 0.0], [10, 1, 883, 0.0]], "uncert10_ablate": [[24, 9, 9582, 0.0], [17, 9, 15386, 0.0], [16, 9, 4068, 0.0], [22, 9, 3427, 0.0], [15, 9, 5443, 0.0], [22, 9, 13619, 0.0], [18, 9, 6338, 0.0], [15, 9, 10896, 0.0], [21, 9, 13210, 0.0], [1, 3, 14143, 0.0]]}, "antonym-0036": {"cert10_ablate": [[0, 2, 9310, 0.0], [9, 1, 15819, 0.0], [0, 1, 354, 0.0], [1, 2, 13107, 0.0], [5, 8, 13502, 0.0], [0, 1, 7738, 0.0], [0, 4, 9739, 0.0], [1, 2, 16177, 0.0], [1, 5, 726, 0.0], [4, 4, 3556, 0.0]], "uncert10_ablate": [[18, 8, 2733, 0.0], [20, 7, 1536, 0.0], [23, 7, 6792, 0.0], [13, 5, 6592, 0.0], [9, 6, 1073, 0.0], [16, 8, 4278, 0.0], [14, 6, 5338, 0.0], [4, 6, 6743, 0.0], [4, 6, 7753, 0.0], [25, 8, 2742, 0.0]]}, "twohop-0108": {"cert10_ablate": [[0, 3, 13096, 0.0], [1, 9, 16375, 0.0], [9, 10, 1440, 0.0], [12, 1, 12493, 0.0], [0, 2, 12403, 0.0], [1, 10, 14025, 0.0], [2, 5, 11749, 0.0], [0, 10, 15508, 0.0], [0, 4, 423, 0.0], [0, 9, 6758, 0.0]], "uncert10_ablate": [[16, 13, 7484, 0.0], [25, 13, 14116, 0.0], [14, 13, 7492, 0.0], [19, 13, 8794, 0.0], [23, 13, 14306, 0.0], [5, 13, 5820, 0.0], [14, 13, 15644, 0.0], [7, 5, 3878, 0.0], [4, 13, 6087, 0.0], [9, 13, 1211, 0.0]]}, "add-0103": {"cert10_ablate": [[0, 6, 2444, 0.0], [0, 1, 5215, 0.0], [15, 5, 3211, 0.0], [9, 9, 8101, 0.0], [0, 9, 200, 0.0], [0, 1, 353, 0.0], [0, 1, 14037, 0.0], [1, 1, 5923, 0.0], [6, 9, 8123, 0.0], [0, 1, 2998, 0.0]], "uncert10_ablate": [[20, 9, 148, 0.0], [17, 9, 7088, 0.0], [22, 9, 12670, 0.0], [24, 9, 1585, 0.0], [24, 9, 261, 0.0], [15, 9, 13859, 0.0], [25, 9, 11718, 0.0], [15, 9, 4737, 0.0], [18, 9, 9410, 0.0], [25, 9, 8090, 0.0]]}, "antonym-0050": {"cert10_ablate": [[25, 8, 4126, 0.0], [0, 1, 12698, 0.0], [2, 8, 2051, 0.0], [1, 2, 13890, 0.0], [1, 1, 9620, 0.0], [1, 1, 12781, 0.0], [3, 3, 7302, 0.0], [0, 7, 12819, 0.0], [0, 1, 2405, 0.0], [0, 4, 5490, 0.0]], "uncert10_ablate": [[15, 8, 3725, 0.0], [19, 8, 5881, 0.0], [25, 8, 7983, 0.0], [16, 8, 1042, 0.0], [18, 8, 12737, 0.0], [13, 8, 13159, 0.0], [25, 8, 5084, 0.0], [24, 8, 7630, 0.0], [16, 8, 1235, 0.0], [10, 5, 5485, 0.0]]}, "twohop-0040": {"cert10_ablate": [[7, 10, 1471, 0.0], [1, 3, 15751, 0.0], [0, 9, 42, 0.0], [4, 13, 14124, 0.0], [2, 10, 95, 0.0], [7, 10, 11292, 0.0], [2, 10, 1539, 0.0], [19, 10, 5954, 0.0], [4, 9, 6786, 0.0], [0, 4, 11253, 0.0]], "uncert10_ablate": [[16, 13, 13497, 0.0], [23, 13, 7412, 0.0], [5, 13, 5820, 0.0], [1, 10, 12117, 0.0], [20, 13, 3634, 0.0], [10, 13, 8977, 0.0], [7, 13, 6844, 0.0], [10, 13, 2109, 0.0], [9, 13, 3776, 0.0], [16, 12, 5014, 0.0]]}, "add-0072": {"cert10_ablate": [[0, 1, 2115, 0.0], [0, 1, 6133, 0.0], [13, 9, 10982, 0.0], [1, 1, 14341, 0.0], [7, 1, 462, 0.0], [4, 5, 14857, 0.0], [1, 1, 16339, 0.0], [8, 1, 4823, 0.0], [4, 2, 9757, 0.0], [8, 9, 13150, 0.0]], "uncert10_ablate": [[24, 9, 2964, 0.0], [21, 9, 9150, 0.0], [15, 9, 13859, 0.0], [24, 9, 9499, 0.0], [17, 9, 7088, 0.0], [16, 9, 16362, 0.0], [13, 9, 8360, 0.0], [23, 9, 4417, 0.0], [16, 9, 8901, 0.0], [22, 9, 234, 0.0]]}, "antonym-0026": {"cert10_ablate": [[8, 5, 2051, 0.0], [0, 5, 7600, 0.0], [2, 2, 13911, 0.0], [0, 5, 12200, 0.0], [0, 1, 1131, 0.0], [0, 4, 5297, 0.0], [0, 4, 9739, 0.0], [4, 5, 9754, 0.0], [11, 5, 7648, 0.0], [0, 2, 6133, 0.0]], "uncert10_ablate": [[23, 8, 9285, 0.0], [15, 6, 2215, 0.0], [20, 8, 14564, 0.0], [8, 5, 7937, 0.0], [20, 6, 5358, 0.0], [12, 8, 9764, 0.0], [5, 5, 15827, 0.0], [3, 3, 11712, 0.0], [2, 3, 3175, 0.0], [3, 3, 7802, 0.0]]}, "twohop-0093": {"cert10_ablate": [[25, 13, 14336, 0.0], [0, 8, 15423, 0.0], [10, 10, 2566, 0.0], [3, 9, 9864, 0.0], [2, 9, 8887, 0.0], [0, 10, 1847, 0.0], [0, 1, 6048, 0.0], [2, 3, 14895, 0.0], [0, 1, 10650, 0.0], [11, 1, 9183, 0.0]], "uncert10_ablate": [[24, 13, 394, 0.0], [25, 13, 1676, 0.0], [14, 13, 13624, 0.0], [15, 13, 15041, 0.0], [14, 13, 1667, 0.0], [19, 13, 7084, 0.0], [7, 13, 9631, 0.0], [24, 13, 3772, 0.0], [16, 12, 5014, 0.0], [1, 5, 2579, 0.0]]}, "add-0148": {"cert10_ablate": [[0, 1, 1801, 0.0], [0, 1, 105, 0.0], [0, 1, 2189, 0.0], [1, 6, 8236, 0.0], [1, 6, 7015, 0.0], [1, 4, 14277, 0.0], [8, 9, 1441, 0.0], [1, 1, 1861, 0.0], [0, 5, 6306, 0.0], [12, 8, 3252, 0.0]], "uncert10_ablate": [[22, 9, 12670, 0.0], [18, 9, 9137, 0.0], [25, 9, 1086, 0.0], [25, 9, 8736, 0.0], [21, 9, 11550, 0.0], [25, 9, 15809, 0.0], [7, 9, 4401, 0.0], [8, 9, 15115, 0.0], [20, 9, 1053, 0.0], [10, 9, 16373, 0.0]]}, "antonym-0112": {"cert10_ablate": [[24, 8, 9283, 0.0], [0, 3, 12823, 0.0], [1, 2, 1875, 0.0], [0, 2, 5358, 0.0], [2, 1, 7343, 0.0], [10, 3, 2290, 0.0], [1, 3, 11771, 0.0], [6, 2, 16223, 0.0], [0, 2, 4298, 0.0], [1, 5, 1235, 0.0]], "uncert10_ablate": [[20, 8, 16299, 0.0], [18, 8, 13858, 0.0], [19, 8, 13029, 0.0], [25, 8, 584, 0.0], [21, 8, 16036, 0.0], [20, 8, 10562, 0.0], [5, 2, 4249, 0.0], [13, 8, 9604, 0.0], [23, 8, 14287, 0.0], [21, 7, 2192, 0.0]]}, "twohop-0010": {"cert10_ablate": [[0, 5, 11986, 0.0], [23, 13, 13880, 0.0], [24, 13, 8620, 0.0], [0, 8, 2015, 0.0], [4, 2, 15561, 0.0], [0, 1, 1847, 0.0], [7, 1, 6756, 0.0], [3, 2, 12247, 0.0], [4, 5, 1019, 0.0], [5, 4, 12419, 0.0]], "uncert10_ablate": [[19, 13, 11872, 0.0], [16, 13, 12042, 0.0], [15, 13, 8853, 0.0], [15, 13, 5255, 0.0], [18, 13, 3483, 0.0], [14, 13, 13624, 0.0], [14, 13, 15644, 0.0], [16, 13, 13497, 0.0], [22, 13, 7687, 0.0], [10, 10, 2566, 0.0]]}, "add-0127": {"cert10_ablate": [[0, 6, 14196, 0.0], [0, 1, 13737, 0.0], [0, 8, 13004, 0.0], [0, 9, 7514, 0.0], [8, 9, 4091, 0.0], [4, 9, 297, 0.0], [5, 8, 14529, 0.0], [6, 1, 2267, 0.0], [0, 1, 5430, 0.0], [2, 7, 638, 0.0]], "uncert10_ablate": [[22, 9, 27, 0.0], [25, 9, 4278, 0.0], [17, 9, 7088, 0.0], [13, 9, 8360, 0.0], [18, 9, 5882, 0.0], [23, 9, 11946, 0.0], [15, 9, 10896, 0.0], [24, 9, 3518, 0.0], [14, 9, 8190, 0.0], [25, 9, 3029, 0.0]]}, "antonym-0113": {"cert10_ablate": [[2, 3, 1496, 0.0], [4, 5, 15846, 0.0], [4, 2, 4, 0.0], [4, 1, 14981, 0.0], [0, 2, 10855, 0.0], [5, 5, 9561, 0.0], [0, 3, 6960, 0.0], [2, 1, 4356, 0.0], [0, 4, 5194, 0.0], [0, 4, 10315, 0.0]], "uncert10_ablate": [[18, 8, 5258, 0.0], [24, 8, 1925, 0.0], [15, 8, 3564, 0.0], [14, 8, 8203, 0.0], [11, 8, 11774, 0.0], [23, 8, 4850, 0.0], [17, 8, 8857, 0.0], [4, 3, 6681, 0.0], [8, 3, 1300, 0.0], [8, 3, 12140, 0.0]]}, "twohop-0092": {"cert10_ablate": [[0, 1, 11938, 0.0], [1, 13, 927, 0.0], [6, 14, 2417, 0.0], [6, 8, 7775, 0.0], [0, 4, 4315, 0.0], [0, 11, 8163, 0.0], [0, 4, 11221, 0.0], [0, 11, 3636, 0.0], [5, 5, 9123, 0.0], [0, 11, 1509, 0.0]], "uncert10_ablate": [[22, 14, 9057, 0.0], [19, 14, 14579, 0.0], [15, 14, 5255, 0.0], [14, 14, 10737, 0.0], [22, 14, 4099, 0.0], [13, 14, 5411, 0.0], [24, 14, 189, 0.0], [14, 14, 588, 0.0], [10, 14, 7399, 0.0], [5, 14, 5820, 0.0]]}, "add-0108": {"cert10_ablate": [[18, 9, 5944, 0.0], [17, 4, 4461, 0.0], [0, 6, 15285, 0.0], [0, 6, 9384, 0.0], [0, 1, 13720, 0.0], [1, 2, 3992, 0.0], [1, 1, 9493, 0.0], [13, 9, 10415, 0.0], [5, 6, 1042, 0.0], [1, 6, 12363, 0.0]], "uncert10_ablate": [[23, 9, 382, 0.0], [24, 9, 3775, 0.0], [23, 9, 8732, 0.0], [20, 9, 90, 0.0], [19, 9, 658, 0.0], [16, 9, 11704, 0.0], [23, 9, 9698, 0.0], [15, 9, 8267, 0.0], [9, 8, 3555, 0.0], [24, 8, 4950, 0.0]]}, "antonym-0007": {"cert10_ablate": [[14, 5, 5338, 0.0], [4, 5, 880, 0.0], [4, 7, 10015, 0.0], [2, 5, 6356, 0.0], [25, 8, 2742, 0.0], [1, 2, 15687, 0.0], [4, 2, 95, 0.0], [0, 2, 1896, 0.0], [0, 4, 15665, 0.0], [0, 1, 2344, 0.0]], "uncert10_ablate": [[23, 8, 2654, 0.0], [22, 8, 2053, 0.0], [23, 8, 14270, 0.0], [24, 8, 2136, 0.0], [21, 8, 5635, 0.0], [18, 8, 8327, 0.0], [16, 8, 6579, 0.0], [25, 8, 11035, 0.0], [8, 8, 1988, 0.0], [22, 8, 7123, 0.0]]}, "twohop-0058": {"cert10_ablate": [[15, 13, 13059, 0.0], [4, 10, 128, 0.0], [0, 4, 138, 0.0], [0, 4, 13769, 0.0], [0, 5, 1966, 0.0], [0, 8, 6440, 0.0], [0, 1, 6048, 0.0], [0, 10, 3242, 0.0], [0, 5, 5631, 0.0], [0, 10, 424, 0.0]], "uncert10_ablate": [[24, 13, 13932, 0.0], [15, 13, 8853, 0.0], [21, 13, 13483, 0.0], [15, 13, 15041, 0.0], [18, 13, 11660, 0.0], [14, 13, 10737, 0.0], [9, 13, 13447, 0.0], [9, 13, 1211, 0.0], [17, 10, 887, 0.0], [6, 5, 5440, 0.0]]}, "add-0111": {"cert10_ablate": [[1, 1, 15250, 0.0], [3, 6, 15926, 0.0], [20, 9, 11293, 0.0], [0, 1, 5319, 0.0], [9, 9, 7967, 0.0], [2, 8, 6104, 0.0], [0, 9, 11608, 0.0], [2, 2, 2248, 0.0], [0, 9, 7514, 0.0], [2, 1, 14537, 0.0]], "uncert10_ablate": [[22, 9, 12670, 0.0], [24, 9, 13565, 0.0], [18, 9, 9137, 0.0], [14, 9, 10141, 0.0], [20, 9, 7426, 0.0], [24, 9, 261, 0.0], [17, 9, 15386, 0.0], [22, 9, 11592, 0.0], [23, 9, 2931, 0.0], [25, 9, 7519, 0.0]]}, "antonym-0025": {"cert10_ablate": [[0, 5, 13846, 0.0], [3, 4, 4315, 0.0], [0, 5, 12570, 0.0], [0, 5, 14947, 0.0], [2, 3, 2051, 0.0], [1, 2, 12759, 0.0], [0, 5, 13815, 0.0], [0, 2, 12623, 0.0], [1, 2, 15734, 0.0], [6, 3, 6140, 0.0]], "uncert10_ablate": [[20, 8, 5599, 0.0], [23, 8, 2137, 0.0], [8, 8, 15624, 0.0], [16, 8, 13305, 0.0], [4, 3, 2890, 0.0], [5, 8, 15940, 0.0], [8, 4, 1988, 0.0], [4, 8, 14442, 0.0], [16, 5, 10171, 0.0], [10, 5, 10514, 0.0]]}, "twohop-0002": {"cert10_ablate": [[7, 10, 6269, 0.0], [20, 13, 8290, 0.0], [0, 11, 11375, 0.0], [25, 13, 10179, 0.0], [2, 13, 3479, 0.0], [1, 5, 10277, 0.0], [9, 1, 3056, 0.0], [4, 5, 6948, 0.0], [1, 1, 11479, 0.0], [2, 8, 535, 0.0]], "uncert10_ablate": [[18, 13, 868, 0.0], [15, 13, 8853, 0.0], [21, 13, 13483, 0.0], [23, 13, 15263, 0.0], [19, 13, 2115, 0.0], [15, 13, 15041, 0.0], [15, 13, 5255, 0.0], [22, 13, 7170, 0.0], [23, 13, 7226, 0.0], [21, 13, 14684, 0.0]]}, "add-0030": {"cert10_ablate": [[24, 9, 13541, 0.0], [0, 1, 10317, 0.0], [14, 9, 9687, 0.0], [7, 8, 12103, 0.0], [0, 1, 2405, 0.0], [1, 9, 9770, 0.0], [0, 1, 15504, 0.0], [2, 2, 2248, 0.0], [0, 1, 13548, 0.0], [21, 3, 8824, 0.0]], "uncert10_ablate": [[25, 9, 6645, 0.0], [24, 9, 15320, 0.0], [19, 9, 732, 0.0], [24, 9, 5668, 0.0], [25, 9, 8742, 0.0], [23, 9, 7138, 0.0], [20, 9, 647, 0.0], [23, 9, 13877, 0.0], [21, 9, 2903, 0.0], [24, 9, 4695, 0.0]]}, "antonym-0034": {"cert10_ablate": [[0, 5, 8063, 0.0], [1, 5, 13951, 0.0], [15, 5, 10306, 0.0], [1, 4, 11472, 0.0], [0, 2, 1896, 0.0], [0, 4, 12678, 0.0], [0, 1, 96, 0.0], [0, 1, 7738, 0.0], [9, 1, 13483, 0.0], [0, 8, 7559, 0.0]], "uncert10_ablate": [[18, 8, 12737, 0.0], [21, 8, 2708, 0.0], [20, 8, 126, 0.0], [9, 8, 10466, 0.0], [13, 8, 1321, 0.0], [6, 5, 5443, 0.0], [15, 8, 10547, 0.0], [4, 3, 9757, 0.0], [6, 4, 14527, 0.0], [6, 6, 9486, 0.0]]}}''',
# ============================== rashomon_circuits/config.py ==============================
'rashomon_circuits/config.py': r'''"""Presets, variant registry and paths.

Every run is fully described by one JSON-serialisable dict (``cfg``). The orchestrator writes it to
``<out>/config.json`` and every worker reads it back, so a run can be resumed or re-analysed exactly.
"""
from __future__ import annotations

import copy
import json
import os

# --------------------------------------------------------------------------------------------------
# Variant registry
# --------------------------------------------------------------------------------------------------
# role:
#   reference  - the BF16 model every comparison is made against (M_0)
#   main       - quantized deployment variants that define the empirical Rashomon set
#   fragile    - aggressive variants (3-bit); analysed on the prompts where they still agree
#   noise_n2   - numerical-precision floor (same weights, higher-precision forward pass)
#   noise_n3   - matched-norm perturbation floor (Gaussian / shuffled real rounding error)
#   ablation   - component / layer-band quantization (which part of the network drives divergence)
# kind: base | hiprec | rtn | nf4 | gptq | gauss | shuffle


def V(name, kind, role, label, bits=16, group=128, scope="all", layers=None, seed=0, ref=None):
    return dict(name=name, kind=kind, role=role, label=label, bits=bits, group=group, scope=scope,
                layers=layers, seed=seed, ref=ref)


def variant_registry(n_layers: int = 26) -> dict:
    q = n_layers // 4
    bands = [(0, q - 1), (q, 2 * q - 1), (2 * q, 3 * q - 1), (3 * q, n_layers - 1)]
    vs = [
        V("base", "base", "reference", "BF16", bits=16),
        V("fp32", "hiprec", "noise_n2", "FP32 (N2)", bits=32),
        V("int8_rtn", "rtn", "main", "INT8-RTN (per-ch)", bits=8, group=-1),
        V("int8_rtn_g128", "rtn", "main", "INT8-RTN g128", bits=8, group=128),
        V("int4_rtn", "rtn", "main", "INT4-RTN g128", bits=4, group=128),
        V("int4_rtn_pc", "rtn", "main", "INT4-RTN (per-ch)", bits=4, group=-1),
        V("int3_rtn", "rtn", "fragile", "INT3-RTN g128", bits=3, group=128),
        V("nf4", "nf4", "main", "NF4 (bnb, b64)", bits=4, group=64),
        V("gptq8", "gptq", "main", "GPTQ-8bit g128", bits=8, group=128),
        V("gptq4", "gptq", "main", "GPTQ-4bit g128", bits=4, group=128),
        V("gptq4_pc", "gptq", "main", "GPTQ-4bit (per-ch)", bits=4, group=-1),
        V("gptq3", "gptq", "fragile", "GPTQ-3bit g128", bits=3, group=128),
        # N3 matched-norm controls (reference perturbation = INT4-RTN g128 rounding error)
        V("gauss_s0", "gauss", "noise_n3", "Gauss-matched s0", bits=4, seed=0, ref="int4_rtn"),
        V("gauss_s1", "gauss", "noise_n3", "Gauss-matched s1", bits=4, seed=1, ref="int4_rtn"),
        V("gauss_s2", "gauss", "noise_n3", "Gauss-matched s2", bits=4, seed=2, ref="int4_rtn"),
        # extra seeds for the stability certificate (S1); same construction, not part of the N3 floor
        *[V(f"gauss_s{sd}", "gauss", "cert_seed", f"Gauss-matched s{sd}", bits=4, seed=sd, ref="int4_rtn")
          for sd in range(3, 7)],
        V("shuffle_s0", "shuffle", "noise_n3", "Shuffled-error s0", bits=4, seed=0, ref="int4_rtn"),
        V("shuffle_s1", "shuffle", "noise_n3", "Shuffled-error s1", bits=4, seed=1, ref="int4_rtn"),
        V("shuffle_s2", "shuffle", "noise_n3", "Shuffled-error s2", bits=4, seed=2, ref="int4_rtn"),
        # ablations: which component / layers drive divergence (INT4-RTN g128 applied partially)
        V("int4_attn_only", "rtn", "ablation", "INT4 attn-only", bits=4, scope="attn"),
        V("int4_mlp_only", "rtn", "ablation", "INT4 MLP-only", bits=4, scope="mlp"),
    ]
    # deployer-side stability seeds (S3): quantized model + noise matched to its own quantization error
    for ref in ("int4_rtn", "nf4"):
        for sd in range(3):
            vs.append(V(f"{ref}+gauss_s{sd}", "qgauss", "deploy_seed", f"{ref} + noise s{sd}", bits=4, seed=sd, ref=ref))
    for a, b in bands:
        vs.append(V(f"int4_L{a}-{b}", "rtn", "ablation", f"INT4 layers {a}-{b}", bits=4, layers=[a, b]))
    return {v["name"]: v for v in vs}


# --------------------------------------------------------------------------------------------------
# Presets
# --------------------------------------------------------------------------------------------------
_COMMON = dict(
    model_name="google/gemma-2-2b",
    transcoder_set="gemma",            # = mwhanna/gemma-scope-transcoders (16k JumpReLU PLTs, frozen)
    n_layers=26,
    dtype="bfloat16",
    hiprec_dtype="float32",
    device="cuda",
    seed=0,
    # ---------------- prompts ----------------
    tasks=["twohop", "add", "antonym"],             # headline tasks (proposal #1)
    extra_tasks=[],                                 # e.g. ["singlehop", "ioi", "acronym"] (proposal #2)
    n_behavior_per_task=200,                        # prompts evaluated behaviourally
    n_agree_per_task=20,                            # agreeing prompts traced per task (main set)
    n_flip_total=30,                                # flip prompts traced for RQ4
    n_ablation_per_task=8,                          # agreeing prompts traced for ablation variants
    n_adapt_per_task=12,                            # agreeing prompts traced with adapted transcoders
    prefer_correct=True,
    min_agree_rate=0.5,                             # proposal: drop a variant (e.g. 3-bit) below this
    # ---------------- variants ----------------
    variants_main=["base", "fp32", "int8_rtn", "int4_rtn", "int3_rtn", "nf4", "gptq4", "gptq3",
                   "gauss_s0", "gauss_s1", "gauss_s2", "shuffle_s0"],
    # layer bands (int4_L*) are in the `full` preset; the course run spends that compute on the
    # adaptation control instead (it separates "the model changed" from "the transcoders stopped fitting")
    variants_ablation=["int4_attn_only", "int4_mlp_only"],
    flip_variants=["int8_rtn", "int4_rtn", "int3_rtn", "nf4", "gptq4", "gptq3"],
    adapt_variants=["base", "int4_rtn", "gptq4"],
    # ---------------- quantization ----------------
    nf4_blocksize=64,
    gptq_nsamples=64,
    gptq_seqlen=512,
    gptq_damp=0.01,
    gptq_act_order=False,
    gptq_blocksize=128,
    calib_dataset="wikitext",                       # wikitext-2-raw-v1 train; falls back to built-in text
    val_nseq=16,                                    # validation loss (Rashomon set definition)
    val_seqlen=512,
    # ---------------- attribution ----------------
    max_n_logits=1,                                 # single fixed target: BF16 top-1 token
    max_feature_nodes=4096,
    attr_batch_size=256,
    attr_batch_size_hiprec=32,
    offload=None,
    offload_hiprec="cpu",
    lazy_encoder=False,
    lazy_decoder=True,
    load_min_free_gb=14,      # a GPU worker waits (<=15 min) for this much free host RAM before loading
    mmap_snapshot=True,       # share the BF16 reference snapshot between workers via a memory-mapped file
    node_thresholds=[0.7, 0.8, 0.9],
    edge_thresholds=[0.95, 0.98],
    default_grid=[0.8, 0.98],
    export_examples=2,                              # prompts exported as circuit-tracer JSON (Fig. 1)
    # ---------------- interventions ----------------
    topk=[1, 3, 10],
    steer_scales=[-2.0, -1.0, 0.5, 2.0],
    steer_k=3,
    primary_k=3,
    freeze_attention=False,
    cross_variants=["base", "int8_rtn", "int4_rtn", "nf4", "gptq4"],
    intervention_variants=None,                     # None = all main variants; e.g. ["int4_rtn", "gptq4"]
    # ---------------- FVU / adaptation ----------------
    fvu_nseq=16,
    fvu_seqlen=128,
    adapt_nseq=96,
    adapt_seqlen=256,
    adapt_steps=300,
    adapt_batch_tokens=2048,
    adapt_lr=1e-4,
    adapt_sparsity_coef=0.05,
    # ---------------- kernel spot-check ----------------
    kernel_check=True,
    kernel_check_nprompts=60,
    # ---------------- statistics ----------------
    n_boot=10000,
    n_perm=10000,
    cv_folds=5,
    # ---------------- budget ----------------
    total_hours=11.0,
    reserve_hours_after_graphs=2.0,
    graph_rounds=3,                                 # prompt-major graph scheduling (see config.graph_round_ids)
)

PRESETS = {
    # CPU-only end-to-end test of the whole pipeline with GPT-2 + random JumpReLU transcoders
    "cpu_smoke": dict(
        model_name="gpt2", transcoder_set="random:512", n_layers=12, dtype="float32",
        hiprec_dtype="float64", device="cpu",
        tasks=["twohop", "add", "antonym"], extra_tasks=["singlehop", "ioi", "acronym"],
        n_behavior_per_task=6, n_agree_per_task=2, n_flip_total=3, n_ablation_per_task=1,
        n_adapt_per_task=1, min_agree_rate=0.0,
        variants_main=["base", "fp32", "int8_rtn", "int4_rtn", "nf4", "gptq4", "gptq3",
                       "gauss_s0", "shuffle_s0"],
        variants_ablation=["int4_attn_only", "int4_L0-2"],
        flip_variants=["int4_rtn", "gptq3"],
        cross_variants=["base", "int4_rtn", "gptq4"],
        gptq_nsamples=4, gptq_seqlen=64, calib_dataset="builtin", val_nseq=2, val_seqlen=64,
        max_feature_nodes=64, attr_batch_size=16, attr_batch_size_hiprec=16, offload_hiprec=None,
        export_examples=1, topk=[1, 3], steer_scales=[-1.0, 2.0],
        fvu_nseq=2, fvu_seqlen=32, adapt_nseq=4, adapt_seqlen=32, adapt_steps=3,
        adapt_batch_tokens=64, kernel_check=False, n_boot=200, n_perm=200, cv_folds=2,
        total_hours=1.0, reserve_hours_after_graphs=0.1, graph_rounds=2, adapt_variants=["base", "int4_rtn"],
    ),
    # Real Gemma-2-2B on Kaggle 2xT4, tiny sizes: checks every stage + benchmarks graph time (~25 min)
    "kaggle_smoke": dict(
        n_behavior_per_task=12, n_agree_per_task=2, n_flip_total=2, n_ablation_per_task=1,
        n_adapt_per_task=1, min_agree_rate=0.0,
        variants_ablation=["int4_attn_only", "int4_L0-5"],
        gptq_nsamples=8, gptq_seqlen=256, val_nseq=4, val_seqlen=256,
        max_feature_nodes=1024, export_examples=1, fvu_nseq=4, fvu_seqlen=64,
        adapt_nseq=8, adapt_seqlen=128, adapt_steps=5, adapt_batch_tokens=512,
        kernel_check_nprompts=12, n_boot=500, n_perm=500, cv_folds=2,
        total_hours=1.0, reserve_hours_after_graphs=0.25,
    ),
    # Course deliverable on Kaggle 2xT4 within one ~11 h session
    "course": dict(),
    # Proposal-scale study (A100/H100; multiple sessions via resume)
    "full": dict(
        extra_tasks=["singlehop", "ioi", "acronym"], n_behavior_per_task=400,
        n_agree_per_task=200, n_flip_total=200, n_ablation_per_task=40, n_adapt_per_task=40,
        variants_ablation=["int4_attn_only", "int4_mlp_only", "int4_L0-5", "int4_L6-11",
                           "int4_L12-17", "int4_L18-25"],
        variants_main=["base", "fp32", "int8_rtn", "int8_rtn_g128", "int4_rtn", "int4_rtn_pc",
                       "int3_rtn", "nf4", "gptq8", "gptq4", "gptq4_pc", "gptq3",
                       "gauss_s0", "gauss_s1", "gauss_s2", "shuffle_s0", "shuffle_s1", "shuffle_s2"],
        flip_variants=["int8_rtn", "int4_rtn", "int4_rtn_pc", "int3_rtn", "nf4", "gptq4",
                       "gptq4_pc", "gptq3"],
        max_feature_nodes=8192, attr_batch_size=512, gptq_nsamples=128,
        adapt_nseq=256, adapt_steps=600, total_hours=200.0, reserve_hours_after_graphs=6.0, graph_rounds=10,
    ),
    # Extension: Llama-3.2-1B with ReLU per-layer transcoders
    "llama_course": dict(
        model_name="meta-llama/Llama-3.2-1B", transcoder_set="llama", n_layers=16,
        variants_ablation=["int4_attn_only", "int4_mlp_only", "int4_L0-3", "int4_L4-7",
                           "int4_L8-11", "int4_L12-15"],
    ),
    # Generalization (proposal #2, Phase A): Qwen3-1.7B + circuit-tracer PLTs. UNTESTED: needs a
    # TransformerLens build that supports Qwen3 (circuit-tracer lists these transcoders as supported).
    "qwen3_course": dict(
        model_name="Qwen/Qwen3-1.7B", transcoder_set="mwhanna/qwen3-1.7b-transcoders-lowl0", n_layers=28,
        variants_ablation=["int4_attn_only", "int4_mlp_only", "int4_L0-6", "int4_L7-13",
                           "int4_L14-20", "int4_L21-27"],
    ),
    # Extension: Gemma-2-2B with the 426K cross-layer transcoder (needs >=40 GB GPU)
    "clt_course": dict(transcoder_set="mntss/clt-gemma-2-2b-426k", adapt_variants=[]),
}


def make_config(preset: str = "course", overrides: dict | None = None) -> dict:
    if preset not in PRESETS:
        raise KeyError(f"unknown preset {preset!r}; choose from {list(PRESETS)}")
    cfg = copy.deepcopy(_COMMON)
    cfg.update(copy.deepcopy(PRESETS[preset]))
    if overrides:
        cfg.update(overrides)
    cfg["preset"] = preset
    reg = variant_registry(cfg["n_layers"])
    cfg["variants"] = reg
    for key in ("variants_main", "variants_ablation", "flip_variants", "adapt_variants", "cross_variants",
                "intervention_variants"):
        for v in cfg[key] or []:
            if v not in reg:
                raise KeyError(f"{key}: unknown variant {v!r}")
    # matched-noise references must be computable in the same worker (they are derived on the fly)
    return cfg


def save_config(cfg: dict, out_dir: str) -> str:
    os.makedirs(out_dir, exist_ok=True)
    p = os.path.join(out_dir, "config.json")
    with open(p, "w") as f:
        json.dump(cfg, f, indent=1)
    return p


def load_config(out_dir: str) -> dict:
    with open(os.path.join(out_dir, "config.json")) as f:
        return json.load(f)


# --------------------------------------------------------------------------------------------------
# Graph scheduling (shared by run.py and worker.py)
# --------------------------------------------------------------------------------------------------
def graph_prompt_ids(s, cfg, v):
    ids = []
    if v in cfg["variants_main"]:
        ids += s["main"]
    if v == "base" or v in cfg["flip_variants"]:
        ids += s["flip"]
    if v == "base" or v in cfg["variants_ablation"]:
        ids += s["ablation"]
    seen, out = set(), []
    for i in ids:
        if i not in seen:
            seen.add(i)
            out.append(i)
    return out


def graph_round_ids(sel, cfg, v, r, R):
    """Prompt-major scheduling: round r (0..R-1) = r-th contiguous chunk of the main prompt list (tasks are
    interleaved, so every chunk is balanced); flip prompts go in the last round. If the deadline hits, every
    variant has graphs for the same leading prompts instead of some variants having none."""
    main = sel["main"]
    k = -(-len(main) // R) if main else 0
    chunk = set(main[r * k:(r + 1) * k])
    if r == R - 1:
        chunk |= set(sel["flip"])
    return [i for i in graph_prompt_ids(sel, cfg, v) if i in chunk]


# --------------------------------------------------------------------------------------------------
# Paths
# --------------------------------------------------------------------------------------------------
def paths(out_dir: str) -> dict:
    p = dict(
        root=out_dir,
        prompts=os.path.join(out_dir, "prompts.jsonl"),
        behavior=os.path.join(out_dir, "behavior"),
        selection=os.path.join(out_dir, "selection.json"),
        graphs=os.path.join(out_dir, "graphs"),
        examples=os.path.join(out_dir, "graph_json"),
        interventions=os.path.join(out_dir, "interventions"),
        fvu=os.path.join(out_dir, "fvu"),
        adapt=os.path.join(out_dir, "adapt"),
        kernel=os.path.join(out_dir, "kernel_check"),
        logs=os.path.join(out_dir, "logs"),
        results=os.path.join(out_dir, "results"),
        figs=os.path.join(out_dir, "results", "figs"),
        tables=os.path.join(out_dir, "results", "tables"),
        timing=os.path.join(out_dir, "timing"),
    )
    for k, v in p.items():
        if k not in ("root", "prompts", "selection"):
            os.makedirs(v, exist_ok=True)
    return p


def cache_dir() -> str:
    d = os.environ.get("RC_CACHE", os.path.join("/tmp" if os.name != "nt" else os.environ.get("TEMP", "."),
                                                "rc_cache"))
    os.makedirs(d, exist_ok=True)
    return d
''',
# ============================== rashomon_circuits/faith_spec.json ==============================
'rashomon_circuits/faith_spec.json': r'''{"_meta":{"n_single":400,"per_tier":50,"k_group":10,"seed":0,"seeds":["gauss_s0","gauss_s1","gauss_s2","gauss_s3","gauss_s4","gauss_s5","gauss_s6"]},"twohop-0031":{"singles":[1049573,1049663,1052212,1053569,1054166,1054624,1056674,1056739,1057218,1057602,1060514,1061578,1061920,1064763,2109555,2110947,2112528,3149119,3160692,4194727,4196651,4197574,4198619,4203518,4204164,4204493,4205440,4206128,4207302,5243125,5243546,5244082,5244846,5246021,5246327,5246837,5247384,5249249,5251605,5252041,5252551,5253745,5254715,5257210,6304376,7348264,8388746,8388786,8390455,8390623,8394692,8395222,8397503,8397634,8401150,8403755,8404023,9437915,9449931,9450314,9453362,10491118,10492315,10494533,10500156,11534369,11534413,11534760,11535035,11535136,11536922,11537578,11537848,11538784,11539551,11539834,11540104,11540328,11540412,11540575,11541615,11544382,11544871,11546182,11546648,11548324,11548732,11549061,13635719,13639099,13647514,14681512,1074795742,1074796963,1074798132,1074804537,1074806379,1075847094,1075854630,1076899831,1076903303,1077946959,1078985683,1078989623,1078989962,1078999777,1079000029,1082138354,1082141471,1082145357,1083179219,1083184774,1083195383,1085280312,1085281665,1085281784,1085283260,1085285203,1085288790,1085289697,1085292061,1086326057,1088427257,1088431460,1088436340,2148540737,2148546799,2148548094,2149590321,2149592539,2152726820,2152729333,2152737012,2152738277,2153785399,2155873993,2155878396,2155888638,2156929774,2159018079,2159028873,2161128879,2162167191,2162168031,2162170394,3222274421,3223323945,3223327517,3223327984,3223328622,3223331563,3223331769,3223334871,3223338330,3223338656,3226468617,3226474692,3226475158,3226475986,3226476869,3226477857,3226484464,3227526487,3230663224,3230664296,3230667649,3230669877,3230672941,3230673892,3232765700,3232775994,3235905801,3235906718,3235908941,3235920822,3235921636,4296021900,4297065150,4297069784,4297075092,4297077061,4297078385,4297080009,4299161949,4300215984,4300217124,4301265700,4303361991,4304404699,4304410751,4304411266,4304416543,4306505132,4306505776,4306505999,4306506920,4306508109,4306510226,4306515125,4309647709,4309648341,4309655724,4309661484,4309662232,4309662740,5369765185,5370806449,5370820574,5377107282,5378151880,5380245839,5380246760,5380247870,5380247882,5380248521,5380250976,5380252038,5380254280,5380257735,5380258575,5380258804,5380259592,5381300016,5382356283,5383393434,5383393960,5383395004,6444555825,6444556341,6444561116,6447697554,6447699264,6451894781,6451895548,6453990378,6453991282,6453994096,6453994587,6453994706,6453995145,6453995873,6453996137,6453998438,6453998924,6453999559,6455035001,6457132475,6457133275,6457146057,7517248100,7521437179,7521450410,7525631890,7525637281,7527735033,7527736878,7527737726,7527738230,7527739091,7527741529,7527742270,7527742785,7527743320,7529833096,7529838523,7530874292,7530874770,7530876168,7530876727,7530876783,7530878312,7530879482,7530879676,7530880340,7530883094,7530886811,7530887087,7530887099,8595181716,8595188612,8601474857,8601475533,8601476202,8601483957,8602523966,8603581109,8604620594,8604622387,8604629863,8604630266,8604630953,9664740811,9675210937,9675213328,9675213571,9675214638,9675215119,9675215197,9675216332,9675220998,9675226403,9678357691,9678360256,9678364063,9678364449,9678366911,9678369927,9678371570,10738479048,10748959827,10748961164,10748961349,10748968489,10752100413,10752102984,10752104389,10752112386,11825851235,12896447138,12899592583,13970183668,13973325801,15043926124,15043926981,15047068254,15047074846,16117670676,16117674163,16120816277,16120816493,16120818416,16120823746,17185120421,17191407150,17191410920,17191416454,17191418743,17194554731,17194559450,18258854355,18265146661,18268298839,18268300321,18268303607,18268306704,19338890857,19338897336,19340997535,19342036432,19342036620,19342040446,19342046111,19342047905,20412642159,20415780137,20415782486,20415783514,20415783935,20415786592,21489517261,21489519949,21489529448,21489530687,22560113400,22563259128,22563265661,22563268635,22563271174,22563271851,23637003651,23637007836,23637010262,23637011321,23637011577,23637012970,23637014916,24710747204,24710750398,24710755623,24710755896,24710756509,24710756741,25781354028,25784484250,25784484501,25784486794,25784487705,25784489728,25784492006,25784493855,25784497084,25784497613,25784499756,26858228240,26858234381,26858237685,26858239080,26858240192,26858240785,26858241584],"groups":{"stable10":[25784499756,20415788086,3226469750,17194554262,19342046976,4300225556,4306511863,5373957820,23637012476,6447696902],"mid10":[15047074846,3226468617,20415786592,4300225033,5383393960,4309655724,9668924971,2162170394,7521450410,16120818416],"unstable10":[5383395004,3235905801,7530879482,9678371570,16120823746,7530878312,6457132475,10752102984,6447699264,6457146057],"top10":[25784499756,20415788086,3226469750,17194554262,19342046976,4300225556,4306511863,5373957820,23637012476,6447696902]}},"add-0045":{"singles":[1048738,1048829,1049366,1050627,1052180,1054318,1054936,1056130,1057022,1057349,1058323,1058716,1058921,1059558,1060776,1061274,1061592,1062492,1062564,1062928,1063114,1063231,1063544,1064170,1064227,1064746,2097630,2102134,2104112,2104950,2106925,2110110,2110947,2111062,2113322,2113352,3149578,4205180,4207882,5243730,6293900,6293903,6294023,6294429,6294836,6295016,6295085,6300482,6302515,6303291,6304446,6305156,6306551,6307689,7349115,8393315,8396698,9437696,9437946,9441380,9446210,9447074,9449691,1074791126,1074793007,1074795191,1074795529,1074797500,1074798248,1074801097,1074802810,1074803174,1074803496,1074804646,1074805069,1074805996,1074806739,1075840226,1075840710,1075847094,1076901695,1077947179,1077950405,1078984950,1078986169,1078986338,1078990692,1080033825,1080039409,1080039681,1080044316,1080045643,1081083321,1081091626,1082132066,1082138256,1083180642,1083180715,1083183799,1083185718,1083190044,1083191792,1083192090,1083192185,1083193281,2148532631,2148533152,2148535495,2148536112,2148538228,2148539214,2148539439,2148539650,2148540737,2148548368,2148548399,2149582629,2149587744,2149589352,2149594825,2149595296,2150638672,2150645650,2151680565,2151691899,2152730159,2152735461,2152740475,2153776926,2153778888,2153783316,2153784157,2155873419,2155887342,2156921019,3223323179,3223324597,3223325061,3223328339,3223329460,3223333478,3223334249,3223334532,3225422981,3225431401,3226483877,3227519260,3227520128,3227521238,3227527844,3227528451,3227529861,3229621690,3230662958,3230663528,3230667459,3230669190,3230673935,4296016391,4296019976,4296021022,4296022709,4296024808,4297065146,4297069557,4297070196,4297074205,4297074670,4297077086,4297079305,4298123246,4298126567,4298128280,4299164327,4299167140,4299174238,4300210605,4300212779,4300212903,4300224931,4301261343,4301271390,4301273894,4302307518,4303358495,4303361912,4303371904,4304414913,5369760879,5369770335,5369770833,5370808943,5370811172,5373961513,5376052895,5377112257,5378148756,5378155352,5378160480,6443501787,6443502320,6443504036,6443507750,6443514570,6444556722,6446655113,6448744184,6448744667,6449798574,6450842193,6450847832,6450854638,6451890395,6451896251,7517241806,7518291084,7518291589,7518293019,7518298260,7518300749,7520390171,7521446477,7523535899,7524586975,7524587500,7524593479,7524596983,7525630345,7525633051,7525635885,7525640548,8590987991,8590991574,8592034843,8592036071,8595180571,8595189574,8596229986,8596241512,8598323927,8598333043,8598334877,8598337259,8599386891,9664738512,9669971482,9672068579,9672076262,9673116360,9673120310,10738473620,10738473922,10738480990,10741616381,10745818298,10745821826,10746859118,10746859735,10746861840,10746866672,10746867038,10746871797,11812209029,11812219573,11813264558,11817458664,11818505753,11819552216,11819557203,11819562512,11820604107,12890147266,12893292994,12893293071,12893293547,12893304042,12894340192,12894352218,13959700416,13962838642,13964948306,13968082260,13968082426,13968085960,13968087804,13968089256,13968091311,13968092865,15033441052,15041827683,15041827764,15041829003,15041832861,16108232951,16111382957,16114531781,16115569987,16115572811,16115577241,16115578403,16115580230,17181976513,17184069390,17189306851,17189309148,17189318072,17189318666,17189322447,18263050696,18263057795,18263058219,18263058944,18263061093,18263064001,18263064205,19336797852,19336798773,19336799426,19336801551,19336801839,19336802226,20405296379,20409498789,20410532356,20410536654,20410541250,20410541867,20410544268,20410544857,20410545458,20410548190,21483227621,21484275105,21484284593,22551732856,22554876763,22558016955,22558017642,22558018273,22558022491,22558025566,22558025576,22558027038,22558028985,22558029456,22558031303,22558031730,23624420783,23631762063,23631762115,23631765878,23631766842,23631770800,23631771818,24705499193,24705499764,24705500176,24705500683,24705501061,24705502699,24705505558,24705506814,24705507253,24705508793,24705510319,24705512998,24705513005,24705514900,25779241220,25779241221,25779242545,25779243227,25779243251,25779244735,25779245527,25779247776,25779248727,25779248986,25779250542,25779251429,25779252754,25779255109,25779255650,25779255975,25779256280,26852983456,26852983870,26852985354,26852985704,26852987501,26852988462,26852988652,26852991243,26852991357,26852991520,26852991812,26852992867,26852993109,26852994502,26852998704],"groups":{"stable10":[25779255193,18263064001,15041837791,16115580230,19336804127,17189306851,24705507754,23631772716,20410539332,26852984075],"mid10":[25779247776,26852992447,16115569987,13962838642,20410541867,17189322730,24705514871,16115577241,21484276490,11820609163],"unstable10":[15041829003,8598337259,22558025576,17189318072,20405296379,24705510319,10745818298,15041832861,8596241512,7518298260],"top10":[25779255193,18263064001,15041837791,16115580230,19336804127,17189306851,24705507754,23631772716,20410539332,26852984075]}},"antonym-0108":{"singles":[1048969,1049054,1051190,1054475,1055536,1055624,1055920,1057506,1060776,1061490,1064791,2097630,2098482,2099535,2101396,2102510,2102521,2102647,2102897,2103228,2104431,2104928,2105307,2105315,2106332,2106946,2107062,2107301,2109172,2109202,2109352,2109380,2110963,2111189,2111548,2111578,2111807,2112660,3146897,3152688,3155467,3157134,3157844,3158551,4194431,4194842,4194992,4196419,4197427,4200636,4203077,4203902,4204350,4208144,4208220,4210487,5243107,5243908,5245248,5246932,5248074,5248622,5251043,5251289,5251902,6295508,6300053,7342761,7344555,7346581,7348221,7353050,7353209,7353987,7354269,7354610,7355231,8390499,8393537,8400724,8401431,8404922,1074791812,1074792261,1074795503,1074805257,1074805771,1074806125,1075840239,1075840851,1075844812,1075845650,1075845703,1075845915,1075846433,1075846514,1075846683,1075847373,1075848234,1076891955,1076892234,1076892267,1076893093,1076894747,1076895549,1076895825,1076895826,1076896266,1076899323,1076902130,1076902764,1076903518,1076903567,1077943193,1077946096,1078985939,1078989337,1078993298,1078995880,1078996515,1078997541,1080043852,1080045058,1082131202,1082131243,1082132080,1082132238,1082132362,1082134152,1082135973,1082136648,1082137627,1082137644,1082138464,1082141180,1082141699,1082145010,1082146398,1082146447,2148537783,2148544836,2148546942,2148547154,2149581374,2149584137,2149584402,2149585044,2149585095,2149585172,2149585691,2149586391,2149587517,2149587885,2149588798,2149591004,2149591382,2149596886,2150631427,2150632142,2150633590,2150636453,2150638651,2150639504,2150640562,2150642323,2150643932,2152728098,2152735613,2152735980,2152737200,2152739884,2153776854,2154833580,2155882714,2155882928,2155885061,3222278076,3222279479,3222282293,3222282375,3222288545,3222290178,3223325829,3223329038,3224372209,3224376823,3224384941,3224385923,3225421221,3225422221,3225432609,3226470839,3226479177,3226481775,3226482529,3226484243,3228573890,3228575951,3228580790,3229614186,3229618781,3229621689,3229627035,4296023373,4296026838,4296029852,4296031233,4297066244,4297066902,4297068335,4297071949,4297074136,4297077510,4297077839,4297079305,4298117870,4298121801,4299163398,4299169009,4300211974,4300217585,4300223938,4300224738,4301266161,4301272514,4301272524,4301273125,4303356328,4303366271,4303368730,4303371569,5369770833,5369773853,5370808539,5370809102,5370809847,5370813064,5370813730,5370816831,5370821037,5370821084,5370822429,5371863379,5371868079,5371870053,5372916926,5373955074,5373958439,5373961561,5375001558,5375005351,5375007015,5377111230,6443499979,6443504036,6444548619,6444551424,6444551735,6444551970,6444562010,6445605554,6445609449,6445610340,6447703606,6448753874,6449792896,6449792923,6450849872,6450853320,7517244443,7518290967,7518294456,7518295070,7518302631,7519347556,7522486777,7522490195,7522498986,7523535353,7523543062,7524583929,7524584475,7524586859,7524587347,7524590801,7524593959,7524595430,7524595771,8590985314,8590986983,8590991574,8592032362,8592046248,8592047208,8592047535,8593081447,8594131430,8595180006,8596228036,8596239718,8597289997,8598331048,9664728048,9664733762,9665774642,9665786764,9666837692,9667880414,9669975653,9671020084,9671021456,9672065089,9672075844,10738480990,10739519363,10739531561,10740565269,10742669421,10745813651,10745817475,10745823092,11812219573,11812224962,11814308814,11819548928,12887010689,12887014003,12888051980,12892251866,12892256100,12893295088,13960745278,13960748413,13960753498,13965997910,13967032633,13967044558,15034484318,15034488890,15034496164,15040776896,15040782347,15040786311,15040789914,16107176787,16114519532,16114519693,17181969142,17181974356,17181976423,17183026229,17187223705,17188260805,17188264373,17188269838,17188273967,18255711690,18255719444,18255721999,18260959010,18262001993,18262010778,19329458140,19334707181,19335746941,19335747242,19335753422,19335754060,19335755026,19335755757,20409491920,22556975865,22556978385,23624429213,23630712494,23630714301,23630717905,23630720669,24704453134,24704456069,24704459048,24704464190,25777146202,25778194861,25778200489,25778202923,25778203700,25778205532,26851934561,26851935226,26851938043,26851938195,26851939086,26851941667,26851943117,26851945499,26851947540,26851950058,26851950128,26851950307],"groups":{"stable10":[25778202923,16108226693,25778194778,2111107,2149587846,21483225706,26851949742,4297077325,1075840211,6444550043],"mid10":[18262002992,19335746941,6450844411,23630712494,19335755757,21483240800,17188260164,6444551735,19335743271,1082137371],"unstable10":[17188273967,7524590801,9672065089,1082135973,17188260805,13967044558,5370809847,9665786764,1082141180,10740565269],"top10":[25778202923,16108226693,25778194778,2111107,2149587846,21483225706,26851949742,4297077325,1075840211,6444550043]}},"twohop-0141":{"singles":[1049054,1049663,1050423,1050765,1051192,1051869,1052037,1053185,1053288,1053399,1053770,1053945,1055618,1057250,1057602,1058039,1058213,1058921,1060246,1061490,1061578,1063114,1063141,1064491,2101477,2103095,2106724,2108987,2109555,2110156,2113352,4194386,4194442,4194963,4196186,4197857,4198130,4198461,4198560,4199754,4200725,4201139,4201691,4204164,4204493,4206234,4206814,4207450,4208526,4209425,5244167,5245069,5246837,5246946,5247384,5249649,5252551,5254131,5256529,6304376,8388746,8393198,8395053,8396930,8397082,8399001,8402136,8403163,9440320,10485887,10486115,10487726,10489016,10489396,10492315,10494925,10495157,10497470,10500279,10500306,10501215,12587559,12590523,12592394,12592585,12598938,13633486,13636227,1074793535,1074796963,1074799719,1074802515,1074803398,1074803969,1074804537,1074806379,1075840710,1075847094,1077936297,1077949484,1077951815,1078987283,1078997405,1078998712,1081097607,1084232842,1084236060,1084236224,1084236352,1084237954,1084240120,1084241609,1084243585,1086325663,1086329994,1087385459,2148533126,2148547832,2149590321,2149592539,2150644271,2152726820,2152729333,2152731166,2152732396,2152733473,2152742539,2155873993,2155877940,2155887779,2156929482,2157977379,2157984331,2157985086,2160066781,2160074912,2161127827,3222286475,3223323945,3223326534,3223327517,3223329460,3223329760,3223333095,3223334871,3224374503,3224385701,3226468617,3226475158,3226480461,3226483308,3226484464,3227517193,3227520416,3230663369,3230668822,3230669877,3230670290,3230673673,3234858142,3234858584,3234868459,3234868946,3234870631,3234873060,4297065045,4297065094,4297066700,4297069959,4297073402,4297074889,4297075092,4297076654,4298118315,4298123418,4300212443,4300215984,4300225556,4301274132,4303360226,4303369474,4304411192,4304412527,4304413426,4304417620,4304419243,4305453184,4305454626,4305455594,4305458121,4305460281,4305460512,4305463975,4305467913,4307550708,4307553407,4307555396,4308599133,4308599765,4308605568,4308609703,4308613656,4308614258,5369761688,5370806449,5370807959,5370817099,5373957820,5378155329,5378159239,5378160033,5379195519,5379195845,5379198515,5379199945,5379202823,5379205388,5379210228,5381307707,5382343839,5382345384,5382354176,5382355041,6444554445,6445601547,6446658168,6447696091,6447698420,6447699264,6447699539,6447702955,6447708873,6451889331,6451894216,6451894781,6451895548,6451900697,6452939293,6452939469,6452941366,6452945924,6452946569,6452946768,6452947155,6452949273,6452950348,6452950993,6453995738,6456097481,6456098502,7518295121,7518297906,7521439526,7521441790,7521442298,7521450410,7525631890,7525634239,7525634490,7525637727,7526680893,7526681327,7526686257,7526687002,7526688050,7526689820,7526692953,7526694209,7526694371,7526694834,7528782564,7529825196,7529825301,7529825731,7529826194,7529826289,7529827055,7529827419,7529831140,7529833887,7529834394,7529835416,7529838305,7529838681,8590987991,8592040549,8595179153,8595181716,8599380598,8599388039,8600423451,8600429545,8600432546,8600432704,8600434712,8600436646,8603567161,8603568647,8603573811,8603576633,8603579653,9664728048,9668934386,9674164747,9674166295,9674171652,9674171989,9677308017,9677309115,9677309835,9677311345,9677313575,9677315681,9677323302,10747909878,10747920231,10750010150,10750013516,10751050594,10751054418,10751058705,10751058726,10751061268,10751065909,11813264613,11816410710,11821654299,11821661946,11824806329,11824806654,11824807765,12895389730,12897499463,12898544007,12898549678,13963890018,13963890596,15042872112,15042878816,15042879346,15046018691,15046021782,15046024516,15046032668,16119763606,16119767701,16119770809,16119772777,16119773889,17185126148,17190367622,17192457110,17193500807,17193509827,17193514169,18264097852,18264110276,18267243247,18267245275,18267249686,19337844016,19340985188,19340987856,19340988327,19340995980,19340999458,20414728340,20414730823,20414731331,20414733354,20414738016,21488471877,21488480494,21488482111,22562215043,22562221758,23635954170,23635964172,23635964607,23635965235,23635965776,23635966340,24709695480,24709696248,24709700807,24709709736,25783435925,25783439129,25783440150,25783441349,25783446450,25783448728,25783448805,25783450958,26857177641,26857179974,26857180812,26857188084,26857191430,26857192309],"groups":{"stable10":[20414739510,24709699359,3226469750,4300225556,7526693532,8600422919,17193505686,5373957820,19340998400,6452949273],"mid10":[3226468617,7529833887,3227517193,4300225033,4308599133,16119763606,5379199945,7529838681,3226474692,7529830906],"unstable10":[16119767701,26857180812,3226480461,7521441790,1078987283,15046018691,16119773889,18267249686,5379202823,19340985188],"top10":[20414739510,24709699359,3226469750,4300225556,7526693532,8600422919,17193505686,5373957820,19340998400,6452949273]}},"add-0038":{"singles":[1048738,1048829,1048929,1049275,1049929,1050070,1050472,1050691,1050944,1051502,1051574,1051818,1051832,1051890,1052059,1053770,1054006,1055092,1055328,1055855,1056130,1058213,1058323,1058668,1058748,1058893,1059132,1060776,1062124,1062613,1062972,1063539,1064074,1064080,1064084,1064170,1064172,1064210,1064759,2102117,2102134,2104112,2106925,2106941,2108087,2109555,2110156,2110641,2111062,4201497,4203466,4205292,5255884,6294086,6294300,6294429,6294836,6294881,6296128,6300932,6304147,6304446,6305652,6306741,6307626,6307689,7345514,7347225,7349115,7353610,8392988,8396123,8399484,9438365,9439825,9440258,9441222,9442481,9444698,9446210,9446923,9447074,9448792,9451380,1074793007,1074793535,1074794543,1074797051,1074797500,1074800829,1074801451,1074803174,1074803713,1074803765,1074804646,1074804677,1074805614,1075839702,1075840710,1075851098,1076887798,1076901695,1078984950,1078986169,1080033825,1080034987,1080039681,1080042328,1080043050,1080044316,1080044331,1080047417,1080049539,1081091626,1082130666,1082132066,1082141483,1082144709,1083179380,1083180473,1083183799,1083183937,1083185718,1083192090,1083192185,2148532451,2148532631,2148536112,2148537902,2148538228,2148539650,2148543488,2148545155,2148547057,2148548368,2149582629,2149593144,2149594337,2149594825,2150638672,2150645650,2152728774,2152728810,2152730159,2152732632,2153782530,2153783316,2154838516,2155882272,2155886203,2156921019,2156925458,3222274421,3223323179,3223324597,3223325061,3223329097,3223333478,3223333903,3223334249,3223334532,3223336198,3225431401,3226470575,3226477603,3226483877,3227523408,3227526812,3227527844,3228581292,3229614827,3229622284,3229623907,3229629605,3230662691,3230667459,3230669190,3230673935,4296016391,4296016478,4296018599,4296019976,4296021022,4296022709,4296024808,4296025843,4297066182,4297067175,4297068837,4297070196,4297071630,4297071814,4297074670,4297078529,4297079305,4298123246,4298126567,4299167140,4299174238,4300210838,4300212903,4300222814,4300224931,4301273894,4301274541,4303356787,4303362094,4303368006,4303370411,4304407071,4304409073,4304419337,5369770833,5370808539,5370808943,5370814704,5370817841,5370821477,5373961513,5376051419,5376055366,5376064387,5377099069,5377100528,5377112257,5378148756,5378156134,5378156953,5378160480,6443501787,6443502114,6443504036,6443507750,6444561706,6444562401,6447696091,6448750523,6449793617,6450853508,6451892020,6451896570,7517247085,7521441772,7524593479,7525629998,7525630077,7525630345,7525633051,7525634353,8592036071,8592044894,8596235875,8597277723,8598327584,8598328863,8599373166,8599373217,8599381534,8599382709,8599387050,9664728048,9664740811,9667884240,9672074899,9673119657,10738479048,10738480990,10745809738,10746855452,10746859735,10746867038,10746871797,11812209029,11812219573,11812224962,11813273050,12885962957,12892249158,12892249231,13962838642,13968081833,13968082260,13968082426,13968084493,13968085960,13968091878,13968092865,15033441052,15034484318,15041827713,15041829003,15041830667,15041831095,15041832407,15041835148,16113471514,16114527455,16115569987,16115578403,17181976513,17189306851,17189308973,17189309246,17189311371,17189314719,17189318666,17189320115,17189322730,18254668367,18257817423,18263050696,18263058280,18263058410,18263059207,18263061059,18263061093,18263061986,19336797301,19336798232,19336799568,19336804187,19336804899,20405296379,20409495547,20410538811,20410539332,20410542131,20410546262,21481134105,21484279262,21484282134,21484283095,21484283922,21484284737,21484286040,21484286291,21484289675,22554876763,22558018196,22558025566,22558027038,22558029456,22558031303,23624420783,23631757353,23631760967,23631768904,23631770800,23631772507,23631772793,24705499193,24705501061,24705502416,24705502539,24705502541,24705502714,24705504029,24705505725,24705506882,24705508103,24705510568,24705512191,24705513013,24705513157,24705513486,25779241220,25779242471,25779242999,25779243251,25779243354,25779244735,25779245667,25779246469,25779246504,25779246628,25779247700,25779248253,25779249726,25779250542,25779251187,25779252485,25779254525,25779256280,26852983870,26852984075,26852985704,26852985813,26852987501,26852988462,26852988652,26852989108,26852989597,26852990210,26852991357,26852992447,26852992866,26852993109,26852994928,26852995798,26852998704],"groups":{"stable10":[21484280594,19336805422,24705505558,23631772716,20410544857,25779251599,20410538811,20410545410,15041837791,23631757353],"mid10":[22558027038,19336804187,13962838642,18263064303,17189306851,26852989108,20410541867,13965984370,26852992447,26852984075],"unstable10":[19336799568,7525634353,12892249231,20405296379,6449793617,15041830667,10746859735,10745809738,24705502541,10746871797],"top10":[21484280594,19336805422,24705505558,23631772716,20410544857,25779251599,20410538811,20410545410,15041837791,23631757353]}},"antonym-0029":{"singles":[1050479,1050920,1050940,1052012,1054764,1055499,1055920,1056584,1057145,1057723,1057924,1061274,1061580,1061948,1064198,2097341,2097659,2097754,2098189,2098527,2098852,2099176,2099587,2100454,2100705,2101163,2101397,2101670,2102346,2102486,2103525,2104932,2105315,2106177,2106380,2106462,2107293,2108027,2108987,2109196,2109352,2109446,2109734,2110488,2110591,2110650,2110863,2112388,2113240,2113328,3146856,3148909,3157563,4194955,4196274,4196419,4201863,4203277,4206892,4208240,5245067,5245298,5245658,5246565,5246601,5246842,5249629,5249720,5253941,5255727,5256040,5258331,5258519,6296482,6303238,6307770,7344771,7353036,7355330,8389001,8389180,8390549,8391214,8391231,8399393,8400390,8404957,1075840315,1075840556,1075840584,1075845064,1075847806,1075847878,1075851119,1075851313,1075853057,1075854209,1075854663,1076888418,1076891394,1076901767,1077941686,1078985430,1078987231,1078987311,1078987323,1078987839,1078990523,1078991643,1078993595,1078994341,1078995417,1078995452,1078998562,1078999937,1082138706,1082142081,2149581121,2149583726,2149584490,2149586393,2149588667,2149589012,2149591596,2149594774,2149595589,2149595755,2149596180,2149596910,2150629663,2150631540,2150632311,2150632551,2150632761,2150635668,2151678886,2151682382,2151689364,2151692882,2152726843,2152727693,2152728524,2152729273,2152731047,2152734981,2152737608,2152739789,2152740654,2152740786,2153788497,2155876686,2155882926,2155883889,2155885061,2155887186,3222279555,3222284245,3223335168,3224372552,3224373056,3224374965,3224375731,3224376457,3224377776,3224379002,3224380409,3224381926,3224384223,3224385487,3225423804,3225424091,3226468795,3226483275,3227523828,3227525832,3227525905,3227527204,3227528146,3228571442,3228577003,3228577324,3228581395,3228581559,3229615503,3229616711,3229622903,4298115914,4298116259,4298116668,4298116905,4298119232,4298119770,4298120240,4298120317,4298122723,4298124426,4298126891,4298127009,4298128971,4299169009,4299171615,4299174426,4300210269,4300212262,4300216273,4300216290,4300217022,4300219207,4300219284,4300219930,4300220443,4300223234,4301263824,4301268167,4301268506,4302308151,4302308207,4302310221,4303356857,4303359460,4303360544,4303360940,4303363313,4303366232,4303367950,4303368083,5369772210,5371857701,5371859199,5371861205,5371861493,5371867871,5371868403,5373952024,5373954351,5373954812,5373960182,5373960496,5373961999,5373964215,5375000600,5375005707,5375009593,5375012791,5376050134,5376052005,5376060336,5377104167,6443504036,6444557878,6445597323,6445598592,6445598939,6445599415,6445600326,6445602812,6446652436,6447696599,6447703188,6447709009,6448756068,6449792896,6450843292,6450853320,7517241806,7519342522,7519345313,7521436187,7521448176,7521450165,7521450998,7522492823,7524587705,8593082308,8594130884,8595178839,8595180571,8595191858,8597279183,8597289010,8598325188,8598336870,8598337530,9664738475,9668926965,9668930406,9668932274,9668933855,9669983420,9671016726,9671024117,9672067398,9672068660,9672069752,9672073841,9672079693,10738479048,10740574258,10742671410,10742672294,10742672804,10745813651,10745815534,11812217823,11817464223,12885954148,12890156417,12890158848,12892252360,12892252551,12893300260,12893300936,13963893184,13965993182,13967041841,15037634241,15039729272,15040777848,15040779522,15040780205,15040786210,15040789914,16111381887,16114516194,16114519311,16114520133,16114522418,16114526515,16114528733,17185112715,17185120113,17185126070,17188263405,17188267901,17188271835,17188272281,18258860527,18260963260,18260967422,18262000669,18262001150,18262004718,18262005076,18262007446,18262011836,18262015998,19334695757,19334698122,19335742599,19335754198,19335754394,19335755026,20406347841,20408447756,20409486383,20409489145,20409496332,20409497482,21483228193,21483231467,21483240404,22553833574,22556967438,22556969311,23630714027,23630723760,24703407921,24704452392,24704459527,24704462557,24704464830,25777157085,25778194871,25778196327,25778196609,25778197091,25778197938,25778200687,25778207096,25778207688,26851935690,26851935900,26851936531,26851936533,26851937667,26851937677,26851938902,26851941297,26851941591,26851942484,26851944015,26851944733,26851947418,26851947549,26851947837,26851948858,26851949012,26851949694,26851949841,26851950462],"groups":{"stable10":[26851949012,24704464910,17185120113,22556972026,17185121845,25778197091,5247578,13963892886,2152739159,19335741759],"mid10":[19335744333,12893300260,10742668160,17188263405,17188271835,17188272281,16114524753,5373964215,5373961017,1078994341],"unstable10":[20409496332,18262015998,18262011836,18262001150,19335742599,7522492823,10742672294,8598325188,26851947549,4300217022],"top10":[26851949012,24704464910,17185120113,22556972026,17185121845,25778197091,5247578,13963892886,2152739159,19335741759]}},"twohop-0155":{"singles":[1049013,1049054,1050765,1051031,1051869,1052037,1052212,1053185,1053288,1054166,1054654,1054709,1056584,1058039,1058893,1060246,1060867,1061181,1061578,1062820,1063114,1063141,2103095,2106724,2108987,3150092,3158824,3160692,4194353,4194963,4195709,4196186,4197742,4199585,4200521,4200600,4201139,4203300,4204408,4204591,4204895,4206128,5245069,5245137,5246516,5247259,5247384,5247635,5248996,5249368,5249941,5250428,5251248,5253745,5254866,5256529,5257635,5257763,6304376,6305756,7353128,7354996,8388786,8395053,8397287,8397526,8401150,8401492,8403163,9448059,9450010,9451368,10492698,10494346,10495333,10501784,11534760,11536037,11536183,11538928,11542745,11543109,11543395,11543755,11547884,11548221,11548324,11550519,13636135,13639099,13643323,13644514,13645475,14682578,14692811,1074793535,1074796963,1074798132,1074798797,1074799562,1074799719,1074801879,1074803398,1074804537,1077936297,1077939889,1078987283,1078989623,1078991567,1078993946,1078994981,1078995992,1079000029,1080045429,1082139704,1083195383,1085279971,1085280618,1085285065,1085288696,1085290588,1085292488,1088427257,1088434435,1088436340,2148533126,2148537356,2148540566,2148547832,2149592539,2150639485,2152726820,2152729333,2152733473,2152733672,2152734615,2152737012,2152740997,2153785399,2155873993,2155878396,2156929719,2156934042,2159019523,2159020251,2159020969,2159028834,2161115357,2162178682,3222286475,3223323945,3223326534,3223327517,3223329760,3223333917,3223335364,3223336563,3223338330,3225428452,3225431885,3226468617,3226469553,3226471557,3226475158,3226476869,3226477857,3226480461,3226482468,3226483308,3226483890,3227517193,3230663011,3230663369,3230664296,3230670211,3230673673,3230676971,3230678203,3235906718,3235908941,3235911336,3235917035,3235917522,3235919524,4296021163,4296029781,4297065045,4297074889,4297075092,4300215464,4300215984,4300216962,4300224996,4300225556,4301265700,4301274132,4304404504,4304408802,4304410385,4304412527,4304416543,4306505999,4306509965,4306512803,4306513871,4306517491,4308601983,4308603972,4309647709,4309648341,4309652518,4309653447,4309654144,4309654146,4309654308,5372915843,5373955347,5373959221,5373962261,5378146559,5378149184,5378151880,5378154513,5378155329,5378162589,5380244095,5380244216,5380246183,5380247882,5380248120,5380248521,5380251399,5380252038,5380254748,5380255437,5381293527,5383395004,5383396104,5383402799,5383403101,6444550363,6444555825,6444561116,6447694442,6447696278,6447699264,6447701970,6447704906,6447705204,6447706708,6451891752,6451895548,6453987575,6453988570,6453992694,6453994254,6453994587,6453995145,6453995873,6453996662,6453997081,6454001423,6455035001,6457131085,6457131187,6457132475,6457133275,6457147078,7521439526,7521441128,7521441790,7521442465,7521445279,7521450410,7527727272,7527733988,7527735357,7527735555,7527741529,7529834030,7530874847,7530878652,7530879676,7530880344,7530881283,7530883443,7530886811,7530887087,8592039418,8592040549,8595182664,8595188612,8599380598,8601481280,8603580440,8604614806,8604616868,8604624633,8604625209,8604628085,8604629863,9664733762,9664740811,9668921220,9668931074,9673113855,9678357691,9678359099,9678360256,9678360854,9678364063,9678365852,9678371110,10738473620,10742668519,10742672534,10748959827,10752100413,10752107281,10752107904,11812219826,11813264613,11816419157,11825842195,11825843956,11825845820,11825851235,12896438306,12898548039,12899598254,13970183668,13970186994,13973338258,15037628702,15043929199,15047066188,15047067267,15047068254,15047073092,15047075946,15047079224,15047080094,15047081244,16107176787,16111383983,16117671234,16120812182,16120813843,16120816277,16120819385,16120822465,16120823746,17191412860,17193505686,17194562745,18268297517,18268302359,19342036379,19342036620,19342046482,20415776835,20415777270,20415779907,20415783514,20415789611,21489519869,21489523263,22563268107,22563270989,23637006661,23637007362,23637007879,23637013811,24710744056,24710745031,24710745814,24710746989,24710749769,24710750983,24710751207,24710752165,24710756360,25784484029,25784484563,25784485207,25784485340,25784488726,25784489224,25784497381,25784499333,26858225987,26858228461,26858229627,26858229706,26858230312,26858230381,26858234381,26858237127,26858240785,26858241966],"groups":{"stable10":[20415788086,23637012476,3226469750,11536037,4300225556,19342046976,17194554262,26858227704,5373957820,26858239419],"mid10":[3226468617,16120812182,18268306019,4300215464,7521450410,16120816277,3226474692,4309647709,8595181716,3227517193],"unstable10":[16117671234,5383395004,3226480461,15047067267,7521441790,14692811,2152733672,19342036379,5383403101,10752107281],"top10":[20415788086,23637012476,3226469750,11536037,4300225556,19342046976,17194554262,26858227704,5373957820,26858239419]}},"add-0188":{"singles":[1048738,1049054,1049929,1050472,1050479,1051502,1051574,1051886,1052180,1052318,1052820,1053024,1055092,1056130,1057270,1057741,1058486,1058622,1058628,1059088,1059226,1059558,1059982,1061592,1061721,1062329,1062564,1063231,1063691,1064074,1064084,1064170,1064607,1064737,2101477,2102117,2102134,2104112,2104950,2106724,2107401,2110641,2113322,3149500,4207882,4210416,5245818,5250073,5255647,6293900,6293903,6294086,6295995,6302515,6304446,6305156,6305652,6307397,7347225,7347547,7353614,8392988,8400300,9437696,9439825,9442481,9446496,9447203,9447563,9449982,9451754,9452469,1074791126,1074793007,1074795191,1074796424,1074796564,1074797051,1074797500,1074799893,1074801097,1074801451,1074802810,1074803174,1074803765,1074804646,1074805081,1074806739,1075842968,1075843767,1076888760,1076901695,1077936374,1077937762,1077947179,1078984938,1078984950,1078993372,1078995755,1080033526,1080038209,1080039492,1080039681,1080040295,1080044316,1080045643,1080047417,1080049539,1081083321,1081094401,1083180473,1083180642,1083180715,1083183292,1083183799,2148532451,2148532631,2148533152,2148533389,2148536627,2148538228,2148539214,2148539650,2148540776,2148542675,2148546927,2148548368,2149582629,2149583048,2149587744,2149589352,2149592564,2149593144,2149594825,2150645650,2152730303,2152735913,2152737636,2153776926,2153780815,2153781915,2153784157,2153790501,2154826293,2155888208,3223323179,3223324597,3223325061,3223328339,3223329460,3223333478,3223334249,3223334532,3223334732,3223336198,3225431401,3226469254,3226478252,3226483571,3227520128,3227529861,3228571956,3229623331,3230667459,3230668993,3230669190,3230673935,4296016391,4296019976,4296021022,4296023524,4296024808,4296025843,4297065146,4297065290,4297066182,4297068837,4297069557,4297071630,4297074670,4297077991,4297078529,4298115751,4298123246,4299164327,4299167140,4299174238,4300210605,4300219950,4300220457,4300224931,4301262341,4302316033,4303358748,4303362094,4304409073,4304409443,4304417036,5369761688,5370808943,5370809541,5370811172,5370814704,5370817841,5370821477,5370822086,5372916354,5375001618,5375003961,5376051419,5377098507,5377099995,5377104339,5377106776,5377113994,5378152413,5378156134,5378156953,5378160480,6443502114,6443503394,6443506491,6443507750,6443510397,6443514570,6443514694,6444557961,6444562401,6448745069,6448750523,6449794516,6449799149,6450841104,6450841673,6450849212,6451891613,6451892649,6451896570,7518291084,7520390171,7521438747,7522490066,7523546637,7524584475,7524593479,7525630077,7525630799,7525631979,7525633333,7525634353,7525637750,7525642055,8590991574,8592044894,8592046535,8595180571,8596229986,8596235875,8596241512,8597277723,8599373217,8599382897,8599383025,8599385453,8599386891,8599387050,9664727754,9667884240,9668932816,9672078544,9673116360,10738480990,10743712886,10743721501,10746855452,10746865152,10746867038,10746871797,11812209029,11812224962,11813273050,12893291734,12893292994,12893301564,12894340192,13968082260,13968082426,13968084493,13968091878,13968092865,13968096580,15033436823,15037635414,15041829003,15041830667,15041832861,16107176787,16114527455,16114531091,16115572656,16115572811,16115573014,16115575440,16115577241,17180928749,17184069390,17189308973,17189312055,17189312683,17189318666,17189320115,17189322730,18254668367,18263049556,18263061986,18263062212,18263063578,19329462518,19336790985,19336792227,19336797301,19336798232,19336799426,19336804187,19336804899,19336805087,20404249208,20409494780,20409495547,20410535505,20410538811,20410541250,20410544857,21483227621,21484278139,21484283095,21484283920,21484287676,21484288634,22554876763,22558016955,22558017642,22558018143,22558022491,22558024494,22558026923,22558029456,23631760815,23631761089,23631768445,23631771818,23631771947,23631772507,24705500176,24705500683,24705501061,24705502416,24705502699,24705502714,24705504324,24705508103,24705508793,24705513005,24705513013,24705514871,25779241220,25779243354,25779244478,25779245667,25779246628,25779247023,25779247147,25779247700,25779250372,25779250542,25779251752,25779252379,25779252538,25779254525,25779256280,25779256959,26852983870,26852985813,26852985893,26852987501,26852987693,26852988462,26852988652,26852989108,26852989451,26852989597,26852991304,26852991520,26852991812,26852991840,26852992200,26852992227,26852994502,26852995555,26852997930],"groups":{"stable10":[21484280594,24705505558,23631772716,19336805422,25779251599,20410538811,26852991304,15041837791,20410544857,23631757353],"mid10":[19336804187,21484282134,18263064303,21484287676,22558026923,21484283095,17189306851,8599382709,10745814512,17189318666],"unstable10":[26852989108,22558024494,16115572811,16115572656,7525630077,24705508103,8599387050,23631771818,25779247023,6450841673],"top10":[21484280594,24705505558,23631772716,19336805422,25779251599,20410538811,26852991304,15041837791,20410544857,23631757353]}},"antonym-0014":{"singles":[1049054,1050479,1050722,1050940,1051031,1051090,1053399,1054689,1054764,1054942,1054997,1055499,1056255,1056314,1057298,1057723,1060776,1061035,1061948,1062496,1064198,2097341,2097659,2098189,2098223,2098687,2098852,2100145,2100230,2100728,2101309,2101374,2101670,2102162,2102185,2102338,2102486,2102792,2105160,2105315,2105437,2105766,2106058,2106174,2106270,2107940,2108027,2108058,2108394,2109211,2109734,2109775,2110488,2110591,2110650,2111039,2111346,2112252,2113430,2113508,3148576,3151545,3157674,4196274,4196675,4201863,4204043,4205146,4206504,5243273,5244134,5244193,5244266,5246167,5246172,5246227,5250037,5250334,5250502,5250943,5251043,5252519,5252725,5253423,5259050,6294743,6303238,6304460,6307309,7342873,7354997,7355330,7355976,8388741,8389001,8396167,8397581,8399450,8400390,8401612,1075840584,1075842069,1075847298,1075849008,1075851119,1075851235,1075851469,1075851718,1075851945,1075853057,1075855153,1076891394,1076898128,1076901767,1077938183,1077947600,1077951361,1078985430,1078988114,1078993101,1078997306,1079000046,1079000868,1081087347,1082131844,1082132487,1082142081,2148541040,2149586393,2149590592,2149591661,2149595589,2149595958,2149596180,2149597030,2150629663,2150631540,2150632311,2150632761,2150635668,2150639671,2150641426,2151682382,2151689364,2152726954,2152727947,2152729077,2152730688,2152732268,2152737255,2152737948,2152739301,2152740646,2152742068,2153780663,2155873190,2155873244,2155881909,2155882856,2155887186,3222274421,3222284245,3223335168,3224372388,3224372552,3224374965,3224375731,3224376516,3224376952,3224378323,3224378493,3224379002,3224379162,3224380409,3224383174,3224384223,3224385487,3224387190,3224387221,3225427385,3225428270,3225430329,3226479816,3227517046,3227522528,3228571442,3228577478,3229629920,4296029607,4297071857,4298114333,4298115818,4298116259,4298116905,4298119232,4298119770,4298120317,4298122723,4298128870,4298128971,4299165156,4299169009,4299171615,4300214875,4300215441,4300216121,4300217022,4300218512,4300220635,4300223899,4300224342,4301263821,4301264017,4301267756,4301267860,4301268202,4301270135,4301272068,4301272475,4301272502,4302310221,4302312509,4303356857,4303359460,4303363313,4303366232,4303370346,5371859199,5371864630,5371866815,5371868403,5373953062,5373956429,5373956746,5373960182,5373960675,5373965331,5373966078,5373966870,5373968064,5375008057,5376053927,5376060336,5377103106,5377109639,5377111230,6444557878,6445600151,6445600326,6447696498,6447696518,6447699920,6447709839,6447710163,6448744526,6448758415,6449806538,6450853403,7517247085,7519343022,7521437005,7521450555,7522498735,8595185808,8595186142,8595189986,8595193374,8596239445,8597276612,8597288954,8597289010,8598325188,8598325734,8598331567,8598335580,8598338980,9664738475,9667878389,9668920428,9668932274,9668935113,9669973859,9671020084,9671021006,9671022435,9671024229,9671029586,9671029783,9671031325,9672068660,9672071548,10740574258,10742662350,10742666006,10742671410,10742673646,10743719986,10743720210,10744768562,10745813651,10745817362,11816406488,11816408372,11817457757,11817461749,11818514459,11819563035,12890156417,12892252551,12893291795,12893300260,12893300936,13963886981,13963893184,13963896030,13965995788,13965997042,13967035224,13967044364,13967045618,15037638312,15037641621,15039739545,15040777848,15040779522,15040780205,15040786311,16111380546,16112434484,16114516194,16114522418,16114528085,17185123789,17185128032,17188259027,17188263170,17188263405,17188265877,17188271835,18259916177,18262000627,18262001150,18262004718,18262007658,18262014183,19332600209,19334706439,19335745382,19335747198,19335747937,19335753166,19335754394,20405295845,20406341247,20406345306,20406346568,20408443720,20409492296,20409499326,21480086299,21483228035,21483228182,21483230421,21483230687,21483231216,21483238790,21483240580,22553836843,22555932030,22556969311,22556974923,22556980606,23630712494,23630718515,24704457935,24704459048,24704459342,24704461660,24704462076,24704462757,24704463675,24704465578,25778193969,25778197938,25778198383,25778201882,25778205056,25778205426,25778205925,25778207306,26851935690,26851935820,26851936766,26851936834,26851937667,26851938398,26851939056,26851943236,26851946494,26851948048],"groups":{"stable10":[26851946494,20409492296,4300223899,5373952103,1078995159,24704464910,22556972026,18258867601,22556977821,16111376882],"mid10":[19335753166,17188263405,15037638312,16114528733,18262001993,19335747198,1078997306,17188265877,2152727947,24704457935],"unstable10":[22556980606,5373956429,5373966078,12893300260,16114528085,8598331567,19335745382,15040786311,9672071548,16114522418],"top10":[26851946494,20409492296,4300223899,5373952103,1078995159,24704464910,22556972026,18258867601,22556977821,16111376882]}},"twohop-0064":{"singles":[1049054,1049663,1050110,1050423,1050765,1051031,1052658,1053185,1053288,1054166,1054732,1056041,1056268,1056584,1058369,1059226,1060153,1060246,1060762,1060867,1061721,1063114,2101977,2103095,2106724,2108987,2110947,2112528,3155501,4194958,4198105,4198461,4200333,4201708,4202467,4203624,4204164,4204493,4204591,4204960,4206234,4206814,4207743,4208526,4209425,5242896,5242987,5244167,5244727,5245069,5246021,5246327,5248511,5249032,5250207,5251248,5251605,5253126,5253995,5254131,5257461,5257763,7343852,8394825,8395222,8396280,8397287,8399721,8401492,9443045,9443276,9443942,9448537,9450010,9453362,10489350,10494169,10494925,10501943,11537125,12585098,12586980,12588270,12588538,12597057,14684711,14689090,14691541,14692567,14693090,14694309,14694905,14695544,15731234,1074802515,1074803398,1074804537,1075846572,1075851098,1075854630,1076899831,1076903303,1077945411,1077946959,1077950098,1077952328,1078985430,1078986066,1078987283,1078989623,1078993946,1078997405,1080037146,1080045429,1082141471,1083184774,1083193763,1084228911,1084229250,1084243830,1087374633,1089475833,1089483011,2148534934,2148540566,2148547832,2148548094,2149592539,2149593552,2149594501,2150639485,2151687914,2151691829,2152733473,2152733543,2152735803,2152738157,2155878396,2160073496,2160080705,2162163933,2162175105,2162177455,2163215767,2163227488,2163227708,3222274421,3222277253,3223323945,3223326534,3223326972,3223328622,3223328879,3223333095,3223333917,3223335364,3223336668,3226468617,3226469553,3226474860,3226475158,3226476869,3226483664,3227517193,3227524562,3230663224,3230668822,3230670211,3230678203,3231714437,3236954689,3236955736,3236957517,3236965611,3236966098,3236967783,3236968100,4296029781,4296030729,4297065150,4297069959,4297070476,4297072999,4297074889,4297075092,4297078395,4300214187,4300215984,4300216936,4300216962,4300221923,4300222420,4300223698,4300223898,4300224166,4300225556,4301274132,4303360271,4303369419,4304404699,4304416543,4304417620,4305467913,4306512789,4307552475,4307552568,4307556111,4309647860,4310699943,4310702722,4310710060,5370806449,5370807959,5372904569,5373953145,5373959221,5378146559,5378149184,5378156812,5381308168,5384443580,5384443669,5384444680,5384451677,6443504036,6444549162,6444552288,6444553131,6444554186,6444561116,6444561744,6446658168,6447699264,6447699539,6447701970,6447704906,6447705298,6447710023,6450844992,6450849228,6451888650,6451889603,6451896232,6451902429,6455036123,6455047894,6458194285,7518295121,7521437179,7521438747,7521441790,7521442465,7521447573,7521451456,7525636836,7525642174,7526679376,7530882606,7530888272,7531922453,7531924571,7531926888,7531928292,7531932019,7531933212,7531935663,7531935833,8592047480,8595182664,8599380598,8599386136,8599387740,8599388039,8600433258,8600435676,8602520603,8602533332,8604624529,8605665444,8605670963,8605671097,8605674252,8605678842,8605679312,9668921220,9668924971,9668931074,9673113855,9676262147,9676263873,9679405169,9679406267,9679406767,9679406939,9679410426,9679410488,9679412495,9679412556,9679412639,9679412833,9679414867,9679416834,10738473922,10738480990,10739515645,10739526671,10742672260,10752107302,10753147746,10753151723,10753154279,11816419157,11825841192,11825848503,11826892532,11826896470,12890146122,12899591153,12899596615,13963890018,13971229639,13971239197,13973325360,13974375894,15037637798,15044978538,15044981691,15048115843,15048118934,15048119072,15048121668,15048127800,15048127839,15048129820,16111383983,16117672779,16118721355,16121861255,16121864853,16121871041,17185126148,17192455968,17192466817,17194554262,17195603307,17195607346,17195611803,18258857419,18269347415,18269348524,19343081903,19343082340,20416825846,20416827975,20416830506,20416832511,20416833396,20416835168,20416836662,21490568445,21490571839,22564313595,22564320370,23638054045,23638057825,23638061052,23638061759,24711792531,24711792632,24711794140,24711798394,24711798571,24711799559,24711800624,24711800773,25785532581,25785532689,25785534680,25785536298,25785537302,25785538063,25785540757,25785541036,25785542742,25785543938,25785544326,25785544915,25785547195,25785547825,25785548110,26859274563,26859276280,26859278203,26859279071,26859279731,26859283395,26859285070,26859286294,26859290160,26859290542],"groups":{"stable10":[20416836662,23638061052,26859275309,19343095552,3226469750,4300225556,17195602838,5373957820,25785545693,6447696902],"mid10":[3226468617,4300215464,7521450410,16121864853,3227517193,19343082327,16121860758,7521437179,11826896470,16121872322],"unstable10":[5384443580,25785532689,10753154279,7521441790,15048115843,7531933212,3236954689,1078993946,9679412495,3236965611],"top10":[20416836662,23638061052,26859275309,19343095552,3226469750,4300225556,17195602838,5373957820,25785545693,6447696902]}},"add-0029":{"singles":[1048829,1049054,1049366,1050627,1050765,1050944,1051686,1051818,1051832,1051886,1052820,1053399,1053791,1054709,1054908,1054936,1055328,1055855,1056130,1056674,1057741,1057973,1058323,1058622,1058668,1058716,1058748,1058893,1059216,1059226,1060286,1061181,1061274,1062124,1062296,1062972,1063231,1063493,1063708,1064031,1064170,1064607,1064737,2104112,2106891,2107503,2110110,3149500,4201819,4202315,4207882,5247260,5250687,6293903,6294023,6294300,6294881,6295501,6295652,6295995,6296128,6300555,6300840,6303291,6304060,6304772,7353610,7355560,8395123,9437384,9437767,9438365,9438527,9440609,9442647,9443531,9445304,9452322,9452472,1074791361,1074793007,1074793535,1074798080,1074798248,1074801451,1074803174,1074803713,1074804677,1074804741,1074805069,1074805596,1075840226,1075843767,1075847094,1076887798,1076901695,1077947179,1078984950,1078989495,1078990692,1078998981,1080033825,1080039492,1080044316,1080044331,1081091626,1082138256,1083183292,1083183799,1083185489,1083191792,1083192090,1083192185,2148532631,2148533152,2148535495,2148536112,2148537539,2148545155,2148548399,2149591176,2149593144,2152728774,2152730159,2152732968,2153776926,2153778888,2153780815,2153782530,2153790281,2155880839,3222284417,3222288636,3223323179,3223328339,3223329460,3223333478,3223333903,3223334249,3223334732,3225422981,3225435564,3226470575,3226471557,3227526812,3227527844,3229617285,3229617429,3230667459,3230673372,4296016391,4296017683,4296018599,4296019976,4296021022,4296023373,4296023524,4296024808,4296025843,4296026094,4297065094,4297065146,4297067175,4297069557,4297071814,4297074205,4297077991,4297078126,4297079305,4297079704,4298118564,4298123246,4298126567,4298128280,4299164327,4299167140,4299174238,4299176284,4299176856,4300210605,4300210838,4300212903,4300214054,4300222814,4300224931,4301261343,4301261552,4301274541,4304406747,4304407071,4304409073,4304416089,4304420535,5369760879,5369770833,5370808539,5370808943,5370811276,5370811277,5370814704,5370817841,5372908746,5375001618,5375003028,5375010891,5377098507,5377099995,5378152413,5378161539,6443501787,6443504036,6443507750,6443514570,6444562401,6446659508,6448744184,6448744667,6448754988,6449799651,6450848757,6450851300,6450851478,6450854638,6451892020,7518291084,7518291589,7518292512,7518293019,7518298260,7520390171,7521438705,7521441772,7524584475,7524590116,7525630077,7525632997,7525635885,7525638395,7525640548,7525642055,8590987991,8590991574,8598326020,8598333043,8598334308,8599373366,8599375135,8599375460,8599382921,9664727754,9667884240,9669971482,9673116698,10739530644,10746856790,10746866672,10746867154,11812224962,11813264558,11819553845,11820602941,11820607894,12893295658,12893303732,12893304042,12894348786,13959698236,13965986987,13968081833,13968085960,13968087804,13968089256,13968090208,13968091176,13968091311,13968092865,13968094872,15033436622,15041827683,15041832861,15041835148,15041837791,16110325786,16111386053,16112423846,16114527455,16115569987,16115572811,16115579867,17181976513,17185116871,17189306851,17189307941,17189309148,17189310436,17189314719,17189314769,17189318401,17189318483,18263050696,18263052118,18263055959,18263058280,18263058944,18263059207,18263061093,18263062212,18263063578,19336790985,19336795898,19336796024,19336798773,19336801551,19336802106,19336804127,19336805087,20405296379,20409498789,20410539016,20410539210,20410539741,20410541250,20410541867,20410544345,20410545410,20410546262,21483227621,21484275105,21484276279,21484278139,21484280594,21484281329,21484282619,21484283589,21484283922,21484284593,21484284870,21484286040,21484286812,22552788537,22558018391,22558020467,22558024528,22558025566,22558027038,22558028712,22558030366,22558031730,23631759967,23631760815,23631760967,23631761434,23631761991,23631770931,23631771089,23631773365,24705500176,24705500683,24705500880,24705501243,24705501626,24705505442,24705505725,24705505856,24705508793,24705508970,24705509224,24705510319,24705512342,24705513005,24705513486,24705513669,25779242637,25779242724,25779243227,25779243251,25779245655,25779245667,25779247147,25779248986,25779249192,25779250495,25779250542,25779251187,25779251429,25779251752,25779255679,25779256280,25779256959,26852983870,26852984901,26852985813,26852989108,26852991357,26852992227,26852992866,26852993272,26852993560,26852998135,26852998704],"groups":{"stable10":[19336804899,21484278139,16115580230,18263064001,17189314719,26852992659,15041837791,26852984901,2156923846,21484282474],"mid10":[17189306851,16115569987,13962838642,15041835148,11820609163,15041827683,23631771947,23631771089,19336801551,17189314769],"unstable10":[12893295658,26852989108,4304416089,12893304042,19336798773,24705505856,13968090208,24705509224,5369760879,21484282619],"top10":[19336804899,21484278139,16115580230,18263064001,17189314719,26852992659,15041837791,17189306851,26852984901,2156923846]}},"antonym-0024":{"singles":[1048672,1054677,1055499,1056255,1058893,1061035,1061652,1061948,1062496,1063112,2097626,2098189,2098223,2098527,2098687,2098852,2098999,2099176,2099587,2100360,2100454,2100705,2101086,2101397,2102346,2102486,2102594,2102968,2104539,2105641,2106376,2106462,2107264,2107293,2107633,2108855,2108954,2109608,2109734,2110488,2110806,2111819,2112252,2112388,2112898,2113240,2113328,3146856,3148909,3151545,3157563,4194955,4196274,4204043,4206420,4206504,4206701,4206892,4210653,5243273,5245069,5245287,5245926,5245993,5246362,5250502,5251628,5252162,5252519,5253551,5253616,5253941,5253996,5255492,5256057,5256439,5259050,6303238,7341326,7344771,7354997,8390549,8400229,8400390,8401612,8402544,1075840837,1075842111,1075844048,1075851313,1075851945,1075854710,1076888418,1076891394,1077941686,1077947336,1077951361,1078991500,1078998974,1080046479,1080048492,1081083177,1082132487,1082142081,2148533975,2148541040,2149583726,2149584490,2149586393,2149587325,2149591596,2149592850,2149594774,2149595589,2149595958,2149596180,2149596910,2150629663,2150631427,2150641426,2151678886,2151682382,2151687605,2151688622,2151689364,2151694202,2152727390,2152731047,2152732083,2152739096,2152740651,2153778231,2153780663,2155873190,2155873244,2155874307,2155876686,2155882856,3222274421,3223333865,3223335168,3223336048,3224372388,3224372552,3224374965,3224375731,3224376457,3224377739,3224377776,3224378323,3224378834,3224379925,3224380409,3224381926,3224382008,3224387221,3225424091,3225428270,3225431600,3226471901,3226473789,3226483980,3227525530,3227528146,3228565937,3228568300,3228571442,3228575780,3228580790,3228581559,3229616711,3229618108,3229628124,3229629920,4296024824,4296029607,4297071857,4298115914,4298116259,4298119770,4298120240,4298120317,4298122237,4298122264,4298122781,4298127009,4298128971,4299169009,4299171615,4299171928,4300213823,4300215699,4300216466,4300216889,4300219914,4300221556,4300221731,4300223219,4300224819,4301262286,4301264246,4301272068,4301272419,4301273436,4302317082,4303360544,4303363313,4303367950,5371856985,5371859199,5371861287,5371867871,5371869078,5372914060,5373957849,5373963173,5375001168,5375008057,5375016253,5377098324,5377104167,5377107989,5377108995,5377109639,6445597323,6445601247,6445606454,6445607515,6445612856,6446652436,6446653976,6447699298,6447701251,6447707947,6448743262,6448744526,6448744667,6448745267,6448750953,6448756068,6448756299,6449793393,6450841819,6450844411,6450846263,7517247085,7519342522,7519354592,7521435667,7521435881,7521437405,7521438747,7521439628,7521441813,7522490195,7522491935,7523540791,7523543062,7524587485,8590986983,8593094706,8594130703,8595180571,8595181166,8595183248,8595190228,8595192554,8596228236,8596228582,8596231824,8596234952,8597277228,8597279183,8597287004,8597288954,8598325734,8598325804,9664727754,9664728048,9664738475,9666826144,9666829813,9667871789,9668934153,9671024117,9671025307,9671027269,9671029586,9671031325,9672066093,9672070180,9672071548,9672079901,10738473922,10742668685,10743716909,10745813651,11819548928,11819556968,11819560446,12885962957,12890151182,12890158848,12893293528,12893302727,13959700416,13963888064,13963894141,13964951350,13967038996,13967042249,13967044364,13967045469,15037634618,15038681152,15039729272,15040777848,16111370400,16111371045,16112428298,16114516194,16114522418,16114524753,16114528085,17185117889,17185119166,17188260793,17188267901,17188270200,17188273810,18258857418,18262000395,18262001150,18262001993,18262004247,18262004718,18262005076,19335745340,19335747937,19335753380,19335757629,20406348582,20408437177,20408442920,20409483316,20409485753,20409486681,20409490149,20409491496,20409497482,20409498574,21483228182,21483231216,21483238938,22556973199,23630713607,23630715506,23630721206,23630722266,24703406816,24704450571,24704451606,24704455205,24704456708,24704459342,24704459845,24704461660,24704462076,24704464910,25777148967,25778194778,25778196717,25778197933,25778198383,25778199161,25778200687,25778204573,25778204581,25778205694,25778206837,25778207074,26851934733,26851936237,26851936661,26851938398,26851938902,26851938925,26851939056,26851939097,26851939978,26851940875,26851941297,26851941553,26851941554,26851941826,26851942147,26851942914,26851943588,26851943866,26851949559],"groups":{"stable10":[16111379722,24704464910,25778197543,20409491496,25778197091,6447694686,22556972026,3226471901,15037631754,23630719108],"mid10":[23630721206,20409483316,25778205594,5373957849,11819556968,9672071548,16114518806,24704459845,12893300442,24704461660],"unstable10":[5377104167,17188260793,6450844411,16111371045,20409498574,20409486681,2152740651,4301272419,8596231824,8595192554],"top10":[16111379722,24704464910,25778197543,20409491496,25778197091,6447694686,22556972026,3226471901,15037631754,23630719108]}},"twohop-0065":{"singles":[1049013,1051031,1051300,1053288,1053945,1054654,1054709,1056739,1057116,1057250,1057602,1058369,1059226,1060246,1061177,1061181,1061490,1063114,1064491,2102117,2102134,2103095,2106724,2108087,2110156,3160692,4194353,4196651,4197742,4198619,4199944,4200600,4200725,4201139,4202793,4203330,4203624,4204164,4204177,4205557,4206234,4206815,4207302,4208526,4209425,4210513,5243546,5246837,5247635,5250207,5251248,5253126,5253995,5254131,5255856,5256529,5257210,5257635,8388746,8388786,8389666,8395029,8403896,8404023,9437226,9439417,9448059,9449931,10488128,10488301,10489070,10495157,10497372,10499797,10501215,10501258,11545711,12583904,12587143,12587559,12596899,12597753,12598938,13631939,13634002,13636227,1074791430,1074792802,1074803398,1074803969,1074806379,1075846572,1075851098,1077943954,1077944312,1077946959,1077950845,1078987283,1078994139,1083179320,1084228126,1084232953,1084233116,1084236217,1084242667,1087382884,1087387337,1087387764,2148534934,2148547832,2149592539,2150644271,2151687914,2152728481,2152729333,2152732396,2152733543,2152734615,2152735803,2152737513,2152738157,2152741908,2153777394,2155887779,2155888638,2156929482,2156936486,2157970660,2157978865,2157980297,2157982245,2157985086,2157985231,2160077953,2161118615,2161121818,2161125872,2161129053,3222286475,3223323945,3223326534,3223327517,3223333095,3223336563,3223338330,3223338656,3224374503,3224385701,3225431885,3226469553,3226476869,3226481427,3226483900,3227517193,3230663011,3230663224,3230663369,3230667649,3230668822,3230670211,3230673673,3231714185,3231717124,3234858584,3234870631,4296021163,4296021900,4297065290,4297065341,4297069700,4297070177,4297072999,4297073402,4297074889,4297075092,4297076654,4297077061,4298123418,4300211195,4300214187,4300215464,4300216936,4300217124,4300223698,4300225033,4300225556,4301274132,4303360226,4303361991,4303369419,4303369474,4304408802,4304410385,4304410567,4304411266,4304417620,4305458121,4305461743,4305466648,4305467640,4308599133,4308599488,4308599765,4308603942,4308604871,4308605568,4308607520,5370813637,5370817841,5372904569,5373957820,5373966198,5373968181,5377103400,5377111457,5378149184,5378150969,5378154513,5378159239,5378162589,5379194970,5379198515,5379199254,5379205240,5379209999,5381293527,5382341753,5382342965,5382343955,5382348010,6443504036,6444553131,6444554186,6444555825,6444561116,6444561744,6444562118,6445601547,6447705204,6447708873,6447709498,6451889603,6451891752,6451894781,6452938437,6452938971,6452941366,6452941805,6452941850,6452943416,6452944396,6452946011,6452947480,6452948092,6452950134,6455039994,6455042300,6456082611,6456092297,6456095352,6456097481,6456098502,7518297906,7521441128,7521444761,7521445279,7521450410,7525631890,7525634490,7525639065,7526684863,7526694357,7529825306,7529826194,7529826786,7529827419,7529830906,7529831140,7529832670,7529834985,7529838681,7529839771,8592040549,8595181716,8599386136,8600422449,8600426814,8600429545,8600432704,8603570324,8603573945,8603576537,8603577717,9664740811,9668924971,9668931074,9674164995,9677309115,9677309615,9677310523,9677313575,9677316203,9677317276,9677319390,9677321351,9677323302,9677323334,10738473620,10747906566,10747907107,10747907733,10747910290,10747916427,10751050594,10751050697,10751054418,10751059593,10751063472,10751064307,11821646105,11821649368,11823751351,11824795380,11824797244,11824802659,12898534730,12898544007,13969139099,15042879268,15042879346,15042879726,15042887661,15046018691,15046019678,15046026270,15046027761,15046028446,15046030648,15046031518,15046032668,16116615227,16119763606,16119764103,16119769840,16119771907,16119772477,17185120421,17190358816,17190365517,17193510500,17193512819,17193515362,17193515895,18258857419,18264110276,18267248358,18267248648,18267248941,18267250263,18267251745,18267255031,19337846363,19340987803,19340987856,20411593829,20414730823,20414736510,20414738016,20414742410,21485326667,21488471293,21488481703,21488483654,22559066751,23635954170,23635962027,23635963001,23635965235,24709695446,24709695890,24709701419,24709702635,24709705287,24709708304,25783437658,25783439300,25783440648,25783440932,25783446450,25783448541,25783448728,26857177103,26857177501,26857178764,26857179109,26857179885,26857181805,26857189113,26857191430,26857192798],"groups":{"stable10":[20414739510,3226469750,4300225556,10491386,4305456851,26857181638,5373957820,6452950134,19340998400,25783448541],"mid10":[3226468617,26857177103,3227517193,26857183346,4300225033,4308599133,4300215464,3226474692,7521450410,16119763606],"unstable10":[1078987283,1084236217,4308604871,10751050697,15046018691,7529832670,10751063472,21488471293,5382342965,10747907107],"top10":[20414739510,3226469750,4300225556,10491386,4305456851,26857181638,5373957820,6452950134,19340998400,25783448541]}},"add-0155":{"singles":[1048681,1048768,1048829,1050377,1050423,1050479,1050691,1051300,1051778,1051832,1052059,1052180,1052318,1053873,1053895,1054908,1055328,1055342,1056087,1056130,1058622,1058891,1058893,1059226,1059982,1060626,1061332,1062492,1062564,1063176,1063231,1063539,1063544,1064031,1064102,1064170,1064210,1064607,1064737,2104112,2106724,2106925,2107503,2108087,2110110,2110166,2110641,2111062,4195881,4206677,5254572,6293042,6294429,6295085,6295873,6295995,6300555,6300932,6303291,6304446,6307689,7345514,7347225,7349115,9439814,9440609,9447074,9449587,9449982,1074791126,1074793553,1074795191,1074795529,1074797500,1074798132,1074803174,1074804537,1074804646,1074804741,1074805069,1075840226,1075843831,1075847094,1075851098,1075853113,1076887798,1078984950,1078992528,1080044316,1080045643,1083180642,1083183799,1083189226,1083192090,1083194866,2148532451,2148532631,2148536112,2148537668,2148539214,2148539439,2148539650,2148540737,2148546927,2148548399,2149591176,2149594337,2149594825,2150638672,2151691899,2152731154,2152732632,2152734352,2152741095,2153776926,2153778888,2153780815,2153784157,2155872723,2155886203,2156921019,2156923846,3222284417,3223323179,3223324597,3223325061,3223329460,3223333478,3223334249,3223334532,3223336198,3223338656,3225422981,3226478252,3227516997,3227520128,3227527844,3227532854,3227533124,3229616055,3229620532,3229622776,3229626944,3229629299,3229630102,3229630276,3230662691,3230667459,3230670595,4296018599,4296019976,4296020981,4296021022,4297066182,4297067175,4297074205,4297074378,4297074670,4297077086,4297078529,4297079305,4298118564,4298123246,4299164327,4299167140,4300210838,4300214054,4300216184,4300217037,4300221794,4300222814,4300224931,4301261201,4301264107,4301265905,4301270739,4301273609,4301273894,4301274541,4302310007,4302321906,4303356787,4303357594,4303360581,4303362992,4304409073,5369760879,5370808539,5370808943,5370811172,5370814704,5373952990,5373954171,5373954267,5373961090,5373963182,5373965316,5373967597,5375009666,5376059856,5376062173,5377098507,5377098718,5377106776,5377113994,5378148571,5378148756,5378155900,6443507750,6443510397,6443514570,6444562401,6446655113,6447703689,6448744184,6448751357,6448752265,6449793243,6450840454,6450841460,6450854638,6451892020,6451892649,6451900121,7517241806,7518291589,7521438747,7521448306,7522490348,7523535899,7524586410,7524586892,7524588584,7524590116,7524593479,7524594034,7524597001,7525631467,7525634353,7525642055,8590991574,8592034843,8592041521,8595182642,8595189149,8596235875,8596237725,8596241512,8598323466,8598331436,8598333724,8599373366,8599375460,8599382709,8599384968,8599385188,8599386891,9664727754,9667884240,9668932816,9669981392,9672067247,9673115429,9673116698,9673120261,9673124179,9673127965,10738473620,10744762491,10746855452,10746858614,10746866672,10746867038,10746871441,10746871797,11812209029,11819549108,11820602941,12892249158,12893303732,12894345840,13960744474,13967035917,13967039228,13968082260,13968082308,13968082426,13968091878,13968094767,15033441052,15034493258,15041826424,15041827120,15041827764,15041829003,16111380287,16111385363,16113472517,16114531091,16115572811,16115575440,16115576493,16115580230,17180928749,17189306851,17189312683,17189314719,17189318666,17189320115,17189322447,18257809274,18262006261,18263052118,18263054837,18263055959,18263062698,18263064205,19336792227,19336792860,19336794924,19336798232,19336802706,19336804793,19336804899,20410533655,20410534586,20410538081,20410540563,20410541440,20410544857,21483227621,21484273806,21484276998,21484278011,21484278480,21484283922,21484286837,21484286853,22550682459,22554876763,22558016955,22558017819,22558018143,22558018261,22558027038,23624420783,23631760815,23631764454,23631765878,23631767343,23631768904,23631770931,23631771818,23631773367,24705501626,24705502416,24705503939,24705504052,24705505442,24705505558,24705505822,24705507868,24705508103,24705510257,24705510321,24705513157,24705514871,25779241037,25779241162,25779242724,25779242999,25779243251,25779244815,25779245310,25779245667,25779246201,25779247700,25779250584,25779251187,25779251429,25779251599,25779253512,25779254525,25779256959,26852983870,26852984601,26852985813,26852985893,26852986189,26852989108,26852989451,26852990099,26852991840,26852992227,26852992723,26852993109,26852993560,26852995555,26852995798,26852996558],"groups":{"stable10":[21484280594,23631772716,24705505558,20410544857,8396415,25779251599,5250687,15041837791,2156923846,24705507754],"mid10":[18263054837,26852989108,20410544027,26852991304,23631771947,23631773367,16114531091,20410538081,17189314719,17189306851],"unstable10":[22558027038,20410540563,18263064205,23631764454,24705513157,19336802706,16115572811,10746858614,23631771818,5377098507],"top10":[21484280594,23631772716,24705505558,20410544857,8396415,25779251599,5250687,15041837791,2156923846,24705507754]}},"antonym-0106":{"singles":[1048969,1049054,1049745,1050479,1050940,1052397,1054475,1055624,1057506,1058230,1064791,2097229,2098148,2098503,2098646,2098763,2099267,2099271,2099341,2100265,2101624,2102498,2102897,2103286,2103484,2103668,2104762,2105275,2106750,2107145,2109234,2109305,2109726,2110588,2110963,2111140,2111504,2112115,2112123,2112267,2112650,2112682,2112796,2112920,3147468,3157928,3158125,3161898,4196298,4199498,4199519,4203714,4204252,4205551,4208220,4209808,5243007,5243235,5248622,5256428,5257535,5257843,5258531,6294712,6295508,7342761,7344130,7349912,7350549,7352036,7352103,7352606,7353209,7354182,7354610,8395489,8395568,8400724,1074791361,1074792261,1074793687,1074804537,1074805257,1074806125,1075840211,1075843119,1075844481,1075847357,1075848613,1075848944,1075849149,1075849284,1075849774,1075851030,1076888302,1076888363,1076888446,1076888750,1076889358,1076891955,1076893371,1076894747,1076897019,1076897520,1076898346,1076899174,1076900623,1076902130,1076902764,1076903034,1076903567,1076903667,1076903690,1077946096,1077948674,1077952143,1078993825,1080036469,1081083431,1082131243,1082132080,1082132362,1082135278,1082136648,1082137627,1082138706,1082139969,1082141180,1082142210,1082146398,1082146447,1082146547,1082146570,2148543020,2148543149,2148544836,2148545761,2148548131,2149582701,2149582851,2149583040,2149585691,2149587223,2149587629,2149588790,2149589642,2149592706,2149593886,2149596863,2150633814,2150636453,2150639504,2150642323,2151682196,2152726843,2152728098,2152728363,2152732268,2152734474,2152735980,2152736173,2152739884,2152741366,2152741749,2153777524,2153790418,2154829919,2155882714,2155882928,2155883889,3222274852,3222277253,3222278657,3222279479,3222280395,3222282375,3222290178,3223325829,3223327786,3223338990,3224378724,3224382418,3224382551,3224382979,3224384496,3224384584,3226469663,3226479177,3226481252,3226482529,3226482915,3228573890,3229617241,3229620158,3229625859,4296022265,4296030850,4296031018,4297065672,4297067583,4297068546,4297071949,4297073400,4297080610,4298114514,4298114762,4298116442,4298117710,4298118093,4298120329,4298121317,4298121801,4298122439,4298122474,4298125983,4299163398,4299169009,4300217585,4301264307,4301266045,4301272514,4301273125,4303366600,4303367419,4303368083,4303368135,4303370277,5369770826,5370810737,5370812473,5370814689,5370816606,5370816999,5370818410,5370821037,5370822429,5371855241,5371863344,5371863525,5371864405,5371864847,5371865521,5371867697,5372907036,5377108062,5377110924,6443501787,6443504043,6444548619,6444549584,6444551459,6444552401,6444557961,6444560644,6445599539,6445601880,6445609449,6446647195,6447705298,6448753874,6448758584,6449792923,6449793393,6450849872,7518290005,7518295070,7518299153,7518301654,7518303607,7519338581,7519340944,7519341595,7519342605,7519343287,7519347556,7519350999,7519351003,7519351079,7519351187,7519352178,7520389625,7523543062,7524583215,7524583929,7524584475,7524593883,7524593959,8590985314,8590991574,8592044659,8593081447,8593085021,8593085975,8593087225,8593089272,8594131430,8595180006,8596228582,8597276612,8597288294,8598323431,8598325426,8598328651,8598331048,8598331567,9664733762,9665787493,9666837795,9671024117,9671032508,9672072801,10738477749,10740571409,10740575670,10744764914,10745808942,10745821829,11812219573,11813266674,11813272325,11819560446,12888051980,12892251866,12892252551,12892256100,13960748758,13965991459,13967035224,13967038180,13967040035,13967041841,13967042249,13967045233,13967045479,15033441052,15034484318,15035536019,15039727844,15040781332,15040786311,16114517794,17181970117,17181976513,17187217221,17188259027,17188260164,17188262070,18255711690,18256764056,18260956417,18260965281,18262002334,19329454587,19329457401,19329458928,19335742024,19335743271,19335745340,19335746043,20403201015,20403205498,20403207564,20408439746,20409483292,20409490149,20409496845,21483228229,21483232198,21483232871,21483236522,22550679130,22556972468,22556974004,22556978213,22556982656,23625477789,23629672093,23630715866,23630716845,23630721881,24703402536,24703406235,24704454811,24704460889,24704461444,24704464236,24704466525,25777158971,25778194309,25778197762,25778198764,25778205302,25778207966,26851935192,26851937510,26851938112,26851941667,26851947402,26851949553,26851950128],"groups":{"stable10":[25778194718,25778194778,23630720669,25778205941,2111107,25778207547,26851938097,6444550043,1075840211,22556980417],"mid10":[23630712717,26851935192,17188273967,18262002992,21483232871,1082146447,24704451903,3229625859,23630719239,17188259027],"unstable10":[19335742024,20409496845,13967035224,21483232198,3229617241,24704464236,21483236522,2154829919,8593089272,8593081447],"top10":[25778194718,25778194778,23630720669,25778205941,2111107,25778207547,26851938097,6444550043,1075840211,22556980417]}},"twohop-0086":{"singles":[1048931,1049663,1050479,1052037,1052212,1052751,1053288,1053873,1056584,1059226,1060867,1061181,1061578,1063114,1063141,1064031,2108987,2109555,2112528,3153736,4194727,4196186,4196493,4197777,4198105,4198315,4199754,4200521,4202199,4202918,4203624,4204493,4204591,4205440,4206128,4206234,4207370,4207743,5242987,5244396,5245137,5246946,5247070,5248305,5249249,5249941,5250428,5251248,5251605,5251902,5254866,5255559,5256529,5257049,6306352,8389666,8390455,8390623,8390935,8394128,8395048,8395053,8396280,8397082,8397503,8399721,8400208,8400923,8401150,8401492,9437915,9439417,9440320,9443942,9449931,10486691,10489350,10491057,10491876,10492315,10493163,10494169,10494411,10495708,10500723,10501268,10501943,12587143,12587559,12592394,12596899,12598392,13632936,1074793535,1074798132,1074799719,1074802515,1074802643,1074803398,1074803969,1075847094,1077936297,1077941077,1077949484,1077950098,1078987283,1078989420,1078989962,1078995992,1078998712,1083179219,1083188531,1083193763,1084233251,1084233643,1084235776,1084240082,1084241721,1084242333,1087381619,1087387764,2148533126,2148548094,2149590321,2149592539,2150639485,2150644271,2151688286,2152728481,2152729333,2152733473,2152738277,2152742539,2152742910,2153777394,2153785399,2155873993,2155877940,2156934042,2156936486,2157979859,2161130336,3223323945,3223324405,3223326534,3223326972,3223327517,3223328879,3223329460,3223333095,3223333917,3223335467,3223336668,3223336801,3224385701,3226468617,3226471557,3226474692,3226475986,3226477857,3226481781,3226483900,3227517193,3229628089,3230667649,3230668822,3230669877,3230670211,3230672941,3230679022,3231727418,3233818571,3234858142,3234860365,3234862918,3234873060,4296021900,4296025629,4297065045,4297065094,4297065150,4297065341,4297075092,4297076654,4297077061,4299169945,4300212443,4300214187,4300215464,4300216962,4300223698,4300224263,4300225033,4303361991,4303368879,4303369279,4304404699,4304409005,4304410385,4304411266,4304417620,4304419243,4305453184,4305453274,4305454094,4305456311,4305458641,4305466424,4305466648,4305466927,4305467196,4305468915,4305468920,4308602791,4308604871,4308607461,5370806449,5372915843,5378146943,5378155858,5378162605,5379195640,5379195798,5379196468,5379197191,5379197263,5379199254,5379201969,5379204895,5379205941,5379206172,5379206216,5379210558,5381300016,5381307707,5382343955,5382345384,6444560719,6445601547,6446658168,6447709498,6450847327,6451894216,6451894781,6451895548,6452939471,6452944185,6452946569,6452947162,6452947684,6452950983,6452952765,6453995738,6456085510,7517248100,7518299902,7521437179,7521441790,7521450410,7525631890,7525634239,7526680466,7526680535,7526681869,7526684823,7526692282,7529825731,7529826194,7529830551,7529831768,7529835416,7529836060,8595177622,8595185337,8599386136,8599388039,8600420410,8600426493,8600431741,8600432704,8600433258,8600433399,8603567161,8603571099,8603573945,8603576057,8603579186,8603580440,9668924971,9674162225,9674164752,9674168173,9674171852,9677308017,9677309615,9677311680,9677317276,9677319390,9677321351,9677322994,10738479048,10739526671,10747907436,10747912588,10747912773,10747919252,10750004690,10750010150,10751057004,10751057127,10751058705,10751059593,10751062368,10751064307,11812219826,11813264613,11821646105,11823751351,11824795380,12895389730,12897499463,12898546215,13963890018,13969132665,13969135092,13969142045,13972280611,15042878415,15042887564,15046017612,15046024516,15046027761,15046028933,15046032668,16111376659,16116623590,16119760583,16119762836,16119763606,16119764103,16119765267,16119767701,16119769840,16119773889,17190367622,17193504054,17193506155,17193509292,17193514169,18258854355,18264107890,18267245629,18267250263,18267251745,18267255031,19337840432,19337845351,19340999329,19340999775,20411593829,20414733354,20414734963,20414735359,20414736244,21485333844,21485334201,21488470004,21488471092,21488471650,21488478086,21488478865,21488480494,21488482111,22559066266,22562224517,23635957653,24709693716,24709696556,24709696709,24709698413,24709698628,24709700904,24709701643,24709702809,24709707512,25780304129,25783439399,25783441152,25783441263,25783441410,25783448071,25783450009,25783450958,26857180508,26857182727,26857186243,26857187333,26857189109,26857191430,26857193390],"groups":{"stable10":[20414739510,25783449857,19340998400,24709696709,4300225556,3226469750,25783435674,17193505686,19340999775,15042886382],"mid10":[25783450958,6456085510,23635956893,3226468617,3227517193,18267253243,20414738016,16119769840,4308607148,22562224517],"unstable10":[4300215464,18267245629,10751057127,16119767701,8603576057,7529836060,1078987283,5379206172,4308604871,26857182727],"top10":[20414739510,25783449857,19340998400,24709696709,4300225556,3226469750,25783435674,17193505686,19340999775,15042886382]}},"add-0021":{"singles":[1048738,1048829,1049054,1049366,1049929,1050479,1050981,1051162,1051502,1051886,1052318,1052820,1053895,1054289,1054318,1054908,1054936,1056130,1057022,1057635,1057741,1057802,1058369,1058628,1058921,1059982,1060776,1061181,1062296,1063073,1063231,1063544,1064170,2102134,2104950,2107401,2108987,2109555,2110947,2111062,2113322,2113352,3148812,3149500,4200610,4201950,4205267,5257541,6294074,6294836,6294881,6295016,6300482,6304147,6305652,6306078,6307558,7349115,7349626,9437696,9438527,9440258,9441380,9446496,9448792,9451380,9452472,9453168,1074791126,1074791361,1074792261,1074793007,1074793535,1074796323,1074797051,1074798248,1074800829,1074801451,1074803174,1074803496,1074803847,1074804537,1074804646,1074804677,1074805069,1074805081,1074805650,1075840226,1075840710,1075843767,1075845105,1075847094,1076887798,1076888760,1076901695,1077947179,1078984950,1078985900,1078986169,1078993372,1078994137,1080033825,1080039060,1080039296,1080039492,1080040295,1080042535,1080044316,1080044331,1081091731,1082138256,1082141483,1083179380,1083183799,1083183937,1083185718,1083188778,1083191792,1083192185,1083193145,1083194866,2148532631,2148536627,2148537539,2148537902,2148538228,2148538665,2148539439,2148539650,2148541365,2148543488,2148545155,2148546927,2149589352,2149591176,2149593144,2149595296,2152730159,2152741614,2153776926,2153781812,2153781915,2153783656,2153785222,2153790035,2154831106,2155875313,2155881641,2155887092,2156923846,2156931912,2156934592,3222277253,3222278595,3222288636,3223323179,3223328339,3223329097,3223334249,3223336198,3226472586,3226476591,3227520128,3227532881,3228568853,3229614827,3230662958,3230667459,4296016391,4296016478,4296018599,4296022709,4296023373,4296023524,4296024808,4296025843,4296029415,4297065146,4297065290,4297066182,4297069557,4297070797,4297071630,4297071814,4297074205,4297078126,4298118564,4298123246,4300226526,4301270739,4301272765,4301273143,4302316738,4304411517,4304414257,4304416089,4304417036,4304420237,4304420535,5369773510,5370808539,5370808943,5370809455,5370814506,5370817841,5370821339,5375000748,5377098185,5378148756,5378156619,5378156953,6443510397,6443514570,6444550363,6444551576,6444555825,6444557961,6448750523,6448750842,6450840198,6450841775,6450851478,6451891613,6451892649,6451896156,6451896251,6451897993,6451899852,7517244443,7517247085,7518291589,7520400278,7524584475,7525634353,7525646315,8590991574,8592034843,8592036071,8596229986,8597277723,8598326020,8598334214,8599373166,8599373217,8599374875,8599381534,8599382709,8599383025,8599384968,8599387050,9667884240,9673115429,9673121701,9673127120,10738467699,10738480990,10745807331,10745814512,10746857879,10746858278,10746859118,10746859261,10746859735,11812209029,11813264558,11819549108,11820601082,11820607894,11820609163,12885962957,12892253695,12893299089,12893303732,12894345840,13964948306,13967043454,13968082308,13968082426,13968089256,13968091176,13968092865,15036583876,15037637249,15041827764,15041830667,15041831095,15041832861,15041835148,15041836319,16107176787,16110333780,16114528685,16115578403,16115578714,17181976513,17189306851,17189308973,17189310436,17189312547,17189312758,17189318401,18254668367,18261999908,18262005527,18263057081,18263059207,18263062698,18263063578,19328411422,19336792227,19336795960,19336798232,19336799153,19336799426,19336801551,19336804725,19336805422,20405301076,20410533181,20410533655,20410534346,20410534586,20410541250,20410544268,20410544345,20410546877,21483227621,21484276279,21484277889,21484279262,21484279527,21484280170,21484280594,21484283922,21484284022,21484284104,22551732856,22558015529,22558016446,22558017912,22558017915,22558018196,22558018391,22558026751,22558026923,22558026939,22558027765,22558031303,23631757339,23631758572,23631760815,23631761434,23631766636,23631766842,23631772480,24705499193,24705500683,24705501023,24705501243,24705501588,24705504052,24705505329,24705505856,24705506882,24705507148,24705507754,24705508103,24705508793,24705512342,24705513005,24705513013,24705513486,24705513669,24705514765,25779242637,25779242724,25779243251,25779244735,25779246738,25779249692,25779250909,25779251752,25779252538,25779255109,25779255650,25779255679,25779256959,26852983818,26852984313,26852985921,26852987062,26852988462,26852990099,26852991812,26852992200,26852993560,26852994502,26852996507,26852997466,26852997668],"groups":{"stable10":[26852996507,26852997466,25779243958,18263064001,2156923846,19336804899,16115580230,17189306851,15041837791,21484284022],"mid10":[13965993227,16115569987,21484279262,17189318666,20410541867,22558016446,2153778888,22558027038,18263050696,22558026923],"unstable10":[17189312547,24705505856,23631757339,25779246738,18263062698,18263063578,17189312758,19336799153,15041832861,5378148756],"top10":[26852996507,26852997466,25779243958,18263064001,2156923846,19336804899,16115580230,17189306851,15041837791,21484284022]}},"antonym-0000":{"singles":[1049054,1054689,1054997,1056980,1057298,1061274,1063033,2098189,2098852,2098999,2099022,2099176,2099375,2100705,2102185,2102407,2103104,2103268,2104286,2104539,2104932,2105160,2107264,2107293,2107940,2108027,2108200,2108202,2108855,2108987,2109899,2110488,2110591,2110806,2111052,2112025,2112252,2113508,3146856,3151545,3151793,3157928,3160624,4194624,4194876,4196675,4205146,4206872,4210653,5243196,5243304,5243765,5244148,5244233,5244250,5244318,5245993,5246003,5246239,5246516,5247117,5247584,5248095,5248135,5248622,5249240,5249261,5251043,5251529,5251574,5253458,5253551,5253772,5254715,5254798,5254952,5255262,5255986,5256070,5256720,5257306,5258118,5258451,5258531,5258565,5258592,5258649,5258890,5259041,5259063,5259096,6296433,6303238,6304279,7341326,7342873,7344771,7351407,7354997,8391214,8391424,8395088,8396167,8399450,8400390,8401286,8404957,1074804667,1075842069,1075843579,1075846183,1075846280,1075847298,1075851718,1075854710,1076890548,1076891394,1076898128,1076899701,1077947336,1078985057,1078985325,1078985430,1078989583,1078993503,1078993609,1078994226,1078994593,1079000887,1080039723,1080046479,2148534076,2149581121,2149581534,2149582964,2149584490,2149587325,2149589012,2149591596,2149595958,2150629663,2150630079,2150631540,2150632311,2150632551,2150632761,2150635668,2150644331,2151678886,2151682382,2151687605,2151689364,2151694202,2152726559,2152727384,2152729346,2152731081,2152734212,2152742068,2153778231,2154838650,2155873190,2155873244,2155881909,2155885061,2155888017,3224372092,3224372388,3224372552,3224374965,3224375691,3224375731,3224377776,3224378323,3224379002,3224379925,3224380409,3224382008,3224384223,3224385487,3224385959,3224387190,3224387221,3225423804,3225424091,3226472391,3226480428,3227522528,3227523828,3227528378,3228575780,3228577003,3228580790,3229614409,3229615503,3229621333,4296029607,4297071857,4298115818,4298115914,4298116259,4298116668,4298116905,4298117694,4298119028,4298119141,4298120317,4298122723,4298124426,4298127009,4298128971,4299165156,4299171615,4300210342,4300210687,4300211348,4300213222,4300214905,4300219930,4300221787,4301259808,4301268202,4302308104,4302310194,4302310221,4302323174,4303356857,4303364935,4303368083,4303370028,5369761688,5371856985,5371857701,5371858775,5371859199,5371861493,5372914060,5373954021,5373958201,5373959716,5373965479,5373968064,5377098501,5377111230,6445598062,6445598939,6445600326,6445602812,6446659433,6447695056,6447696091,6447697306,6447697760,6447706549,6447707833,6448745451,6448756068,6449795718,6449804644,6449805677,6449806538,6449807160,6450844779,7519342522,7519343022,7523535353,7523540791,7524587705,8595180571,8595180820,8595186969,8595189083,8595192962,8597277158,8597279183,8597281620,8597281744,8598325734,8598331048,8598336870,9666826144,9666828668,9666835479,9666837021,9668923488,9668924616,9668930853,9668931347,9668934133,9671021974,9671025265,9671029586,9671030754,9672066660,9672071789,9672079693,10738479048,10742661798,10742665253,10742669422,10742674833,10745813985,10745816825,11814320155,11816406488,11818514459,11819556968,11819560446,12885962957,12890151182,12890156417,12892252360,12893291795,12893300260,12893300442,12893300936,13963886981,13963890596,13963894141,13963895529,13967035224,13967040035,13967042249,13967044850,15037640217,15040776896,15040777848,16111371045,16111372046,16111386285,16114518806,16114529876,17185127928,17188258834,17188259027,17188263405,17188264371,17188270880,18258859370,18258864712,18262003759,18262004718,18262010028,18262010033,18262010497,19332600826,19335747937,19335754204,19335755426,20408440303,20409485420,20409486681,20409486893,20409488322,20409488879,20409491446,21480084183,21480094272,21483225883,21483231917,21483233262,21483238592,21483239652,22553833447,22553836760,22556972026,22556975505,22556979175,22556979769,23630709696,23630713607,23630716881,23630717680,24704452820,24704456537,24704459333,24704459845,24704459871,24704461660,24704463960,24704466820,25778194075,25778199130,25778200687,25778201102,25778203559,25778204581,25778206169,26851934994,26851938925,26851939097,26851940079,26851941297,26851941794,26851941942,26851944015,26851947418,26851947516,26851949064,26851949970],"groups":{"stable10":[24704459333,24704464910,6447708435,25778197091,4300211232,20409490602,22556972026,18258859370,2152729346,20409491920],"mid10":[17188263405,13967042249,22556979769,11819548928,11819556968,16114516194,4303366232,9672071548,16114518806,5373965479],"unstable10":[21483239652,7524587705,12893300260,13967044850,2155873244,2149584490,6449807160,2150631540,5244233,10742665253],"top10":[24704459333,24704464910,6447708435,25778197091,4300211232,20409490602,22556972026,18258859370,2152729346,20409491920]}},"twohop-0163":{"singles":[1049663,1052037,1053569,1054624,1054654,1056041,1056388,1056584,1058213,1058714,1058921,1060153,1060246,1060762,1061274,1061578,1064746,2097420,2103095,2104800,2106724,2108987,2110156,2112528,3149119,3149388,3150785,3153189,3153736,3155306,4196651,4197857,4198130,4198619,4199193,4200333,4200691,4202793,4203300,4203518,4203624,4204164,4205274,4205440,4205557,4206234,4206815,4208526,4209451,5242896,5244082,5248305,5249249,5249649,5250182,5250207,5251248,5252551,5256529,5256798,5257763,5258228,6306352,7343852,7354996,8390623,8395053,8396280,8396576,8396930,8397082,8401150,8402106,9453362,10486560,10486756,10487832,10487833,10487946,10487949,10488128,10488686,10489016,10489364,10489828,10491079,10491220,10492315,10493923,10494786,10495331,10500723,10501264,10501528,12584152,12590523,12592394,12595415,12596899,12598392,12598938,13634002,13644235,1074791430,1074794599,1074799562,1074799719,1074803969,1075840710,1076897481,1077941077,1077945411,1077947631,1077950098,1078987283,1078989623,1078994139,1078997405,1078998712,1082134227,1082137176,1082139704,1082141471,1083194507,1084230050,1084235316,1084239748,1084242333,1084242813,1087378681,1087381619,1087382884,1087385859,2148533126,2148540566,2148540737,2148548094,2149595296,2150644271,2151688286,2152728481,2152729333,2152730287,2152733473,2152737012,2152742539,2153775234,2153785399,2155873993,2155877940,2155879332,2155887779,2156929482,2156929719,2157969755,2157975562,2157980297,2157985496,2160066781,2161122958,3223323054,3223323945,3223324405,3223326534,3223327517,3223329460,3223329760,3223331563,3223333100,3223338330,3224374503,3226468617,3226474692,3226476869,3226483900,3227520416,3227527824,3229628089,3230663369,3230667649,3230668821,3230668822,3230672941,3230673673,3230679022,3231722755,3234858584,3234862760,3234868946,3234870631,3234872246,3234873060,4297065045,4297065094,4297066346,4297068670,4297069739,4297075092,4297076654,4297077061,4299169945,4300214187,4300216936,4300217124,4300223698,4301274132,4303360226,4303361991,4304404699,4304413426,4304416543,4304417620,4304417963,4305454001,4305455594,4305457354,4305457423,4305458121,4305458959,4305466424,4307555396,4308599488,4308599765,4308603942,4308604871,4308605570,4308608136,4308612256,5370820574,5373953145,5377107282,5378151080,5378154513,5378155329,5379198184,5379201761,5379203168,5379209999,5379210574,5379210907,5381293527,5381307707,5382341753,5382342965,6444549182,6447694442,6447702955,6447706744,6451895548,6451896532,6452938434,6452941366,6452944250,6452945678,6452945924,6452952765,6453986425,6453990478,6456084849,6456097133,6456097481,6456098502,7521437179,7521439526,7521441790,7521450410,7525631890,7525636836,7525637727,7526679219,7526680134,7526686942,7526690345,7526692577,7529825301,7529826194,7529829736,7529830906,7529832331,8595181716,8599386136,8600431741,8600432704,8601475390,8601478801,8602527377,8603568353,8603573811,8603573945,8603576550,8603579509,8603581690,9665782694,9665789478,9674167716,9674173651,9674176935,9677308017,9677309115,9677312278,9677313575,9677314978,9677315487,9677315681,9677317276,9677318412,9677321043,9677322534,9677323302,10738477749,10738479048,10747920231,10751050697,10751057808,10751061268,10751064307,10751065193,11816419157,11823751351,11824799318,11824806654,12885962957,12890146122,12897499463,13960743770,13969135092,13972277225,13972289682,15037628702,15042880623,15046018691,15046021782,15046021920,15046024516,15046028933,15046031518,16116615887,16119761176,16119762836,16119763606,16119764103,16119767701,16119770809,16119773889,16119775170,17190367622,17190369340,17193506155,17193509827,17193510194,17193510500,17193514169,17193515895,18258854355,18258857419,18264101780,18264101993,18264104619,18264107890,18267248870,18267251745,18267253783,19340985188,19340995556,19340995980,19341000244,21488472370,22562214113,22562217669,22562220059,22562222413,22562225651,23635952766,23635958786,23635961481,23635963071,23635964607,23635965562,23635966340,23635966737,24709694033,24709695484,24709700466,24709701193,24709703589,24709707047,24709708304,25783436022,25783439300,25783440648,25783443193,25783443884,25783448541,26857177411,26857179885,26857187267,26857187302,26857191430,26857192209,26857193008],"groups":{"stable10":[26857178524,4305468940,20414739510,10491386,19340998400,3226469750,8600430822,4300225556,17193505686,20414737065],"mid10":[3226468617,4308607148,3227517193,16119763606,5379201370,18267248870,3226474692,1084230050,4300215464,5382345384],"unstable10":[16119761176,7529830906,16119775170,15046018691,16119767701,1078987283,15046024516,9677312278,16119773889,11816419157],"top10":[26857178524,4305468940,20414739510,10491386,19340998400,3226469750,8600430822,4300225556,17193505686,20414737065]}},"add-0055":{"singles":[1048578,1048681,1049054,1049366,1049724,1050377,1050691,1052180,1052318,1053024,1053532,1053895,1054936,1056130,1057270,1057741,1058486,1058622,1058628,1059088,1059216,1059558,1059982,1062018,1064074,1064170,1064172,1064227,1064526,1064746,1064800,2097455,2101683,2106891,2107503,2109555,2110641,2111062,3149500,4198441,4203898,5242921,5250327,5251608,6294836,6295085,6295352,6295501,6295652,6295995,6302515,6302970,6303291,6304147,6305652,6307397,6307558,7343089,8395769,8399484,9441222,9443531,9446406,9446660,9447074,9447563,9449691,9451380,1074792850,1074793007,1074795191,1074796424,1074796910,1074797051,1074797500,1074798080,1074800829,1074802515,1074803174,1074803713,1074804646,1074804677,1074805459,1074805614,1074805996,1075840226,1075843767,1075843831,1075845105,1075847094,1076887798,1076901695,1077945898,1077947179,1078995755,1078998981,1080035957,1080038209,1080039060,1080039296,1080043050,1080044316,1080045643,1080049539,1081083321,1081091626,1083179380,1083180473,1083180715,1083183937,1083185718,1083188625,1083188778,1083190044,1083191792,2148532631,2148533152,2148536112,2148536627,2148539650,2148541365,2148544072,2148548368,2148548399,2149591176,2150638672,2150645650,2152728992,2152729564,2152730159,2152733177,2152736383,2152739621,2153778888,2153780815,2153783656,2154837627,2155872723,2155876158,2155877745,2155882272,2155888208,3223323368,3223333478,3223333903,3223334532,3223336198,3225431401,3226477635,3227531846,3228579990,3229621991,3229622470,3229628365,3230662958,3230663528,3230667459,3230669190,4296016391,4296018599,4296019976,4296021022,4296025843,4296029415,4297065094,4297065146,4297069557,4297071630,4297074205,4297074378,4297074670,4297078126,4297078529,4298115751,4298123246,4298128280,4299164327,4300212903,4300219950,4300224754,4300224931,4301258888,4301262341,4301270739,4301272765,4302307518,4302314358,4302322185,4303356787,4303358195,4303360581,4303369063,4303369811,4303370761,4304404777,4304409073,4304414019,4304416089,4304417036,4304420237,5369760879,5369765185,5369770833,5370809541,5370811277,5370817841,5373954267,5373962704,5375001618,5375003961,5375014989,5377098594,5377105941,5377106776,5378156134,6443506491,6443507750,6444555825,6447696091,6447707714,6448742720,6448745069,6448751422,6449799651,6450844336,6450844524,6450847150,6450847832,6450849770,6450850123,6450851478,6450854700,6451891613,6451896251,6451896570,6451900121,7518291084,7518291589,7518300749,7522490066,7524593026,7525630077,7525631979,7525637750,8590991574,8592044894,8596229147,8596229986,8596230375,8598327584,8598328863,8598334356,8598335032,8599373166,8599373217,8599382921,8599383025,8599385453,9664738475,9667884240,9669971482,9669981392,9673119657,9673121701,10738479048,10738480990,10743712886,10745812559,10745814512,10745820470,10746855452,10746858614,10746859261,10746867038,10746867154,10746871797,11812209029,11812217823,11817457177,12894340192,12894352957,13959698236,13959700416,13962847499,13964948306,13968082426,13968091878,15033436823,15034493258,15041826424,15041827120,15041827683,15041832861,16111380503,16114527455,16114531091,16115570703,16115572811,16115573014,16115575440,16115576866,16115577241,16115578403,16115578714,17189312683,17189322447,18263048570,18263054050,18263054352,18263057795,18263058410,18263059207,18263060644,18263061059,18263061093,18263061986,18263064205,19336790985,19336791042,19336791395,19336795960,19336796874,19336801839,20410533181,20410533655,20410534637,20410538081,20410539118,20410541867,20410544345,21483227621,21483239648,21484276760,21484282134,21484283095,21484286357,21484288001,21484288634,21484289161,22554876763,22558024638,22558025566,22558026049,22558026923,22558027038,22558030473,22558031730,23624420783,23631761089,23631769982,23631771947,23631773061,24705499193,24705499860,24705500176,24705502067,24705504052,24705505114,24705507253,24705507868,24705509219,24705509224,24705513005,24705513013,24705515263,25779241037,25779241220,25779241221,25779242637,25779242724,25779243251,25779245310,25779246628,25779246959,25779247023,25779247776,25779248593,25779249692,25779250181,25779250551,25779250909,25779251752,25779254266,25779254501,25779254745,25779255650,25779256280,25779256561,26852983870,26852985704,26852987693,26852989108,26852990210,26852991243,26852991812,26852993109,26852994502,26852995555,26852995798,26852996708],"groups":{"stable10":[21484280594,25779251599,26852991304,23631772716,19336805422,15041837791,2156923846,18263064001,19336802106,7524590116],"mid10":[17189306851,20410538811,24705514871,22558026923,25779247776,22558022491,20410533181,20410538081,16115569987,22558027038],"unstable10":[26852989108,16115576866,23631769982,16115577241,8598334356,15041827120,4304416089,6450844524,1083191792,16115572811],"top10":[21484280594,25779251599,26852991304,23631772716,19336805422,15041837791,2156923846,18263064001,19336802106,7524590116]}},"antonym-0016":{"singles":[1048930,1050920,1054997,1056314,1056388,1057145,1057924,1061580,1063033,1064746,2097575,2098852,2099375,2099403,2099595,2100285,2100728,2101086,2101241,2101397,2102162,2102792,2103098,2103285,2103766,2104539,2105160,2105766,2106174,2106177,2106366,2107940,2108027,2108200,2109589,2109608,2109775,2109899,2110178,2110488,2110863,2111039,2111819,2112388,2113322,3151545,3157928,4196675,4196927,4202733,4205089,4205146,4206701,4208240,4208866,5244140,5245990,5247468,5249301,5249484,5250211,5251289,5251369,5252627,5252767,5253216,5253458,5253612,5254068,5255080,5256441,5257416,5257821,5258038,6294743,6296433,6304460,6306436,7355330,8388741,8389001,8389180,8397581,8399450,8401176,8401286,1074802515,1075839212,1075840556,1075840837,1075842111,1075844048,1075845064,1075851469,1075854209,1075854710,1075855153,1076891394,1076893182,1076898128,1076899701,1076901767,1077937089,1077937350,1077947777,1078985430,1078989672,1078991544,1078993305,1078994143,1078999940,1078999985,1079000325,1080034091,1080046479,1082138706,1082141904,2148541040,2149584223,2149584490,2149589012,2149589866,2149595958,2149596761,2149596910,2150631540,2150632761,2150634845,2151678886,2151688622,2151689364,2151693266,2152727608,2152728126,2152731349,2152733308,2152734163,2152734813,2152736812,2152740160,2152742482,2153778231,2153778522,2153779606,2153781177,2154838650,2154838880,2155873190,2155873244,2155879509,2155883889,3222274421,3222284245,3223333865,3224372552,3224373729,3224375691,3224375731,3224376952,3224377427,3224377776,3224378323,3224378984,3224379002,3224379162,3224382008,3224383020,3224383894,3224386807,3224387190,3224387221,3225423804,3226481083,3227517333,3227517339,3227520987,3227522179,3227522866,3227523828,3227527963,3229615503,3229618108,3229622574,3229623009,3229629920,4296024824,4298116259,4298116905,4298117694,4298120240,4298120433,4298122237,4298123039,4298124980,4298127009,4298128971,4299169009,4299171615,4300213565,4300214590,4300219620,4300222911,4300224819,4300225033,4301259094,4301262060,4301263598,4301264386,4301268167,4301271487,4301272068,4302308207,4302310194,4302310372,4302314689,4302322200,4302323174,4303363313,4303366232,4303368083,4303368372,4303370028,5369765185,5371859199,5371867871,5372916516,5373952079,5373955649,5373955780,5373964262,5375002961,5375003083,5375008057,5376060336,5377098324,5377109639,6445598062,6445600007,6445601247,6445612856,6446652436,6446653976,6447707790,6448745267,6448749524,6449792896,6449793393,6449806538,6450853737,7519343022,7521438747,7521439798,7521450138,7522484226,7522487096,7523540791,7524582396,7524589367,8593082854,8593094706,8595180015,8595180571,8596234262,8596238021,8596240434,8597277158,8597288294,8597289010,8597289683,8598323851,8598325734,8598331048,8598335580,8598336870,9664740811,9666826144,9668921359,9668924617,9668928036,9668928261,9669981207,9671025307,9671029783,9672066299,9672071548,9672073764,9672073841,9672074669,9672078359,9672079901,10738479048,10738480990,10742661929,10742675150,10743723726,10745813651,10745813985,10745817362,11816405054,11816408372,11816413528,11819556968,12890156417,12893299775,12893300260,12893300936,13963899994,13964951350,13967035224,13967044850,15037637394,15038682578,15040777848,15040782004,16111381887,16113469127,16114520133,16114522418,16114524753,16114526515,17185115688,17186171957,17188260164,17188261662,17188263405,18260961787,18261999727,18262001150,18262003759,18262003869,18262014183,19332605368,19334696400,19334703477,19335749031,19335755026,20408444717,20409486939,20409490718,20409494738,20409495523,20409497373,21482183369,21483227245,21483229233,21483231945,21483238399,21483239652,22553835645,22555923793,22556976259,22556979538,22556979769,22556983271,23629674602,23630721206,23630722603,23630723178,24703410580,24704450716,24704459330,24704461660,24704463622,24704464309,24704465079,24704465176,24704465578,24704466936,25777145481,25778195102,25778197762,25778198383,25778200687,25778203021,25778203226,25778204581,25778204634,25778205694,25778205925,26851934544,26851934639,26851934705,26851935141,26851935820,26851935885,26851936219,26851936367,26851936676,26851936950,26851938015,26851941181,26851942191,26851942816,26851944860,26851945243,26851947103,26851947264,26851947418,26851949366,26851950128],"groups":{"stable10":[25778194057,24704464910,22556972026,25778197091,15037641981,17185115688,6447704411,5247117,23630719108,20409493293],"mid10":[20409490168,21483239652,17188263405,16114517011,19335747198,22556979769,18262003869,12893300260,20409495523,26851935141],"unstable10":[23630721206,18261999727,20409494738,15038682578,20409490718,7522487096,23630722603,2155873190,3229629920,4301264386],"top10":[25778194057,24704464910,22556972026,25778197091,15037641981,17185115688,6447704411,5247117,23630719108,20409493293]}},"twohop-0003":{"singles":[1049054,1049663,1050983,1053532,1053945,1054624,1054732,1055920,1057116,1057602,1060503,1060762,1060888,1061177,1063141,1064763,2101477,3154445,4194442,4194727,4196679,4198130,4198619,4200521,4200600,4201708,4202793,4203300,4204164,4204408,4204591,4205525,4205557,4206815,4208073,5243125,5243546,5248305,5248511,5249649,5250120,5250182,5251605,5254385,5254715,5258228,6300835,7343852,8390935,8392382,8396280,8400923,8402106,8404031,9440320,9441561,9443045,9443942,9444205,10486459,10486560,10489350,10492315,10495358,10495806,10500723,10500875,10502050,11537459,11539551,11540589,11544083,11546835,11548252,13632480,13645475,13646329,14682062,14696008,1074793535,1074798797,1074799562,1074803969,1075854630,1077945425,1077947631,1078985430,1078987283,1078999777,1079000029,1083193482,1083194507,1084228765,1084230172,1084231746,1084234746,1084236421,1084240120,1084240332,1084240475,1085278782,1085280893,1085281784,1085283617,1085284836,1085284962,1085290009,1085291355,1088436340,2149590321,2151687914,2153785399,2155877940,2155879332,2157976484,2159018668,2159019348,2159019900,2159020516,2159022163,2159023139,2159024030,2159024701,2159025263,2159025940,2159026383,2159026674,2159029532,2159029551,2159030007,2159030210,2159030273,2159031386,2159031846,2159032070,2162173031,3222274421,3222286475,3223323945,3223326534,3223329760,3223335467,3223338656,3224385701,3226474692,3226481427,3226483308,3226483900,3227520416,3227524562,3227532466,3230663369,3230667649,3230667840,3230669877,3230670211,3230671061,3230678203,3232760288,3232760755,3232762771,3232763013,3232765096,3232765859,3232766362,3232766662,3232767533,3232767901,3232768210,3232770548,3232771218,3232771291,3232771349,3232772215,3232772515,3232772790,3232773305,3232774273,3232774455,3232774459,3232774499,3232774549,3232774812,3232774824,3232774980,3232774994,3232775780,3232776089,3235916365,3235917035,3235918053,3235921636,4296017080,4296030729,4297065150,4297065290,4297065656,4297070177,4297070476,4298118315,4300210525,4300215984,4300221923,4300224263,4300225033,4301259101,4303367127,4303369279,4304404699,4304410567,4304411266,4305462638,4305467913,4306501760,4306502250,4306503322,4306504267,4306504551,4306510673,4306511207,4306514370,4306514651,4306516216,4306517690,4308599284,4309647709,4309648064,4309662232,4309662740,5373953145,5378151080,5378153171,5378156812,5378162589,5380244095,5380247407,5380248120,5380250161,5380253964,5380259274,5380259481,5380259592,5381293527,5383392415,5383393960,5383403101,6444549182,6444552288,6444560719,6444562118,6447696091,6447699539,6447705204,6447706744,6447708873,6451899388,6451902429,6453989054,6453989130,6453990360,6453990569,6453990890,6453991641,6453992354,6453993689,6453994210,6453995104,6457133425,6457134086,6457138081,7517247085,7521437179,7521441128,7521447573,7525641112,7525643271,7526693559,7527728006,7527729912,7527736182,7527737442,7527738396,7527738802,7527739332,7530873096,7530875995,7530876168,7530879482,7530880907,7530886268,7530886811,7530886857,7530887087,8592039418,8595188612,8595190901,8601471534,8601477270,8601481181,8601481280,8604614806,8604618900,8604619246,8604625796,8604627521,8604629016,9664727754,9668924971,9673113855,9675210937,9678357691,9678360893,9678363554,9678364063,9678364257,9678364449,9678365852,9678368258,9678369927,9678371570,9678371878,9678372612,10742661224,10748958866,10752103096,10752103877,10752112883,10752114146,11824799927,11825842195,11825845820,11825855230,12896438935,12899592583,13970181063,13970183668,13973325801,13973333814,15043927922,15043928504,15043933115,15047067267,15047070358,15047079263,15047080094,15047081244,16117669958,16117674374,16120812182,16120823746,17190368501,17191408541,17191414093,18258857419,18264111879,18265150458,18265150569,18268294603,18268300321,18268306019,19342048747,20411586608,20415776143,20415776835,20415782486,20415784820,21486379445,22563263619,22563271174,23637001342,23637009249,23637010584,23637010603,23637011014,24710746090,24710752165,24710756579,24710757108,25784484077,25784484501,25784485579,25784488726,25784489508,25784489728,25784489922,25784491138,25784494208,25784495912,25784496668,25784499249,25784499534,26858227340,26858228240,26858228640,26858232059,26858235331,26858235909,26858236155,26858240006,26858240316],"groups":{"stable10":[5380244064,20415788086,19342046976,3226469750,19342045188,17194554262,4300225556,7527737442,5373957820,26858241281],"mid10":[7521447573,3226468617,6457134086,16120812182,4300225033,4309662740,7521450410,13970181734,26858240316,3226474692],"unstable10":[15047067267,8604625796,1078987283,5383393960,3232774459,18258857419,4305462638,6453990569,13973333814,7530886268],"top10":[5380244064,20415788086,19342046976,3226469750,19342045188,17194554262,4300225556,7527737442,5373957820,26858241281]}},"add-0071":{"singles":[1048681,1048829,1049289,1049724,1050070,1051502,1052318,1053024,1053399,1054006,1054318,1054692,1054997,1055092,1056087,1056130,1057022,1057065,1058213,1058369,1058622,1059226,1060188,1061181,1061721,1061845,1062018,1062564,1062972,1063073,1063231,1063329,1063493,1064080,1064170,1064607,2104112,2106724,2106925,2110641,4200610,4203387,5244184,6292563,6293900,6293903,6294881,6295352,6295952,6297803,6300555,6300932,6303291,6304060,6304147,6304446,6306078,6306551,7341700,7345514,8396698,9437767,9437946,9441222,9441380,9442481,9445304,9446632,9447203,9447563,9451754,9453168,1074791126,1074792850,1074793007,1074796424,1074796564,1074797051,1074797500,1074798080,1074799893,1074802515,1074803174,1074803765,1074804646,1074804677,1074804741,1074805069,1074805596,1074805996,1074806739,1075840226,1075840710,1075843767,1075847094,1075851098,1076887798,1076901695,1077947179,1078992026,1078995755,1078998981,1080033825,1080034927,1080039296,1080047066,1080047417,1080049539,1081083321,1081094212,1081094401,1082130678,1082138256,1082141019,1083180473,1083180715,1083190059,1083191792,2148532451,2148532631,2148534929,2148536112,2148536627,2148538228,2148538665,2148541365,2148542675,2148546927,2148548368,2148548399,2149582629,2149583048,2149587744,2149591176,2149594825,2150645650,2151681583,2152728774,2152730159,2152733445,2152733584,2153782530,2153783656,2153784157,2154830681,2154837627,2155874538,2155887905,2156922143,2156923894,2156934592,3223323179,3223323368,3223325061,3223328339,3223329460,3223331179,3223333478,3223334249,3223334532,3223336198,3225422981,3226472586,3227522253,3227526426,3230665817,3230667459,3230668993,4296016391,4296016478,4296018599,4296019976,4296024808,4296025843,4297065146,4297066182,4297067175,4297069557,4297074205,4297074378,4297074670,4297077086,4297077991,4297078529,4298123246,4299167140,4300210605,4300213020,4300221794,4300224254,4300225033,4301259550,4301262341,4301273609,4302307518,4303358507,4303365878,4304407071,4304409073,4304414133,4304414608,4304414913,4304416014,4304416089,4304420237,5369758019,5369760879,5369770833,5370808943,5370811172,5370814506,5375001618,5375010891,5376058253,5377099995,5377100528,5378147346,5378152413,5378156134,6443502114,6443502320,6443507750,6443510397,6443514694,6444555825,6444557961,6444562401,6447702266,6450840820,6450842824,6450847832,6451896570,6451897993,7517244443,7517248100,7518291084,7518291589,7518300749,7522490066,7523535899,7524589766,7524593586,7524594034,7525630077,7525631467,7525632997,7525634353,7525640548,7525642055,8590991574,8592044894,8595189149,8596229986,8596230375,8597277723,8598327584,8599373166,8599374875,8599376103,8599381534,8599383025,8599385453,8599386891,8599387050,9671029968,9673116360,9673116698,9673120261,9673120310,9673127120,10739517682,10741616381,10743712886,10743713533,10745812559,10746866672,10746871797,11812209029,11812224962,11813273050,11816408601,11820602905,11820609163,12893303732,12894340192,12894352218,13962838642,13964948306,13967039228,13968082260,13968082426,13968084493,13968085960,13968091878,13968092865,13968095769,13968096580,15033441052,15041827120,15041827764,15041835148,16111370562,16111385363,16115570703,16115577241,16115578403,17181976513,17189306851,17189315545,17189320805,17189322730,18254668367,18263048570,18263050696,18263056557,18263057081,18263058280,18263062417,18263062698,19329462518,19336791395,19336794044,19336794943,19336797301,19336804187,19336804793,19336804899,19336805422,20410538081,20410539741,20410539843,20410542360,20410544345,20410545410,20410546262,21484276279,21484276758,21484278101,21484278139,21484281794,21484282792,21484283095,21484284593,22558017642,22558022491,22558026689,22558026923,22558027038,22558027334,22558028712,22558030366,23631758684,23631760967,23631762327,23631766128,23631768904,23631769982,23631770800,23631772472,24705499918,24705502541,24705504029,24705504324,24705507585,24705507754,24705508793,24705510319,24705513486,25779241220,25779242637,25779242724,25779242999,25779244735,25779244815,25779246504,25779246628,25779247023,25779249192,25779249726,25779250542,25779250584,25779252485,25779253512,25779254525,25779254745,26852983870,26852984601,26852985704,26852987501,26852989108,26852990099,26852990210,26852991357,26852991520,26852993560,26852995555,26852996708,26852997930,26852998593,26852998704],"groups":{"stable10":[21484280594,19336805422,24705505558,23631772716,15041837791,20410544857,25779251599,21484282134,17189314719,8599382897],"mid10":[17189306851,19336804187,22558027038,16115569987,15041827683,16115578403,8599382709,11820609163,18263054352,23631771947],"unstable10":[26852989108,20410538081,16115577241,23631769982,18263056557,23631768904,12894340192,25779247023,25779242999,22558030366],"top10":[21484280594,19336805422,24705505558,23631772716,15041837791,20410544857,25779251599,21484282134,17189314719,8599382897]}},"antonym-0066":{"singles":[1049311,1050981,1051252,1051376,1054997,1055920,1058755,1063285,2097576,2097690,2098711,2100275,2100287,2100396,2100756,2102894,2104442,2105641,2105948,2106178,2106211,2107687,2109352,2109464,2111578,2113517,3152526,3157928,4194876,4200784,4201863,5243273,5245391,5246516,5246677,5247468,5251017,5252250,5252263,5253772,5255154,5255919,5258145,5258452,5258602,5258979,5259121,6291583,6291827,6292118,6292452,6293116,6293571,6293751,6293757,6296372,6297816,6298615,6298995,6299619,6301567,6302042,6302676,6302725,6303921,6303958,6304495,6304587,6305281,6306911,6307163,6307477,8393496,8393524,8396455,8396553,8397302,8398471,9437756,9439790,9444263,9444982,9448966,1074797945,1074804290,1074804537,1074805512,1075839634,1075840157,1075841738,1075841802,1075853113,1075854209,1075855071,1075855132,1076892328,1076901689,1076902774,1077937843,1077942298,1077944561,1077947265,1078986068,1078987280,1078988149,1078993137,1078993646,1078996861,1078997120,1078998594,1080035856,1080038117,1080038862,1080039715,1080040221,1080041046,1080041057,1080041167,1080042816,1080043390,1080046033,1080047249,1080048434,1081088299,1081089633,1081095645,1081096667,1081097078,1081097562,1082131121,1082133877,1082135579,1082143422,1082144413,1082144824,1083183078,1083185067,1083186553,1083186785,1083187950,1083192486,2148540737,2148543493,2149584183,2149584580,2149591264,2149593838,2149595755,2150629715,2151687674,2151694202,2153775942,2153776747,2153778189,2153779745,2153780313,2153780672,2153780723,2153780835,2153780920,2153781459,2153783478,2153783614,2153787199,2153787393,2153788226,2153789229,2153790823,2154829239,2154834866,2155878927,2155880032,2156921820,3222287783,3223325089,3224371539,3224379005,3224379700,3224381477,3224381926,3224383927,3224387417,3225424296,3225424808,3225430022,3227517297,3227517591,3227517621,3227517765,3227519234,3227519696,3227520758,3227522097,3227523084,3227523411,3227524381,3227524825,3227524927,3227525578,3227526741,3227527430,3227527595,3227528585,3227529894,3227532420,3230666684,4297064543,4298116259,4298117035,4298120240,4298120317,4298126074,4299167239,4299173646,4300210739,4300226389,4301259907,4301260093,4301260552,4301261023,4301261225,4301261763,4301263913,4301263953,4301264270,4301264562,4301268165,4301268957,4301269599,4301270050,4301271290,4301273166,4301273266,4301274530,4301274721,4301275119,4302316105,4303371750,4304405433,4304416659,4304418604,5370817456,5370820257,5371864085,5371866815,5372916516,5375000764,5375001767,5375008220,5375013259,5375014074,5375015181,5376057648,6443504036,6444563658,6444564280,6445598592,6445599415,6445600326,6445604280,6445612856,6448744317,6448745307,6448746708,6448749424,6448753475,6448754549,6448757940,6449793102,6449804644,6450841472,7519349364,7519354592,7520393043,7522484457,7522493553,7522499170,7523538771,7525632270,7525632358,7525645870,8594136744,8596236859,8598325734,8598331945,8599372427,8599380680,9672075845,9673121178,9673128269,9673129836,10738477749,10743711134,10743711267,10743713964,10743717256,10743719540,10743723052,10745815974,10746855652,10746858928,10746859118,10746862227,10746862561,10746865714,11817453058,11817461749,11817466666,11820597504,12893300936,12894343604,13967043279,13968084447,13968086737,13968087262,13968094194,15038691183,15041828781,15041829710,15041836474,16115568269,16115573329,16115574395,16115574946,16115575091,16115577978,16115580874,17186166918,17186173778,17186176396,17189307410,17189307603,18255718726,18263050600,18263055238,18263058609,19336791382,19336793916,19336794233,19336796513,19336803602,20410532326,20410535469,20410536791,20410539552,21484278300,21484281516,22558015837,22558017172,22558026202,23631764353,23631766946,23631769054,23631772747,24705501690,24705502330,24705503083,24705503451,24705504270,24705504757,24705507585,24705508837,24705510795,24705512280,24705512484,24705513176,24705514851,24705514857,24705515428,24705515433,24705515491,25779241006,25779241436,25779241443,25779242714,25779243678,25779243983,25779245451,25779246338,25779246446,25779247703,25779248937,25779253925,26852983120,26852983570,26852984857,26852985526,26852986642,26852986926,26852986974,26852987347,26852987673,26852988554,26852988757,26852989727,26852992263,26852993600,26852994412,26852995407,26852995872],"groups":{"stable10":[3227531433,4301272477,2101228,1080048502,23631767878,16112425208,1080041057,1080036725,6303924,20410537642],"mid10":[7522492585,15041830465,16115577978,9669983548,12891207056,5375013776,2153775900,8596236859,16115573329,6448749424],"unstable10":[16115580874,7522484457,19336794233,1083185067,7520393043,1078998594,8599380680,19336803602,2153781459,19336796513],"top10":[3227531433,4301272477,2101228,1080048502,23631767878,16112425208,1080041057,1080036725,6303924,20410537642]}},"twohop-0154":{"singles":[1049013,1050691,1051223,1052037,1052658,1053288,1053399,1053873,1055952,1056041,1056584,1058369,1060153,1060804,1061181,1061274,1061490,1063114,1063301,1064746,1064763,2100010,2101977,2106891,2107401,2108987,2110156,3154445,3154679,4194442,4197574,4198461,4198619,4199130,4200665,4200691,4201139,4203330,4203624,4204493,4205440,4206815,4207450,4210513,5242987,5243125,5244167,5244846,5245137,5249941,5250120,5251477,5251605,5252551,5253126,5255080,5257635,5259010,7343852,7353128,7354996,8390935,8393198,8395289,8395523,8396930,8400808,8401336,8402106,9437915,9446210,9450010,10486115,10487656,10488533,10489070,10490631,10491057,10491129,10491876,10493163,10493923,10494454,10495240,10497606,10498072,10500244,10500798,10501264,12583904,12587143,12590523,12591938,13634082,13647432,1074793420,1074793480,1074793535,1074794599,1074798132,1074799562,1074802515,1075839937,1076896216,1076899831,1077946959,1077949484,1077952328,1078987283,1078995992,1078997405,1083179219,1084229908,1084230101,1084231195,1084233556,1084235650,1084236400,1084237332,1084239820,1084242333,1084242806,1084243505,1087374633,1087385859,2148540737,2148547832,2149590321,2149595296,2150639485,2152729333,2152734615,2152737012,2152738277,2152742539,2152742910,2155873993,2155877940,2155887779,2157977378,2160080303,3222274421,3223323945,3223326534,3223328879,3223329460,3223329760,3223333095,3223334871,3223335364,3226468617,3226474692,3226476869,3226482468,3226483890,3227517193,3227526487,3227527824,3230663011,3230663224,3230663369,3230664296,3230668822,3230669877,3230673673,3230675857,3231714338,3231714437,3234862760,3234868459,3234868946,4296024824,4296025629,4297065094,4297069959,4297070177,4297075092,4297077061,4297078385,4300214187,4300215464,4300223698,4300224263,4303360226,4303369419,4303369474,4304410567,4304416543,4305455919,4305457423,4305458344,4305459050,4305459461,4305461389,4305465714,4305468052,4308599765,4308602791,4308605732,4308607461,4308609703,4308613656,4308614164,5370806449,5370810514,5370817099,5370820574,5372904569,5373953145,5373957820,5373961123,5378149184,5378151880,5379194970,5379195845,5379197854,5379198515,5379199945,5379199995,5379205388,5379207583,5379209540,5382341753,5382342232,5382344858,5382345384,5382346428,5382354525,6444552288,6444561116,6444562118,6445601547,6447694442,6447695541,6447696902,6447699264,6447705298,6447708329,6450847327,6451888650,6451891752,6451894781,6451899388,6452940421,6452942252,6452942659,6452945924,6452952765,6456083050,6456096413,6456097481,7517241806,7518299902,7521438747,7521441128,7521441790,7521442298,7525631890,7525634239,7525636836,7526682430,7526690217,7529825301,7529828422,7529830906,7529832331,7529834518,7529836060,7529838235,7529838681,8592039418,8595185337,8595191045,8599380598,8599386136,8600423488,8600432704,8601475390,8602523966,8603567161,8603573811,8603573945,8603579620,8603580440,8603581120,8603581287,9665782694,9668924971,9668934386,9673113855,9674162504,9674164995,9674174470,9677308017,9677309115,9677309615,9677310523,9677311680,9677313614,9677314575,9677315873,9677317276,9677318335,9677322509,9677322994,10738479048,10742668519,10742672260,10747904692,10747904967,10747909878,10747912588,10747912773,10751050697,10751054571,10751057004,10751057127,10751058501,10751058705,10751059832,11812219826,11813264613,11821660421,11821660969,11824795380,11824799318,12898546215,13963901047,13969135092,13972277225,13972282258,13972283541,13972289682,15046018691,15046021920,15046028933,15046031518,16111383983,16116616998,16119763606,16119765267,17185126148,17192457110,17193505686,17193510874,18258868413,18267243022,18267243247,18267246027,18267248317,18267251745,18267253243,18267253783,19340985188,19340987803,19340988044,19340995980,19340999329,19340999377,19340999458,20411586370,20411589714,20414726515,20414728259,20414734938,20414735359,21488471293,21488471602,21488471650,21488483089,22562220059,22562220463,22562223275,23635956289,23635956367,23635956893,23635957854,23635962745,24709697514,24709698413,24709700852,24709701419,24709707047,25780293308,25783438082,25783439036,25783439136,25783443927,25783448805,25783450009,25783450958,26857178764,26857179827,26857180252,26857181805,26857187333,26857189872,26857191424,26857191430,26857192798],"groups":{"stable10":[26857185994,20414739510,19340998400,23635963900,3226469750,17193505686,25783448541,26857189109,25783439036,4300225556],"mid10":[18267253243,23635961481,25783439300,9668924971,3226468617,16119763606,5382345384,16119767701,19340988044,18267255031],"unstable10":[3234862760,5382346428,15046021920,3234868459,22562223275,9677322994,9677309615,10742672260,15046018691,8603573811],"top10":[26857185994,20414739510,19340998400,23635963900,3226469750,17193505686,25783448541,26857189109,25783439036,4300225556]}},"add-0085":{"singles":[1048681,1048829,1049572,1049929,1050377,1050423,1050479,1051162,1051502,1051886,1052059,1052318,1054709,1054936,1055342,1056130,1056674,1057270,1057802,1058174,1058198,1058213,1058628,1058716,1061181,1061332,1062018,1062928,1063176,1063329,1064074,1064172,1064210,1064607,2097630,2104112,2104950,2106891,2106925,2110110,2111062,2113352,3149578,4203387,4207886,5242921,5257541,6293042,6293903,6294836,6295501,6295995,6296236,6296328,6297803,6304772,6306078,6306741,6307397,6307558,7356144,8402958,9437946,9442481,9444698,9446406,9448792,9449019,9449587,9451380,9453168,1074790531,1074792261,1074793007,1074794543,1074795191,1074796424,1074796564,1074797051,1074797500,1074798080,1074798248,1074798797,1074803174,1074803496,1074803765,1074804646,1074804677,1074805069,1074805614,1074805996,1075842968,1075843767,1075847094,1075851098,1076887798,1076888760,1077947179,1078992026,1078995755,1078997478,1078998981,1080033825,1080034914,1080034927,1080038071,1080039296,1080039681,1080047066,1083180473,1083183799,1083183937,1083184912,1083188625,1083188778,1083191493,1083192720,1083193145,1083194866,2148536112,2148538228,2148539439,2148539650,2148542675,2148548368,2148548399,2149583048,2149593144,2149594337,2149594825,2150638672,2151681583,2152730159,2152732968,2152733445,2152740475,2153778888,2153781812,2153783656,2153784157,2155882332,2155887092,2156923846,3222278595,3223323179,3223324597,3223325061,3223329097,3223329460,3223331179,3223333478,3223334249,3223334532,3223336198,3225431401,3226468381,3226472586,3226479093,3226479862,3227522253,3227526426,3228579990,3229623281,3230668993,3230669190,4296016478,4296019976,4296021022,4296022709,4296023524,4296024808,4296025843,4296030729,4297065094,4297066182,4297067175,4297069557,4297071630,4297071814,4297077991,4297078529,4298123246,4298126567,4299164327,4299167140,4300210605,4300212913,4300213020,4300219603,4300221794,4301273609,4301273894,4302321906,4303358016,4304414133,4304416089,4304417930,4304420237,5369760879,5369761688,5369770833,5370808539,5370808943,5370809541,5370811172,5370814506,5375002843,5376051419,5376059856,5377098185,5377099069,5377100528,5377106685,5378155285,5378156134,5378160480,6443501787,6443502114,6443504036,6443507750,6443514570,6444561706,6444562401,6447696091,6447702266,6450840867,6450841460,6450841819,6450844524,6450851478,6450852185,6451891613,6451896251,6451897993,6451898739,7517247085,7518291084,7518291589,7522490066,7523540995,7524586185,7524588070,7524596853,7525630345,7525631467,7525633051,7525638395,8590987991,8590991574,8592044894,8595189149,8596229986,8597277723,8599382709,8599383025,8599387050,9667884240,9672071339,9673116698,9673120310,9673121567,10738473620,10739517682,10743712886,10743713533,10745809738,10745814512,10746855452,10746858614,10746859735,10746865152,10746866672,10746867038,10746871797,11812209029,11812217823,11812219573,11816408601,11819554329,11820604107,12894340192,12894352957,13959698236,13967039228,13968082260,13968082426,13968084493,13968084506,13968085960,13968087804,13968089256,13968091878,13968096580,15041827713,15041831095,15041832861,15041835148,15041835216,16110325786,16114516302,16115567210,16115569879,16115569987,16115576493,16115576866,16115577106,16115577241,16115578403,16115579184,17189306851,17189315545,17189320115,18254668367,18263048570,18263057795,18263060644,18263061986,18263062698,18263064303,19329462518,19336791395,19336794044,19336798232,19336799568,19336804187,19336804899,20410535505,20410538081,20410538811,20410539118,20410542131,20410545148,20410545410,20410545458,21484273968,21484275105,21484277904,21484278080,21484281329,21484283095,21484286357,21484286837,22558017912,22558018143,22558018196,22558024528,22558026923,22558027038,22558028610,23624420783,23631758302,23631760815,23631761089,23631768542,23631769982,23631772716,24705500683,24705502416,24705502714,24705504052,24705507754,24705508103,24705508793,24705510321,24705513486,24705515263,25778197334,25779241220,25779242471,25779242637,25779242724,25779243227,25779243354,25779244735,25779245310,25779245655,25779246469,25779246628,25779247147,25779247700,25779248727,25779250909,25779251021,25779254501,25779254525,25779255650,26852983870,26852984601,26852985354,26852985704,26852985893,26852987501,26852987693,26852988462,26852989597,26852991971,26852994928,26852995555,26852995798,26852997370],"groups":{"stable10":[21484280594,19336805422,24705505558,23631772716,18263064001,15041837791,25779251599,26852991304,4304411517,2156923846],"mid10":[17189306851,22558026923,13962838642,19336804187,20410538081,20410538811,18263064303,22558027038,16115576866,22558022491],"unstable10":[23631769982,19336799568,7524586185,17189315545,24705510321,9673120310,4304416089,22558018196,7525630345,12894340192],"top10":[21484280594,19336805422,24705505558,23631772716,18263064001,15041837791,25779251599,26852991304,4304411517,2156923846]}},"antonym-0079":{"singles":[1050479,1052397,1053505,1054475,1055536,1055920,1056584,1060692,1060776,1061580,1063138,2097185,2097545,2098371,2098412,2098999,2099429,2100613,2100880,2101188,2101396,2102894,2103630,2104567,2105973,2106178,2106750,2106925,2109726,2110380,2111107,2111140,2111172,2111436,2111635,2112117,2112267,2112678,2112803,2112973,2113322,2113335,3147619,3148342,3152688,3157595,3157844,3157928,4195300,4197427,4198752,4199519,4202467,4202793,4203077,4204619,4205551,4208259,4209393,4209830,4210487,5246003,5246932,5247178,5251906,6306111,7344111,7344498,7345961,7349425,7352439,7353209,7354182,7355418,8394098,8395489,8400475,8401431,8403170,1074791361,1074791812,1074792224,1075840287,1075840728,1075843647,1075846063,1075847249,1075847585,1075848355,1075853113,1075853222,1076888513,1076888758,1076888815,1076889034,1076889358,1076890190,1076890734,1076891068,1076892223,1076892234,1076893093,1076893529,1076894206,1076894491,1076895010,1076895825,1076895826,1076896587,1076897302,1076897520,1076898657,1076898819,1076898937,1076899174,1076900328,1076900983,1076901176,1076901529,1076901936,1077943193,1077948674,1078987270,1078995880,1082131638,1082132080,1082132362,1082133162,1082133719,1082134152,1082135278,1082136409,1082136648,1082137086,1082137159,1082138464,1082138706,1082140400,1082141180,1082141191,1082143863,1082146398,1082146447,1082146547,2148539776,2148543020,2148544836,2148545761,2148547567,2149580886,2149585044,2149585798,2149586224,2149587338,2149588895,2149592690,2149593571,2149594479,2149594489,2149594927,2149596481,2150634935,2150640168,2150641790,2150642086,2150642769,2150643932,2150645382,2152732268,2152734474,2152736173,2152739884,2152741749,2153776854,2155872537,3222274421,3222277253,3222278657,3222279479,3222282375,3222290178,3223323249,3223326703,3223329389,3223336637,3223338901,3224372511,3224378724,3224382979,3224383488,3224383584,3224385033,3224385094,3224385121,3224386952,3225423884,3225426805,3226470839,3226474179,3226479177,3229614186,3229617311,3229627594,3229628367,4296016311,4296017020,4296022265,4296030959,4297064529,4297064541,4297066159,4297066284,4297072048,4297073479,4297074842,4297078951,4298116104,4298116310,4298117710,4298117870,4298119705,4298120329,4298120837,4298122990,4298127881,4299171615,4300217585,4300220191,4300223938,4301264932,4303366600,5369766842,5370810236,5370812473,5370813064,5370813730,5370814519,5370819812,5371856314,5371857115,5371860276,5371861307,5371861733,5371863379,5371868219,5371871084,5373952243,5373952982,5375005351,5377102941,5377104167,6444558076,6444560479,6445599723,6445604409,6448753874,6449792923,6449796203,6450844411,6450845252,7517247085,7518293019,7518295070,7518298281,7518306194,7519341595,7519351079,7519354300,7521438201,7521440346,7521441619,7521442824,7521448340,7522490195,7523540119,7524583929,7524584475,7524593883,8590991574,8592031764,8592036889,8592044659,8593081447,8593085021,8593092330,8593095468,8594142566,8594144434,8596228036,8596239718,8597277158,8597283528,8598332104,9664733762,9665786764,9666824981,9666826178,9666829246,9671020084,9671024117,9671024229,9672066888,9672071796,10738480990,10739525705,10745813651,11813264864,11813272325,11814318495,12885954148,12888054352,12888054862,12892251866,13960745278,13960753498,13965991459,13967032633,13967040035,13967045479,15034495769,15040776896,15040782347,15040789914,16108236360,16108237560,16114517794,16114528733,17181971340,17188260164,17188260805,17188261662,17188270200,18255708619,18255715800,18255719873,18255723700,18260953849,18260965281,18261999641,18262002334,18262004319,18262004718,18262011947,18262015998,19329462888,19335742561,19335743271,19335747937,19335749767,19335749925,19335755015,20403202193,20403207425,20408436701,20409483292,20409490040,20409493283,21483230421,22556968040,22556968494,23628623517,23629672093,23630712495,23630714211,23630719239,23630719931,23630722518,24704455240,24704457320,24704458841,24704461127,24704462557,24704463596,24704465313,25777146202,25778195535,25778197091,25778198079,25778199242,25778200454,25778201667,25778204602,25778205532,25778205925,25778205941,25778206933,25778207024,25778207662,26851938195,26851938659,26851939086,26851942240,26851942951,26851944571,26851946075,26851947402,26851947540,26851948114,26851949577,26851950128],"groups":{"stable10":[24704458841,24704455681,25778194778,24704452887,20409485277,1075840211,25778205941,26851948114,2111807,2111107],"mid10":[19335747594,18262001993,17188273967,16114524753,18262002992,23630714211,19335743271,1082137159,13967045479,18262015998],"unstable10":[18262002334,15040789914,1082141180,23630722518,24704462557,13960745278,10745813651,4300217585,8592044659,20409490040],"top10":[24704458841,24704455681,25778194778,24704452887,20409485277,1075840211,25778205941,26851948114,2111807,2111107]}},"twohop-0030":{"singles":[1049013,1050423,1050765,1051300,1053399,1053945,1054624,1056268,1057065,1057116,1058714,1058921,1060503,1060888,1061177,1061186,1061578,1061721,2097420,2106724,2108087,2110156,3154445,4194727,4194958,4194963,4196419,4197857,4198484,4198560,4198619,4202793,4204591,4205525,4205575,4207302,4207370,5242987,5243546,5247384,5248305,5250182,5251605,5251902,5252551,5253126,5254385,5256746,5259010,6305756,7354996,8389975,8390455,8391130,8395289,8396280,8397287,8397634,8400208,8401150,8403755,9437226,9450314,10488403,10491451,10493605,10494169,10497329,10499676,10500351,11534689,11535697,11536922,11542745,11543358,11543362,11544907,11550325,12585280,12585712,12586222,12588127,12588904,12591506,12591938,12592309,12592510,13631559,13633230,13636782,13638227,13640514,13640539,13641764,13644201,13645741,13647806,13647841,16781955,16789963,1074793535,1074793553,1074799562,1074806379,1075840710,1076897481,1077945411,1077946959,1077947631,1077950098,1078985430,1078989623,1078994981,1078995992,1082145357,1085277419,1085279622,1085280394,1085283089,1085284034,1085284758,1085292311,1086331504,1086338596,1086340637,1086341064,1087378681,1087384579,1087386992,1087387896,1087388397,1087388615,1090530890,2148540737,2148547832,2149594501,2150639929,2151687164,2151687914,2151688286,2152731011,2152731166,2152735803,2152738386,2153785399,2155877940,2155879332,2157974070,2159021881,2159024271,2159024754,2159028393,2159028486,2159030375,2160072969,2160080705,2161116530,2161119096,2161120889,2161122109,2161123455,2161124154,2161124481,2161124593,2161125576,2161126025,2161126627,2161126770,2161128470,2161128538,2164276284,3223327517,3223328622,3223333095,3223334871,3223335467,3226468585,3226468617,3226475986,3226476869,3226483308,3227517193,3227527824,3230663011,3230667840,3230672941,3232761849,3232763013,3232765322,3232765455,3232765859,3232767078,3232767127,3232768102,3232768977,3232772149,3232772246,3232772718,3232773918,3232776106,3234861393,3234865854,3234867729,3234868764,3234870431,3238008646,3238014187,3238018743,3238018788,4296017080,4296030729,4297065094,4297065290,4297066346,4297069959,4297070177,4297074205,4297074984,4297075092,4297076654,4300212443,4300215464,4300215984,4300216962,4300223698,4300225033,4303367127,4303369474,4304410385,4304414651,4304416543,4306503312,4306506857,4306516558,4306517771,4308598924,4308602778,4308603151,4308604541,4311751296,4311752876,5369759383,5370806449,5370817099,5370820574,5373966198,5378151880,5378160033,5378162589,5380250804,5380254170,5380256781,5382347098,5382350227,5382351322,5384453435,5385487960,5385491112,6443504036,6444555825,6444562118,6447696091,6447699539,6450849228,6451893229,6451894781,6451899388,6453991160,6453992972,6453993200,6453998520,6455039736,6456093412,6456093820,6459228322,6459235233,6459243209,7518299902,7521437179,7521445279,7525639065,7525643271,7527739655,7529835382,7532970907,7532980246,7532980713,7532981320,7532981788,8590987991,8595185337,8595188612,8601470137,8601472878,8601485014,8601485060,8603578274,8605677592,8606722948,8606725237,8606726848,9673113855,9675225623,9680454843,9680457408,9680459064,9680460706,9680464100,9680468722,9680469030,10738480990,10742672260,10746858006,10754196048,10754196322,10754200146,10754202732,10754204454,10754206870,10754208644,10754210035,11813272325,11816410710,11826897079,11827941108,11827952057,11827952382,12890146122,12901680458,13972280820,15043935530,15049165406,15049173489,15049174661,15049176415,15049178396,16116613520,16122906311,16122908564,16122909334,16122909831,16122916537,16122920898,17191417978,17195602838,17196648054,17196651414,17196655555,17196660379,18267253618,18267253895,18270389044,18270395991,19344130916,19344133531,19344137266,19344142340,19344145186,20417873295,20417877059,20417879638,20417880666,20417881972,20417883744,21486371419,21486380213,21486381165,21486386031,21491615732,21491617021,21491626222,22565368141,23639098494,23639100678,23639102621,23639106401,23639106902,24712840697,24712841377,24712842437,24712842899,24712852775,24712855367,25786581653,25786582565,25786589612,25786590404,26860324492,26860327456,26860327533,26860327647,26860330216,26860331410,26860331971,26860333059,26860335321,26860335618,26860337158,26860337937,26860338526],"groups":{"stable10":[20417885238,19344144128,17196651414,3226469750,25786586373,4300225556,5373957820,25786594269,4306510058,25786581402],"mid10":[3226468617,3227517193,7532976634,4300225033,19344133772,18270403171,9668924971,3226474692,16122909334,4311752876],"unstable10":[26860327456,6447699539,15043935530,7532980246,7532981788,11827952057,15049173489,10754208644,12901680458,3238018788],"top10":[20417885238,19344144128,17196651414,3226469750,25786586373,4300225556,5373957820,25786594269,4306510058,25786581402]}},"add-0154":{"singles":[1049054,1049564,1049572,1049724,1049929,1050981,1052059,1052318,1053532,1053567,1053791,1053895,1054997,1056130,1057022,1057635,1057741,1057802,1058622,1058628,1058893,1059558,1060188,1060286,1061181,1062018,1062928,1063002,1063231,1063493,1063708,1063893,1064031,1064080,1064170,1064210,1064526,1064737,1064746,1064800,2104112,2106925,2110641,2111062,3148812,4197580,4201497,4203387,4204056,4205292,5243730,5250073,6293903,6294086,6295352,6295398,6296128,6300840,6302515,6302970,6303291,6304446,6305156,6306594,6306741,6307397,6307558,6307689,7343089,7347225,8392988,8394380,8404720,9438365,9442481,9449019,9449691,9449875,9452469,1074791126,1074791361,1074793007,1074793495,1074793535,1074794399,1074797051,1074797500,1074799893,1074801097,1074801451,1074803174,1074803429,1074803496,1074803765,1074804677,1074805596,1074806739,1075839937,1075840226,1075842968,1075843831,1075845105,1075847094,1076901695,1077936362,1077947179,1077948122,1077950405,1078993372,1078997708,1080033825,1080034914,1080035957,1080039492,1080040295,1081091626,1081097368,1082130678,1083183937,1083184912,1083190044,1083191493,1083191792,1083192090,1083192720,2148532451,2148534929,2148535855,2148536112,2148536627,2148539214,2148544002,2148546927,2148547094,2148548399,2149582629,2149593144,2150645650,2151680565,2151685781,2152729206,2152738059,2153780815,2153783316,2153790035,2155878023,2155883787,2155887824,2155888208,2156922143,2156934592,3223323179,3223325061,3223329460,3223334532,3223336198,3224382825,3225423187,3225425250,3225429273,3226482838,3227517294,3227526426,3228568709,3228574269,3229615243,3229618662,3229620503,3229623389,3229629128,3230663528,3230667459,4296016391,4296021022,4296022709,4296023524,4296025843,4296029415,4297065290,4297067175,4297069557,4297078529,4298115751,4298123246,4299164327,4299176457,4300210605,4300212288,4300214150,4300215209,4300217037,4300222814,4301263785,4301270739,4301271390,4301272765,4301273894,4303360937,4303362094,4303363036,4303363775,4303369063,4303370482,4304409073,4304411517,4304414913,4304417036,4304418285,5369760879,5369761688,5369770833,5370808539,5370808943,5370809541,5370811172,5370814704,5373954267,5373964930,5373965316,5377103106,5377105920,5377108432,5377112963,5378152413,5378156083,5378156134,5378161539,6443503394,6443510397,6443514570,6447696091,6447697096,6448742720,6448750523,6448752265,6450848227,6450850074,6450855787,6451892649,6451896570,6451897150,6451898739,6451900833,7518291589,7524581443,7524586958,7525629998,7525633051,7525633333,7525634353,7525635885,8590987991,8596229147,8596230375,8596241512,8597277723,8598325273,8598326485,8598333043,8599373166,8599373366,8599374243,8599384968,8599385188,9664733762,9667884240,9672077506,9672078544,9673116360,9673116698,9673119657,9673121567,10738480990,10746855436,10746857879,10746859261,10746859735,10746867154,10746871797,11812217823,11813273050,11817457177,11819554329,11820602905,12893303732,12894340192,13962845662,13965991390,13967039408,13968081833,13968082260,13968082308,13968091878,13968094872,15033441052,15040787586,15041826424,15041827683,15041832861,15041834015,15041835148,15041837791,16111385363,16115565183,16115567210,16115573014,17181976513,17184069390,17189308973,17189312055,17189312758,17189314769,17189320331,18257809274,18263055959,18263064001,18263064205,19336791142,19336793494,19336794943,19336799426,19336802106,20409495547,20409498789,20410534620,20410534637,20410539757,21483227621,21483231103,21483239648,21484273968,21484276444,21484278694,21484280877,21484281329,21484283922,21484284737,21484288330,21484289635,21484289688,22558017642,22558018143,22558018391,22558025900,22558026689,22558029456,23631758349,23631762327,23631762965,23631763392,23631768974,23631770800,23631773121,24705499155,24705499193,24705499764,24705499918,24705502367,24705502416,24705504052,24705504324,24705505367,24705505442,24705505616,24705507736,24705507754,24705510319,24705512342,24705513005,24705513157,25778197334,25779242637,25779246420,25779247023,25779247700,25779248593,25779248727,25779249726,25779250542,25779252379,25779253394,25779254266,25779255109,25779255966,26852985143,26852985354,26852985813,26852985893,26852987478,26852987501,26852987772,26852989597,26852991812,26852991833,26852992200,26852992227,26852992305,26852992866,26852993109,26852993560],"groups":{"stable10":[21484280594,24705507356,20410538811,26852989108,22558017449,26852992575,16115567210,19336802106,19336805422,23631772716],"mid10":[17189314769,15041827683,15041836661,8598333043,24705499764,17189314719,25779256280,6450852257,23631758349,13962845662],"unstable10":[16115565183,3227526426,10746857879,10746855436,26852987772,22558025900,13968081833,1083191493,10746871797,24705502416],"top10":[21484280594,24705507356,20410538811,26852989108,22558017449,26852992575,16115567210,19336802106,19336805422,23631772716]}},"antonym-0071":{"singles":[1050462,1056310,1056751,1056999,1057537,1057778,1058755,1060739,1060776,1061146,1061274,1062915,1064127,2097507,2097840,2098533,2100396,2101228,2102446,2102510,2104932,2105343,2105363,2105611,2109079,2109908,2110726,2110963,2111068,2113313,2113376,3146083,3153267,3154375,3157193,3158253,4194955,4194972,4199794,4204043,4206872,4207308,4208866,4209969,5244727,5244999,5245248,5247124,5247720,5247915,5248095,5248340,5248789,5248996,5250283,5250799,5251043,5251289,5251906,5251939,5253052,5253415,5254930,5255262,5255348,5256149,5257004,5258549,5258648,5258893,5259219,6306018,7340220,7346050,7347467,7348242,7348803,7351766,7351867,7353184,8389180,8390979,8391214,8395687,8396167,8397581,1074797945,1074800020,1074802776,1074803181,1075839496,1075839518,1075840733,1075841906,1075842449,1075843046,1075845614,1075845720,1075846508,1075846605,1075847202,1075849270,1075849774,1075849791,1075850258,1075851140,1075854198,1076888964,1076891622,1076897493,1076902774,1077942187,1077943905,1077944561,1077948245,1077948285,1077951350,1077951361,1077951834,1078984746,1078986745,1078987249,1078987280,1078987535,1078988479,1078990150,1078991702,1078992236,1078992249,1078995322,1078995346,1078996414,1078996682,1078996861,1078997138,1078997306,1078998493,1078999137,1078999926,1080041057,1080045961,1081085301,1081087347,1081091982,1081095230,1081097078,1082132487,1082134502,1082136602,1082138209,1082142589,1082143113,1082145654,1082146138,2148543554,2149584580,2149585203,2149587486,2149591212,2149591264,2149592203,2149593307,2149593670,2149593838,2149594540,2149594611,2149595146,2149595958,2149596198,2150629715,2150637140,2151678886,2151682382,2151684880,2152726867,2152728721,2152729077,2152730797,2152733069,2152742458,2153786290,2154831456,2154838880,2155873244,2155876686,2155879184,2155879509,2155881909,2155887186,2155888506,3222286956,3222287783,3223325219,3223334575,3223335168,3224371735,3224372388,3224373729,3224374405,3224376516,3224377530,3224379005,3224379700,3224387190,3225431600,3226472680,3226472738,3226473546,3226481754,3226482830,3226482990,3228575188,3228581604,3229619956,4297068680,4297071857,4298113101,4298113372,4298115818,4298116668,4298117035,4298120240,4298120317,4298122723,4298122781,4298127881,4299164540,4299169508,4300212443,4300212917,4300216049,4300218084,4300219930,4300222195,4300225033,4301268167,4301273081,4302311903,4302322221,4302323174,4303364268,4303367950,5370807254,5371863030,5371864970,5371866815,5371868362,5373956325,5373962664,5373963393,5375008057,5377098310,5377100651,5377105859,5377109639,6444550016,6444550363,6444550839,6445599415,6445600151,6445600326,6446652436,6447694347,6447694987,6447698803,6447707543,6447708009,6447710047,6448744526,6448744768,6448756068,6449792443,6449793393,6450841819,6450853320,7518294446,7519338870,7519346487,7519349364,7519354592,7521438150,7521441561,7523543784,7523547562,7524581750,7524582419,7524587705,7524589819,8590991574,8594130884,8595179955,8595181866,8595187741,8597276612,8597278173,8597287004,8597288954,8597289683,8597290924,8598325734,8598325804,9664728048,9666826144,9666829813,9666829925,9668922693,9668934133,9671020084,9671020448,9671026892,9671029783,9672065302,9672071548,9672072693,9672072805,9672077242,9672079901,10738479048,10738480990,10742662350,10742662558,10742670689,10745821829,11816406488,11819563035,12890147177,12893291795,13965991459,13967035224,13967040035,13967041841,13967045479,15037628687,15037634618,15040776896,16111371045,16111373585,16111374372,16114518806,16114524753,16114530358,17185118920,17188261662,17188264373,17188270200,18262000627,18262003759,19335746283,19335747937,19335754062,20406341936,20409486660,20409486893,20409488215,20409488322,20409491920,21480091817,21483225538,22556974004,23630709162,23630711632,23630715138,23630718437,23630720223,23630724171,24704452820,24704453152,24704455410,24704457748,24704459045,24704461196,24704463967,24704464910,24704465023,24704466786,25778192742,25778193611,25778193917,25778194470,25778195357,25778196249,25778199127,25778199825,25778202426,25778202841,25778204072,25778205925,26851934639,26851935516,26851937956,26851938398,26851938772,26851939097,26851940875,26851941075,26851941404,26851943236,26851946355,26851949194,26851950458],"groups":{"stable10":[4300224505,19335743271,25778196156,24704464910,22556969854,2101228,5245680,23630710190,21483225538,2152737891],"mid10":[15040781889,17188269838,16114530358,23630720272,22556973835,17188260164,19335741842,17188262837,20409491920,12893300442],"unstable10":[13967045479,5375008057,6450853320,4299164540,7519346487,19335747937,1082136602,9672065302,9668922693,5373963393],"top10":[4300224505,19335743271,25778196156,24704464910,22556969854,2101228,5245680,23630710190,21483225538,2152737891]}},"twohop-0127":{"singles":[1048931,1049663,1050110,1051031,1051192,1052658,1052751,1053185,1053288,1054692,1056584,1057065,1057250,1057602,1058213,1063114,1063141,1064746,2101477,2103095,2108987,2112528,2113352,3149119,3155501,4194727,4196151,4196651,4196679,4197742,4197857,4198619,4199130,4199193,4200333,4200521,4201139,4201708,4202793,4202918,4203300,4203330,4204177,4204960,4206128,4207450,4208073,4208526,5243546,5245137,5247259,5247384,5249032,5250182,5251605,5252551,5255559,5256529,5256798,5257763,5258228,5259010,6305756,7353128,7354996,8390955,8391130,8394825,8397503,8399721,8402106,8403163,9437226,9437915,9441561,9443942,10485837,10487949,10488560,10489828,10491876,10494169,10495708,10495909,10500186,10500798,10501264,10501411,10501943,12587559,12591938,12592585,12594389,13631939,13632936,13644492,1074795742,1074799719,1074800491,1074802515,1074803969,1075840710,1075847094,1075851098,1077945411,1077951815,1077952328,1078985683,1078987283,1078989623,1078989962,1078994139,1078994981,1080037146,1080045429,1082137176,1084227769,1084228989,1084231942,1084232953,1084233080,1084234905,1084240546,1084241251,1085277481,1087378681,1087381181,1087382884,1087385459,1087387764,2148533126,2148546799,2148547832,2148548094,2149589840,2149594501,2149595296,2150639485,2152728481,2152729333,2152733473,2152738386,2153785399,2155873993,2155877940,2155879332,2156923122,2157971579,2157979120,2157979178,2157983553,2157985231,2160066781,2161118615,2161127827,2161129053,2161130106,3222286475,3223323054,3223323945,3223326534,3223326972,3223327517,3223331563,3223331769,3223333095,3223333100,3226468617,3226471557,3226483890,3227526487,3227527393,3227532466,3229628089,3230663369,3230668822,3230669877,3230672520,3230673892,3230676971,3230678203,3230679022,3231727418,3233810405,3234858622,3234868459,3234868946,3234873015,4297065045,4297065094,4297065150,4297066346,4297067199,4297070476,4297073402,4297074889,4297077061,4297078806,4299161949,4300214187,4300215464,4300216936,4300218102,4300223698,4300225556,4301274132,4301274341,4303360226,4303361991,4303369279,4304409005,4304410567,4304410751,4304412527,4304413426,4304417620,4304419243,4305455594,4305456311,4305457423,4305463975,4305466075,4308599133,4308601650,4308602791,4308607148,5370816531,5370817099,5370817841,5370820574,5372904569,5373953145,5373961123,5378150053,5378151080,5378151880,5378159239,5378162589,5379197692,5379202823,5379205269,5379209999,5381307707,6444554186,6444556594,6447694442,6447697554,6447699264,6447699539,6447700932,6447708873,6451890395,6451894216,6452939293,6452940552,6452943065,6452944179,6452945113,6452947297,6452948092,6452950348,6452950658,6452952765,6456083899,6456096569,6456097133,7518304242,7521438747,7521442298,7521442465,7521450410,7525634239,7525634490,7525636836,7525641112,7526684543,7526685133,7526686781,7529825301,7529826194,7529826289,7529831100,7529833887,7529833913,7529838235,8592036218,8592039418,8592040549,8595179153,8595182664,8595185337,8595186941,8599380598,8600421879,8600428142,8600428459,8601471773,8603567607,8603581287,9664727754,9674163616,9674166543,9674168131,9674174470,9677308017,9677309615,9677311680,9677312278,9677318335,9677319682,9677323457,10742672260,10747904967,10747912773,10747918705,10750009682,10751051837,10751054418,10751054571,10751057557,11812217823,11813264613,11816410710,11821660969,11824802659,12897499463,12898546215,13972277225,15042873188,15042879726,15042884539,15046018691,15046021782,15046026270,15046027761,15046028933,15046031518,16111383983,16116623590,16119760583,16119763606,16119764103,16119765267,16119769840,16119770809,16119775170,17185126148,17190358949,17192457110,17193505686,17193506155,17193510500,17193515362,18258868413,18267248941,18267253783,18267257443,19340984751,19340985188,19340988044,19340995980,20414728259,20414731331,20414738016,21485328497,21485330869,21488471293,21488471650,21488472370,21488475634,21488481818,22562215599,23635952332,23635952980,23635954170,23635955340,23635959303,23635961246,24709693646,24709698297,24709698628,24709700904,24709703764,25783435658,25783436631,25783438589,25783439129,25783440648,25783441152,25783443969,25783446450,25783448754,25783451257,26857177411,26857178764,26857186034,26857186282,26857187609,26857189142,26857191430],"groups":{"stable10":[20414739510,3226469750,4300225556,19340998400,17193505686,5373957820,23635963900,25783448541,26857187609,25783451386],"mid10":[7529833887,3226468617,7521450410,19340985188,19340988044,4308607148,4308599133,3227532466,16119763606,8595181716],"unstable10":[4300215464,16119775170,1078987283,15046018691,6447699264,6456096569,8595179153,2155877940,25783435658,9677318335],"top10":[20414739510,3226469750,4300225556,19340998400,17193505686,5373957820,23635963900,25783448541,26857187609,25783451386]}},"add-0053":{"singles":[1048829,1049054,1049289,1049724,1049929,1051686,1053024,1053873,1055342,1055920,1056130,1057022,1057250,1057270,1058628,1058893,1058921,1059132,1059558,1059982,1060286,1061181,1061332,1062018,1062928,1062972,1063231,1063301,1064080,1064170,1064607,1064746,2097420,2097455,2101477,2101683,2102117,2102134,2106925,2107503,2108087,2111062,2113322,4205958,5250073,6293903,6294300,6294881,6295016,6295085,6295352,6297569,6297803,6300482,6300840,6305652,6306551,6307626,8395801,9442481,9442647,9443531,9447563,9448792,9451380,9451754,1074791126,1074793007,1074793535,1074796910,1074797051,1074798080,1074798248,1074802515,1074803174,1074803496,1074804537,1074804646,1074805069,1074805459,1074805596,1074805650,1074806739,1075840226,1075842968,1075843767,1075845105,1076901695,1078986169,1078998981,1080033526,1080038209,1080039060,1080039492,1080041516,1080045643,1081091289,1082131897,1082132066,1082141483,1082142977,1082144709,1083179380,1083183292,1083183798,1083183799,1083183937,1083184912,1083192185,1083192720,1083193145,2148532631,2148536112,2148537539,2148537668,2148538228,2148539439,2148547905,2148548399,2149585084,2149587744,2149589352,2149591176,2149592564,2149593144,2149594337,2149594549,2152735913,2152737011,2152737636,2153778888,2153781915,2153783316,2153790035,2155880839,3222278595,3222284417,3223323179,3223329460,3223331179,3223333478,3223333903,3223336198,3225431401,3230662958,3230669190,3230671742,3230673935,4296016478,4296017683,4296019976,4296020981,4296021022,4296022709,4296030251,4296030729,4297065146,4297066182,4297067175,4297071630,4297071814,4297074378,4297074670,4297077086,4297078126,4297079704,4298126567,4298128280,4299176457,4300210410,4301261201,4301265905,4301271390,4301272555,4301273609,4303360581,4303369063,4303370815,4304409073,4304409443,4304416089,4304416366,4304420535,5369765185,5369770335,5370808943,5370811172,5370817841,5370822086,5373954267,5373956569,5373961101,5375003028,5375003961,5375010891,5375015811,5377097859,5377098507,5377099995,5377106118,5377112257,5378152413,5378156953,5378161539,6443502114,6443514570,6444555825,6444556722,6447695858,6447697393,6448744667,6448750523,6448751422,6448754988,6450846941,6450850123,6450853664,6451892020,6451900833,7517244443,7517248100,7518298260,7521438747,7522487323,7522490066,7524581443,7524581943,7524586717,7524586958,7525630077,7525630345,7525633051,7525634353,8590987991,8592034843,8592034955,8592046535,8596229986,8596235875,8598325273,8598325667,8599374243,8599374875,9664738475,9672076262,9673121701,9673123294,9673127120,10738473922,10738480990,10746859260,10746859261,10746866672,11812217823,11813264558,11817457177,11817458664,11820601779,11820609163,13959698236,13967047133,13968081833,13968082260,13968087804,13968091878,13968094872,13968096765,15033436823,15033436964,15033441052,15034493258,15040782977,15041829003,15041831095,15041832861,15041834015,15041836661,15041837791,16107176787,16112423846,16114520738,16114527455,16115567210,16115569987,16115576493,16115577241,16115579184,16115580230,17185113063,17189306851,17189308592,17189312182,17189312758,17189314371,17189320115,17189320201,18254668367,18263048708,18263052973,18263053510,18263055280,18263055959,18263057081,18263058410,18263060644,18263061986,18263064134,19328411422,19329462518,19336794943,19336799426,19336802106,19336803308,19336805087,19336805422,20410533727,20410538811,20410539634,20410541250,20410544345,20410544484,20410544857,20410545148,20410545458,21483227621,21484273968,21484274311,21484274717,21484283922,21484289775,22558016955,22558018391,22558020590,22558021479,22558024638,22558025566,22558027038,22558028712,23631757359,23631760452,23631762327,23631763392,23631765079,23631765673,23631766536,23631767782,23631770800,23631772507,24705499860,24705501023,24705503781,24705505856,24705507253,24705508793,24705510321,24705511401,24705511468,24705512150,24705512342,24705513123,24705513486,25779241006,25779242637,25779243354,25779243740,25779243958,25779244735,25779244825,25779245310,25779246959,25779248524,25779250584,25779250909,25779251752,25779253394,25779255109,25779255650,25779255966,25779256229,25779256280,25779256959,25779257179,26852982935,26852983564,26852983870,26852983998,26852987772,26852988462,26852989108,26852989597,26852990210,26852991520,26852991526,26852992867,26852994928,26852995555,26852996151,26852996708,26852997908,26852998012],"groups":{"stable10":[20410538811,16115567210,18263048708,19336803308,25779246406,26852997362,22558021340,24705501061,21484280143,21484279527],"mid10":[17189306851,17189314769,26852989108,24705504662,15041836661,19336801551,16115580230,19336805087,25779256280,16115569987],"unstable10":[22558016955,7524586958,7524586717,5377097859,6450853664,2152735913,23631765079,8592034955,24705510321,8592046535],"top10":[20410538811,16115567210,18263048708,19336803308,25779246406,26852997362,22558021340,17189306851,24705501061,21484280143]}},"antonym-0096":{"singles":[1051190,1052397,1052901,1055624,1057506,1058315,1058349,1060692,1061274,1061839,1064908,2097405,2097505,2098505,2101450,2101975,2102363,2102897,2103065,2103285,2104045,2105315,2105561,2107100,2107419,2107677,2107730,2109154,2110261,2110700,2111114,2111504,2112492,2112678,2113365,3147619,3149549,3150084,3150705,3153736,3157844,3158732,3160290,4194842,4196200,4199519,4200636,4201686,4201707,4203077,4203701,4203714,4204339,4205411,4210474,5247178,5248074,5251906,5253987,5256900,5257164,5257535,5257843,5258531,6291994,6292837,6293824,6304249,7340320,7341349,7343027,7344555,7346469,7348917,7349425,7351068,7351098,7351646,7354458,8392463,8393537,8394098,8395489,8404922,1074791361,1074791812,1074794392,1075840211,1075842864,1075843647,1075844812,1075845614,1075847599,1075849422,1075851091,1076888302,1076888446,1076888750,1076889200,1076890427,1076890734,1076892267,1076894206,1076894491,1076894764,1076895290,1076895549,1076895825,1076896587,1076897019,1076898657,1076898819,1076898937,1076899024,1076899323,1076899422,1076901176,1076901529,1076902130,1076903667,1076903690,1077945665,1077946297,1077950512,1078993298,1078996515,1078997541,1080040367,1080047417,1081090938,1081097871,1081098048,1082131182,1082131243,1082132362,1082132998,1082135114,1082135147,1082135973,1082136409,1082136899,1082137644,1082138844,1082140400,1082141180,1082146398,2148536580,2148542439,2148543149,2148547567,2149583677,2149585098,2149587875,2149590344,2149591127,2149593170,2149593267,2149594126,2150633004,2150638469,2150640562,2150642769,2150645382,2150645446,2151682196,2152728098,2152732276,2152734474,2152735980,2152736172,2152736173,2152739884,2153776854,2154827754,2154833580,2155875674,2155882928,2155883889,2155886945,3222277253,3224372209,3224376800,3224382418,3224382551,3224384460,3224386137,3226469663,3226474866,3226477955,3226481775,3226483894,3227531540,3227532819,3228576330,3228577003,3229618108,3229621551,3229622574,3229626811,4296023106,4296023373,4296031018,4297066890,4297069108,4297071949,4297073400,4297073604,4297076806,4297077704,4297080118,4298113408,4298116810,4298119705,4298121636,4298126456,4298127096,4300217585,4300220191,4300223938,4300224738,4301262396,4301264932,4301268767,4301271185,4301272524,4302313508,4303360544,4303367419,5370808539,5370810236,5370820870,5370821347,5371855382,5371861733,5371863344,5371864847,5371866986,5371870410,5373952243,5375005351,5375007015,5375011760,5377103722,5377108062,5377111230,6443506301,6444548573,6444550043,6444557014,6445599040,6445601034,6445603860,6445604697,6445606427,6445609449,6445611199,6447695744,6447704147,6447705298,6447710008,6448745143,6448745402,6449792896,6450841041,7518292465,7518302427,7519339147,7519340866,7519342605,7519348954,7519351187,7521436963,7522498986,7523540119,7524583929,7524584475,7524587347,7524590801,7524591638,7524593883,7524593959,7524597294,8592034843,8592038145,8592044659,8592045870,8593080615,8593082371,8593085975,8593093717,8593095207,8596228036,8596228582,8596239718,8597277158,8597277228,8597278191,8598331048,8598332104,9665780760,9665787088,9666834639,9668926965,9672065089,9672070180,9672074539,9672076951,10738479048,10742668656,10745821829,11819560446,12885954148,12885962957,12888049683,12888051021,12888051980,12888054862,13960747601,13965989585,13967032633,13967034847,13967041924,13967042249,13967042369,13967045479,15034488886,15034496164,15039739545,15039741338,15040780205,15040781332,15040786311,16108226129,16109288106,16110333512,16114518806,16114523302,16114524753,16114532024,17187222367,17188269838,17188273967,18255720491,18257817643,18260961921,18262001150,18262001993,18262002334,18262003759,18262007383,18262010778,18262011488,18262012684,19334706439,19334707046,19335743271,19335746925,19335751227,20403193243,20409485420,20409485833,20409486383,20409491922,20409493862,21483239711,21483240781,22550688759,22555931841,22556968040,22556972468,22556974004,22556976079,22556978213,22556980417,22556982656,22556982950,23627574941,23629664141,23630711509,23630713949,23630717377,23630722518,24703410472,24704450610,24704454243,24704459009,24704463160,24704463398,25777157365,25778192790,25778197762,25778201631,25778202605,25778202658,25778202677,26851935591,26851938328,26851939121,26851947838,26851949032],"groups":{"stable10":[19335750842,25778194778,16108230129,2111107,3223335458,25778205941,5369761688,26851948114,24704459243,2111807],"mid10":[1082146447,16114525819,20409491920,5375007015,19335743271,5370820202,20409491922,3226479177,3224373424,17188268928],"unstable10":[5371870410,18262011488,17188273967,4300217585,9665780760,11819560446,20409486383,7524593883,6447710008,1082131243],"top10":[19335750842,25778194778,16108230129,2111107,3223335458,25778205941,5369761688,26851948114,24704459243,2111807]}},"twohop-0116":{"singles":[1049054,1049663,1050479,1050765,1050983,1053288,1053399,1054709,1056268,1056388,1056584,1058265,1060762,1060804,1060867,1060888,1061186,1061578,1061920,1063114,1063141,1063301,1064031,2100010,2101977,2103095,2106724,2106891,2107401,3154679,3161898,4195851,4196651,4196679,4198461,4200333,4200691,4202467,4203518,4204895,4205440,4205525,4205557,4206234,4206814,4206815,4207370,5242896,5244846,5245069,5246021,5246327,5248511,5248996,5249368,5251902,5255080,5255559,5256798,5257210,6304376,6306352,8388786,8389975,8390623,8392382,8394692,8395053,8404023,9437226,9438479,9440320,9441561,9443045,9451368,10485887,10486298,10486756,10488758,10489004,10490145,10490232,10490975,10491502,10491876,10494533,10494782,10495806,10496272,10497372,10497864,10499748,10501215,10501984,12587559,12594389,12594747,12597753,12598938,13642863,13647432,1074793535,1074794599,1074798132,1074801879,1074802515,1074802643,1076896216,1076897481,1077949484,1077952328,1078985683,1078989420,1078989962,1078994981,1078998712,1078999777,1082139704,1083179219,1083193482,1083195383,1084233105,1084235316,1084236851,1084242677,1087379499,1087383749,1087387764,2148533126,2148540566,2148547832,2148548094,2149592539,2150644271,2152731166,2152733473,2152733672,2152734615,2152737012,2152742539,2153785399,2155873993,2155877940,2155878396,2157969503,2157973875,2157983277,2161118615,2161130556,3223323054,3223323945,3223326534,3223327517,3223328879,3223329460,3223329760,3223336801,3223338330,3223338656,3225428452,3226468617,3226469553,3226474860,3226475158,3226476869,3226477857,3226480461,3226482468,3227517193,3230663224,3230663369,3230669877,3230672941,3230673673,3230676971,3231714437,3233818571,3234858584,3234862760,3234865091,3234868459,3234868946,4296021900,4296030729,4297065045,4297065341,4297069959,4297074889,4297076654,4300214187,4300215464,4300221923,4301265700,4301274132,4304410567,4304410751,4304411266,4304413426,4304416543,4304417620,4305459895,4305462097,4305465295,4305466648,4305467913,4307553407,4308599765,4308602791,4308605570,4308607148,4308607461,4308608136,5370807959,5370810514,5370817099,5372915843,5373955347,5373965834,5378151880,5378154513,5379197147,5379197263,5379203136,5379206172,5379207354,5379209999,5381307707,5382343955,5382345384,5382346428,5382354223,6444550363,6444561116,6444562118,6447696278,6447699264,6447705204,6447706744,6447708873,6451891752,6451894781,6451895548,6452937313,6452938274,6452938437,6452941366,6452945113,6452946569,6456097133,7518295121,7521437179,7521439526,7521441790,7521442465,7521447573,7525631890,7526686979,7528785454,7529826194,7529830076,7529830906,7529831100,7529832331,7529833887,7529836060,7529838681,8592040549,8595185337,8599380598,8600425471,8600426957,8600427626,8602523966,8602531864,8603567161,8603568292,8603570324,8603571199,8603572845,8603576633,8603579509,9673113855,9674164995,9674165432,9674166721,9677308017,9677309615,9677312278,9677312792,9677313336,9677315487,9677322509,10742668519,10742672534,10747906566,10747920231,10751054418,10751057127,10751064307,11812217823,11813264613,11816419157,11821657449,11823751351,12885962957,12895403833,12897499463,13963890018,13963901047,13972277515,13972280611,13972282258,15037628702,15042881386,15046017612,15046019678,15046021920,15046024516,15046028446,15046031518,15046032501,16107176787,16111383983,16116615887,16116616493,16119763606,16119764103,16119765267,16119766012,16119769840,17185117078,17185126148,17189312214,17190358816,17192457110,17193509827,17193514169,17193515362,18264110276,18267243247,18267246027,18267248317,18267248941,18267253783,19340987856,19340988044,19340995980,19340999458,20411591269,20411595776,20414726515,20414732954,20414734963,20414735359,20414736244,20414738016,20414741504,21485323518,21488469246,21488478086,21488480494,22559066615,22562212300,22562212343,22562215043,22562216213,23635954170,23635958786,23635966340,24709698628,24709701419,24709707784,25783435453,25783435987,25783436631,25783436755,25783439418,25783440648,25783440932,25783442364,25783448541,25783450958,26857177641,26857178764,26857179827,26857180266,26857181051,26857181130,26857181736,26857185131,26857185805,26857186777,26857187333,26857188551,26857189109,26857190504,26857191424,26857191430,26857192798,26857193212],"groups":{"stable10":[20414739510,23635963900,3226469750,19340998400,4300225556,10487461,17193505686,26857179128,5373957820,25783448541],"mid10":[26857190843,23635956893,26857186777,3226468617,18267253243,23635966340,19340988044,7521450410,18267257443,19340999458],"unstable10":[3226480461,5382346428,9677315487,2152733672,6447706744,7521441790,15046021920,6447699264,3226482468,26857178764],"top10":[20414739510,23635963900,3226469750,19340998400,4300225556,10487461,17193505686,26857179128,5373957820,25783448541]}},"add-0037":{"singles":[1048738,1048829,1049054,1049275,1050070,1050377,1050695,1050944,1051502,1051686,1052180,1053567,1053714,1053791,1054006,1054692,1054997,1055342,1055920,1056087,1056130,1056674,1056739,1057065,1058323,1058891,1059132,1059426,1059558,1060626,1061181,1061332,1061845,1062564,1062972,1063114,1063231,1063544,1063893,1064080,1064170,1064172,1064210,1064227,1064737,1064746,2097630,2101683,2104112,2104950,2113322,3148812,4195881,5243730,5247260,5251963,5253756,6293042,6294023,6294300,6294881,6295016,6295501,6296128,6297803,6300555,6302515,6304060,6304772,6306078,6307397,6307558,7342473,7343850,8396055,8401612,8401811,9437696,9438365,9442647,9443531,9452472,9453168,1074792850,1074793007,1074795191,1074796424,1074797051,1074801097,1074801451,1074802810,1074803174,1074803713,1074804646,1074804677,1074805069,1074805996,1075840226,1075843767,1075843831,1075845105,1075847094,1076887798,1076888760,1076901695,1077937593,1077941908,1078984938,1078985725,1078985900,1080033526,1080033825,1080039060,1080039681,1080044316,1080044331,1080047417,1081092907,1082132274,1083180473,1083183798,1083188625,1083190044,1083192185,1083192720,2148532631,2148535855,2148536112,2148537539,2148537902,2148538228,2148538665,2148539439,2148539650,2148540776,2148542675,2148547057,2148547905,2148548399,2149589352,2149593144,2151685008,2152730670,2153778888,2153783316,2153783656,2153790035,2153791348,2155876398,2155880839,2155887092,2155887342,2156921019,3222277828,3223325061,3223328339,3223333903,3224382825,3226471088,3226473362,3227532854,3227532881,3229616997,3229629868,3230662958,3230667459,3230669190,3230673372,4296016391,4296016478,4296018599,4296019976,4296023524,4296023639,4296024808,4296025843,4296030251,4297065094,4297067175,4297069557,4297071814,4297074378,4297074670,4297078126,4297079305,4298118564,4298123246,4298126567,4300212903,4300218881,4300219950,4300224254,4300225033,4301261201,4301271390,4301272765,4301273143,4301273894,4303360581,4303362934,4303370761,4303372254,4304409073,4304411517,4304419337,4304420237,5369770335,5370808539,5370808943,5370811172,5370814506,5370817841,5370822086,5377098507,5377100528,5377103106,5377103666,5377104954,5377106118,5377113230,5378147454,5378148571,5378152413,6443502114,6443502320,6443503394,6443510397,6444550363,6444551576,6447703689,6448750842,6448754988,6450841204,6450842193,6450846941,6450850123,6450851034,6451892649,6451896251,6451896570,6451899852,6451900121,7521438747,7522487323,7524581443,7524581906,7524584475,7524586717,7525629998,7525630077,7525633316,7525635885,7525638395,7525646315,8592034843,8592034955,8592036071,8592044894,8596241512,8598325273,8598325667,8598327527,8599373166,8599373217,8599373366,8599373518,8599381406,8599382709,8599384926,9664727754,9664728048,9664733762,9672077506,9673116360,9673116683,9673120522,9673121133,9673123294,9673127120,10738480990,10745810280,10746858278,10746858614,10746859261,10746866672,10746871441,11813264558,13959698236,13962841259,13967039408,13968081833,13968082426,13968087804,13968090208,13968091878,13968092865,13968096580,15033441052,15041826424,15041827683,15041831095,15041832407,15041832861,16111384305,16115567210,16115569879,16115573014,16115574737,16115577241,16115579867,17189306851,17189308592,17189312758,17189322447,18254668367,18263052927,18263053510,18263057795,18263058280,18263058643,18263059207,18263064001,19331560832,19336797598,19336798211,20410534620,20410535505,20410539918,20410541864,20410541867,20410544044,20410544857,20410546262,21483239648,21484274849,21484275105,21484284022,21484285915,21484286291,21484287786,21484289775,22558020590,22558022491,22558024638,22558025576,22558025900,22558027334,22558028611,22558029456,23631757546,23631760967,23631762028,23631762063,23631762327,23631765673,23631770800,23631771947,23631772507,23631772716,24705499155,24705499860,24705499918,24705500683,24705501023,24705501243,24705502367,24705502416,24705503193,24705504324,24705505114,24705507585,24705507754,24705507868,24705508481,24705509219,24705509224,24705510076,24705514871,25779243227,25779243740,25779244825,25779246628,25779248986,25779250542,25779250909,25779252379,25779255650,26852983870,26852985733,26852985813,26852987062,26852989597,26852990462,26852993109,26852993272,26852994502,26852995555,26852996708,26852998270,26852998827],"groups":{"stable10":[26852984427,26852998365,20410538811,25779255655,16115567210,2156923846,21484279148,18263048708,24705501061,6307397],"mid10":[17189314769,17189306851,8599382709,25779257212,25779256280,13962841259,16115577241,20410541867,10745810280,24705509224],"unstable10":[6451899852,19331560832,16115574737,17189312758,8592034955,24705503193,18263058643,21484284022,21484274849,8598325667],"top10":[26852984427,26852998365,20410538811,25779255655,16115567210,2156923846,21484279148,18263048708,24705501061,6307397]}},"antonym-0013":{"singles":[1048930,1049054,1051090,1052012,1052099,1053650,1054516,1054689,1054997,1055499,1056314,1056584,1057298,1058893,1060739,2097247,2097595,2098852,2098999,2099022,2099176,2100381,2100467,2100705,2101163,2101203,2101309,2101374,2101670,2102346,2102480,2104539,2104918,2105315,2105437,2106178,2107264,2108200,2108202,2108674,2108855,2109446,2109775,2110488,2110806,2111052,2111346,2112282,2113430,3146856,3151793,3157113,3157563,4194437,4196274,4196419,4205089,4205925,4206420,4206504,4206701,4206872,5243708,5244140,5244727,5245258,5248206,5248405,5248889,5251906,5252450,5253543,5254544,5255404,5255548,5257237,6295311,6296433,6303238,6307770,7354997,8388741,8390979,8391214,8391424,8396167,8401176,8404957,1074804537,1075839212,1075841062,1075841462,1075842637,1075843579,1075844048,1075847473,1075848489,1075851469,1075853057,1075854209,1076888418,1076890768,1076891394,1076899701,1077937350,1077941686,1077947777,1078986565,1078987104,1078987839,1078987930,1078991130,1078996965,1078997250,1078997306,1080034091,1081087781,1082131654,1082131844,2149584490,2149588667,2149593838,2149594711,2149594774,2149595755,2149595958,2149596180,2150630079,2150631540,2150632311,2150632761,2150635919,2150639671,2150641426,2150644331,2151678886,2151687605,2151692882,2152731267,2152733008,2152734717,2152737608,2152739643,2152742244,2153782181,2153790161,2154838650,2154838880,2154839100,2155873244,2155876686,2155882856,2155882926,3222274421,3223333865,3224372388,3224372552,3224373729,3224374405,3224374965,3224375731,3224376457,3224376952,3224377739,3224377776,3224378984,3224379002,3224382008,3224385959,3224386323,3224387221,3225424296,3225427385,3225430329,3226477028,3226481092,3226482990,3228567435,3229618108,3229618600,3229629920,4296025629,4298115818,4298117729,4298119141,4298119232,4298119770,4298120317,4298120433,4298122781,4298124039,4298124426,4298128971,4299169009,4299171615,4299171928,4300210589,4300212275,4300214040,4300217226,4300217392,4300217585,4300218978,4300219416,4300219930,4300220443,4300224068,4300224551,4300224605,4300224819,4300225927,4301265325,4301267529,4302308104,4303363313,4303368372,5371859199,5371861205,5371862845,5371864630,5371866032,5373952750,5373958201,5373958547,5373959587,5373960496,5373961999,5373966578,5375012876,5376052005,5376060336,5377103106,5377110406,5377111230,6443504036,6443514051,6445598939,6445599415,6445600326,6445601247,6445602812,6445606454,6445612856,6446659433,6447698420,6447704871,6447707846,6447708386,6447708410,6448745267,6448758415,6449805677,6450843292,6450844779,7517247085,7519343022,7519345313,7519354592,7521435659,7521439292,7521445502,7524587705,8593082854,8595178868,8595180653,8595181166,8595181839,8595186489,8595188874,8597277158,8598325188,9664727754,9666837021,9668920949,9668922421,9668923427,9668926909,9668929727,9668935048,9671024229,9671030754,9672065790,9672072448,9672079330,9672079693,10738477749,10738480990,10742663783,10742664107,10742672804,10742674119,12885962957,12890156417,12893300260,12893300936,13963886981,13963894141,13963894307,13967038996,13967042249,15037634241,15037634333,15037638348,15037638671,15039737634,15040781134,15040781332,15040786210,15040789914,16111371045,16111371703,16112425165,16114522418,16114528733,16114528948,16114531428,17185114510,17185118123,17187210122,17188258834,17188259027,17188271935,18258866731,18258869394,18259913869,18262000669,18262002024,18262009499,18262010033,18262011488,18262011836,19332598652,19333652541,19334708634,19335743356,19335757025,19335757210,20406339981,20406347129,20406352999,20406353508,20408437992,20409486568,20409490149,20409491920,20409499400,21480085001,21482189509,21483228182,21483230747,21483234299,21483238790,22553827451,22553828971,22556968576,22556969457,23627571921,23630709210,23630713099,23630718206,23630719108,23630719749,23630722790,23630723451,24704451461,24704454123,24704455748,24704456537,24704459194,24704459845,24704462076,24704462650,24704463196,24704466820,25778197086,25778197614,25778198004,25778200687,25778201528,25778202340,25778206088,25778207096,26851935690,26851935885,26851937613,26851937754,26851938663,26851938873,26851940388,26851940875,26851941591,26851941712,26851941978,26851942114,26851942484,26851943651,26851944015,26851947296,26851949366,26851950128],"groups":{"stable10":[25778197024,24704464910,1078999053,4300222789,17185117304,5373964300,3226476529,25778197091,4300212275,20409486568],"mid10":[22556968576,18262011836,13967042249,4300219416,7521435659,26851940885,24704459845,15037638348,4300224551,5373959587],"unstable10":[3226481092,9668922421,7521439292,4303368372,17187210122,4298122781,8595180653,10742663783,16114522418,9668935048],"top10":[25778197024,24704464910,1078999053,4300222789,17185117304,5373964300,3226476529,25778197091,4300212275,20409486568]}},"twohop-0156":{"singles":[1050110,1050765,1053185,1053399,1053532,1053791,1054709,1054997,1056584,1056674,1056739,1058213,1058265,1058893,1059226,1060776,1060867,1061177,1061181,1061186,1061274,1061578,1061920,1062820,1064746,2097420,2101683,2103095,2104800,2106724,2110110,3150785,3154679,4194386,4194442,4196419,4196679,4197777,4202918,4204895,4205274,4205440,4206234,4206815,4207370,4207743,4210513,5244899,5245069,5246327,5246837,5246946,5247259,5249649,5251906,5252551,5254306,5254385,5254866,5255856,5256798,5257635,8394692,8396280,8397526,8399362,8404023,9437915,9443045,9446210,9446395,9450314,9451368,10485837,10486756,10487607,10488962,10490004,10490232,10491220,10492070,10492315,10493163,10495157,10495267,10496742,10497595,10499600,10499748,10500798,10501215,10501411,12587143,12591938,12595938,13631939,13632936,13636227,1074792729,1074793420,1074793553,1074794599,1074798132,1074799562,1074800491,1074801879,1074802515,1074803398,1074804537,1074806379,1075846572,1075847094,1076899831,1077939263,1077941077,1077950845,1077952328,1078985683,1078987283,1078989623,1078989962,1078997405,1078999777,1079000029,1082145357,1083195383,1084228126,1084228310,1084229442,1084235036,1084238201,1084241721,1084243744,1085277481,1087374633,1087381181,1087385459,1087387764,2148533126,2148540566,2148547832,2149590321,2149595296,2150639485,2150644271,2152728481,2152729333,2152730287,2152735803,2152737012,2152738277,2152738386,2152742910,2155877940,2155879674,2155885905,2155887779,2156929482,2157977379,2157980297,2157982245,2157984758,2159033404,2161125872,2161130556,3222286475,3223326534,3223328622,3223328879,3223331563,3223338330,3226468617,3226474692,3226475158,3226476869,3226483308,3227517193,3227524562,3229628089,3230663369,3230667649,3230668822,3230672941,3230678203,3231717124,3234862760,4296021163,4296024016,4297065094,4297068670,4297070476,4297073402,4297074889,4297075092,4297076654,4297077061,4299161949,4300211195,4300212443,4300214187,4300215984,4300216936,4300217124,4300223698,4300225033,4303367127,4304404504,4304409005,4304410567,4304417620,4304419243,4305457423,4305457568,4305458344,4305458959,4305468052,4307555396,4308599765,4308602791,4308603942,4308605568,4308605732,4308607461,4308608136,4308613656,4308614258,5370807959,5370814506,5373959221,5377107282,5378146559,5378149184,5378162589,5379195845,5379199254,5379199306,5379199544,5379199995,5379205388,5382355041,6444550363,6444552288,6444552643,6444555825,6444561236,6444561744,6445601547,6446658168,6447696091,6447708873,6447709498,6450844992,6450847327,6451891752,6451895548,6451899459,6451902429,6452938274,6452941717,6452942659,6452945435,6452946569,6452947155,6452947162,6452952402,6456082611,6456084699,6456085510,6456098502,7518297906,7521437179,7521450410,7525636836,7525637281,7525643271,7526684797,7526686583,7526692721,7529833369,7529835339,7529839771,8590987991,8595188612,8599380598,8599388039,8600427322,8600427626,8600429150,8600431466,8603567539,8603581120,8603581287,9668921220,9674162258,9674166543,9674174470,9677309115,9677309615,9677309787,9677310523,9677311680,9677314665,9677315487,9677317369,9677319390,9677319682,9677321351,10738473620,10751054408,10751054571,10751057808,10751058316,10751059832,11816410710,11821657449,11824799318,11824802659,12895389730,12897499463,13963890018,13969135092,15042875945,15042884539,15046017612,15046024516,15046026270,15046030687,15046031518,16111376659,16119761191,16119763606,16119764103,16119765267,16119767701,16119768390,16119769840,16119770809,16119773889,17185120421,17190358816,17190362146,17193504054,17193506276,17193509827,18258857419,18264101654,18264107890,18267245660,18267246027,18267248941,18267250263,18267251745,18267257443,19337840137,19340987856,19340995980,19341000244,20411586370,20411591269,20414727048,20414735359,21488471650,21488475918,21488482111,22562220059,23635952766,23635956367,23635958588,23635960673,23635961481,23635962027,23635962745,23635964607,23635965235,23635965323,23635966340,24709694097,24709695480,24709697514,24709700807,24709700852,24709701193,24709703472,24709707320,25783435730,25783436631,25783438082,25783440231,25783442505,25783443884,25783448805,25783449604,25783450009,25783451182,26857178764,26857184905,26857185805,26857189113,26857192309,26857192798],"groups":{"stable10":[26857187477,4305456310,20414739510,3226469750,15042882483,4300225556,5379199945,19340985865,25783448541,5373957820],"mid10":[6456085510,7529833887,15046026270,3227517193,3226468617,7521447573,4300225033,16119763606,16119761191,18267257443],"unstable10":[1078987283,16119773889,11816410710,1084238201,9677309615,15046017612,2155887779,24709697514,16119770809,10751058316],"top10":[26857187477,4305456310,20414739510,3226469750,15042882483,4300225556,5379199945,19340985865,25783448541,5373957820]}},"add-0169":{"singles":[1048578,1048829,1049054,1049289,1049366,1049564,1049929,1051686,1051818,1052318,1053532,1053791,1054289,1056674,1057065,1057635,1057973,1058323,1058622,1058628,1058748,1058921,1059132,1059226,1060286,1061181,1062124,1062296,1062313,1063544,1064080,1064170,1064800,2102117,2104112,2108087,2110947,3148812,4194339,4200610,4203802,5254534,5255884,6293903,6296328,6297803,6303291,6304147,6304446,6306078,6307558,7354518,9437946,9439633,9439814,9442481,9446210,9446406,9447074,9448792,9450198,9450852,9451754,1074791126,1074791361,1074792261,1074793007,1074794543,1074796424,1074797051,1074798080,1074798248,1074798797,1074800829,1074802931,1074803174,1074803765,1074804646,1074804677,1074805069,1074805596,1074805614,1075840226,1075842968,1075843831,1075845105,1075847094,1075853113,1076888513,1076901695,1077937593,1078985900,1080034914,1080041918,1080042535,1080044316,1080045643,1080047066,1080047417,1082141483,1083179112,1083183292,1083183799,1083183937,1083185489,1083188625,1083189445,1083190059,1083192185,1083193281,2148532631,2148532650,2148533152,2148536112,2148536627,2148538228,2148539439,2148539650,2148541365,2148542675,2148544072,2148546927,2148547905,2148548399,2149585084,2149589352,2149591176,2149593144,2149594825,2151680919,2152731302,2152732592,2153778888,2153783316,2153783656,2153784157,2153785222,2153790281,2154831106,2155874502,2155878360,2155881641,2156921019,2156922143,2156931286,2156931912,3222288636,3223322686,3223323179,3223324597,3223325061,3223329460,3223333478,3223334249,3223335221,3223336198,3225431401,3226475204,3226476223,3227518240,3227520128,3227521218,3227529861,3227531846,3229616452,3229622284,3230667459,4296016391,4296016478,4296023373,4296023524,4296024808,4296025843,4296029415,4296030729,4297065146,4297066182,4297067175,4297069557,4297070797,4297071630,4297074205,4297074670,4297077086,4297079704,4298118564,4298123246,4299176457,4300222814,4301259550,4301270009,4301272765,4301273894,4302314358,4302321906,4303356787,4303361912,4303365878,4303370761,4304404777,4304409073,4304414133,4304416089,5369758019,5369760879,5369770833,5370808539,5370808943,5370811172,5370811276,5370814704,5370817841,5375000748,5375001618,5375003028,5375005409,5376052895,5377106776,5377109605,5378147346,5378148756,5378160480,6443509547,6443514570,6444556722,6444562401,6448750842,6450848227,6451892020,6451892649,7517248100,7518291084,7521438747,7522494244,7523535899,7524584433,7524594034,7525631979,7525632997,7525634353,7525635885,7525638395,7525645185,8590987991,8592034843,8592036071,8592046535,8596235806,8597277723,8598335097,8599373166,8599373217,8599375460,8599381534,8599382921,9669975839,9669981392,9672078544,9673115429,9673121701,10738479048,10739530644,10745814512,10746858278,10746859260,10746859261,10746865152,10746866672,10746867154,11812209029,11812224962,11813264558,11813273050,11817457177,11817458664,11819549108,11819557203,11820609163,12893303315,12893303732,13959698236,13968084493,13968084506,13968085960,13968089256,13968090208,13968091176,13968091311,13968091878,13968094872,15033436622,15040778793,15041826424,15041827683,15041827764,15041831095,15041832861,15041833371,15041835148,16110333780,16112423846,16113478879,16114527455,16115569879,16115569987,16115575440,16115578714,16115580230,17181976513,17188262599,17189310436,17189311284,17189314719,17189316994,17189320201,17189322447,18257820011,18260956951,18262005527,18263050696,18263052927,18263055959,18263056557,18263057081,18263058410,18263059207,18263063578,18263064134,18263064303,19336790985,19336796354,19336798773,19336801551,19336802632,19336804725,20408446971,20409495547,20410532103,20410534586,20410539741,20410542360,20410544268,20410548190,21483227621,21484278139,21484279262,21484280170,21484283922,21484284870,22558017912,22558018391,22558022491,22558026923,22558028698,22558028712,22558031730,23631757774,23631760739,23631760967,23631762063,23631765878,23631767343,23631769996,23631770931,24705499860,24705500683,24705501023,24705501243,24705506904,24705509224,24705512342,24705513013,24705514629,24705514765,24705514871,25779242637,25779242724,25779243227,25779243251,25779244735,25779244944,25779246508,25779249117,25779249192,25779250495,25779250542,25779250909,25779256109,26852983818,26852985704,26852985813,26852987501,26852989451,26852990303,26852990874,26852992866,26852992867,26852995555,26852995639,26852997930],"groups":{"stable10":[26852984901,18263064001,25779241308,21484281867,15041837791,16115580230,17189314719,16113472517,4304411517,5369761688],"mid10":[26852992659,21484279262,25779256109,17189306851,19336804793,22558026923,19336798773,20410541867,21484278139,7525634353],"unstable10":[16115569987,7522494244,18263063578,16115575440,19336796354,7524584433,22558028698,17189310436,2154831106,13968094872],"top10":[26852992659,26852984901,18263064001,25779241308,21484281867,15041837791,16115580230,17189314719,16113472517,21484279262]}},"antonym-0036":{"singles":[1048672,1050940,1051031,1051090,1053650,1054997,1056255,1061274,1061580,1063033,1064198,2099048,2099375,2099587,2100145,2100454,2100625,2100705,2101086,2101163,2101203,2101241,2101374,2101397,2101670,2102594,2103268,2103766,2104286,2104539,2105160,2105437,2106058,2106174,2106177,2106178,2106270,2106462,2108027,2108855,2108896,2108987,2109734,2110488,2110591,2110863,2112252,2113508,3151793,3155107,3157928,3160028,4196274,4196419,4196427,4203277,4205089,4205146,4206086,4210537,4210653,5243273,5244225,5244485,5244573,5244727,5246796,5248177,5248206,5248710,5249108,5249773,5249915,5250117,5250947,5251902,5253127,5253458,5254715,5255229,5255450,5256399,5258246,6296433,6296482,6304460,8390723,8391214,8400390,1074802515,1074804667,1075841462,1075842069,1075842637,1075843579,1075846280,1075847298,1075847560,1075847806,1075851235,1075853057,1076888418,1076891394,1076893182,1076901767,1077951361,1078985430,1078986043,1078987839,1078987849,1078988715,1078990920,1078991476,1078991643,1078994873,1078995579,1078998447,1078999282,1079000046,1080039723,1080046479,1082131844,1082141180,1082142305,2149583726,2149584223,2149584490,2149587908,2149589012,2149589866,2149591661,2149592850,2149594322,2149594774,2149595755,2149595958,2149596198,2149596761,2150630079,2150631427,2150631540,2150632311,2150635668,2150639671,2150644331,2151682382,2151688622,2151689364,2152727693,2152730641,2152733394,2152741084,2152742729,2153778522,2153781177,2153786290,2153788497,2154827159,2154838880,2154839100,2155873190,2155873244,2155876686,2155883889,3222274421,3223333865,3224371539,3224372388,3224372552,3224374405,3224375324,3224375691,3224375731,3224376457,3224376516,3224376952,3224377776,3224379002,3224380409,3224384223,3224385487,3224387190,3225424296,3225427385,3225428270,3225434063,3226468977,3226483980,3227517846,3227519805,3227522256,3227527464,3227528378,3228577003,3229615503,3229617135,3229618600,3229622574,3229623009,4296025629,4297064543,4298115818,4298116259,4298117729,4298119232,4298120317,4298122781,4298123039,4298124039,4299169009,4299171615,4300210276,4300212893,4300217677,4300219207,4300221397,4300225033,4301259967,4301263821,4301265495,4301266505,4301267074,4301267529,4301268167,4301272068,4302310221,4303359460,4303366232,4303367884,5371861205,5371865762,5371867871,5373952750,5373957942,5373960675,5373964215,5373964644,5375002499,5375008057,5375009072,5375011235,5375014078,5376060336,5377104167,5377109639,6445597323,6445599415,6445600326,6445606454,6445612234,6447696731,6447697222,6447700648,6447705872,6447707021,6448745451,6448749224,6448756068,6450844294,6450853320,6450853712,7517250114,7519354592,7521438197,7521440597,7521447954,7521448794,7522484392,7523537326,7523540791,7524587347,7524587485,8590991574,8593082308,8593094706,8594130703,8595180325,8595180571,8595185850,8596226334,8596236649,8597277158,8598325188,8598332104,9664728048,9664728561,9666828668,9666837021,9668932816,9668934145,9669968945,9669982721,9671031325,9672069752,9672070180,9672072693,9672072805,9672073841,10738473922,10738477749,10740574258,10743716736,10744767074,10745817362,10745821829,11812217823,11812219573,11816406488,11816415816,11819560446,12890158848,12892252360,12892252551,12893291795,12893300442,13963889092,13963893184,13963894141,13964950799,13965987354,13967040035,15037643073,15038682330,15040777848,15040779040,15040782347,16111371045,16111374673,16111380546,16112423249,16114516194,16114517794,16114526370,16114528733,16114529876,17185115637,17188258834,17188262070,17188263405,17188264373,17188265797,17188270880,17188272281,18258856338,18260961787,18262001993,18262002024,18262004718,18262005076,19332602523,19334696400,19334698122,19335744173,19335746698,19335754198,20406341606,20407398329,20408447756,20409486383,20409487717,20409496332,21482178048,21482183550,21483230421,21483239652,22556971121,22556983017,23627577552,23630709696,23630721881,24703408776,24703416254,24704453791,24704455046,24704456537,24704457748,24704457786,24704459527,24704465578,25777159112,25778195748,25778198383,25778200017,25778200687,25778202343,25778206933,25778207306,26851934544,26851934705,26851934792,26851936950,26851937985,26851940875,26851941978,26851943588,26851944733,26851945006,26851949054,26851949064,26851949781],"groups":{"stable10":[26851940704,24704464910,4300211391,4300218498,17185115637,22556972026,25778197091,15037631989,23630719108,5257496],"mid10":[21483239652,26851934792,17188263405,20409496332,5377104167,4303366232,3229618108,24704457786,19335744333,4300225033],"unstable10":[19335744173,9672072693,16114517794,16114516194,15040779040,3229622574,13963893184,1078986043,6450853320,8594130703],"top10":[26851940704,24704464910,4300211391,4300218498,17185115637,22556972026,25778197091,15037631989,23630719108,5257496]}},"twohop-0108":{"singles":[1049054,1050691,1051223,1051869,1053288,1053532,1055952,1056041,1056584,1056739,1057065,1058039,1059226,1060246,1060514,1060762,1060804,1061177,1061920,1063114,1064491,2103095,2106724,2107401,2110156,3149119,3154445,3154679,3158824,4197574,4197742,4199585,4200521,4202918,4203300,4203330,4204177,4204493,4204591,4204895,4206234,4206815,4208073,4209451,5242896,5242987,5244846,5245137,5246516,5246837,5247070,5247384,5247635,5248996,5249368,5251902,5252041,5252551,5253745,5254385,5254715,5254866,5255856,5256529,5257635,6306352,7353128,7354996,8389850,8389975,8390935,8390955,8394692,8395053,8397287,8401150,8401557,8404023,9437226,9440320,9443045,10489305,10489364,10490208,10491502,10495179,10495358,10496410,10497470,10499571,10500186,10501264,12583904,12590523,12594389,12597753,13631939,13633486,13644235,1074791430,1074793420,1074794599,1074795742,1074802515,1074803398,1077936297,1077939889,1077949484,1078986066,1078989962,1078993946,1078997405,1078998729,1080038910,1080045429,1083194507,1084233345,1084237332,1085277481,1087378681,1087379499,1087381181,1087383749,1087385859,1087387764,2148533126,2148537356,2148540566,2148540737,2149590321,2149592539,2150639485,2150644271,2151687164,2152733473,2152733672,2152734615,2152738277,2152742539,2155872791,2155873993,2155877940,2155879332,2157977379,2157980297,2157983553,2159033404,2160066781,2160074912,2161130336,2161130556,3223323945,3223326534,3223327517,3223328622,3223329460,3223329760,3223333095,3223334871,3223336563,3224385701,3226468585,3226468617,3226469553,3226471557,3226474692,3226474860,3226476869,3226477857,3226480461,3226482468,3227517193,3227527824,3230663011,3230663369,3230668822,3230678203,3233818571,3234860365,3234862760,3234862918,3234865091,3234868946,3234873060,4296021900,4296029781,4297065045,4297065094,4297065290,4297074205,4297076654,4298114796,4300215464,4300215984,4300216962,4303361991,4303369419,4304404504,4304411192,4304411266,4304413426,4304416543,4305457423,4305458959,4305468915,4307550708,4307553407,4308599133,4308599765,4308601650,4308604871,4308605570,4308608136,4308612159,4308613656,4308614258,5370817099,5370817841,5370820574,5373962261,5373965834,5377107282,5378151880,5378162589,5379199995,5379202864,5379203360,5381300016,5382343955,5382345384,5382346428,5382354223,5382354525,5382354680,6444550363,6444552288,6444561744,6444562118,6445601547,6447694442,6447696278,6447699264,6447699539,6447701970,6447704906,6447705298,6447706708,6447706744,6447708873,6448745478,6451888650,6451890395,6451891752,6451894781,6452940407,6452943065,6452945113,6452947297,6452948092,6452950348,6452952765,6453986425,6455044645,6456082509,6456084849,7521439526,7521441790,7521442465,7521447573,7521450410,7525631890,7526679999,7526682808,7526685118,7526686781,7526688185,7529825731,7529831100,7529831140,7529834518,7529837140,7529838235,7529838681,8592040549,8595177622,8595181716,8595191045,8599380598,8599388039,8603567161,8603567207,8603568684,8603572845,8603577165,8603579509,8603579653,9668931074,9673113855,9677309115,9677309615,9677309878,9677310523,9677311680,9677312278,9677314575,9677314665,9677315487,9677321351,9677322994,9677323302,9677323334,10742672260,10742672534,10747906566,10751050697,10751051837,10751054408,10751058705,10751065268,11812217823,11812219826,11813264613,11823751351,11824802659,13972289682,15037628702,15042876549,15044973314,15046017612,15046018691,15046024516,15046026270,15046028933,15046031518,15046032668,16107176787,16119764103,16119765267,16119767701,17184067268,17185126148,17192457110,17193506155,17193508156,18258854355,18258868413,18264107890,18267253783,18267257443,19337845580,19337854685,19340984751,19340985188,19340988386,19340989345,19340995980,19340999458,19341000244,20414728259,20414731331,20414734938,21488471293,21488474687,22562209976,22562210597,22562213583,22562225198,23635956367,23635958786,23635959303,23635960671,23635960673,23635962745,23635963326,23635963900,23635965235,24709693716,24709694033,24709695480,24709698413,24709699286,24709700904,24709701242,24709701419,24709702407,24709707746,24709708304,25783435987,25783439129,25783440150,25783440648,25783440911,25783441152,25783443969,25783450958,26857178764,26857179827,26857187240,26857187333,26857191204],"groups":{"stable10":[20414739510,26857190843,4305461389,3226469750,23635963900,10487461,4300225556,19340998400,5373957820,26857179128],"mid10":[3226468617,16119763606,15046026270,4308607148,2157983553,19340988044,4300215464,7521450410,3226474692,18267257443],"unstable10":[17193508156,5382346428,3226480461,7521441790,15046024516,10751058705,15046018691,2152733672,3234862760,6447699264],"top10":[20414739510,26857190843,4305461389,3226469750,23635963900,10487461,4300225556,19340998400,5373957820,26857179128]}},"add-0103":{"singles":[1048578,1048665,1048738,1048829,1048929,1049572,1050423,1050472,1051300,1051778,1051818,1051886,1051890,1053567,1054364,1054692,1056087,1057022,1057270,1057741,1058198,1058323,1058628,1058668,1059132,1059226,1059426,1060286,1060626,1061592,1062329,1062492,1062928,1063002,1063114,1063231,1063691,1064170,1064172,1064210,1064227,1064607,1064759,2102134,2106925,2109555,2110947,2111062,2113322,2113352,4195881,5249186,5250970,6293903,6295016,6295873,6296128,6296328,6304446,6305652,6307397,7345514,7351686,8395769,8397525,8400048,8401612,9437946,9439633,9439814,9440258,9440609,9441380,9442481,9446210,9446632,9447074,9449875,9451754,1074790531,1074791126,1074793007,1074793495,1074798080,1074799893,1074803174,1074804646,1074805069,1074805996,1075839937,1075840226,1075843767,1075843831,1075845105,1075847094,1076901695,1077947179,1078984950,1080039409,1080039681,1080041516,1081086859,1082132407,1083179380,1083180473,1083183799,1083185489,1083190044,1083190059,1083192090,1083192185,2148536112,2148537539,2148537902,2148539439,2148542675,2148546927,2148548399,2149593144,2149594549,2149594825,2149595296,2152727326,2152737636,2153775291,2153778888,2153782530,2153783316,2153791348,2154824318,2154837627,2155877030,2155878320,2155881641,2155883702,2156921019,2156922143,3222277828,3222278595,3223323179,3223323368,3223328339,3223329097,3223331179,3223333478,3223334249,3223336198,3226469548,3226470724,3226471557,3227521238,3227523408,3227526812,3227532854,3228568853,3229622266,3230662958,3230663528,3230667459,3230671742,4296016478,4296017683,4296018599,4296019976,4296021022,4296023524,4296024808,4296030251,4296030729,4297065094,4297065146,4297065290,4297066182,4297071814,4297074205,4297074378,4297074670,4297078126,4298118564,4298123246,4298128280,4300214054,4300222814,4300224807,4301259550,4301261201,4301270739,4301271390,4301272555,4302314358,4303368542,4303370761,4304404777,4304414608,4304416089,5369758019,5369765185,5369773853,5370808943,5370820504,5370822086,5372914128,5376052895,5377098507,5377106240,5377107241,5377107794,5378148571,5378148756,5378149955,5378156953,6443502114,6443504036,6443510397,6444556722,6447696091,6448744184,6448745069,6448750523,6448754988,6450839872,6450848227,6450849770,6450851300,6450853508,6451892020,7517241806,7518291084,7518298260,7518300749,7524593479,7524596983,7525630345,7525634353,7525637750,7525642055,8590991574,8592046535,8596230375,8596235875,8599373366,8599375460,8599375867,8599382709,8599383025,8599383644,8599384980,9664728048,9667884240,9668932816,9672077772,9673116683,9673119657,9673120310,10746858278,10746859735,10746865152,11812209029,11812217823,11812219826,11813264558,11817458664,11819557203,11820607894,11820609163,12893293269,13959698236,13968081833,13968082260,13968082426,13968085960,13968087804,13968089256,13968091311,13968094872,13968096580,15033436622,15033441052,15040782977,15041827713,15041827764,15041829003,16111386053,16112423846,16115567210,16115569281,16115569879,16115575440,16115578403,17189308973,17189309758,17189312683,17189318072,17189318666,18254668367,18263055280,18263057081,18263057795,18263058410,18263062698,18263064303,19328411422,19329462518,19336790985,19336791395,19336798437,19336799426,19336802632,19336803308,19336804899,20409495547,20410533655,20410534586,20410539741,20410541250,20410541867,21484273754,21484273812,21484274717,21484276758,21484277889,21484278011,21484279529,21484284870,21484286837,22554876763,22558017642,22558017912,22558018143,22558018391,22558020467,22558022491,22558025566,22558028712,22558029456,23631757339,23631759914,23631760967,23631761089,23631761434,23631761852,23631762063,23631764454,23631765113,23631765878,23631766636,23631767583,23631769982,23631770931,23631771947,23631772507,24705499478,24705503193,24705505114,24705505329,24705506239,24705508103,24705508970,24705509224,24705512449,24705513005,24705514945,25779241221,25779241272,25779242545,25779243060,25779243227,25779244735,25779245310,25779245527,25779245712,25779246120,25779246628,25779247147,25779250584,25779251028,25779251187,25779252538,25779254501,25779254525,25779255966,26852985733,26852985921,26852987062,26852988652,26852990210,26852990462,26852990874,26852991357,26852991520,26852991526,26852992200,26852992866,26852993393,26852994502,26852995798,26852996529,26852996708,26852997981,26852998865],"groups":{"stable10":[18263064001,25779246406,21484279527,19336801551,2156923846,26852997362,24705501061,20410544268,15041837791,18263058280],"mid10":[17189306851,26852993393,16115569987,20410541867,22558024948,22558026923,24705512449,24705514871,23631762028,25779250627],"unstable10":[10746859735,21484273812,23631769982,17189318072,16115578403,16115575440,4304416089,16115569281,13968085960,13968081833],"top10":[18263064001,25779246406,21484279527,19336801551,2156923846,26852997362,24705501061,17189306851,20410544268,15041837791]}},"antonym-0050":{"singles":[1049311,1051090,1051376,1056751,1057778,1058349,1058893,1060739,1063982,1064908,2097690,2098310,2098533,2099475,2099595,2099993,2100315,2100396,2101220,2102480,2102510,2102963,2103268,2103391,2103512,2105343,2105611,2105641,2107687,2108862,2108987,2111336,2112115,2112267,2112974,3146355,3152308,3152526,3154559,3157547,3158253,3158767,3162009,4201383,4208866,5244999,5246239,5247039,5248996,5249445,5249496,5251562,5251902,5251939,5254068,5254715,5254952,5256872,5257244,5257368,5258531,6296482,6304460,7340871,7344920,7346836,7348242,7348726,7348803,7350158,7350280,7351626,7351867,7354271,8397302,8397581,1074797945,1074800531,1074802776,1074804505,1075839496,1075840157,1075840593,1075840811,1075841556,1075845720,1075846508,1075846605,1075847202,1075847773,1075850252,1075851140,1075852015,1075852168,1075853113,1075855132,1076888964,1076890768,1076890997,1076894917,1076901588,1077937350,1077938169,1077943673,1077945070,1077948809,1077951350,1078987535,1078987702,1078990523,1078991995,1078993646,1079000609,1079000799,1079000831,1080037683,1080046479,1080048492,1081090571,1081094692,1081094846,1081095645,1081095791,1081097078,1082134502,1082138209,1082139374,1082141180,1082143910,1082146138,1082146559,2148533673,2148544069,2149581139,2149581226,2149582241,2149584183,2149584712,2149585457,2149590784,2149591264,2149592398,2149593910,2149595755,2150629715,2150640796,2151693618,2152728449,2152728482,2152729634,2152735411,2152737706,2152742869,2155883889,3223326389,3223329071,3223338823,3224379700,3224380409,3224382408,3224383927,3224387190,3225420105,3225424091,3225427029,3225430329,3225431555,3226479293,3226483980,3227528279,3228580790,3229614657,3229617241,3229619717,3229620179,4297068680,4297071857,4297073661,4297075523,4298113372,4298115818,4298115914,4298116259,4298116668,4298117035,4298117125,4298120317,4298120433,4298120753,4298122158,4298122723,4298124426,4299165156,4300211479,4300215634,4300220840,4300225002,4300225448,4300225782,4301263821,4301272068,4301272580,4302314112,4302317343,4303362562,4303368083,5369761688,5370807254,5370817186,5370822048,5371854978,5371855024,5371859199,5371864085,5371864630,5371866737,5371866815,5371867729,5372916926,5373967987,5375001168,5375009072,5375010575,5376062654,5377108995,5377111230,6443504036,6444560210,6444563658,6445598939,6445599415,6445601247,6445608786,6445610902,6445612310,6447696091,6447696513,6447703188,6447706241,6447706657,6447707521,6447707723,6447709803,6447709839,6449792896,6449793344,6449795718,6450841986,6450846740,6450850120,7519342595,7519346487,7519349364,7521438747,7521444009,7523544312,7524583694,7524584475,7524589367,7524591638,8593083256,8594143282,8595179114,8595181166,8598323397,8598338824,9666826144,9668923153,9668923841,9668924512,9668931123,9671016726,9671020084,9671021806,9671024117,9671027713,9671031117,9672065089,9672066660,9672068660,9672070180,9672072805,9672073764,10738473922,10740568112,10740574258,10742665388,10742666605,10742669421,10742671729,10742672804,10742673751,10745811533,10745817362,11816406488,11816413173,12892242015,12892252360,12893300442,13967042249,13967045479,15037634618,15039737634,15040775861,15040781134,15040781332,15040782339,15040786311,16111373554,16111379537,16111380546,16114517994,16114519693,16114521624,16114525819,16114526370,16114528733,16114531428,17185117960,17185121870,17186171957,17188258834,17188259027,17188261662,17188262552,17188265639,17188270880,17188271260,17188272281,18255718726,18262001150,18262003759,18262004718,18262010033,19332597166,19332600555,19332604480,19332608783,19335754177,20405295845,20406343338,20406344361,20409486893,20409489145,21480080814,21483225165,21483226542,21483232290,21483234299,21483236522,22556969083,22556972468,22556977626,23630709475,23630710190,23630711492,23630713124,23630718766,23630724171,23630725091,24703404576,24704453000,24704453117,24704453497,24704453791,24704456491,24704461669,24704464707,24704466281,24704466786,25777144284,25778193611,25778196732,25778197350,25778197516,25778197671,25778197791,25778198832,25778199792,25778200014,25778203119,25778203226,25778203320,25778205158,25778205925,25778207096,25778207258,25778207690,25778208104,26851934536,26851935690,26851937559,26851937956,26851938873,26851939292,26851941591,26851942191,26851944185,26851945986,26851946683],"groups":{"stable10":[2152731998,1078988149,2101228,19335743271,20409486660,4300220840,3226469617,3226482985,21483225538,23630710190],"mid10":[15040781889,19335747693,5373957859,22556978039,1078998594,18258864454,23630719108,9672072805,5245680,7524583694],"unstable10":[9672065089,17188259027,13967045479,16114519693,20409489145,3226483980,7519346487,4300215634,1082143910,2150640796],"top10":[2152731998,1078988149,2101228,19335743271,20409486660,4300220840,3226469617,3226482985,21483225538,23630710190]}},"twohop-0040":{"singles":[1049054,1049573,1051223,1053288,1054654,1057065,1060464,1061186,1061274,1062570,1063114,1064491,2097420,2103095,2107401,2108987,2110156,2112528,3149388,3150092,3150785,3153515,4194353,4194386,4194727,4194958,4195709,4196151,4200665,4202793,4202918,4204177,4204895,4206814,4207370,4207450,4208073,5244082,5244899,5245069,5245137,5246021,5246327,5250207,5251248,5251902,5253126,5253745,5256798,5259010,6294304,6304376,7348264,8388746,8391673,8395029,8395523,8397634,8398785,8399001,8399721,8400808,8402106,8403163,8404023,9437915,9440320,9441561,9449931,10486115,10487833,10488128,10489016,10489272,10490058,10490751,10490975,10491118,10491220,10494454,10495240,10496742,10498072,10499748,10501258,10501411,12594389,1074792802,1074793535,1074802515,1074802643,1074803398,1075840710,1075851098,1075854630,1077939889,1077945425,1077952328,1078987283,1078989962,1078997405,1080045429,1083194507,1084230410,1084231029,1084231563,1084239701,1084241373,1084243153,1084243489,1085277481,1086325663,1087383749,1087385859,1087387764,2148540737,2148543549,2148547832,2148548094,2149590321,2150639929,2151687164,2152734615,2152737012,2152737513,2152738277,2152740997,2152742539,2155873993,2155877940,2155878396,2155887779,2156934042,2157969755,2157974563,2157979120,2157979469,2157980297,2157983020,2161119455,2161127827,3223326534,3223329460,3223329760,3223333917,3223334871,3223335467,3226468617,3226474692,3226474860,3226475158,3226476869,3226477857,3229628089,3230663224,3230663369,3230667840,3230668822,3230669877,3231717124,3234858142,3234858584,3234862918,3234868946,3234872246,4296021163,4296024824,4296025629,4297065045,4297065150,4297068670,4297070177,4297073402,4297074984,4297077061,4300211195,4300214187,4300215464,4300223698,4300224166,4300224263,4301274132,4303360226,4303361991,4303369474,4304410385,4304413426,4304414179,4305454001,4305457354,4305457423,4305459461,4305469114,4307553407,4307555396,4308602791,4308605732,4308607461,4308609703,4308613656,4308614164,5369765185,5370806449,5370807959,5370810514,5370815321,5370817099,5373953145,5373955192,5373961123,5377107282,5378146559,5378151880,5378156812,5378162589,5379194970,5379195845,5379198184,5379199945,5379205388,5381293273,5382345384,5382346428,5382354525,5382355041,6444553131,6444555825,6444562118,6445601547,6447695541,6447696091,6447699264,6447700932,6447705204,6447709498,6450847327,6451894781,6451895548,6452940421,6452940552,6452946569,6452947297,6452950101,6452952799,6456083050,6456085510,6456097481,7518299902,7521437179,7521438747,7521439056,7521441128,7521442465,7521447573,7521450410,7525634239,7525636836,7525641112,7525643271,7526679999,7526682624,7526682808,7526689762,7526689820,7529825301,7529826194,7529831100,7529833369,7529834518,7529836060,7529838235,8592039418,8592040549,8595185337,8595188612,8595191045,8599380598,8599388039,8600423587,8602523966,8603567161,8603567207,8603570324,8603571099,8603573811,8603578945,8603580440,8603581120,8603581287,8603581690,9664738475,9668934386,9674163616,9674166181,9677308017,9677309115,9677309615,9677311680,9677312278,9677313274,9677313614,9677314575,9677315873,9677319390,9677322994,9677323964,10742668519,10747906566,10750004690,10751051837,10751057808,10751058705,10751059832,10751064307,11812219826,11816419157,11821660421,11821660969,11824802659,11824807765,12885962957,12898546215,12898549678,13963901047,13969132487,13972289682,15042878405,15042880623,15046018691,15046024516,15046026270,15046027370,15046030687,15046031518,16116623590,16116625587,16119763606,16119767701,16119769840,16119775170,17185120421,17190358816,17190369192,17192457110,17193506155,17193514169,18258857419,18258868413,18267248317,18267251745,18267257443,19337848760,19340988101,19340988386,19340999458,20414730823,20414731331,20414735359,20414738016,21488471293,21488471602,21488471650,21488480429,21488480494,22562213583,22562215043,22562222817,23635956289,23635956367,23635959303,23635963900,23635965235,23635966340,24709693673,24709693716,24709696455,24709698413,24709700852,24709701030,24709701242,24709701895,24709708003,25783435674,25783435740,25783436631,25783436755,25783438082,25783439136,25783440150,25783440648,25783440911,25783442364,25783445632,26857178764,26857180756,26857181805,26857184538,26857187267,26857187333,26857189113],"groups":{"stable10":[20414739510,26857185994,19340998400,17193505686,3226469750,23635963900,4300225556,5373957820,25783439036,25783448541],"mid10":[18267253243,15046026270,18267257443,16119769840,19340988044,3226468617,3227517193,9668924971,16119763606,16119767701],"unstable10":[5382346428,9677322994,16119775170,15046018691,6456097481,7529836060,10751058705,6447699264,17192457110,9677309615],"top10":[20414739510,26857185994,19340998400,17193505686,3226469750,23635963900,4300225556,5373957820,25783439036,25783448541]}},"add-0072":{"singles":[1048665,1048829,1049054,1049275,1049366,1049564,1051300,1051686,1052059,1053532,1053770,1054289,1054692,1054936,1055855,1056130,1057250,1058213,1058323,1058369,1060286,1061181,1062928,1063176,1063231,1063329,1063893,1064080,1064084,1064170,1064210,1064227,2097420,2097455,2097630,2102117,2107503,2109555,2113322,3149500,4195881,4207882,5249186,6294086,6294300,6294429,6294836,6295398,6295501,6299070,6300482,6300555,6302970,6304147,6304446,6305652,6306741,6307397,7342473,8404720,9437384,9437946,9439814,9442050,9442481,9442647,9445304,9446496,9446923,9447563,9451754,9452322,9452469,9452472,1074791361,1074793007,1074793495,1074794543,1074795191,1074796323,1074797500,1074798080,1074801451,1074802931,1074803174,1074803713,1074803847,1074804677,1074805069,1074805459,1074805650,1074805996,1075840226,1075840710,1075843767,1075847094,1076901695,1077947179,1078986169,1078995755,1078998981,1080038071,1080041516,1080042535,1080043050,1080047417,1082130666,1082130678,1082141483,1083180473,1083183292,1083183799,1083183937,1083184912,1083190044,1083190059,1083191792,1083192090,1083193145,2148532631,2148533152,2148536112,2148539439,2148546927,2148547905,2148548368,2148548399,2149583048,2149587744,2149592564,2149594549,2152727691,2152729559,2152732632,2153778888,2153782530,2154824318,2155874720,2155880839,2155886203,2156921019,2156923894,3222274421,3223323179,3223331179,3223333478,3223335221,3225431401,3226476591,3226478190,3227526812,3227527446,3227528451,3227529861,3229624156,3230662958,3230669190,3230673935,4296016391,4296018599,4296019976,4296020981,4296023524,4296023639,4296024808,4296026768,4296029415,4296030251,4297065094,4297066182,4297067175,4297069557,4297071814,4297074378,4297074670,4297079305,4297079704,4298126567,4298128280,4299176457,4300212903,4300222814,4300226526,4301261201,4301262341,4301265905,4301273143,4301273609,4302316755,4303362934,4303365678,4304404777,4304409073,4304414913,5369770335,5369773510,5369773853,5370808943,5370814506,5370817841,5370822086,5375003028,5377098185,5377107794,5377110658,5377112257,5378147454,5378148571,5378152413,5378156134,5378156619,6443502114,6443502320,6444555825,6448744667,6448754988,6450851478,6450853508,7518298260,7520390171,7521438705,7521441772,7523540995,7524586975,7524588200,7524592948,7525633051,7525641474,7525642055,8590991574,8592034843,8592044894,8592046535,8596229147,8596237725,8596241512,8598326185,8599373217,8599373366,8599374875,8599376103,8599381534,8599382709,8599384926,8599386891,9664728048,9664738475,9669971482,9669981392,9672070255,9672077772,9673116360,9673124179,9673127120,10738473620,10738480990,10745812559,10746855452,10746858614,10746859735,10746866672,11812209029,11812224962,11813264558,11817458664,11819557203,12887011637,12893301564,13959698236,13964948306,13965986987,13968082260,13968082308,13968082426,13968084506,13968085960,13968089256,13968091311,13968092300,13968092865,13968096580,15033436622,15037637249,15040775631,15040781486,15041827120,15041827713,16113477473,16115565436,16115569987,16115575440,16115576493,16115578403,16115579184,17181976513,17189309148,17189309758,17189314769,17189315269,17189318483,17189318666,17189322730,18257820011,18263055280,18263057081,18263059207,18263064303,19328411422,19329462518,19336790985,19336795898,19336796354,19336798773,19336799153,19336801551,19336802226,19336804793,19336805422,20405301076,20409494780,20410534346,20410534620,20410541250,20410544268,20410548190,21484276758,21484279527,21484282474,21484283922,22558017915,22558021638,22558021719,22558022037,22558024638,22558025566,22558029456,23631757546,23631758684,23631759967,23631760074,23631762063,23631767343,23631770129,23631770931,23631771947,23631772716,24705499193,24705499478,24705500683,24705501023,24705501061,24705501243,24705502416,24705502539,24705503193,24705503553,24705504052,24705505103,24705505725,24705506718,24705507754,24705508793,24705509716,24705510319,24705513005,24705513486,24705514765,24705514871,25779241220,25779242637,25779242724,25779243227,25779243251,25779243924,25779244735,25779246120,25779250459,25779250909,25779251028,25779251187,25779251752,25779252379,25779252763,25779254501,25779254791,25779254856,25779255655,25779255679,25779256959,26852987536,26852988462,26852988652,26852990099,26852990210,26852990462,26852990874,26852993560,26852996708,26852997668,26852997930],"groups":{"stable10":[26852998365,21484279148,26852984427,24705501061,20410546262,25779255655,21484282474,2156923846,15041837791,18263064001],"mid10":[17189306851,25779257212,16115569987,19336798437,23631770129,20410541867,25779256478,24705505856,23631767343,24705514871],"unstable10":[10746859735,17189322730,17189315269,25779243924,13968092300,17189309758,18257820011,15041827120,12893301564,16115578403],"top10":[26852998365,21484279148,26852984427,24705501061,20410546262,25779255655,21484282474,2156923846,15041837791,18263064001]}},"antonym-0026":{"singles":[1048930,1050940,1052012,1053399,1053650,1056314,1056388,1056973,1060776,1061035,1061948,1062496,1064198,1064637,2097247,2097341,2097552,2097659,2098189,2098852,2099375,2099587,2099824,2100145,2100360,2100625,2100728,2101086,2101203,2101241,2102162,2102486,2102968,2103268,2103285,2104539,2104918,2105437,2105766,2106366,2106472,2107025,2107940,2108027,2108674,2108781,2108987,2109196,2109352,2109446,2109899,2109985,2111039,2111052,2112025,2112282,2112960,2113322,2113328,2113430,3148909,3151545,3151793,3157113,3157563,3157674,3157928,4194624,4196245,4196274,4196427,4196818,4204329,4206504,4206982,4207308,4209969,5243587,5244140,5244813,5245648,5246167,5246168,5246324,5248177,5248545,5248996,5250218,5250580,5251858,5252450,5253544,5255492,5256057,5256725,5257435,5257827,5258565,5258634,6295311,7344771,7354997,8389001,8390549,8391214,8399393,8400229,8401286,8404957,1075840584,1075842637,1075844048,1075847298,1075847806,1075851119,1075851469,1075852083,1075853057,1076888418,1076888964,1076890130,1076890768,1076891394,1076897493,1077938183,1077941686,1077947336,1078987914,1078988592,1078989350,1078991544,1078993027,1078993609,1078993889,1078999602,1080046479,1081093328,1082131654,1082131844,1082138706,1082141180,1082141904,2148534076,2149581121,2149584490,2149587325,2149589012,2149590592,2149591661,2149592398,2149594322,2149595958,2149596761,2150630079,2150632311,2150632551,2150632761,2150634845,2150635919,2150636245,2151678886,2151689364,2152728697,2153778231,2153778522,2153782181,2153788051,2153791177,2154825190,2154839100,2155873190,2155876686,2155880718,2155882926,3224371539,3224372092,3224372388,3224372552,3224374965,3224375691,3224375731,3224377776,3224379002,3224379005,3224379162,3224379925,3224380409,3224382912,3224385487,3224385959,3225419882,3225430329,3226468977,3226476255,3226478009,3226480715,3226483131,3227517846,3227520052,3227528279,3228571442,3228575780,3228581559,3229614186,3229615503,3229618108,3229618600,3229619717,3229628124,4297071857,4298115818,4298115914,4298116259,4298116668,4298116905,4298119232,4298120317,4298120433,4298122781,4298127009,4298127730,4298127881,4298128971,4299165156,4299171615,4299174426,4300216532,4300217677,4300218852,4300219627,4300221990,4300222299,4300223984,4300225216,4301263598,4301268167,4301268506,4302316743,4302322200,4303359460,4303363313,4303365919,4303366232,4303370885,5371855830,5371859199,5371861205,5371862845,5371863030,5371864085,5371864630,5371867871,5373952750,5373956249,5373957942,5373958201,5373962870,5373967827,5375014078,5376063069,5377104167,5377109639,5377111880,6443514051,6445597323,6445601247,6445607515,6445607966,6446653976,6447696091,6447698129,6447701251,6447704262,6447706241,6447707723,6447709009,6448744526,6448745451,6448745739,6448748771,6448749827,6448756299,6449791952,6449795075,6449807160,6450841472,7517247085,7517250114,7519343022,7522487323,7522496915,7523535353,7523538771,7523544241,7524587347,8593092700,8593093512,8595180571,8595185409,8595191022,8596229430,8597277158,8597281620,8597288954,8598325734,9664738475,9664740811,9668932816,9669972769,9669975541,9669976612,9671020448,9671022972,9671025265,9672072693,10738473620,10738479048,10738480990,10745817138,10745817362,10745820093,11816415816,11817462104,11817464223,12885962957,12893300260,12893300442,12893300936,13965994097,13967040035,15037628875,15037634241,15037643073,15039729272,15040777848,16111374242,16112421031,16112422590,16114517794,16114522418,16114526515,16114529876,17185114616,17188259027,17188270880,17188271097,18262001150,18262001993,18262008653,18262010028,18262010497,18262013763,18262014183,19332605825,19335749980,19335750383,20406337630,20408439746,20409486383,20409488322,21481133294,21482181870,21483230421,21483234299,21483239652,21483241112,22553832555,22556968576,22556969311,22556972026,22556972468,22556977767,23627563310,23630719108,24704454480,24704459845,24704460176,24704461444,24704464910,25778192430,25778197091,25778197614,25778200687,25778201882,25778205694,25778205925,25778207756,25778208452,26851934792,26851939117,26851939978,26851940356,26851941297,26851941978,26851943866,26851947296,26851947418,26851950128,26851950251,26851950462],"groups":{"stable10":[24704464910,15037637943,26851948905,25778197091,18258861486,1078997696,22556972026,20409488322,2152728424,24704466133],"mid10":[22556968576,26851934792,19335754198,18262013763,18262001993,3226476255,16114517794,16114525819,16114518806,20409486383],"unstable10":[21483239652,24704459845,12893300260,3229619717,8400229,16114526515,16112421031,11817464223,5245648,9669976612],"top10":[24704464910,15037637943,26851948905,25778197091,18258861486,1078997696,22556972026,20409488322,2152728424,24704466133]}},"twohop-0093":{"singles":[1048931,1049013,1049054,1050423,1050765,1051300,1052357,1052830,1053288,1053945,1054692,1056067,1056268,1056584,1056739,1057250,1060867,1061186,1061578,1063114,2100010,2106724,2106891,2108087,2108987,2112528,3150092,3155501,4194353,4194727,4195851,4196186,4196493,4198484,4198619,4199193,4199585,4200691,4201708,4202199,4202467,4202918,4203300,4204408,4204895,4205440,4206234,4207302,4207370,4207450,4207743,5244167,5244396,5244727,5245069,5245137,5247384,5247635,5249249,5252551,5253126,5256798,5257210,6302841,8390623,8390955,8394128,8397287,8399721,8401150,8402136,9446210,9453362,10487254,10487949,10489822,10490208,10490954,10490975,10491876,10493292,10494169,10494782,10496295,10497470,10497606,10499797,10501286,11545711,12583904,12590866,12592394,12594389,13634002,13647432,1074793420,1074795742,1074798132,1074800491,1074802515,1074803398,1075847094,1075854630,1076896216,1077950098,1077950845,1078987283,1078989962,1078993946,1078994139,1080037146,1082135052,1082137176,1082141471,1084231195,1084232782,1084233988,1084235316,1084235611,1084238876,1084240120,1084242333,1087378681,1087381181,1087382884,1087383749,2148537356,2148540566,2149589840,2149592539,2149595296,2150639929,2151687164,2152729333,2152733473,2152737012,2152738277,2152738386,2152741908,2155873993,2155879674,2155886012,2155888638,2157974772,2157976754,2157977711,2157980297,2157981550,2157985126,2160066781,2160080303,2161127827,2161129053,2161130336,3223323368,3223326534,3223326972,3223327517,3223329460,3223331563,3223331769,3223333095,3223336668,3223336801,3223338656,3226468617,3226469553,3226477857,3226483308,3227517193,3230663369,3230667649,3230669877,3230673673,3230678203,3231714338,3231717124,3233810405,3233823219,3234858142,3234858622,3234860365,3234864376,3234868459,3234869477,4296021163,4296025629,4297065045,4297065094,4297067199,4297073402,4297073891,4297076654,4297077061,4297078385,4297078395,4297078806,4299161949,4300214187,4300215464,4300215984,4300225033,4301274132,4301274341,4303360271,4303369279,4303369474,4304412527,4304417620,4304419243,4305453184,4305454001,4305459693,4305460892,4305463239,4305467913,4305468915,4307550708,4308601650,4308603942,4308605570,4308607461,4308608136,4308612908,5370806449,5370807959,5370820574,5378146559,5378151080,5378155329,5378162589,5379194970,5379197692,5379202823,5379203106,5379204080,5379208369,5379211016,5382341247,5382343839,5382345384,5382346428,5382347528,6443504036,6444552288,6444553131,6444555825,6444556594,6444561116,6444561744,6447696091,6447697554,6447699264,6447700932,6447708873,6450848956,6451888650,6451891752,6451894216,6451894781,6451899388,6452937097,6452938971,6452939293,6452940407,6452946222,6452951819,6453990478,6456083899,7517248100,7518304242,7520390480,7521441128,7521441790,7521442465,7525634239,7525636836,7526682808,7526692340,7529825716,7529826194,7529830551,7529830906,7529831100,7529832331,7529833887,7529838068,8595179153,8595181716,8595185337,8595186941,8599380598,8600421879,8600423197,8601471773,8603567161,8603567607,8603568684,8603570324,8603580440,9674163616,9677308017,9677308233,9677309115,9677309615,9677313579,9677315681,9677317276,9677318335,9677318412,10738473620,10738479048,10742668519,10742672260,10751051837,10751054571,10751059832,10751063472,11816410710,11821654299,11824807765,12897499463,12898549678,15042873830,15046018691,15046024516,15046026270,15046027370,15046028933,15046030648,15046030687,16111376659,16111383983,16116615227,16116628250,16119763606,16119764103,16119767701,16119770809,16119773889,17185120421,17185126148,17192457110,17193504054,17193514169,17193516384,18258868413,18264107890,18266202261,18267251372,18267251745,18267253783,19340984751,19340986318,19340987803,20414730823,20414731244,20414731331,20414733228,20414734938,20414735359,20414739510,20414740686,21488469936,21488475918,21488481222,21488483089,22562217389,22562221064,22562223275,22562224476,23635954170,23635955340,23635961678,23635962745,23635964607,24709695480,24709700852,24709703472,24709703764,24709707756,24709708003,24709708304,25783435453,25783435658,25783438589,25783439036,25783439129,25783440648,25783441263,25783445231,25783448754,25783450009,25783450958,26857177409,26857178764,26857188084,26857191430,26857192209,26857192309],"groups":{"stable10":[20414739510,3226469750,4300225556,19340998400,5373957820,17193505686,23635963900,25783448541,25783451386,26857187609],"mid10":[3226468617,15046026270,4300225033,3227517193,4300215464,7521450410,16119763606,16119767701,10751064307,19340988044],"unstable10":[7529833887,5382346428,5382345384,7521441790,15046018691,1078987283,4308603942,20414733228,15046030648,17192457110],"top10":[20414739510,3226469750,4300225556,19340998400,5373957820,17193505686,23635963900,25783448541,25783451386,26857187609]}},"add-0148":{"singles":[1048829,1049366,1049929,1053399,1053714,1053873,1053895,1054006,1056087,1056130,1056674,1057250,1057349,1058174,1058265,1058323,1058628,1059088,1059426,1061181,1061592,1061845,1062124,1063002,1063114,1063231,1063691,1064170,1064210,1064759,1064800,2097630,2104112,2106925,2106941,2108987,2110641,2111062,3149500,4195972,4207882,5250687,5250970,5255884,6293042,6294023,6294542,6295398,6295873,6295995,6300904,6302515,6303291,6306551,6307626,7347225,7347547,8394808,9437767,9438365,9439814,9442481,9443531,9446210,9446660,9448792,9449019,9450852,1074791126,1074792261,1074793007,1074794399,1074797500,1074798080,1074800829,1074802931,1074803174,1074803713,1074804646,1074805069,1074805081,1074805596,1074805614,1074805996,1075840226,1075847094,1075851098,1076887798,1077936362,1077945898,1077949493,1078984950,1078986169,1078998981,1080038071,1080041918,1080042328,1080042535,1080044316,1080045643,1080049539,1082130752,1082131897,1083183799,1083183937,1083189445,1083190044,1083192090,2148532451,2148533152,2148534929,2148535855,2148536627,2148537902,2148539439,2148544072,2148546761,2148548368,2148548399,2149582629,2149589352,2149591176,2149593144,2149594337,2149594825,2149595296,2150638672,2150645650,2151691899,2152731154,2152735461,2152735913,2152741350,2153775291,2153776926,2153778888,2153780815,2153782530,2153790293,2154830854,2155872913,2155881644,2155886203,2155888208,2156922143,2156925458,2156926859,3223322686,3223323179,3223325061,3223333478,3223333903,3223334249,3223334532,3223336198,3225422981,3225431401,3226469538,3226470724,3226472586,3226482501,3227520128,3227521238,3227525668,3227527660,3227531846,3230662691,3230662958,3230663528,3230665817,4296016391,4296016478,4296018599,4296019976,4296022709,4296023524,4296024808,4296025843,4297065146,4297065290,4297066182,4297069557,4297074378,4297074670,4297078529,4298126567,4298128280,4299172225,4300214054,4301262341,4301263785,4301270739,4301273894,4302314416,4302315386,4303358748,4303370761,4304406747,4304407071,4304409073,4304416211,4304419337,4304420489,5369758019,5369770833,5369773510,5369773853,5370808943,5370817841,5372907993,5373954267,5375003961,5376062494,5376064387,5377106776,5377107794,5378148756,5378152413,5378155285,5378156134,5378156619,6443507750,6443509547,6443514570,6444561706,6444562401,6448744667,6450841482,6450849062,6450849122,6451888448,6451890395,6451891613,7517244443,7517247085,7518291084,7518291589,7520390171,7522490348,7524584475,7524594034,7525630077,7525630345,7525631467,7525632997,7525633167,7525634353,7525645067,7525646315,8590991574,8592044894,8595180571,8597277723,8598334877,8599375867,8599382709,8599383025,8599384371,8599384980,8599385453,8599386891,9671029968,9673116360,9673120261,9673120310,10738473620,10738473922,10738477749,10745809738,10745812559,10745814986,10746856790,10746865152,10746871797,11812209029,11812224962,11813273050,11817458664,11818505753,11819549108,11819557819,13967039228,13968082260,13968084493,13968085960,13968087804,13968091878,13968092300,15041827683,15041827764,15041829003,15041831095,15041832407,15041832861,15041837791,16114527455,16115569281,16115569879,16115572811,16115575440,16115578403,16115580230,17181976513,17184069390,17189306851,17189309758,17189312683,17189318072,17189318666,17189320115,17189322447,17189322730,18254668367,18257808892,18263054352,18263057081,18263058410,18263061059,18263061093,18263062698,19329462518,19336790985,19336799153,19336804899,20410533655,20410534586,20410539118,20410542131,20410544345,21483227621,21484274717,21484278101,21484282134,21484286812,22551732856,22554876763,22558018196,22558020467,22558025576,22558025634,22558026923,22558027038,22558027334,22558028712,22558029456,22558030366,23631757353,23631761089,23631762327,23631765878,23631767343,23631768904,23631769982,23631772716,24705499193,24705499860,24705500176,24705501023,24705502416,24705502541,24705504029,24705504052,24705504324,24705505558,24705505725,24705508103,24705510319,24705510568,24705511401,24705514871,25779241220,25779242637,25779243251,25779244478,25779244735,25779245655,25779247147,25779249176,25779250584,25779254525,25779255650,26852983870,26852984601,26852985813,26852988462,26852988652,26852989108,26852989597,26852990749,26852990874,26852991357,26852991520,26852991812,26852992200,26852995555,26852995639,26852996708,26852997370,26852998593,26852998704],"groups":{"stable10":[21484280594,19336805422,24705505558,23631772716,2156923846,15041837791,20410544857,21484276758,19336802106,9439237],"mid10":[25779251599,26852989108,17189306851,26852991304,23631757353,24705514871,24705513157,17189318666,13968091311,23631767343],"unstable10":[22558027038,13968092300,23631769982,4304416211,7525634353,16115572811,26852983870,21484274717,26852991520,24705500176],"top10":[21484280594,19336805422,24705505558,23631772716,2156923846,15041837791,25779251599,20410544857,26852989108,21484276758]}},"antonym-0112":{"singles":[1048969,1049700,1054475,1055536,1055920,1057506,1061580,1064791,1064908,2097507,2097576,2099341,2099373,2099693,2100146,2100408,2100462,2102894,2102920,2103573,2104534,2104897,2105846,2106178,2106179,2106317,2106548,2106750,2107585,2107896,2108399,2109380,2109722,2109726,2110751,2110991,2111068,2111107,2111189,2111436,2112607,2112650,3146206,3146897,3147619,3149549,3150657,3151218,3151627,3152609,3153736,3157134,3157928,3160290,4197427,4200049,4201707,4203714,4204339,4204954,4210072,5246136,5251043,5255192,7343027,7345961,7346581,7347030,7351098,7352036,7353987,7354182,7354835,7355258,8389732,8400475,8401431,1074791650,1074791973,1074796570,1074796894,1075839125,1075841805,1075842847,1075843791,1075843973,1075844233,1075846708,1075852681,1075854069,1075855118,1076888513,1076889200,1076889358,1076890190,1076892267,1076893057,1076893093,1076893211,1076893768,1076894491,1076895290,1076896587,1076897019,1076898393,1076898937,1076900328,1076901689,1076902130,1076902409,1076902764,1076903518,1077943586,1077947704,1080043852,1082132080,1082136648,1082138705,1082139969,1082140400,1082142210,1082146447,2148537783,2148539567,2148541140,2148542439,2148543149,2148544041,2148544836,2148548474,2149581603,2149582225,2149582272,2149582707,2149582969,2149586530,2149587831,2149591728,2149592214,2149593493,2149595541,2149596063,2149596591,2150629657,2150633004,2150636453,2150639504,2150640046,2150640096,2150640562,2150642323,2150644370,2152732268,2152735980,2152736173,2155872537,2155874747,2155882714,3222279479,3222281519,3222284559,3223325441,3223329302,3223331949,3223335896,3223337768,3224372209,3224372342,3224374361,3224375786,3224376823,3224378220,3224378724,3224381823,3224382418,3224382551,3224384941,3225423884,3225430052,3226469027,3226470839,3226473010,3226473332,3226477955,3227524843,3227531215,3227532819,3228566622,3228575951,3229617311,3229621333,4296022265,4296031018,4297066284,4297067583,4297072775,4297075378,4297076128,4297077510,4297080118,4297080137,4298116332,4298117992,4298119988,4298121519,4298124355,4298125106,4298125449,4298125847,4298128102,4300211974,4300214816,4300217585,4300223938,4302311903,4302313508,4303366271,4303367950,4303368135,5369769880,5369770833,5370807361,5370810521,5370812473,5370813730,5370815703,5370817608,5370822265,5371855192,5371857533,5371858554,5371858871,5371859607,5371859953,5371862505,5371865521,5371866038,5371866184,5371867697,5371870053,5377111230,6444548619,6444549977,6444550363,6444553490,6444556743,6444557100,6444557300,6445599723,6445599835,6445602882,6445604174,6445606427,6445609449,6445609608,6447698566,6448744320,6449793243,7517247085,7518292290,7518294269,7518301134,7518303124,7519342605,7519345080,7519346095,7519346804,7521440866,7521441619,7521450410,7522498986,8590986983,8592031764,8592044659,8592045870,8593080340,8593083330,8593084222,8593087422,8593087509,8593090579,8593094508,8594131303,8595178714,8595179879,8598331048,8598336870,9664728048,9664728561,9664733762,9664739166,9665773691,9665774022,9665780017,9665780453,9666822470,9666823788,9666828956,9666830318,9666836887,9666836900,9671024229,9671031308,9672065089,9672072693,10738473922,10738477749,10739516364,10739525649,10740566258,10740572532,10745811533,10745820540,11812217823,11812219573,11814312549,11814313134,11814314159,11814314811,11816412230,12887001669,12888049245,12888054352,12892252551,12893300442,13961793854,13964951236,13967035224,13967038996,13967039013,13967041924,15033450076,15034488064,15035536535,15039729272,15040776896,15040781332,15040782347,16108239475,16109282141,16109284591,16114517794,16114517994,16114519693,17188272281,17188273967,18255712230,18262007383,18262009499,18262011836,19329451475,19335743704,19335745340,19335755298,19335755441,20403193744,20408445694,20409484989,20409496293,21476939442,21476948219,21476948526,21482187789,21483231001,21483232871,21483235650,21483238071,21483240781,21483241387,22555920528,22556978055,22556978213,22556982656,22556982948,23630712386,23630719239,24704454779,24704454911,24704462076,24704463398,24704464847,24704465313,24704466159,25777158971,25777159390,25778192434,25778194778,25778196210,25778197078,25778201631,25778202968,25778205302,25778205532,26851934792,26851940927,26851946918,26851947418,26851949064,26851949190,26851950128],"groups":{"stable10":[25778206156,25778194778,19335755107,23630720669,22556980417,25778207547,25778205941,16108236015,20409488322,5369761688],"mid10":[19335743271,26851949190,1082146447,6446647195,19335755441,16109284591,23630719239,20409493283,3223329302,7519340156],"unstable10":[17188273967,9672065089,9666828956,19335755298,5370810521,21483241387,26851934792,22556982948,3224382551,20409496293],"top10":[25778206156,25778194778,19335755107,23630720669,22556980417,25778207547,25778205941,16108236015,20409488322,5369761688]}},"twohop-0010":{"singles":[1049573,1050765,1050983,1052658,1053185,1053569,1053791,1056674,1056739,1058213,1059226,1060464,1060762,1060804,1060867,1060888,1061177,1061186,1061274,1061578,1064491,1064763,2103095,2107401,2110110,2110156,3155501,4194727,4194963,4195851,4196151,4198130,4200351,4200725,4202199,4204164,4204960,4205525,4206234,4206504,4206814,4207302,4207450,4208526,5243125,5245069,5247070,5249249,5249368,5250182,5252551,5254131,5254866,5257210,8390935,8395289,8395523,8396280,8396930,8397503,8400208,8402106,8403755,9437260,9437915,9439752,9443045,9450010,10488128,10488883,10489350,10490447,10492092,10492120,10493292,10495157,10496295,10499004,10500798,12583904,12587559,12592394,12595938,1074792802,1074796963,1075847094,1075851098,1077939263,1077947631,1077950098,1077951815,1078985683,1078986066,1078987283,1078997405,1078999218,1082145357,1083188531,1084232455,1084233251,1084234328,1084235316,1084242333,1087387764,2148548094,2149590321,2149592539,2150639485,2150639929,2150644271,2152728481,2152733473,2152735803,2152738277,2152740997,2155873993,2155877940,2156936486,2157982245,3222286475,3223323945,3223326534,3223327517,3223328879,3223329760,3223336563,3223338330,3224374503,3226474692,3226474860,3226476869,3226477857,3226481427,3227517193,3227526487,3230664296,3230667649,3230668821,3230668822,3230669877,3230679022,3231714338,3231722304,3231726067,3234873060,4296024824,4296025629,4296029781,4297065290,4297066700,4297073891,4297074889,4297074984,4297075092,4297078385,4297078806,4299161949,4300211195,4300215464,4300218102,4300223698,4303369474,4304409005,4304416543,4304417620,4304419243,4305453220,4305454966,4305457423,4305459533,4305460402,4305466648,4308599133,4308605568,4308607520,5370807959,5372904569,5373957820,5373961123,5378146559,5378149184,5378155858,5378162589,5379194970,5379197692,5379198831,5379199544,5379201648,5379204384,5379205269,5379206172,5379209540,5380244951,5380251440,5381293527,5381300016,5382344858,5382345384,5382346428,6444556341,6444561116,6445601547,6447705298,6451894781,6451896532,6451899388,6451902429,6452942194,6452942342,6452945520,6452946011,6452949176,6452950742,6452952472,6452952765,6456082611,6456085510,6456093607,6456097133,7517247085,7521442298,7521442465,7522491041,7525631890,7525634239,7525636836,7525637727,7526681627,7526684797,7526686942,7526689109,7526689820,7526694625,7526694744,7528780218,7529825731,7529826194,7529829088,7529829736,7529830906,7529831100,7529831768,7529832331,7529832670,7529833369,7529834518,7529836060,7529838235,7529838681,7529839771,8590991574,8592040549,8592047480,8595179153,8595181716,8595185337,8595188612,8600421361,8600422515,8600428173,8601475390,8602527377,8603567161,8603568684,8603573811,8603576549,8603579186,8603581287,8603581690,8603582377,9673113855,9674162766,9674167241,9674167716,9674174470,9674174622,9676274390,9677308017,9677309115,9677309835,9677311345,9677313274,9677313575,9677314575,9677315487,9677315681,9677319390,9677322994,9677323302,9677324036,10738473620,10738473922,10738477749,10738480990,10747906566,10747910290,10747912588,10747912773,10747920231,10750009740,10751058316,10751062368,10751065268,11812217823,11812219826,11816410710,11821654299,11824795380,11824802659,11824807765,12895388508,12895398562,13969138104,13969138418,13969142045,13972277515,13972283541,15042878415,15042879726,15042881290,15042884539,15046017612,15046024516,15046026270,15046027370,15046027761,15046028446,15046028933,15046030648,15046031518,15046031971,15046032668,16111383983,16116625958,16119763606,16119764103,16119767701,17190365517,17190367622,17192457110,17193504054,17193505686,17193506155,17193509827,17193512714,17193514169,17193515362,18258857419,18262000083,18264098441,18264108766,18264110276,18267243022,18267253783,18267255031,18267257443,19340984444,19340987803,19341000244,20411591704,20414726999,20414728259,20414731331,20414734938,20414735359,20414738016,21485336924,21488480494,22562215599,22562216140,23635956893,23635958786,23635959303,23635960673,23635966340,23635966823,24709698628,24709701419,24709702407,24709702418,24709705287,24709707047,24709708304,25783435674,25783436755,25783440150,25783440648,25783441152,25783441284,25783448805,25783449037,26857177234,26857177411,26857177530,26857178764,26857179813,26857181736,26857187267,26857191424,26857192798],"groups":{"stable10":[20414739510,17193505686,19340998400,23635963900,3226469750,4300225556,26857192309,5373957820,26857189109,25783448541],"mid10":[26857179813,23635956893,3226468617,15046026270,5382345384,3227517193,18267257443,19340999458,25783439300,23635966340],"unstable10":[5382346428,4300215464,7529830906,16119767701,20414738016,1078987283,5379204384,6456097133,17192457110,15046030648],"top10":[20414739510,17193505686,19340998400,23635963900,3226469750,26857179813,4300225556,26857192309,5373957820,26857189109]}},"add-0127":{"singles":[1048703,1049054,1049724,1049929,1050472,1050627,1051162,1052318,1053024,1053714,1053770,1053791,1054318,1055920,1056087,1056130,1057635,1058213,1058265,1058628,1058716,1058921,1060286,1061181,1061274,1061721,1062124,1063073,1063176,1063231,1064102,1064170,1064172,2102134,2104112,2109555,2110110,4203898,5243730,5247260,5250327,5257541,6291892,6294023,6294881,6295016,6300932,6304147,6305156,6306741,7350995,9437696,9437946,9439237,9440258,9440609,9441380,9445304,9446660,9447074,9447203,9447563,9448792,9450852,9451754,9452322,9452469,9453168,1074791126,1074793007,1074794543,1074795191,1074796323,1074796910,1074798797,1074801451,1074802515,1074802810,1074803174,1074803847,1074804646,1074804677,1074804741,1074805069,1074805996,1074806739,1075839937,1075840226,1075842968,1075847094,1076888760,1076901695,1077947084,1077947179,1078986930,1078995755,1078999500,1080033526,1080034927,1080038409,1080039060,1080039296,1080039492,1080039681,1080040295,1080047417,1081083321,1082130678,1082131897,1082132066,1082139865,1082141483,1083183798,1083185718,1083190059,1083192185,1083193281,2148532631,2148534929,2148535855,2148538228,2148542675,2148544072,2148548399,2149589352,2149591176,2149594549,2151691899,2152728350,2152728774,2153778888,2153781812,2153783656,2153785222,2154826647,2154831106,2154837627,2155874502,2155880839,2155881641,2155886730,2155887092,2156923846,2156934592,3222277253,3222277828,3222278595,3222284417,3222288636,3223323179,3223324597,3223328339,3223334249,3223336198,3226473362,3226476049,3226478849,3226482587,3227517860,3227524414,3227531846,3229615428,3229621951,3229624156,3229626944,3229626954,3230669190,3230671742,4296016391,4296016478,4296020981,4296022709,4296023524,4296024808,4296025843,4296029415,4297065094,4297065146,4297067175,4297069557,4297070196,4297071814,4297074378,4297074670,4298118564,4298123246,4298126567,4299171010,4301261343,4301270370,4301270739,4301272765,4301273143,4302314358,4302322185,4302323337,4303362992,4303366556,4303368542,4304411517,4304414019,4304414133,4304414257,5369765185,5369770335,5369770833,5370808539,5370808943,5370811277,5373954267,5375000748,5375001618,5375010891,5375015428,5375015811,5377098185,5377098507,5377106240,5378155900,5378156953,6443502114,6443504036,6444551576,6444555825,6444556722,6444562401,6447696091,6447703689,6448750014,6448750842,6450841460,6450851300,6450852185,6451899852,7518291589,7521438747,7523535899,7524586060,7524586975,7524588070,7524593479,7524596853,7525630345,7525631467,7525631979,7525633051,7525637773,7525642055,7525646315,8592038961,8592046535,8596229147,8596241512,8598325526,8598326020,8599373217,8599381534,8599382709,8599383644,9664728561,9664738512,9665788568,9669975839,10738477749,10738479048,10745809738,10746857879,10746858278,10746866672,10746867154,11812224962,11813264558,11817457177,11817458664,11819551244,11819555816,11820601082,11820602941,12893292994,12893303732,13959698236,13962847499,13963887400,13965999871,13968082260,13968082426,13968084506,13968089256,13968091176,13968091311,13968091878,15033441052,15038687341,15041827764,15041830910,15041832861,15041835148,15041835216,16111383973,16114523214,16115565436,16115575440,16115576493,16115578403,16115579184,17180928749,17181974091,17181976513,17184069390,17184078301,17189306851,17189309148,17189309758,17189311371,17189316994,17189320115,17189322447,18254668367,18257812936,18262005527,18263048570,18263055280,18263056557,18263063578,19329462518,19336791395,19336792227,19336795898,19336798232,19336802636,19336804793,20410533655,20410533727,20410542360,20410544857,21483227621,21484274717,21484276760,21484280468,21484281090,21484283922,21484284022,21484284957,22558017642,22558017912,22558018196,22558021719,22558022491,22558026751,22558027038,22558027334,22558027765,23631757339,23631757546,23631757774,23631760074,23631761991,23631762327,23631764454,23631766842,23631769996,23631773365,24705500683,24705501023,24705502539,24705502541,24705504052,24705505329,24705507585,24705508103,24705509224,24705510319,24705511082,24705512449,24705514871,25779241806,25779242637,25779243227,25779243251,25779244478,25779245310,25779249692,25779250909,25779251187,25779251752,25779255966,26852983120,26852983818,26852985813,26852987062,26852989451,26852990099,26852991520,26852992200,26852992227,26852992867,26852996708,26852997362,26852997466,26852997930],"groups":{"stable10":[26852996507,18263064001,26852997466,16115580230,2156923846,16110325274,15041837791,20410534815,25779243958,17189314719],"mid10":[17189306851,13962847499,16115569987,21484279262,10745814512,20410542360,19336804793,8599382709,20410541867,7525634353],"unstable10":[15041830910,10746866672,23631757339,19336795898,6448750842,16115575440,5375015428,6443502114,7524588070,26852987062],"top10":[26852996507,18263064001,26852997466,17189306851,16115580230,2156923846,16110325274,15041837791,20410534815,25779243958]}},"antonym-0113":{"singles":[1048969,1049745,1051863,1052397,1053505,1054997,1055920,1057506,1060979,2097505,2097507,2097835,2098684,2099267,2099341,2100021,2103228,2103285,2103522,2103573,2105641,2106655,2106899,2107087,2107198,2107869,2111140,2112172,2112656,2112723,2113335,3146206,3149549,3155467,3157757,3157844,3158125,3160290,4194431,4196523,4197560,4199339,4202467,4203330,4204839,4205916,4206927,4208656,4208700,4209419,4209955,5243107,5244727,5244874,5246439,5246560,5246608,5251091,5257361,5257535,6295508,6300053,7344130,7350366,7352103,7352953,7353050,7354610,7354687,7355258,8395656,8400475,1074791812,1074792224,1074802515,1074804537,1075840211,1075840624,1075843867,1075845614,1075846433,1075846708,1075847587,1075848613,1075848739,1075850992,1075851020,1075851091,1075852407,1075852719,1075853573,1075853669,1075854279,1076887602,1076888302,1076890734,1076891955,1076892234,1076892267,1076893093,1076893995,1076894206,1076894491,1076894747,1076895826,1076896266,1076898957,1076899174,1076902130,1076903518,1076903667,1077937363,1077944402,1077945665,1077951431,1078987270,1078989585,1080034515,1080040367,1080045058,1081090938,1081096299,1082131243,1082132238,1082133614,1082134968,1082138464,1082138706,1082139969,1082146570,2148539797,2148542029,2148542439,2148543020,2148543149,2149585044,2149586481,2149587081,2149588200,2149589021,2149592648,2149593206,2149597107,2149597175,2150632794,2150632886,2150633004,2150633590,2150636453,2150639504,2150645382,2150645446,2152728155,2152732268,2152732276,2152737149,2152739884,2152740266,2152740711,2153777524,2154827754,2155878261,2155882714,3222274421,3222274852,3222279479,3222281519,3222282293,3222282375,3222282560,3223324859,3223325039,3223338070,3224372209,3224373166,3224376800,3224377138,3224377628,3224380224,3224382320,3224384460,3224384941,3224386137,3225434470,3226469663,3226472017,3226474866,3226477955,3226482529,3226484664,3227532764,3227532819,3228573890,3229614186,3229617311,3229619717,3229621551,3229621689,4296023373,4296029852,4297067047,4297073016,4297073400,4297074205,4297077510,4297080610,4298113155,4298113813,4298116442,4298117710,4298119705,4298120329,4299169009,4299177446,4300217392,4300220191,4300224738,4301264932,4301271437,4301272514,4302322554,4303358510,4303366232,4303366271,4303368083,4303368730,5369761688,5369765185,5369769880,5369770833,5370810236,5370811965,5370813730,5370815703,5370816747,5370818536,5370821037,5370822429,5371855597,5371857115,5371867697,5371870598,5373955074,5375007015,5377100651,5377107989,6443499979,6443503930,6443504043,6443513575,6444548496,6444548619,6444549024,6444550363,6444552854,6444555067,6444560169,6444560214,6445599040,6445609449,6447694402,6447703606,6448747254,6448756384,6450845074,6450846363,6450846620,7517244443,7518293569,7518295973,7518298281,7518302503,7518304327,7519341595,7519342605,7519344274,7519351079,7519354439,7520393043,7521436963,7521450053,7521450410,7523535353,7523540119,7523545205,7524584475,7524593883,8590986983,8590987384,8592034843,8592039770,8592040782,8593081620,8593082672,8593085021,8593089116,8593092460,8594131430,8595178714,8595180006,8596239718,8597274855,8597276612,8598325607,8598331567,8598332104,9664728048,9665774022,9665780760,9665786764,9665787088,9665789387,9672065089,9672066093,9672071796,10739519363,10739527076,10742674934,11812212696,11814313134,11819560446,12886999250,12887004328,12887006286,12888054862,12892251866,12892252360,12893291795,13960745278,13960747021,13960748413,13967040035,13967041841,13967045233,15034488890,15035544740,15039727844,15040776896,15040782347,15040789914,16108225317,16108236360,16109276862,16114519532,16114528733,17187217221,17188260164,17188273967,18255709498,18255712230,18258866219,18259914795,18262001993,18262002334,18262005542,18262008473,18262010497,19329454587,19329458226,19335746698,20409486893,20409490149,20409496720,21483241020,22556969311,22556970393,22556972468,22556974004,22556977767,22556978213,23624432955,23628623517,23630709296,23630710127,23630712456,23630716773,23630719239,23630719324,24704455410,24704459048,24704463398,24704463687,24704464910,25777158971,25777159390,25778192434,25778194309,25778194778,25778199242,25778200454,25778203700,25778205532,25778207024,26851934792,26851941667,26851942416,26851946604,26851949032,26851950058,26851950128],"groups":{"stable10":[25778194778,2111107,17181967340,23630720669,6444550043,25778207547,1075840211,22556980417,25778205941,25778200671],"mid10":[23630712717,17188273967,17188260164,21483240445,23630719239,18262002334,17188270200,1082137159,22556974004,15040789914],"unstable10":[19335746698,9672065089,1082131243,8593081620,18262008473,15040776896,16114519532,25778194309,24704455410,7523540119],"top10":[25778194778,2111107,17181967340,23630720669,6444550043,25778207547,1075840211,22556980417,25778205941,25778200671]}},"twohop-0092":{"singles":[1049013,1050765,1051031,1052212,1053185,1053288,1053945,1054624,1056041,1058039,1058265,1060153,1060867,1060888,1061177,1061490,1063114,1064746,2102117,2106724,2106891,2107401,2108987,2109555,2110156,2113352,3150092,3161898,4194353,4194442,4196123,4196151,4196679,4197857,4199754,4200600,4203624,4204591,4206128,4206234,4206504,4206815,4208526,5244082,5244846,5244899,5245137,5246429,5247384,5248996,5249368,5249941,5255080,5256746,5256798,5257210,6294973,6306352,7343852,8394825,8395048,8399721,8402106,9439417,9443045,9443942,9448059,9453362,10490695,10492848,11535845,11536037,11538404,11538808,11539023,11540668,11543109,11546263,11548732,11549425,12594287,13635719,13636135,13640514,13644514,14681512,14682062,14682578,14684803,1074793535,1074794599,1074796963,1074798132,1074802643,1074803398,1075851098,1076897481,1076899831,1077936297,1077950845,1078985683,1078986066,1078993946,1078997405,1078998712,1080038910,1082139704,1083179320,1083184774,1083193763,1083195383,1085276702,1085279351,1085281099,1085286367,1085288535,1085289697,1086326057,1088432325,2148533126,2148540566,2149590321,2149592539,2149595296,2150644271,2152726820,2152730287,2152732396,2152733473,2152733672,2152734615,2152737012,2155873993,2155877940,2155878396,2155886012,2155888638,2156929719,2159018331,2159019655,2159020969,2159024138,2159028834,2162178912,3222277253,3223326534,3223328622,3223329760,3223333095,3223334871,3223336563,3225428452,3226468585,3226469750,3226475158,3226477857,3226480461,3226482468,3227517193,3229628089,3230663011,3230663224,3230663369,3230664296,3230669877,3230672941,3232763013,3232767424,3232772357,3235906718,3235911494,3235917035,3235921636,4297065045,4297069739,4297074205,4297074889,4297075092,4297076654,4298114796,4300215984,4300216962,4300220808,4300225033,4301265700,4303367127,4304404504,4304404699,4304411192,4304416543,4306503623,4306505580,4306506782,4306510322,4306511379,4306512803,4306516489,4309647709,4309653447,4309654144,4309654308,4309655724,4309656712,5370817099,5370820574,5373962261,5373965834,5378150053,5378151080,5378151880,5378155329,5378156260,5380244095,5380247882,5380250337,5380250545,5380253782,5380254280,5380258575,5380259592,5381293527,5383392531,5383393960,5383395004,5383402799,5383403101,5383403256,6444550363,6444552472,6444561116,6444561744,6446658168,6447694442,6447696278,6447699264,6447704906,6447705298,6447706744,6447708873,6450844992,6451888650,6451891752,6451899459,6451902429,6453985430,6453988813,6453997219,6455045635,6457131085,6457133275,6457134086,6457147078,7518295121,7518299902,7521437179,7521439526,7521441128,7521441790,7525643271,7527730203,7527731175,7527735555,7527742891,7529834030,7530874292,7530874307,7530874770,7530876479,7530879127,7530879676,7530880344,7530881246,7530881283,7530882463,7530886811,7530888347,8592039418,8595181716,8595188612,8599380598,8601475497,8601475533,8603575953,8603580440,8604616868,8604619775,8604622387,8604628085,8604629863,8604630266,9664728048,9664740811,9668924971,9668931074,9675215297,9675223430,9678357691,9678358191,9678358404,9678360256,9678364063,9678372540,10738473922,10742668519,10742672534,10748962441,10748968807,10752099170,10752099273,10752100413,10752105703,10752107281,10752107285,10752113844,11812219826,11813264613,11822694681,11825851235,12898548039,12899592583,13959700416,13973325801,13973326091,13973329187,15037628702,15043927922,15047066188,15047070358,15047071398,15047074846,15047076337,15047077022,15047077509,15047080094,16107176787,16111376659,16111383983,16117664463,16117666323,16120812679,17185126148,17193505686,17194552630,17194558770,17194559450,17194563938,17194564471,18258857419,18262000083,18268291823,18268297517,18268303607,18268306019,19332601631,19338888023,19342037725,19342044556,19342048034,20412639845,20415776835,20415779399,20415783539,20415783935,20415786592,20415789299,21489517822,21489523263,21489523336,21489525175,21489526662,21489531665,22563258992,22563263619,22563264789,23627577732,23637004291,23637007362,23637009247,23637009249,23637016045,24710744056,24710747862,24710749995,24710755557,24710756360,25784484029,25784485207,25784487705,25784489487,25784489508,25784493807,25784497117,26858229627,26858234381,26858235843,26858237127,26858239080,26858240000,26858240006,26858240785],"groups":{"stable10":[20415788086,23637012476,26858227704,3226469750,25784497117,4300225556,19342046976,24710755623,17194554262,5373957820],"mid10":[26858239419,23637005469,21489517822,18268301819,26858227883,12899594791,3226468617,19342036432,19342033751,16120818416],"unstable10":[3226480461,5383395004,7521441790,6447699264,3226482468,6457147078,16120812679,2152733672,10752105703,8604628085],"top10":[20415788086,23637012476,26858227704,3226469750,25784497117,4300225556,19342046976,26858239419,24710755623,17194554262]}},"add-0108":{"singles":[1049054,1049289,1050472,1050627,1050691,1050981,1051162,1051686,1052318,1053791,1056130,1057250,1058323,1058486,1058716,1060776,1061181,1062018,1062124,1062564,1062972,1063176,1063231,1063708,1064031,1064074,1064080,1064170,1064210,1064607,1064759,1064800,2102134,2104112,2104950,2106925,2107503,2110641,2110947,2111062,2113322,3149500,5255322,5256228,6294881,6295352,6295398,6295995,6300932,6303291,6304147,6306741,6307397,7345514,8396123,8398190,9437384,9440258,9441222,9445304,9446632,9447074,9447563,9447879,9449019,9449587,9451380,9452469,9452472,1074791126,1074793007,1074797500,1074798248,1074799893,1074801451,1074802515,1074803174,1074803429,1074803765,1074804537,1074804646,1074804677,1074805459,1074805596,1074805996,1075840226,1075840710,1075843767,1075843831,1075847094,1076901695,1077947179,1077948122,1077951640,1080033526,1080034987,1080038071,1080038209,1080039409,1080049539,1081091626,1082144709,1083180473,1083180715,1083183799,1083183937,1083191792,1083192720,1083193281,2148532451,2148532631,2148533152,2148533389,2148537539,2148538228,2148538665,2148539214,2148539439,2148539650,2148544002,2148545155,2148547094,2148548399,2149589352,2149594337,2149595296,2150638672,2150645650,2151691899,2152728365,2152740414,2153778888,2153780815,2153781812,2153782530,2154837627,2155880839,2155888208,2156921019,2156923846,2156926859,2156931912,3222277828,3223325061,3223328339,3223333478,3223334532,3223334732,3223335221,3223336198,3225422981,3225425250,3225428541,3225429273,3227519260,3227527446,3228568709,3228577680,3229617116,3229617285,3229629605,3230667459,4296016391,4296021022,4296023524,4296023639,4296025843,4297065094,4297065146,4297065290,4297066182,4297069557,4297070196,4297070797,4297074378,4297074670,4297077991,4297078529,4298118564,4298123246,4298126567,4298128280,4299161665,4299164327,4299174238,4300214150,4300225855,4301259550,4301270739,4303358641,4303370411,4304409073,4304414019,4304417036,4304418285,4304420237,5369760879,5369761688,5369770335,5369773853,5370808943,5370814704,5370821477,5375003961,5375010891,5377099995,5378156134,5378160480,6443502320,6443506491,6443507750,6443514570,6444556722,6444562401,6448750523,6448752265,6449793243,6449799651,6450841460,6450844146,6450848227,6450853442,6451896570,6451900121,7518300749,7521441772,7523540995,7524588070,7524596853,7525630077,7525630345,7525630799,7525631467,7525631979,7525633333,7525638395,7525645067,8592044894,8595180571,8596235875,8597277723,8598324258,8598327584,8598327926,8599374875,8599382709,8599383025,9664738475,9664740811,9668932816,9669971482,9672068579,9672077772,9673120310,9673121701,10738473922,10738479048,10745810685,10745812559,10745814512,10746858614,10746859735,10746867154,10746871797,11812217823,11812219826,11820600792,11820602905,12885962957,13959700416,13960744474,13967039228,13968082260,13968085960,13968087804,13968096580,15033441052,15034484318,15034493258,15041826424,15041827713,15041829003,15041831095,16111380287,16115569987,16115572811,16115575440,16115576493,16115577241,16115578403,16115579867,16115580657,17181976513,17184069390,17189311371,17189315545,17189316210,17189318072,18254668367,18257809773,18263048570,18263057795,18263058280,18263058410,18263060644,18263061986,18263062417,18263062698,18263064303,19329462518,19336790405,19336790985,19336791395,19336794943,19336799426,19336802106,19336804187,19336805422,20409495547,20410532498,20410533181,20410533655,20410533727,20410539864,20410543241,20410545148,21481134105,21483239648,21484273754,21484273968,21484278480,21484279527,21484280594,21484283922,21484286357,21484286837,22550682459,22554876763,22558018143,22558024528,22558025900,22558026923,22558028712,23631758349,23631760815,23631762965,23631770800,23631771947,23631772716,23631773061,24705499193,24705499518,24705500683,24705502367,24705502539,24705503939,24705505725,24705507356,24705507868,24705508793,24705508834,24705509219,24705510321,24705511082,24705513005,24705514871,25778197334,25779242637,25779243251,25779244735,25779245527,25779245620,25779245667,25779248986,25779250181,25779250372,25779250542,25779250909,25779251187,25779252538,25779253065,25779253557,25779254525,25779256229,25779257163,26852983870,26852987693,26852988462,26852988652,26852989108,26852989451,26852989597,26852990210,26852991520,26852992305,26852992723,26852992866,26852993109,26852995798,26852998593],"groups":{"stable10":[21484280594,19336805422,23631772716,24705507356,19336802106,24705505558,20410538811,15041837791,2156923846,4197580],"mid10":[26852989108,19336804187,20410533181,24705509224,22558026923,16115569987,17189306851,24705514871,17189315545,16115567210],"unstable10":[23631762965,20410532498,16115572811,17189318072,7523540995,9672068579,24705499518,6444556722,7525645067,1081091626],"top10":[21484280594,19336805422,23631772716,24705507356,26852989108,19336802106,24705505558,20410538811,15041837791,2156923846]}},"antonym-0007":{"singles":[1048672,1049707,1050920,1052012,1052099,1054516,1054689,1057723,1057924,1060776,1062481,2097247,2097595,2097626,2097754,2098687,2099176,2099403,2099475,2099587,2100360,2100381,2100625,2100728,2101086,2101163,2101397,2102346,2102792,2102968,2104539,2104918,2105437,2106178,2106380,2106944,2108058,2109446,2109608,2109985,2110488,2111052,2112025,2112252,2113322,2113508,3146856,3155107,3157113,3157928,3160028,3160624,4196419,4196818,4201863,4202733,4203277,4205089,4205925,4206504,4207308,4208866,5244727,5244995,5245422,5245865,5246393,5246516,5247117,5247751,5248423,5248516,5248996,5250037,5251289,5251574,5252627,5254068,5254874,5255080,5256617,5259016,7342873,7344771,7353036,7354997,7355330,8389001,8389180,8390723,1075839738,1075844048,1075844899,1075845064,1075847298,1075847473,1075848489,1075851718,1075852083,1075853057,1075854209,1076888418,1076898128,1077937350,1077942298,1077947777,1077951499,1078986465,1078987211,1078987886,1078988102,1078988542,1078993397,1078995579,1078996739,1078998447,1079000046,1079000616,1082132487,1082141904,2149581121,2149581534,2149582718,2149582964,2149584490,2149585457,2149587325,2149589012,2149590592,2149591596,2149593838,2149594322,2149594774,2149596761,2150630079,2150631666,2150632311,2150632551,2150632761,2150634845,2150635919,2151693266,2152728359,2152730688,2152731419,2152733345,2152740119,2154825476,2154838650,2154838880,2155873190,2155874307,2155881909,2155883889,3222274421,3222284245,3222286612,3224372092,3224373453,3224373729,3224374965,3224375324,3224375731,3224376180,3224376457,3224376516,3224376952,3224377427,3224377776,3224379002,3224380409,3224380803,3224381926,3224386807,3225423804,3225434063,3226474197,3226484680,3227522256,3227528378,3228567435,3228568174,3228575780,3228577310,3228581395,3229618108,3229618600,3229623009,4296024824,4296025629,4297064543,4298115914,4298116259,4298116668,4298117729,4298119770,4298120240,4298120317,4298124426,4299166535,4299171615,4300210269,4300219207,4300219930,4300220355,4300223639,4300224819,4301263821,4301273012,4302308104,4302308207,4302310221,4302315735,4302322200,4303356857,4303363313,4303368083,4303370028,5371859199,5371861205,5371862845,5371864085,5371866815,5371867871,5371868403,5373952750,5373956746,5373960496,5373960725,5373966764,5375008057,5375016096,5377111880,6444550839,6445599415,6445600326,6445601048,6446653976,6447695926,6447697525,6447697698,6447703008,6447703880,6447705035,6447706241,6447709839,6448745451,6448756299,6448758415,6449801142,6450841819,6450843292,7517250114,7519346487,7521436483,7521437405,7523543668,7524587347,8593082854,8593092700,8595180375,8595180571,8595182647,8595192661,8597287004,8598325188,8598333183,8598333993,9664727754,9664728048,9664733762,9664740811,9668923093,9668926874,9668933659,9671016726,9671021974,9671024229,9672069112,9672071548,9672071796,10738473922,10742662558,10742663249,10742666605,10742671634,10745807019,10745810542,10745811607,10745813651,10745817138,10745817362,11816408372,11816415833,11819560446,12890151182,12890154694,12893291568,12893299775,12893300260,12893300936,13963890596,13963895529,13965991459,13967038526,13967038996,13967042249,15037633831,15037636725,15037642808,15039727285,15039739545,15040781174,16111373554,16111380546,16114517794,16114517994,16114519311,16114526370,17185114584,17185122484,17185126887,17188258834,17188262070,17188264371,17188265797,17188270189,17188270880,19332596019,19335745340,19335747937,19335749767,19335749980,19335750580,20406339486,20406340428,20406344631,20408444355,20409485640,20409489886,20409491139,20409494763,21482184940,21482185443,21483233516,21483236083,21483238790,22553825469,22556968576,22556969567,22556972547,22556982656,23630710789,23630711614,23630713187,23630715859,23630717184,23630721703,24701319282,24704452442,24704452820,24704453214,24704456537,24704459009,24704459845,24704459871,24704462465,24704464830,24704465243,24704466820,25778192430,25778194520,25778195130,25778197541,25778197938,25778198004,25778198383,25778200711,25778203355,25778204072,25778205426,25778206169,25778206789,25778208389,26851934733,26851935885,26851936013,26851937281,26851937915,26851938779,26851938873,26851938925,26851940388,26851942816,26851943155,26851945006,26851945243,26851945826,26851947004,26851949970],"groups":{"stable10":[4300212756,3226484270,24704464910,26851937114,18258870249,5373967520,16111374313,24704465010,25778197091,20409486156],"mid10":[22556968576,23630720272,19335747198,16114517794,20409494763,12893291795,16114519311,19335750580,3226474197,15037642808],"unstable10":[12893291568,7521436483,8598325188,3228575780,4300220355,2152730688,7521437405,7519346487,9672071796,19335749767],"top10":[4300212756,3226484270,24704464910,26851937114,18258870249,5373967520,16111374313,24704465010,25778197091,20409486156]}},"twohop-0058":{"singles":[1048931,1050110,1050765,1051031,1051162,1052751,1053185,1053399,1053770,1054732,1056067,1056584,1056739,1057250,1058213,1058369,1058921,1061186,1061721,1061920,1063114,1064763,2101683,2102134,2103095,2106724,2106891,2108087,2110110,2113352,3155501,4197574,4197857,4198619,4200691,4200725,4201139,4203624,4204164,4204591,4205525,4207450,5242896,5244396,5244727,5244899,5245069,5245137,5246327,5250182,5251605,5251902,5252041,5252551,5253126,5255080,5255856,5257049,6294304,6302841,7353128,8388746,8389666,8390455,8391130,8391673,8392382,8394128,8397526,8398785,8399721,8400808,8400923,9443276,9446395,9450010,9452596,10485837,10486298,10487832,10487949,10488883,10491386,10491790,10493039,10495240,10499600,10500279,10500798,10501108,10501215,12587143,12588589,12590523,12592394,12592585,12594389,12594747,12595319,12597753,13632936,13633486,1074798132,1074803398,1075840710,1075846572,1075847094,1076896216,1076899831,1076903303,1077941077,1077943954,1077945411,1078989420,1078989962,1078994139,1078994981,1078997405,1079000874,1080037146,1080038910,1082138354,1082139704,1082145357,1083179219,1083179320,1084233345,1084233608,1084234171,1084235025,1084236350,1084237061,1084237110,1084237225,1084239653,1084240120,1084241609,1084241721,1087381619,1087387764,2148534934,2148536766,2148548094,2149592539,2149595296,2150639485,2150639929,2150644271,2151691829,2152728481,2152733473,2152742539,2155877940,2155879229,2157969755,2157970660,2157970947,2157980297,2157983396,2157985496,2160077953,2161118615,2161119455,2161125872,3222286475,3223323945,3223326534,3223327517,3223328622,3223331521,3223331563,3223333095,3223333917,3223336563,3223338330,3226468617,3226474692,3226476869,3226477857,3226481427,3226482468,3226483308,3226483890,3226484464,3227517193,3227522607,3227524562,3227526487,3230663011,3230663369,3230667649,3230669877,3230670211,3230672941,3230673892,3231719565,3231727418,3233810405,3234862918,3234868459,3234870631,4296029781,4297065045,4297066700,4297073402,4297074889,4297074984,4297076397,4297077061,4297078806,4298125343,4300224166,4300224996,4303361991,4304412527,4304414651,4304416543,4305453184,4305458121,4305465583,4305465714,4305466350,4308599765,4308607148,4308607461,4308613656,4308614164,4308614258,5369759383,5370806449,5370813637,5370817099,5371864357,5372915843,5373953145,5373965834,5373966198,5375010604,5377103400,5378146559,5378149184,5378155858,5378162589,5379198020,5379198184,5379202823,5381293527,5382342965,5382353311,6443504036,6444550363,6444553131,6444561236,6445605621,6447699264,6447699539,6447705298,6447709498,6450847327,6451899388,6451899459,6452940766,6452942194,6452945678,6452946569,6452946971,6452947297,6452947862,6452952152,6453995738,6455042300,6456090479,6456096569,7517241806,7517247085,7518297906,7521442465,7521447573,7521449197,7521450410,7522491041,7525634239,7525634458,7526682808,7526690683,7528780218,7529831768,7529833887,7529834394,7529836060,7529837805,7529838235,7529839771,8595181716,8595191045,8600423451,8602531864,8603566558,8603567161,8603580440,9664727754,9674174854,9677308017,9677309115,9677309828,9677313579,9677314575,9677315681,9677321351,9677323302,10739526671,10751054408,10751055813,10751057127,11816419157,11821654299,11821660969,11824802659,12898549678,13963890018,13972280611,13972282258,15042883778,15046017612,15046021782,15046027370,15046027761,15046030648,15046031518,15046032501,16111376659,16116625592,16119760583,16119765267,16119767701,16119773889,17185120421,17190358653,17190365517,17190367622,17193504054,17193510500,17193510874,17193514169,17193515188,17193515895,18258868413,18264097655,18267243247,18267250263,18267253243,18267255031,19340987856,19340993146,19340995980,20411587418,20414738016,21485333844,21488472456,21488475918,21488476258,22559076904,22559079663,22562223275,22562225391,22562226016,23635958786,23635958829,23635960673,23635963001,24709696499,24709697514,24709698413,24709699286,24709700396,24709702418,24709703472,24709703589,24709707019,24709708003,24709708304,25783435925,25783436631,25783438082,25783443339,25783443884,25783448805,25783449196,25783449717,25783450958,25783451182,26857177411,26857177501,26857178764,26857184562,26857186243,26857186873,26857187240,26857187267,26857189109],"groups":{"stable10":[20414739510,3226469750,4300225556,19340998400,5373957820,23635963900,17193505686,25783448541,4305467544,8600420830],"mid10":[3226468617,3227517193,7529833887,16119769840,15046026270,4300225033,18267253243,19340988044,4308607148,16119763606],"unstable10":[25783449196,7529836060,16119767701,17193510500,6447699264,9677321351,7529837805,13963890018,11816419157,22562223275],"top10":[20414739510,3226469750,4300225556,19340998400,5373957820,23635963900,17193505686,25783448541,4305467544,8600420830]}},"add-0111":{"singles":[1048578,1048703,1048829,1049054,1050765,1050981,1051162,1051832,1051890,1052059,1052318,1052820,1053532,1053770,1056130,1056739,1057270,1058198,1058628,1059216,1059226,1060188,1060626,1061181,1061332,1062296,1062613,1063539,1063708,1064074,1064080,1064170,1064172,1064210,1064759,2101477,2104112,2106925,2106941,2107503,2108087,2109555,2110166,2110641,2113322,2113352,3149500,4207652,5242921,5249186,5250327,5255322,5256228,6292563,6294300,6296328,6300840,6306741,6307689,7356144,8396415,8397691,9440258,9441222,9442481,9443531,9446406,9446632,9447879,9448792,9449982,9451754,9452469,1074793007,1074794543,1074795191,1074796424,1074796564,1074797500,1074798248,1074801451,1074802810,1074803174,1074803765,1074804646,1074804677,1074805069,1074805081,1074805596,1074805650,1074805996,1074806739,1075839702,1075843767,1075845105,1075847094,1075851098,1076901695,1077947179,1078995755,1080034914,1080040295,1080043050,1082138256,1082141483,1083180715,1083183799,1083185489,1083190044,1083191792,1083192090,1083194866,2148532631,2148533152,2148536112,2148538665,2148539439,2148548368,2148548399,2149582629,2149587744,2149591176,2149593144,2149594337,2149594825,2150645650,2151681583,2151681858,2152732711,2152733177,2152737636,2152740475,2153778888,2153780815,2153781915,2153784157,2153785222,2153791348,2154830681,2154837627,2155887905,2156931286,2156934592,3223323179,3223324597,3223325061,3223333478,3223334249,3223334532,3223336198,3225431401,3226474963,3226476223,3226479141,3227520128,3227532881,3229615266,3229616055,3229617285,3229630094,3230667459,3230668993,4296017683,4296019976,4296020981,4296021160,4296022709,4296023524,4296024808,4296025629,4296025843,4296026768,4297065094,4297065146,4297065290,4297067175,4297069557,4297070797,4297074378,4297074670,4297077991,4297078529,4298115751,4298118564,4298123246,4298126567,4298128280,4299164327,4299174238,4300214054,4300222814,4301261201,4301261552,4301270739,4301271390,4301273609,4301273894,4301274541,4301274678,4303370761,4304407071,4304409073,4304417036,4304419337,5369760879,5369773510,5370808539,5370808943,5370817841,5373954267,5375001618,5376053721,5376063644,5377099069,5377112257,5378147346,5378152413,5378155352,5378156134,6443507750,6443514570,6443514694,6444550363,6444561706,6444562401,6447696091,6448750523,6448751357,6448752173,6448752265,6449793243,6450840198,6450847832,6451896156,6451896570,6451897993,7517241806,7517247085,7518291084,7518291589,7521438747,7521441772,7521446477,7524584475,7524587412,7524594034,7525630077,7525633051,7525634353,7525637750,7525640548,7525642055,8592036071,8592041521,8592044894,8597277723,8598333724,8599373166,8599374875,8599375460,8599375867,8599376103,8599382897,8599383025,9664738475,9664738512,9671029968,9673115429,9673119657,9673120261,9673120310,10741616381,10745807331,10745817258,10746856790,10746866672,11812209029,11812217823,11812224962,11813273050,11819549108,11819555243,11820600792,11820609163,12890147266,12894340192,12894352957,13962847499,13964942076,13964948306,13965998377,13967039228,13968082426,13968084493,13968085960,13968094872,13968095769,15033441052,15041829003,15041832861,15041833371,16111370574,16111383973,16115569987,16115572811,16115575440,16115578403,16115578714,17189306851,17189314818,17189318072,18254668367,18263048570,18263049863,18263056557,18263061059,18263061093,18263061986,18263062777,18263063578,19329462518,19336790405,19336796354,19336797301,19336798793,19336799153,19336801551,19336802636,19336805087,20408446971,20410534586,20410535505,20410538081,20410539332,20410539757,20410542131,20410544345,21483227621,21484281090,21484281794,21484283095,22554873149,22558016955,22558017642,22558018143,22558018196,22558018605,22558025900,22558027038,23624420783,23631768904,23631769587,23631769982,23631772507,23631773691,24705499340,24705500683,24705501626,24705502067,24705502416,24705502539,24705502714,24705504052,24705505442,24705505725,24705507585,24705508793,24705509001,24705510257,24705512342,25779241220,25779241221,25779241305,25779242471,25779242724,25779243227,25779243251,25779244478,25779245621,25779246469,25779249726,25779250542,25779251187,25779252538,25779254266,25779254525,25779255109,26852984601,26852985354,26852988652,26852990210,26852990303,26852990749,26852991812,26852992200,26852992227,26852992866,26852995555,26852996708,26852998704],"groups":{"stable10":[21484280594,19336805422,24705505558,18263064001,23631772716,15041837791,5369761688,2156923846,17189314719,25779251599],"mid10":[17189306851,26852991304,22558026923,17189322730,21484283095,16115578403,24705514871,20410538081,16115569987,9669971482],"unstable10":[18263049863,23631769982,18263063578,10745807331,18263056557,22558018605,16111383973,25779254525,23631768904,12894340192],"top10":[21484280594,19336805422,24705505558,18263064001,23631772716,15041837791,17189306851,5369761688,2156923846,17189314719]}},"antonym-0025":{"singles":[1049054,1051090,1052099,1053650,1055499,1055518,1057723,1064198,2097247,2097754,2098189,2098852,2099022,2099176,2099499,2099587,2100285,2100360,2101353,2101670,2102968,2103285,2103766,2105315,2106178,2106366,2106944,2107264,2107293,2108027,2108855,2108954,2109608,2109775,2110488,2111052,2112299,2112960,2113240,2113322,3146856,3157674,3157928,3159010,3160624,4194624,4199601,4205427,4206420,4206504,4208866,4209969,5243273,5243574,5244140,5244733,5245069,5245113,5245422,5246307,5247117,5247578,5247846,5248074,5248996,5249218,5249536,5250446,5250975,5252167,5252240,5252675,5252766,5253423,5253536,5254031,5254068,5254715,5255023,5255450,5256057,5256200,5257804,6294743,6304279,6304460,6307309,7352779,8390549,8391214,8391231,8401176,8402544,1074804537,1074804667,1075839738,1075840837,1075843579,1075847298,1075847370,1075847806,1075849008,1075851469,1075854710,1076888418,1076890768,1076891394,1076893182,1076901767,1077937350,1077937540,1077938183,1078990523,1078997306,1078998041,1078998994,1080046479,1080048492,1082136602,1082141180,1082141904,1082143910,2149581534,2149582718,2149582964,2149585459,2149589866,2149594711,2149596180,2150630079,2150631540,2150632311,2150632551,2150632761,2150635668,2150635919,2150641426,2150644331,2151678886,2151689364,2151693266,2152727385,2152728435,2152731200,2152731267,2152734300,2152734395,2152737881,2152739789,2152740854,2152740945,2153788497,2155881909,2155882856,2155887186,3222274421,3223336048,3224372092,3224372388,3224372552,3224373056,3224374965,3224375731,3224376180,3224376952,3224379002,3224380409,3224384223,3224385487,3224387190,3224387221,3226468618,3226474643,3226480824,3226483980,3227518622,3227521444,3227527204,3227528146,3227528279,3228575780,3228577003,3228581395,3229618108,3229629920,4296025629,4297064543,4298115818,4298115914,4298116259,4298117694,4298119141,4298119232,4298120317,4298120433,4298122781,4298124980,4298127009,4299169009,4299169508,4300212262,4300212917,4300213784,4300216889,4300217392,4300221704,4300221856,4300224819,4300225033,4301259043,4301263821,4301273776,4301274475,4302310221,4302316523,4302321783,4303369762,4303370028,4303370346,5371857701,5371861205,5371864630,5371866815,5371867871,5371870788,5373953903,5373955530,5373964411,5373965930,5373966948,5375002479,5375009072,5375014078,5377103106,5377104167,5377111230,5377111880,5377113668,6443514105,6444550839,6444557878,6445598592,6445600326,6445600771,6445607515,6445612856,6447696731,6447696788,6447700281,6447703188,6447706892,6447707901,6448745451,6448755503,6448756299,6448756477,6448758415,6449792896,6450841472,6450841819,7519342522,7519343022,7521436299,7521438501,7521438527,7521448442,7521449644,7522492671,7522498220,7523540791,7523548998,7524583929,7524587705,7524597294,8593093512,8594130714,8594130884,8595179523,8595183438,8595186035,8595189054,8595191618,8596228582,8596229677,8597277158,8598331048,8598331567,8598338824,9664728048,9668922789,9668923238,9668925384,9668928036,9668931370,9671020448,9671021974,9671024117,9671024229,9671029586,9672068660,9672075490,10738477749,10742667098,10742671634,10745811607,10745815534,10745817138,11816413173,11819556968,11819560446,12890158848,12892252551,12893298250,13967042673,13967044558,15037634382,15037643073,15040782339,15040786311,16111373554,16111384498,16112425586,16114518806,16114525819,16114526515,16114531428,17185112779,17185121135,17185122235,17185124314,17188258443,17188259027,17188264373,17188265639,17188271097,18258855845,18262009240,18262014183,19335749767,19335750343,19335751463,19335752612,20408443680,20409485420,20409489193,20409490149,20409492256,20409497482,21480090296,21483228182,21483230421,21483230687,21483233413,21483238790,21483239652,22555927408,22556972468,22556979769,22556982656,22556982950,23630712541,23630713736,23630716941,23630718515,23630721447,24703415349,24704451903,24704452697,24704452820,24704454167,24704457935,24704459527,24704464048,24704464847,24704464910,24704465183,24704465578,25778193165,25778196327,25778197614,25778201605,25778201862,25778206933,26851934792,26851935690,26851935818,26851935820,26851936219,26851937737,26851938663,26851938873,26851938925,26851938966,26851940356,26851942484,26851942816,26851943851,26851943866,26851948048,26851948989],"groups":{"stable10":[23630720335,4300225200,24704464910,16111377010,4300225899,24704463925,19335752612,25778197091,22556972026,22556968576],"mid10":[21483239652,22556979769,23630712541,23630713736,21483232673,19335754198,15040782339,17188264373,8396167,11819556968],"unstable10":[17188271097,11819560446,3228581395,7524587705,1082143910,9672075490,8598331048,1080046479,5377113668,21483230687],"top10":[23630720335,4300225200,24704464910,16111377010,4300225899,24704463925,19335752612,25778197091,22556972026,22556968576]}},"twohop-0002":{"singles":[1048931,1049054,1050627,1050765,1051223,1054624,1055952,1056041,1056584,1056674,1057602,1060246,1060762,1061490,1061721,1061920,1063114,1064763,2103095,2106724,2108987,2110156,2112528,3149388,3155306,4194727,4196123,4196651,4197742,4198461,4200333,4200351,4200725,4202793,4203300,4204164,4204493,4204591,4205274,4205525,4205575,4206815,4207450,5244082,5244846,5245069,5251248,5251902,5253745,5254385,5254715,5257049,5257744,5258228,6300835,8388746,8390935,8391512,8394128,8395222,8396280,8396930,8397634,8399362,8402106,8402136,8404031,9439417,9441561,9446210,9451368,10487254,10487607,10487833,10487875,10489350,10490751,10490954,10492397,10493039,10494169,10494454,10496272,10498072,10499797,10500044,10500875,10501429,11547340,12592394,12592585,12595415,12598938,13632936,13642863,1074792009,1074792261,1074792802,1074802515,1074803969,1075840388,1075840710,1075847094,1075851098,1075854630,1076896216,1076899831,1077939263,1077950098,1077951815,1078985642,1078986066,1078987283,1078989962,1078999218,1080045429,1082141471,1083193482,1083193763,1084229960,1084233116,1084233403,1084235316,1084243580,1086329994,1087379499,1087387764,2148536766,2148540737,2148547832,2149590321,2149592539,2149593552,2150644271,2151691829,2152729333,2152733473,2152733543,2152742910,2153777394,2153785399,2155873993,2155877940,2155887779,2156929482,2156929719,2156936486,2157977826,2157983709,2160080303,3223323054,3223323945,3223326534,3223329460,3223329760,3223331563,3223331769,3223333095,3223333100,3223335020,3223335467,3224374503,3225431885,3226469553,3226474692,3226474860,3226475986,3226476869,3226477857,3227517193,3227527824,3230663224,3230667649,3230668821,3230668822,3230678203,3230679022,3231717124,3232766986,3233810164,3234858891,4297065045,4297065656,4297066700,4297069959,4297072999,4297073891,4297080009,4300215464,4300218102,4300223698,4304409005,4304411266,4304412527,4304417620,4304419243,4305458121,4305458238,4308599133,4308604871,4308605568,4308605732,4308607520,4308608136,5370807959,5370820574,5371864357,5372915843,5373953145,5373959221,5378146559,5378151880,5379201969,5379205388,5379205704,5379206172,5379208364,5379211016,5381293527,5381300016,5381307707,5382345384,6443504036,6444561236,6444562118,6445601547,6447696902,6447699539,6447708639,6451890395,6451895548,6452941366,6452941805,6452944151,6452945333,6452947297,6452949706,6453990478,6455034846,6456083050,6456083899,6456096569,6456097481,7521437179,7521441128,7521442465,7521447573,7521450410,7522491041,7525633007,7525636836,7525637727,7526681627,7526689567,7528780218,7528782564,7528785454,7529825716,7529825731,7529827592,7529831100,7529831768,7529832331,7529833887,7529836060,7529838235,7529839771,8590991574,8592036218,8592047480,8595179153,8595181716,8595191045,8600423611,8600426814,8600436661,8602523767,8603567161,8603572845,8603573811,8603573945,8603579186,8603579653,9674171786,9674173211,9676274390,9677308017,9677309115,9677309615,9677309835,9677311345,9677313274,9677313336,9677313579,9677314575,9677314978,9677315681,9677315873,9677321351,9677322994,9677323964,10747906566,10747920231,10750009740,10751054571,10751062368,10751063810,10751064307,10751064564,10751065268,11812219826,11816419157,11821649368,11821660969,11824795380,11824802659,12890146122,12897490337,12898549678,13963890018,13972289682,15042878405,15042880623,15046017612,15046024516,15046026270,15046028933,15046031518,15046032668,16111383983,16116621386,16119760583,16119763606,16119764103,16119765267,16119767701,16119769840,16119773889,17185120421,17192457110,17193504054,17193505686,17193514169,17193515895,18264107890,18264108167,18267248941,18267250263,18267252658,18267253783,18267255031,19340985188,19340987803,19340995980,19340998950,19340999329,19340999458,20411581271,20414727048,20414728259,20414729419,20414733354,20414735359,20414736244,20414738016,21485333844,21488471293,21488478086,21488480494,21488481509,22562217274,22562222297,22562223275,22562224476,23635952027,23635958786,23635959173,23635960885,23635961481,23635963900,23635964607,24709695480,24709696499,24709700666,24709701419,24709708703,25783436755,25783438451,25783439300,25783440089,25783440911,25783442213,25783442364,25783450958,26857177411,26857177530,26857178764,26857186435,26857187477,26857192309],"groups":{"stable10":[26857179813,20414739510,3226469750,17193505686,19340998400,4300225556,26857192309,23635963900,5373957820,25783448541],"mid10":[3226468617,5382345384,3227517193,23635961481,19340988044,15046026270,18267257443,3226474692,16119763606,25783439300],"unstable10":[19340985188,22562223275,9677322994,16119767701,4308608136,4308604871,9677315681,23635958786,16119764103,10750009740],"top10":[26857179813,20414739510,3226469750,17193505686,19340998400,4300225556,26857192309,23635963900,5373957820,25783448541]}},"add-0030":{"singles":[1048578,1049275,1049289,1049572,1049724,1050695,1050981,1051502,1051818,1052212,1054289,1055092,1056130,1057270,1057635,1057973,1058213,1058323,1058628,1058893,1059132,1060286,1060626,1061181,1061592,1061721,1061845,1063073,1063231,1063301,1064170,1064526,1064607,1064737,1064759,2104112,2107401,2111062,2113322,3149500,5249186,5258992,6292563,6293903,6294881,6295501,6295873,6300482,6300840,6302970,6304147,6305156,6305652,6307397,8392745,8398202,9440258,9440609,9441222,9441380,9445304,9446923,9447074,9451754,9453168,1074792850,1074793007,1074793495,1074793535,1074795191,1074796323,1074796564,1074796910,1074797051,1074798080,1074798248,1074799893,1074801451,1074803174,1074803713,1074803847,1074804537,1074804646,1074804677,1074804741,1074805069,1074805596,1074805996,1075840226,1075840710,1075843831,1076888513,1076901695,1077938103,1077945898,1077947179,1078984950,1078986169,1078993372,1078995755,1080034987,1080038209,1080039060,1080039296,1080043050,1080047066,1082130678,1083180473,1083190044,1083191792,1083193281,1083194866,2148532650,2148536112,2148537539,2148537902,2148539214,2148539439,2148540776,2148542675,2148544072,2148546927,2148547057,2148548399,2149589352,2149591176,2149592564,2149593144,2149594337,2149594549,2151685914,2152728774,2152733177,2152735913,2152740475,2152741614,2153778888,2153782530,2153783656,2153784157,2153785222,2153790293,2154837627,2155879682,2155880839,2155887092,2156921019,2156931286,2156931912,3222277828,3223323179,3223329460,3223333478,3223334732,3223336198,3225431401,3226475594,3226482838,3227524434,3228568853,3229614781,3229616865,3229625590,3229630160,3230663528,4296016391,4296019976,4296021022,4296023373,4296023524,4296023639,4296024808,4296030729,4297065094,4297066182,4297067175,4297069557,4297071814,4297078126,4298118564,4298123246,4301272765,4301273143,4303357393,4303362992,4303368160,4303369063,4303369982,4303370535,4304406747,4304411517,4304414257,4304414913,4304416014,4304420535,5369760879,5369770833,5370808943,5370811276,5370814704,5372914128,5373962704,5375001618,5375010891,5375015811,5377099995,5377106814,5377112257,5378151275,5378152413,5378156619,5378156953,5378161539,6443504036,6443507750,6443514570,6444555825,6444556722,6444562401,6448742720,6448745069,6448751422,6449799651,6450841819,6451892649,6451897993,6451899852,6451900121,7518291589,7518292512,7518300749,7520390171,7521438747,7522487323,7522490066,7524586135,7525634353,7525638395,7525640548,7525645185,8590991574,8592046535,8596229986,8596235875,8596241512,8598327527,8598328095,8599375867,8599382897,8599387448,9664727754,9665788568,9668932816,9669975839,9672066959,9673114852,10738467699,10738473922,10745814512,10746858278,10746859261,10746865152,10746866672,11817457177,11819557203,11819562613,11820609163,12893291734,12893298874,13964948306,13965991055,13968084493,13968084506,13968085960,13968091311,13968092865,13968096580,15033436823,15033441052,15041827683,15041831095,15041832407,15041832861,15041835148,15041835216,16113483406,16114527455,16115576493,16115577106,16115580230,17180928749,17184071121,17189308973,17189311284,17189311371,17189314371,17189317336,17189322730,18263048708,18263052927,18263053510,18263056557,18263057795,18263058643,18263059207,18263061986,18263062698,18263063940,18263064134,18263064205,19328411422,19329462518,19336797598,19336798437,19336798793,19336799426,19336802226,19336804187,19336804714,20410532383,20410532572,20410533655,20410534346,20410535505,20410541250,20410542131,20410545458,21484273968,21484274311,21484275105,21484276279,21484280594,21484283920,21484287676,21484288001,21484289635,22558018391,22558020451,22558024528,22558024638,22558025846,22558026049,22558031303,22558031730,23631757546,23631760296,23631760300,23631760967,23631768163,23631770860,23631770931,23631772716,23631773365,24698165504,24705501061,24705501626,24705502416,24705503193,24705505114,24705505616,24705506274,24705506882,24705507736,24705508103,24705510321,24705511401,24705512342,24705512472,24705513013,24705513486,24705514590,24705514765,25779241148,25779242724,25779243060,25779243251,25779245655,25779246628,25779248727,25779250542,25779250584,25779252538,25779254745,25779255650,25779256109,25779256229,25779256280,26852983120,26852984712,26852985921,26852987062,26852987501,26852988462,26852988652,26852989429,26852990210,26852991520,26852991526,26852992866,26852993272],"groups":{"stable10":[26852992659,19336802106,20410538811,26852984901,19336797301,2156923846,4304411517,5369761688,21484273754,15041837791],"mid10":[23631768163,24705504662,10745814512,17189314719,23631758349,25779256109,10746859735,20410542360,17189322730,18263053510],"unstable10":[26852989429,25779256280,6449799651,18263064134,22558026049,16115577106,8596241512,2155879682,8598328095,17189317336],"top10":[26852992659,19336802106,20410538811,26852984901,19336797301,2156923846,4304411517,5369761688,21484273754,15041837791]}},"antonym-0034":{"singles":[1049707,1053399,1054516,1054677,1054689,1054764,1055499,1055920,1063033,1064198,2097247,2098223,2099048,2099375,2099499,2099587,2100454,2100467,2101203,2101397,2103098,2104539,2104932,2105315,2105641,2106058,2106270,2106944,2107940,2108202,2108855,2109211,2110488,2111819,2112282,2112299,2112388,2112681,3146856,3148576,3151545,3158648,4196274,4196910,4203277,4206420,4208240,4208866,4210653,5243333,5243478,5244727,5245422,5245440,5245865,5246307,5247117,5247510,5247578,5248171,5248233,5248415,5248423,5248996,5250060,5250242,5250943,5253458,5253612,5253941,5254424,5255080,5256304,5257335,5257912,5258565,6296482,6303238,6306018,7342030,7342873,7351407,7354997,7355976,8388741,8389001,8390731,8399450,8401612,1075839738,1075840556,1075841021,1075841462,1075842069,1075843156,1075846183,1075846253,1075847298,1075851119,1075851718,1075851945,1075853057,1076890768,1076891394,1076897493,1077937776,1077941686,1077947336,1078985499,1078985523,1078986757,1078987224,1078988393,1078989423,1078989550,1078990039,1078992017,1078993929,1078995249,1078995253,1078997306,1078997424,1078999771,1080046479,1081083177,2149584490,2149586393,2149587325,2149588667,2149591596,2149594774,2149595958,2149596180,2150631540,2150632311,2150632551,2150632761,2151678886,2151688622,2151692882,2151693266,2152726954,2152729225,2152730453,2152731267,2152732071,2152737894,2152742068,2155873190,2155876686,2155885061,3222279555,3222284245,3224372552,3224373056,3224374405,3224374965,3224375324,3224375731,3224376180,3224377776,3224379002,3224380409,3224382008,3224385487,3224385959,3224387135,3225424296,3225431600,3225434063,3226474973,3226480953,3227517846,3228571442,3228575780,3228581395,3228581559,3229622574,4296024824,4296030464,4297064543,4298114333,4298115818,4298115914,4298116259,4298119232,4298119770,4298120317,4298122264,4298122723,4298122781,4298124039,4298127881,4298128870,4298128971,4299169009,4299171615,4300211050,4300212893,4300221856,4300225250,4301259133,4301263598,4301263821,4301268167,4301272068,4302322200,4302323174,4303363313,4303370028,5371859199,5371867871,5371871001,5372914060,5373954021,5373957849,5373960496,5375004825,5375008057,5375009593,5375013947,5376051509,5377109639,5377111230,6443514105,6445599415,6445600151,6445601247,6446652436,6446659775,6447699267,6447703188,6447705867,6447706241,6447708000,6447709839,6448749021,6448749649,6448751886,6448755089,6448756068,6449792896,6449800758,6449804644,6449805677,6450844294,6450844411,7519354592,7521437308,7521439639,7521448409,7522496915,7523538771,7523545609,7524583929,8590986983,8594130703,8595179523,8595185599,8595188396,8597276612,8597289010,8598332104,9666837021,9668923251,9668928575,9668933626,9668935225,9671024229,9672068660,9672070180,9672073764,9672075490,10738473620,10742668333,10742668829,10742670689,10742673477,10745821829,11816403846,11816406488,11816415816,11818514459,11819556968,11819560446,12885962957,12892251753,12892252360,12892252551,12893293528,12893299775,12893300260,12893300936,12893304347,13963894141,13965987354,13967033641,13967038996,13967042249,13967044558,15039729272,15040777848,15040780205,16108231721,16111371086,16111380546,16112431174,16114525819,16114526515,16114529876,17185114204,17185125108,17188261662,17188263405,17188270880,17188272281,18258857958,18262001150,18262005076,18262008440,18262010033,18262010497,18262011488,18262014183,19332611044,19335744876,19335747937,19335749980,19335753192,19335754177,19335754198,20406347731,20408447717,20409488322,20409490149,20409492019,20409496319,20409497482,21480079397,21482179606,21483225214,21483239062,21483239089,22555929479,22556968576,22556969620,22556972468,22556982058,22556982656,22556982950,23630713607,23630723882,24701306904,24702355480,24703404056,24703414553,24704452632,24704456708,24704457973,24704459135,24704462076,24704464048,24704464527,24704464910,24704465578,25778193389,25778193799,25778193875,25778194871,25778196327,25778197614,25778198004,25778198383,25778200017,25778200687,25778201882,25778202848,25778205925,25778206116,25778206169,25778206933,25778208452,26851934705,26851934792,26851935518,26851936533,26851936750,26851938779,26851940238,26851940356,26851941643,26851941978,26851942816,26851943614,26851943866,26851944015,26851946918,26851947304,26851947328,26851947516],"groups":{"stable10":[16111382598,24704464910,4300215282,26851936750,20409496293,3226474973,5373957106,25778197091,22556972026,20409486720],"mid10":[22556968576,17188263405,16114529876,6447699561,20409492019,19335754198,18262010033,5377104167,11819556968,6450844294],"unstable10":[6447699267,16114526515,6450844411,22556969620,9672075490,12893299775,19335754177,4301263821,4298122781,13967033641],"top10":[16111382598,24704464910,4300215282,26851936750,20409496293,3226474973,5373957106,25778197091,22556972026,20409486720]}}}''',
# ============================== rashomon_circuits/faithfulness.py ==============================
'rashomon_circuits/faithfulness.py': r'''"""Faithfulness of attribution graphs by stability layer (experiments F-A, F-B, F-C).

Question: when the BF16 attribution graph says a feature (or an edge) matters, is that true, and is it
truer for the stable layer of the graph (kept by all 7 noise re-traces) than for the unstable layer?

  F-A  feature -> answer: zero-ablate one BF16-graph feature at a time; compare the measured change in
       the target logit (FP32 readout, demeaned, pre-softcap: the graph's logit node) with the change
       the pruned graph predicts. Compared by node stability tier.
  F-B  edge: from the same single ablations, the measured change in every graph feature's pre-activation
       (what attribution edges describe) against the edge weight and the pruned-graph path sum.
       Compared by edge stability tier.
  F-C  groups: ablate the 10 features with the largest predicted effect within each stability tier
       together; measured vs predicted (sum of single predictions).

The same feature lists (built here from the BF16 graph and the 7 noise-seed graphs, committed as
faith_spec.json) are applied to BF16 and to the quantized models, so F-A/F-B also ask whether the BF16
explanation stays faithful for the deployed quantized model.

Predicted effects use the pruned graph at the default grid point. A[i, j] is the contribution of node j
(at its activation a_j) to node i's pre-activation. Zeroing s removes A[:, s]; a feature t whose
pre-activation moves by d moves its own contributions by d * A[:, t] / a_t (linear above the JumpReLU
threshold). So the predicted change of every node is  P[:, s] = -(I - B)^-1 A[:, s],  B[:, t] = A[:, t] / a_t
for feature columns (error and token nodes never change).
"""
from __future__ import annotations

import json
import os
from functools import partial

import numpy as np
import torch

from .graphs import T_FEAT, T_LOGIT, Summary, dec_key

SPEC_FILE = os.path.join(os.path.dirname(os.path.abspath(__file__)), "faith_spec.json")
TIERS = {"stable": (7, 7), "mid": (3, 6), "unstable": (0, 2)}


# ==================================================================== graph-side predictions
def pruned_prediction(s: Summary, gi: int):
    """Returns (node_keys, M, A) restricted to nodes in the pruned graph at grid gi:
    A = edge weights [dst, src]; M = (I - B)^-1 so that the predicted change of all nodes when
    source column j is zeroed is  -M @ A[:, j]."""
    m = ((s.e_bits >> gi) & 1).astype(bool)
    dst, src, w = s.e_dst[m], s.e_src[m], s.e_w[m].astype(np.float64)
    nodes = np.unique(np.concatenate([dst, src]))
    idx = {int(n): i for i, n in enumerate(nodes)}
    n = len(nodes)
    A = np.zeros((n, n))
    A[[idx[int(d)] for d in dst], [idx[int(c)] for c in src]] = w
    act = np.zeros(n)
    is_feat = nodes < s.n_feat
    act[is_feat] = s.act[nodes[is_feat]]
    B = np.zeros_like(A)
    ok = is_feat & (np.abs(act) > 1e-8)
    B[:, ok] = A[:, ok] / act[ok]
    M = np.linalg.inv(np.eye(n) - B)
    return s.keys[nodes], M, A


def predict_singles(s: Summary, gi: int, sources):
    """Predicted change of every pruned-graph node (rows: node_keys) when each source key is zeroed,
    by the pruned-graph path sum (total) and by the direct edges only."""
    keys, M, A = pruned_prediction(s, gi)
    pos = {int(k): i for i, k in enumerate(keys)}
    direct = np.zeros((len(keys), len(sources)))
    for j, k in enumerate(sources):          # a kept node with no kept edge predicts no change
        if int(k) in pos:
            direct[:, j] = -A[:, pos[int(k)]]
    total = M @ direct
    return keys, total, direct


# ==================================================================== spec (built locally, committed)
def node_stability(gdir: str, pid: str, gi: int, seeds) -> dict:
    sets = [set(Summary(os.path.join(gdir, sd, f"{pid}.npz")).feature_keys(gi).tolist()) for sd in seeds]
    base = Summary(os.path.join(gdir, "base", f"{pid}.npz"))
    return {int(k): sum(int(k) in st for st in sets) for k in base.feature_keys(gi)}


def build_spec(gdir: str, pids, n_single: int = 400, per_tier: int = 50, k_group: int = 10, seed: int = 0) -> dict:
    seeds = sorted(x for x in os.listdir(gdir) if x.startswith("gauss_s") and "+" not in x)
    rng = np.random.default_rng(seed)
    spec = {"_meta": dict(n_single=n_single, per_tier=per_tier, k_group=k_group, seed=seed, seeds=seeds)}
    for pid in pids:
        base = Summary(os.path.join(gdir, "base", f"{pid}.npz"))
        gi = base.meta["default_grid"]
        stab = node_stability(gdir, pid, gi, seeds)
        keys = np.array(sorted(stab))
        cnt = np.array([stab[int(k)] for k in keys])
        # sources: up to per_tier random features from each stability count 0..7, then fill at random
        chosen = []
        for c in range(len(seeds) + 1):
            pool = keys[cnt == c]
            chosen += rng.choice(pool, min(per_tier, len(pool)), replace=False).tolist()
        rest = np.setdiff1d(keys, chosen)
        chosen += rng.choice(rest, max(0, min(n_single - len(chosen), len(rest))), replace=False).tolist()
        chosen = sorted(int(k) for k in chosen)
        # groups: the k features with the largest |predicted logit change| within each tier
        gkeys, total, _ = predict_singles(base, gi, keys)
        t, *_ = dec_key(gkeys)
        li = int(np.flatnonzero(t == T_LOGIT)[0])
        pred = np.abs(total[li])
        groups = {}
        for name, (lo, hi) in TIERS.items():
            m = (cnt >= lo) & (cnt <= hi)
            o = np.argsort(-pred[m], kind="stable")[:k_group]
            groups[f"{name}{k_group}"] = [int(k) for k in keys[m][o]]
        o = np.argsort(-pred, kind="stable")[:k_group]
        groups[f"top{k_group}"] = [int(k) for k in keys[o]]
        spec[pid] = dict(singles=chosen, groups=groups)
    return spec


# ==================================================================== GPU side
@torch.no_grad()
def raw_readout(model, x, target: int, chunk: int = 16384):
    """FP32 readout of a final-norm output x: (raw target logit, raw mean logit, softcapped log P(target)).
    The graph's logit node is the raw (pre-softcap) target logit minus the raw mean logit."""
    u = model.unembed
    u = getattr(u, "old_unembed", u)
    W = u.W_U
    xf = x.float()
    out = torch.empty(W.shape[1], dtype=torch.float32, device=x.device)
    for i in range(0, W.shape[1], chunk):
        out[i:i + chunk] = xf @ W[:, i:i + chunk].float()
    b = getattr(u, "b_U", None)
    if b is not None:
        out += b.float()
    cap = float(getattr(model.cfg, "output_logits_soft_cap", 0.0) or 0.0)
    soft = cap * torch.tanh(out / cap) if cap > 0 else out
    return out[target].item(), out.mean().item(), torch.log_softmax(soft, -1)[target].item()


def _tuples(keys):
    _, layer, pos, feat = dec_key(np.asarray(keys, dtype=np.int64))
    return [(int(l), int(p), int(f), 0.0) for l, p, f in zip(layer, pos, feat)]


@torch.no_grad()
def run_prompt(model, toks, target: int, entry: dict, target_keys, freeze_attention: bool = False,
               max_singles: int | None = None) -> dict:
    """Single ablations (with the pre-activation of every target feature) and group ablations."""
    from .interventions import FinalNormCapture
    _, tl, tp, tf = dec_key(np.asarray(target_keys, dtype=np.int64))
    tl, tp, tf = (torch.as_tensor(a, device=toks.device) for a in (tl, tp, tf))
    cap = FinalNormCapture(model)
    try:
        _, pre = model.get_activations(toks, apply_activation_function=False)
        base_pre = pre[tl, tp, tf].float().cpu().numpy()
        by, bm, blp = raw_readout(model, cap.x, target)
        singles = entry["singles"][:max_singles] if max_singles else entry["singles"]
        dy, dm, dlp = (np.zeros(len(singles), np.float32) for _ in range(3))
        dpre = np.zeros((len(singles), len(target_keys)), np.float16)
        for i, iv in enumerate(_tuples(singles)):
            _, pre = model.feature_intervention(toks, [iv], freeze_attention=freeze_attention,
                                                apply_activation_function=False, return_activations=True)
            y, mu, lp = raw_readout(model, cap.x, target)
            dy[i], dm[i], dlp[i] = y - by, mu - bm, lp - blp
            dpre[i] = (pre[tl, tp, tf].float().cpu().numpy() - base_pre).astype(np.float16)
        groups = {}
        for name, ks in entry["groups"].items():
            model.feature_intervention(toks, _tuples(ks), freeze_attention=freeze_attention, return_activations=False)
            y, mu, lp = raw_readout(model, cap.x, target)
            groups[name] = dict(dy=y - by, dmean=mu - bm, dlogp=lp - blp, n=len(ks))
    finally:
        cap.close()
    return dict(singles=np.asarray(singles, np.int64), dy=dy, dmean=dm, dlogp=dlp, dpre=dpre,
                target_keys=np.asarray(target_keys, np.int64), base_pre=base_pre.astype(np.float32),
                base=np.array([by, bm, blp], np.float32), groups=json.dumps(groups))


# ==================================================================== FP32 single ablations (F-A at full precision)
class FP32Ablator:
    """F-A/F-B/F-C in FP32: the same BF16 weights up-cast to FP32 (the 'fp32' hiprec model, as N2), with the
    ablation done by plain hooks instead of feature_intervention, so no full transcoder ever runs. In BF16
    the readout steps (0.0625-0.5) swamp single-feature effects (~0.1); in FP32 they are ~1e-5.

    Same intervention as circuit-tracer 0.5.5 feature_intervention (no frozen attention, value 0): at
    blocks.l.<feature_input_hook>, the source feature's activation a = JumpReLU(W_enc[f] . x + b_enc[f]) is
    recomputed from the current input; at blocks.l.<feature_output_hook>, -a * W_dec[f] is added at its
    position. Pre-activations of the target features are W_enc[f] . x + b_enc[f] at their layer and position.
    Several ablations run as one batch (one ablation per batch row; row 0 is the clean run)."""

    def __init__(self, model, keys, log=print):
        self.model = model
        _, layer, _, feat = dec_key(np.unique(np.asarray(keys, np.int64)))
        dev = model.cfg.device
        tcs = model.transcoders
        self.rows = {}                     # layer -> (feat -> row index, W_enc rows, b_enc, threshold, W_dec rows)
        for l in np.unique(layer):
            fs = np.unique(feat[layer == l])
            tc = tcs[int(l)]
            W = tc.W_enc                   # lazy: read once from disk, [d_tc, d_model]
            if W.shape[0] != tc.b_enc.shape[0]:
                W = W.T
            ft = torch.as_tensor(fs, device=W.device)
            We = W[ft].to(dev, torch.float32).contiguous()
            del W
            be = tc.b_enc[ft.to(tc.b_enc.device)].to(dev, torch.float32)
            th = tc.activation_function.threshold[ft.to(tc.b_enc.device)].to(dev, torch.float32)
            Wd = tc._get_decoder_vectors(torch.as_tensor(fs)).to(dev, torch.float32)
            self.rows[int(l)] = ({int(f): i for i, f in enumerate(fs)}, We, be, th, Wd)
        n = sum(len(r[0]) for r in self.rows.values())
        log(f"[faith32] FP32 rows for {n} features in {len(self.rows)} layers "
            f"({n * 2 * model.cfg.d_model * 4 / 2**20:.0f} MiB)")
        self.in_hook = model.feature_input_hook
        self.out_hook = model.feature_output_hook
        u = model.unembed
        self.unembed = getattr(u, "old_unembed", u)
        self.cap = float(getattr(model.cfg, "output_logits_soft_cap", 0.0) or 0.0)

    @torch.no_grad()
    def run(self, toks, target: int, target_keys, ablations):
        """ablations: list of lists of feature keys (one list per batch row, [] = clean).
        Returns raw target logit, raw mean logit, log P(target) [B] and target pre-activations [B, n_target]."""
        m = self.model
        B = len(ablations)
        dev = toks.device
        _, tl, tp, tf = dec_key(np.asarray(target_keys, np.int64))
        tgt = {}                           # layer -> (column ids, positions, row ids)
        for l in np.unique(tl):
            c = np.flatnonzero(tl == l)
            ri = self.rows[int(l)][0]
            tgt[int(l)] = (torch.as_tensor(c, device=dev), torch.as_tensor(tp[c], device=dev),
                           torch.as_tensor([ri[int(f)] for f in tf[c]], device=dev))
        src = {}                           # layer -> (batch ids, positions, row ids)
        for b, ks in enumerate(ablations):
            if len(ks):
                _, sl, sp, sf = dec_key(np.asarray(ks, np.int64))
                for l, p_, f in zip(sl, sp, sf):
                    src.setdefault(int(l), ([], [], []))
                    src[int(l)][0].append(b)
                    src[int(l)][1].append(int(p_))
                    src[int(l)][2].append(self.rows[int(l)][0][int(f)])
        src = {l: tuple(torch.as_tensor(x, device=dev) for x in v) for l, v in src.items()}
        pre = torch.zeros(B, len(target_keys), dtype=torch.float32, device=dev)
        delta = {}

        def in_hook(x, hook, l):
            xf = x.float()
            _, We, be, th, Wd = self.rows.get(l, (None,) * 5)
            if l in tgt:
                c, p_, r = tgt[l]
                pre[:, c] = torch.einsum("bnd,nd->bn", xf[:, p_], We[r]) + be[r]
            if l in src:
                b, p_, r = src[l]
                a = (xf[b, p_] * We[r]).sum(-1) + be[r]
                a = a * (a > th[r]).float()
                d = torch.zeros(B, x.shape[1], x.shape[2], dtype=torch.float32, device=dev)
                d.index_put_((b, p_), -a[:, None] * Wd[r], accumulate=True)
                delta[l] = d
            return x

        def out_hook(x, hook, l):
            if l in delta:
                x = x + delta.pop(l).to(x.dtype)
            return x

        hooks = [(f"blocks.{l}.{self.in_hook}", partial(in_hook, l=l)) for l in set(tgt) | set(src)]
        hooks += [(f"blocks.{l}.{self.out_hook}", partial(out_hook, l=l)) for l in src]
        with m.hooks(hooks):
            resid = m(toks[None].expand(B, -1).contiguous(), stop_at_layer=m.cfg.n_layers)
            x = m.ln_final(resid)[:, -1].float()
        assert not delta, f"ablation deltas not applied at layers {sorted(delta)}"
        W = self.unembed.W_U
        logits = x @ W.float() if W.dtype != torch.float32 else x @ W
        b = getattr(self.unembed, "b_U", None)
        if b is not None:
            logits = logits + b.float()
        soft = self.cap * torch.tanh(logits / self.cap) if self.cap > 0 else logits
        return (logits[:, target].cpu().numpy(), logits.mean(-1).cpu().numpy(),
                torch.log_softmax(soft, -1)[:, target].cpu().numpy(), pre.cpu().numpy())


@torch.no_grad()
def run_prompt_fp32(abl: FP32Ablator, toks, target: int, entry: dict, target_keys, batch: int = 8) -> dict:
    """Same outputs as run_prompt (so the analysis reads both), from the FP32 model."""
    singles = list(entry["singles"])
    by, bm, blp, bpre = abl.run(toks, target, target_keys, [[]])
    by, bm, blp, bpre = float(by[0]), float(bm[0]), float(blp[0]), bpre[0]
    dy, dm, dlp = (np.zeros(len(singles), np.float32) for _ in range(3))
    dpre = np.zeros((len(singles), len(target_keys)), np.float32)
    for i in range(0, len(singles), batch):
        chunk = singles[i:i + batch]
        y, mu, lp, pr = abl.run(toks, target, target_keys, [[k] for k in chunk])
        j = slice(i, i + len(chunk))
        dy[j], dm[j], dlp[j], dpre[j] = y - by, mu - bm, lp - blp, pr - bpre
    names = list(entry["groups"])
    y, mu, lp, _ = abl.run(toks, target, target_keys, [entry["groups"][n] for n in names])
    groups = {n: dict(dy=float(y[i] - by), dmean=float(mu[i] - bm), dlogp=float(lp[i] - blp),
                      n=len(entry["groups"][n])) for i, n in enumerate(names)}
    return dict(singles=np.asarray(singles, np.int64), dy=dy, dmean=dm, dlogp=dlp, dpre=dpre,
                target_keys=np.asarray(target_keys, np.int64), base_pre=bpre.astype(np.float32),
                base=np.array([by, bm, blp], np.float32), groups=json.dumps(groups))


def save(res: dict, path: str):
    tmp = path + ".tmp.npz"
    np.savez_compressed(tmp, **res)
    os.replace(tmp, path)


if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser(description="build faith_spec.json from a finished run folder")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    sel = json.load(open(os.path.join(a.out, "selection.json")))
    spec = build_spec(os.path.join(a.out, "graphs"), sel["main"])
    json.dump(spec, open(SPEC_FILE, "w"), separators=(",", ":"))
    n = [len(v["singles"]) for k, v in spec.items() if k != "_meta"]
    print(f"wrote {SPEC_FILE}: {len(n)} prompts, {sum(n)} single ablations (median {int(np.median(n))}/prompt)")
''',
# ============================== rashomon_circuits/fvu.py ==============================
'rashomon_circuits/fvu.py': r'''"""Transcoder reconstruction quality per layer per variant (the transcoder-mismatch control).

FVU_l = ||y - y_hat||^2 / ||y - mean(y)||^2 where y = true MLP output and y_hat = frozen transcoder
reconstruction from the (possibly quantized) MLP input. A rise in FVU under quantization means the
frozen dictionary fits the quantized model less well; the matched-noise variants suffer the same misfit,
which is why they are the right control for graph differences.
"""
from __future__ import annotations

import numpy as np
import torch

from .quant import calibration_batches


def _is_plt(model):
    from circuit_tracer.transcoder import TranscoderSet
    return isinstance(model.transcoders, TranscoderSet)


@torch.no_grad()
def collect_io(model, toks_batch, layers, mb=4):
    """returns {layer: (x_in [T, d], y_out [T, d])} with BOS positions dropped (kept on GPU)."""
    in_names = {f"blocks.{l}.{model.feature_input_hook}": l for l in layers}
    out_names = {f"blocks.{l}.{model.original_feature_output_hook}": l for l in layers}
    xs = {l: [] for l in layers}
    ys = {l: [] for l in layers}
    stop = max(layers) + 1
    for i in range(0, toks_batch.shape[0], mb):
        t = toks_batch[i:i + mb].to(model.cfg.device)
        _, cache = model.run_with_cache(t, names_filter=lambda n: n in in_names or n in out_names,
                                        stop_at_layer=stop)
        for n, l in in_names.items():
            xs[l].append(cache[n][:, 1:].reshape(-1, cache[n].shape[-1]))
        for n, l in out_names.items():
            ys[l].append(cache[n][:, 1:].reshape(-1, cache[n].shape[-1]))
        del cache
    return {l: (torch.cat(xs[l]), torch.cat(ys[l])) for l in layers}


@torch.no_grad()
def layer_fvu(tc, x, y, chunk=1024):
    """FVU, L0, cosine and relative error for one per-layer transcoder."""
    sse = 0.0
    l0 = 0.0
    cos = 0.0
    y = y.float()
    mu = y.mean(0, keepdim=True)
    sst = (y - mu).pow(2).sum().item()
    ynorm2 = y.pow(2).sum().item()
    n = x.shape[0]
    for i in range(0, n, chunk):
        xb = x[i:i + chunk]
        f = tc.encode(xb)
        rec = tc.decode(f, xb).float()
        yb = y[i:i + chunk]
        sse += (yb - rec).pow(2).sum().item()
        l0 += (f > 0).float().sum().item()
        cos += torch.nn.functional.cosine_similarity(yb, rec, dim=-1).sum().item()
    return dict(fvu=sse / max(sst, 1e-12), l0=l0 / n, cos=cos / n, rel_err=(sse / max(ynorm2, 1e-12)) ** 0.5)


def compute_fvu(model, cfg, variant: str, log=print) -> list[dict]:
    if not _is_plt(model):
        log("[fvu] cross-layer transcoder: per-layer FVU skipped")
        return []
    calib = calibration_batches(model, cfg, cfg["fvu_nseq"], cfg["fvu_seqlen"], split="test", seed=cfg["seed"] + 7)
    rows = []
    L = model.cfg.n_layers
    chunk = 7
    for s in range(0, L, chunk):
        layers = list(range(s, min(L, s + chunk)))
        io = collect_io(model, calib, layers)
        for l in layers:
            x, y = io[l]
            r = layer_fvu(model.transcoders[l], x, y)
            r.update(variant=variant, layer=l, n_tokens=int(x.shape[0]))
            rows.append(r)
        del io
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    log(f"[fvu] {variant}: mean FVU {np.mean([r['fvu'] for r in rows]):.4f}, "
        f"mean L0 {np.mean([r['l0'] for r in rows]):.1f}")
    return rows
''',
# ============================== rashomon_circuits/gallery.py ==============================
'rashomon_circuits/gallery.py': r'''"""Paper-style attribution-graph gallery: one figure per prompt comparing BF16 with each variant, plus a
written explanation computed from that prompt's numbers. Output: <out>/results/gallery/{index.html, *.png}.

    python -m rashomon_circuits.gallery --out rc_out
"""
from __future__ import annotations

import argparse
import html
import json
import os
import re

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.collections import LineCollection  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402

from .analysis import A  # noqa: E402
from .graphs import T_FEAT, T_LOGIT, T_TOK, dec_key  # noqa: E402

plt.rcParams["font.family"] = ["DejaVu Sans", "Hiragino Sans GB", "Arial Unicode MS"]  # fallbacks cover CJK prompts

PANELS = ["base", "int8_rtn", "nf4", "gptq4", "int4_rtn", "gauss_s0"]
QUANT4 = ["nf4", "gptq4", "int4_rtn"]
STAB = ["int8_rtn", "nf4", "gptq4", "int4_rtn"]
K_NODES, K_EDGES = 30, 70
C_CORE, C_PART, C_NEW, C_MISS = "#1f4e9a", "#8fb0dc", "#e8833a", "#9a9a9a"
C_POS, C_NEG = "#5b8bc9", "#c8504a"


class G:
    """One variant's graph for one prompt, reduced to its top-K features and the edges between shown nodes."""

    def __init__(self, s):
        self.s = s
        gi = s.meta["default_grid"]
        keys, infl = s.nodes_at(gi)
        t = dec_key(keys)[0]
        m = t == T_FEAT
        o = np.argsort(-infl[m], kind="stable")[:K_NODES]
        self.top = keys[m][o]
        self.top_infl = infl[m][o]
        self.top_set = set(self.top.tolist())
        tf = dec_key(s.keys)[0]
        shown = self.top_set | set(s.keys[(tf == T_TOK) | (tf == T_LOGIT)].tolist())
        d, src, w, sc = s.edges_at(gi)
        keep = np.fromiter(((a in shown) and (b in shown) for a, b in zip(d.tolist(), src.tolist())), bool, len(d))
        d, src, w, sc = d[keep], src[keep], w[keep], sc[keep]
        o = np.argsort(-np.abs(sc) if np.any(sc) else -np.abs(w), kind="stable")[:K_EDGES]
        self.edges = (d[o], src[o], w[o])


def layout(keys, n_layers, n_pos):
    """(layer, position) grid. Each token column is as wide as its busiest layer needs, so crowded positions
    (usually the last token) spread out instead of overlapping. Returns node xy and the column centres."""
    t, l, p, f = dec_key(np.asarray(keys))
    cells = {}
    for k, ti, li, pi in zip(np.asarray(keys).tolist(), t.tolist(), l.tolist(), p.tolist()):
        cells.setdefault((ti, li, pi), []).append(k)
    step = 0.22
    width = [1.0] * n_pos
    for (ti, li, pi), ks in cells.items():
        if ti == T_FEAT:
            width[pi] = max(width[pi], step * len(ks) + 0.4)
    centres, x = [], 0.0
    for w in width:
        centres.append(x + w / 2)
        x += w
    xy = {}
    for (ti, li, pi), ks in cells.items():
        y = -1.2 if ti == T_TOK else (n_layers + 0.8 if ti == T_LOGIT else li)
        for j, k in enumerate(sorted(ks)):
            xy[k] = (centres[pi] + (j - (len(ks) - 1) / 2) * step, y)
    return xy, centres


def draw(ax, g, ref, xy, centres, n_layers, toks, answer, title, stab=None):
    s = g.s
    d, src, w = g.edges
    segs, cols, lws = [], [], []
    wmax = np.abs(w).max() if len(w) else 1.0
    for a, b, wi in zip(d.tolist(), src.tolist(), w.tolist()):
        if a in xy and b in xy:
            segs.append([xy[b], xy[a]])
            cols.append(C_POS if wi > 0 else C_NEG)
            lws.append(0.4 + 2.6 * abs(wi) / wmax)
    ax.add_collection(LineCollection(segs, colors=cols, linewidths=lws, alpha=0.45, zorder=1, rasterized=True))
    tot = max(float(ref.top_infl.sum()), 1e-9)
    if ref is not g:
        miss = [k for k in ref.top.tolist() if k not in g.top_set]
        for k in miss:
            ax.scatter(*xy[k], s=55, facecolors="none", edgecolors=C_MISS, linewidths=1.0, linestyle="--", zorder=2)
    for k, v in zip(g.top.tolist(), g.top_infl.tolist()):
        if stab is not None:
            c = C_CORE if stab[k] == 1.0 else (C_PART if stab[k] > 0 else C_NEW)
        else:
            c = C_CORE if k in ref.top_set else C_NEW
        ax.scatter(*xy[k], s=25 + 400 * v / tot, color=c, edgecolors="white", linewidths=0.6, zorder=3)
    ax.scatter(centres, [-1.2] * len(centres), marker="s", s=30, color="#555555", zorder=3)
    ax.scatter([centres[-1]], [n_layers + 0.8], marker="D", s=60, color="#2b2b2b", zorder=3)
    ax.text(centres[-1], n_layers + 2.0, f"→{answer!r}", ha="center", fontsize=8)
    ax.set_xticks(centres)
    ax.set_xticklabels(toks, rotation=55, ha="right", fontsize=7)
    ax.set_yticks([0, 5, 10, 15, 20, 25])
    ax.set_ylim(-2.2, n_layers + 3)
    ax.set_xlim(centres[0] - 0.6, centres[-1] + (centres[-1] - centres[-2] if len(centres) > 1 else 1) / 2 + 0.2)
    ax.set_ylabel("layer", fontsize=8)
    ax.tick_params(axis="y", labelsize=7)
    for sp in ("top", "right"):
        ax.spines[sp].set_visible(False)
    ax.set_title(title, fontsize=9.5, loc="left")


def explain(pid, p, toks, answer, gs, dist, T, kept, core_n, core_share, top5_lost):
    b = gs["base"]
    t, l, pos, f = dec_key(b.top)
    share = {}
    for pi, li, v in zip(pos.tolist(), l.tolist(), b.top_infl.tolist()):
        share.setdefault(pi, []).append((li, v))
    tot = max(float(b.top_infl.sum()), 1e-9)
    order = sorted(share, key=lambda q: -sum(v for _, v in share[q]))[:2]
    where = "; ".join(f"at {toks[q]!r} (layers {min(x for x, _ in share[q])}–{max(x for x, _ in share[q])}, "
                      f"{100 * sum(v for _, v in share[q]) / tot:.0f}% of top-feature influence)" for q in order)
    lines = [f"BF16 answers {answer!r} with p = {b.s.meta['target_prob']:.2f}. Its {K_NODES} strongest features sit mostly {where}."]
    lines.append(f"{core_n} of those {K_NODES} features stay in the top {K_NODES} of every quantized variant (INT8, NF4, GPTQ-4, INT4-RTN); "
                 f"together they carry {100 * core_share:.0f}% of BF16's top-feature influence.")
    if not top5_lost:
        lines.append("The five strongest BF16 features survive in every 4-bit variant: the change is in the weaker periphery.")
    else:
        lost = ", ".join(f"L{li}/F{fi} in {', '.join(vs)}" for (li, fi), vs in top5_lost.items())
        lines.append(f"Some of the five strongest BF16 features drop out of the top {K_NODES}: {lost}.")
    big = max(QUANT4, key=lambda v: dist.get(v, -1))
    lines.append(f"The 4-bit variant that moves this graph most is {LBL[big]} (d_E {dist.get(big, float('nan')):.2f}; "
                 f"matched-noise floor 0.47).")
    rows = []
    for v in PANELS[1:]:
        g = gs.get(v)
        if g is None:
            continue
        rows.append((LBL[v], dist.get(v), kept.get(v), g.s.meta["error_mass"], g.s.meta["target_prob"], T.get(v)))
    return lines, rows


LBL = {"base": "BF16", "int8_rtn": "INT8-RTN", "nf4": "NF4", "gptq4": "GPTQ-4bit", "int4_rtn": "INT4-RTN",
       "gauss_s0": "Gauss noise (control)"}


def token_labels(prompt, n_pos, exact):
    """Exact tokens when a circuit-tracer JSON exists; otherwise a Gemma-like split, used only if its length
    matches the traced length (the gated tokenizer is not available offline); else position numbers."""
    if exact:
        return exact, True
    t = ["<bos>"] + re.findall(r" ?[A-Za-z]+|\d| ?[^\sA-Za-z\d]| ", prompt)
    if len(t) == n_pos:
        return t, True
    return [f"#{i}" for i in range(n_pos)], False


def fmt(x, nd=2):
    return "–" if x is None or x != x else f"{x:.{nd}f}"


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--limit", type=int, default=0)
    a = ap.parse_args(argv)
    an = A(a.out)
    an.build_distances(reuse=True)
    an.load_interventions()
    q = an.transfer_table("dlogit_y")
    prim = f"top{an.cfg['primary_k']}_ablate"
    q = q[q.intervention == prim]
    Tmap = {(r.prompt_id, r.variant): r.Tr for r in q.itertuples()}
    D = an.D[(an.D.set == "main") & (an.D.grid == an.gi)]
    Dmap = {(r.pid, r.variant): r.d_E for r in D.itertuples()}
    gj = os.path.join(a.out, "graph_json", "graph-metadata.json")
    exact_toks = {}
    if os.path.exists(gj):
        for g in json.load(open(gj))["graphs"]:
            exact_toks[g["slug"].split("__")[0]] = g["prompt_tokens"]
    answers = {r["id"]: r["top1_str"] for r in an.beh["base"]["rows"]}
    try:
        from transformers import AutoTokenizer
        tok = AutoTokenizer.from_pretrained(an.cfg["model_name"], token=os.environ.get("HF_TOKEN"))
    except Exception as e:
        print(f"[gallery] tokenizer unavailable ({type(e).__name__}); using approximate token labels", flush=True)
        tok = None
    outd = os.path.join(an.P["results"], "gallery")
    os.makedirs(outd, exist_ok=True)
    pids = sorted(an.sel["main"], key=lambda x: (an.prompts[x]["task"], x))
    if a.limit:
        pids = pids[:a.limit]
    exported = {f.split("__")[0] for f in os.listdir(os.path.join(a.out, "graph_json")) if "__" in f} \
        if os.path.isdir(os.path.join(a.out, "graph_json")) else set()
    sections = []
    for n, pid in enumerate(pids):
        gs = {v: G(an.S(v, pid)) for v in PANELS if an.S(v, pid) is not None}
        b = gs["base"]
        n_layers = b.s.meta["n_layers"]
        if tok is not None:
            toks, tok_ok = [tok.decode([i]) for i in b.s.meta["input_tokens"]], True
        else:
            toks, tok_ok = token_labels(an.prompts[pid]["prompt"], b.s.meta["n_pos"], exact_toks.get(pid))
        answer = answers.get(pid, an.prompts[pid].get("answer", "?"))
        allk = set()
        for g in gs.values():
            allk |= g.top_set
        tf = dec_key(b.s.keys)[0]
        allk |= set(b.s.keys[(tf == T_TOK) | (tf == T_LOGIT)].tolist())
        xy, centres = layout(sorted(allk), n_layers, b.s.meta["n_pos"])
        stab = {k: np.mean([k in gs[v].top_set for v in STAB if v in gs]) for k in b.top.tolist()}
        core = [k for k in b.top.tolist() if stab[k] == 1.0]
        tot = max(float(b.top_infl.sum()), 1e-9)
        core_share = float(sum(v for k, v in zip(b.top.tolist(), b.top_infl.tolist()) if stab[k] == 1.0)) / tot
        top5_lost = {}
        for k in b.top[:5].tolist():
            vs = [LBL[v] for v in QUANT4 if v in gs and k not in gs[v].top_set]
            if vs:
                _, li, _, fi = dec_key(np.array([k]))
                top5_lost[(int(li[0]), int(fi[0]))] = vs
        dist = {v: Dmap.get((pid, v)) for v in PANELS[1:]}
        T = {v: Tmap.get((pid, v)) for v in PANELS[1:]}
        kept = {v: f"{len(gs[v].top_set & b.top_set)}/{K_NODES}" for v in PANELS[1:] if v in gs}

        fig, axs = plt.subplots(2, 3, figsize=(18, 10.5))
        for ax, v in zip(axs.ravel(), PANELS):
            if v not in gs:
                ax.axis("off")
                continue
            if v == "base":
                ttl = f"BF16 (reference) · p(answer) = {b.s.meta['target_prob']:.2f} · colour = stability across quantized variants"
                draw(ax, b, b, xy, centres, n_layers, toks, answer, ttl, stab=stab)
            else:
                ttl = f"{LBL[v]} · d_E = {fmt(dist[v])} · keeps {kept[v]} top BF16 features · T = {fmt(T[v])}"
                draw(ax, gs[v], b, xy, centres, n_layers, toks, answer, ttl)
        p = an.prompts[pid]
        note = "" if tok_ok else "   (x labels are token positions; exact token split unavailable offline)"
        fig.suptitle(f"{pid} ({p['task']}):  {p['prompt']!r}  →  {answer!r}{note}", fontsize=13, x=0.01, ha="left")
        handles = [Line2D([], [], marker="o", ls="", color=C_CORE, ms=8, label="shared with BF16 (BF16 panel: in all 4 quantized top-30)"),
                   Line2D([], [], marker="o", ls="", color=C_PART, ms=8, label="BF16 panel: in some quantized top-30"),
                   Line2D([], [], marker="o", ls="", color=C_NEW, ms=8, label="new in this variant (BF16 panel: in none of the 4)"),
                   Line2D([], [], marker="o", ls="", mfc="none", mec=C_MISS, ms=8, label="BF16 top feature missing here"),
                   Line2D([], [], color=C_POS, lw=2, label="positive edge"), Line2D([], [], color=C_NEG, lw=2, label="negative edge"),
                   Line2D([], [], marker="s", ls="", color="#555555", ms=6, label="input token"),
                   Line2D([], [], marker="D", ls="", color="#2b2b2b", ms=6, label="answer logit")]
        fig.legend(handles=handles, loc="lower center", ncol=4, fontsize=8.5, frameon=False)
        fig.tight_layout(rect=(0, 0.06, 1, 0.95))
        png = f"{pid}.png"
        fig.savefig(os.path.join(outd, png), dpi=110)
        plt.close(fig)

        lines, rows = explain(pid, p, toks, answer, gs, dist, T, kept, len(core), core_share, top5_lost)
        tbl = "".join(f"<tr><td>{html.escape(r[0])}</td><td>{fmt(r[1])}</td><td>{r[2]}</td><td>{fmt(r[3])}</td>"
                      f"<td>{fmt(r[4])}</td><td>{fmt(r[5])}</td></tr>" for r in rows)
        inter = (" <span class='tag'>interactive JSON in graph_json/</span>" if pid in exported else "")
        sections.append(dict(pid=pid, task=p["task"], maxd=max([x for x in dist.values() if x is not None] or [0]), html=f"""
<section id="{pid}"><h2>{html.escape(pid)} · {html.escape(p['task'])}{inter}</h2>
<p class="prompt"><code>{html.escape(p['prompt'])}</code> → <b>{html.escape(answer)}</b></p>
<img src="{png}" alt="Attribution graphs for {html.escape(pid)}" loading="lazy">
<div class="explain"><ul>{''.join(f'<li>{html.escape(x)}</li>' for x in lines)}</ul>
<table><tr><th>variant</th><th>d_E</th><th>top-30 kept</th><th>error mass</th><th>p(answer)</th><th>T (top-{an.cfg['primary_k']} ablation)</th></tr>
<tr><td>BF16</td><td>0</td><td>30/30</td><td>{fmt(b.s.meta['error_mass'])}</td><td>{fmt(b.s.meta['target_prob'])}</td><td>1</td></tr>{tbl}</table></div></section>"""))
        print(f"[gallery] {n + 1}/{len(pids)} {pid}", flush=True)

    nav = " · ".join(f"<a href='#{s['pid']}'>{s['pid']}</a>" for s in sections)
    page = f"""<!DOCTYPE html><html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>Attribution graphs under quantization: every prompt</title><style>
body{{font-family:-apple-system,BlinkMacSystemFont,"Segoe UI",sans-serif;max-width:1180px;margin:2rem auto;padding:0 1rem;color:#1d1d1f;line-height:1.5}}
h1{{font-size:1.7rem;margin-bottom:.2rem}} h2{{font-size:1.15rem;margin:0 0 .3rem}} section{{border-top:1px solid #ddd;padding:1.6rem 0}}
img{{width:100%;height:auto;border:1px solid #eee;border-radius:6px}} .prompt{{margin:.2rem 0 .8rem}} code{{background:#f4f4f6;padding:.1rem .35rem;border-radius:4px}}
table{{border-collapse:collapse;font-size:.88rem;margin-top:.5rem}} td,th{{padding:.25rem .7rem;border-bottom:1px solid #eee;text-align:left}} th{{color:#555;font-weight:600}}
.tag{{font-size:.75rem;background:#eef3fb;color:#1f4e9a;padding:.1rem .45rem;border-radius:10px;margin-left:.4rem;font-weight:500}}
.nav{{font-size:.82rem;color:#555}} .nav a{{color:#1f4e9a;text-decoration:none}} .lead{{font-size:1.02rem}}
</style></head><body>
<h1>Attribution graphs under quantization, prompt by prompt</h1>
<p class="lead">Gemma-2-2B with Gemma Scope transcoders. Each figure shows the BF16 attribution graph and the graph for the same prompt under INT8, NF4, GPTQ-4bit, INT4-RTN and a random-noise control of the same size as INT4's error. Every model gives the same answer as BF16 on all {len(sections)} prompts.</p>
<h3>How to read a figure</h3><ul>
<li><b>Axes:</b> x is the input token, y the layer. Squares at the bottom are input tokens; the diamond at the top is the answer logit.</li>
<li><b>Nodes</b> are the {K_NODES} transcoder features with the most influence on the answer (default pruning 0.8 / 0.98); size is that influence.</li>
<li><b>BF16 panel colour</b> = how stable the feature is: dark blue if it stays in the top {K_NODES} of all four quantized models, light blue if in some, orange if in none.</li>
<li><b>Variant panels:</b> dark blue = also a top feature in BF16, orange = new, hollow grey = a BF16 top feature that dropped out here.</li>
<li><b>Edges:</b> the {K_EDGES} strongest edges between shown nodes; blue excites, red inhibits; width is weight.</li>
<li><b>d_E</b> = edge distance to BF16 (0 identical, 1 nothing shared; matched-noise floor 0.47, a different prompt 0.78). <b>T</b> = how much ablating BF16's top-{an.cfg['primary_k']} features moves the answer in this model, relative to BF16 (1 = same effect); "–" means the ablation moved the BF16 answer by less than 0.1 logit, so the ratio is undefined.</li></ul>
<p class="nav">{nav}</p>
{''.join(s['html'] for s in sections)}
</body></html>"""
    with open(os.path.join(outd, "index.html"), "w") as fh:
        fh.write(page)
    print(f"[gallery] wrote {outd}/index.html", flush=True)


if __name__ == "__main__":
    main()
''',
# ============================== rashomon_circuits/graphs.py ==============================
'rashomon_circuits/graphs.py': r'''"""Attribution graphs -> compact keyed summaries.

circuit-tracer orders adjacency rows/cols as
    [selected features | error nodes (layer-major, n_layers*n_pos) | token nodes (n_pos) | logit nodes]
with rows = targets, cols = sources. Feature node i is active_features[selected_features[i]] =
(layer, pos, feature_id). Because the transcoder basis is frozen for every variant, the key
(layer, pos, feature_id) means the same thing in every graph, so graphs from different variants can
be compared node-by-node and edge-by-edge.

A summary stores every node (key, influence, activation) and the union of pruned edges over the
(tau_n, tau_e) grid with a bitmask saying at which grid points each edge/node survives.
"""
from __future__ import annotations

import json
import os
import time

import numpy as np
import torch

T_FEAT, T_ERR, T_TOK, T_LOGIT = 0, 1, 2, 3


def enc_key(t, layer, pos, feat):
    t = np.asarray(t, dtype=np.int64)
    return (((t * 64 + np.asarray(layer, np.int64)) * 1024 + np.asarray(pos, np.int64)) << 20) | np.asarray(feat, np.int64)


def dec_key(k):
    k = np.asarray(k, dtype=np.int64)
    feat = k & ((1 << 20) - 1)
    rest = k >> 20
    pos = rest % 1024
    rest = rest // 1024
    layer = rest % 64
    t = rest // 64
    return t, layer, pos, feat


def grid_points(cfg):
    return [(tn, te) for tn in cfg["node_thresholds"] for te in cfg["edge_thresholds"]]


def default_grid_index(cfg):
    return grid_points(cfg).index(tuple(cfg["default_grid"]))


def run_attribution(model, toks, target_id: int, cfg: dict, hiprec: bool = False):
    from circuit_tracer import attribute
    return attribute(
        toks, model,
        attribution_targets=torch.tensor([int(target_id)]),
        batch_size=cfg["attr_batch_size_hiprec"] if hiprec else cfg["attr_batch_size"],
        max_feature_nodes=cfg["max_feature_nodes"],
        offload=cfg["offload_hiprec"] if hiprec else cfg["offload"],
        verbose=False,
    )


@torch.no_grad()
def summarize(graph, cfg: dict, device=None) -> dict:
    from circuit_tracer.graph import (compute_edge_influence, compute_graph_scores,
                                      compute_node_influence, prune_graph)

    device = device or ("cuda" if torch.cuda.is_available() else "cpu")
    graph.to(device)
    A = graph.adjacency_matrix.float()
    graph.adjacency_matrix = A
    N = A.shape[0]
    n_pos = len(graph.input_tokens)
    n_layers = graph.cfg.n_layers
    n_logits = len(graph.logit_targets)
    sel = graph.selected_features.cpu()
    n_feat = len(sel)
    af = graph.active_features.cpu()[sel]
    acts_all = graph.activation_values.cpu()
    acts = acts_all[sel] if len(acts_all) == len(graph.active_features) else acts_all[:n_feat]

    # ----- node keys
    keys = np.zeros(N, dtype=np.int64)
    keys[:n_feat] = enc_key(T_FEAT, af[:, 0].numpy(), af[:, 1].numpy(), af[:, 2].numpy())
    e = np.arange(n_layers * n_pos)
    keys[n_feat:n_feat + n_layers * n_pos] = enc_key(T_ERR, e // n_pos, e % n_pos, 0)
    p = np.arange(n_pos)
    s = n_feat + n_layers * n_pos
    keys[s:s + n_pos] = enc_key(T_TOK, 0, p, 0)
    keys[s + n_pos:] = enc_key(T_LOGIT, n_layers, n_pos - 1, graph.logit_token_ids.cpu().numpy())

    # ----- influence on the target logit (full, unpruned graph)
    lw = torch.zeros(N, device=A.device)
    lw[-n_logits:] = graph.logit_probabilities.float()
    lw_n = lw / lw.sum().clamp(min=1e-12)
    infl = compute_node_influence(A, lw_n).float()
    feat_m = infl[:n_feat].sum().item()
    err_m = infl[n_feat:s].sum().item()
    tok_m = infl[s:s + n_pos].sum().item()
    tot = feat_m + err_m + tok_m
    try:
        rep, comp = compute_graph_scores(graph)
    except Exception:
        rep, comp = float("nan"), float("nan")

    # ----- pruning grid
    grids = grid_points(cfg)
    dgi = default_grid_index(cfg)
    lin_all, bit_all = [], []
    node_bits = torch.zeros(N, dtype=torch.int32, device=A.device)
    edge_score_default = None
    for gi, (tn, te) in enumerate(grids):
        pr = prune_graph(graph, node_threshold=tn, edge_threshold=te)
        node_bits |= pr.node_mask.int() << gi
        r, c = pr.edge_mask.nonzero(as_tuple=True)
        lin_all.append(r.long() * N + c.long())
        bit_all.append(torch.full_like(r, 1 << gi, dtype=torch.int32))
        if gi == dgi:
            pm = A.clone()
            pm[~pr.node_mask] = 0
            pm[:, ~pr.node_mask] = 0
            edge_score_default = compute_edge_influence(pm, lw_n)
    lin = torch.cat(lin_all)
    bits = torch.cat(bit_all)
    uniq, inv = torch.unique(lin, return_inverse=True)
    ebits = torch.zeros(len(uniq), dtype=torch.int32, device=A.device).scatter_add_(0, inv, bits)
    r = (uniq // N).long()
    c = (uniq % N).long()
    ew = A[r, c]
    es = edge_score_default[r, c] if edge_score_default is not None else torch.zeros_like(ew)

    meta = dict(
        n_nodes=int(N), n_feat=int(n_feat), n_pos=int(n_pos), n_layers=int(n_layers), n_logits=int(n_logits),
        n_active_total=int(len(graph.active_features)),
        target=int(graph.logit_token_ids[0].item()), target_prob=float(graph.logit_probabilities[0].item()),
        error_mass=err_m / max(tot, 1e-12), feature_mass=feat_m / max(tot, 1e-12), token_mass=tok_m / max(tot, 1e-12),
        replacement_score=float(rep), completeness_score=float(comp), grids=grids, default_grid=dgi,
        input_tokens=[int(t) for t in graph.input_tokens.cpu().tolist()],
        n_edges_default=int(((ebits >> dgi) & 1).sum().item()),
        n_nodes_default=int(((node_bits >> dgi) & 1).sum().item()),
    )
    return dict(
        keys=keys, infl=infl.cpu().numpy().astype(np.float32), act=acts.float().numpy().astype(np.float32),
        node_bits=node_bits.cpu().numpy().astype(np.int32),
        e_dst=r.cpu().numpy().astype(np.int32), e_src=c.cpu().numpy().astype(np.int32),
        e_w=ew.cpu().numpy().astype(np.float32), e_bits=ebits.cpu().numpy().astype(np.int32),
        e_score=es.float().cpu().numpy().astype(np.float32), meta=meta,
    )


@torch.no_grad()
def feature_acts(model, toks) -> tuple[np.ndarray, np.ndarray]:
    """Every active transcoder feature on the prompt (forward pass only, no gradients): keys (layer, pos, feature)
    as in the graph summaries, and activation values. BOS is zeroed by circuit-tracer. This is the activation-level
    view (does the same feature fire?), independent of the linearised attribution and of pruning."""
    _, a = model.get_activations(toks, sparse=True)
    a = a.coalesce()
    idx = a.indices().cpu().numpy()
    val = a.values().float().cpu().numpy()
    m = val > 0
    keys = enc_key(T_FEAT, idx[0][m], idx[1][m], idx[2][m])
    o = np.argsort(keys)
    return keys[o], val[m][o].astype(np.float32)


def save_feature_acts(model, toks, path: str):
    k, v = feature_acts(model, toks)
    tmp = path + ".tmp.npz"
    np.savez_compressed(tmp, keys=k, vals=v.astype(np.float16))
    os.replace(tmp, path)
    return len(k)


def acts_path(graph_dir: str, pid: str) -> str:
    return os.path.join(graph_dir, f"{pid}.acts.npz")


def save_summary(summ: dict, path: str, extra_meta: dict | None = None):
    meta = dict(summ["meta"])
    if extra_meta:
        meta.update(extra_meta)
    arrs = {k: v for k, v in summ.items() if k != "meta"}
    tmp = path + ".tmp.npz"
    np.savez_compressed(tmp, meta=np.array(json.dumps(meta)), **arrs)
    os.replace(tmp, path)


class Summary:
    """Lazy view over a saved summary."""

    def __init__(self, path: str):
        z = np.load(path, allow_pickle=False)
        self.meta = json.loads(str(z["meta"]))
        for k in ("keys", "infl", "act", "node_bits", "e_dst", "e_src", "e_w", "e_bits", "e_score"):
            setattr(self, k, z[k])
        self.n_feat = self.meta["n_feat"]

    # nodes ------------------------------------------------------------
    def feature_keys(self, gi=None):
        k = self.keys[: self.n_feat]
        if gi is None:
            return k
        return k[((self.node_bits[: self.n_feat] >> gi) & 1).astype(bool)]

    def feature_table(self):
        """(keys, influence, activation) for all selected features."""
        return self.keys[: self.n_feat], self.infl[: self.n_feat], self.act[: self.n_feat]

    def nodes_at(self, gi):
        m = ((self.node_bits >> gi) & 1).astype(bool)
        return self.keys[m], self.infl[m]

    # edges ------------------------------------------------------------
    def edges_at(self, gi):
        m = ((self.e_bits >> gi) & 1).astype(bool)
        return self.keys[self.e_dst[m]], self.keys[self.e_src[m]], self.e_w[m], self.e_score[m]

    def top_edges(self, gi, k):
        d, s, w, sc = self.edges_at(gi)
        rank = sc if gi == self.meta["default_grid"] else np.abs(w)   # edge influence only stored at default
        o = np.argsort(-rank, kind="stable")[:k]
        return d[o], s[o], w[o], sc[o]


def export_example_json(graph, slug: str, out_dir: str, cfg: dict, log=print):
    """Neuronpedia/circuit-tracer frontend JSON (Figure 1 side-by-side graphs)."""
    try:
        from circuit_tracer.utils.create_graph_files import create_graph_files
        tn, te = cfg["default_grid"]
        create_graph_files(graph, slug=slug, output_path=out_dir, node_threshold=tn, edge_threshold=te)
        log(f"[export] wrote {slug} -> {out_dir}")
    except Exception as e:
        log(f"[export] skipped {slug}: {type(e).__name__}: {e}")


def trace_and_save(model, toks, target_id, cfg, path, extra_meta, hiprec=False, export=None, log=print):
    t0 = time.time()
    g = run_attribution(model, toks, target_id, cfg, hiprec=hiprec)
    t1 = time.time()
    summ = summarize(g, cfg)
    if export is not None:
        export_example_json(g, export[0], export[1], cfg, log=log)
    em = dict(extra_meta)
    em.update(attr_seconds=t1 - t0, summary_seconds=time.time() - t1)
    save_summary(summ, path, em)
    del g
    return summ["meta"], t1 - t0
''',
# ============================== rashomon_circuits/interventions.py ==============================
'rashomon_circuits/interventions.py': r'''"""Intervention transfer (RQ3, RQ5, cross-precision matrix).

A standardised intervention I = list of (layer, pos, feature, value) is built from the *BF16* graph and
applied unchanged to every variant through circuit-tracer's ``feature_intervention``:
  topK_ablate      top-K BF16 features by influence on the target logit, set to 0          (K in topk)
  topK_steer{s}    same features set to s * a_BF16                                         (s in steer_scales)
  randK_ablate     K features matched on |activation| to the top-K but outside them        (baseline)
  consK_ablate     top-K BF16 features that survive pruning in *every* main variant        (RQ5, stable)
  fragK_ablate     top-K BF16 features missing from >= 1 main variant graph                (RQ5, fragile)
  src:<v>          top-k features of variant v's own graph, ablated (cross-precision matrix)
For each we record the change in logit(y) and in logit(y) - logit(foil), and whether argmax flips.
Transfer ratio T_q = Delta_q / Delta_BF16 is computed in the analysis (plus sign agreement and
effect-size differences, which stay stable when Delta_BF16 is near 0).
"""
from __future__ import annotations

import json
import os
import random

import numpy as np
import torch

from .graphs import T_FEAT, dec_key


def _feat_tuples(keys, values):
    t, layer, pos, feat = dec_key(np.asarray(keys))
    return [(int(l), int(p), int(f), float(v)) for l, p, f, v in zip(layer, pos, feat, values)]


def build_interventions(cfg, base, presence: dict, cross: dict, pid: str) -> dict:
    """base: Summary of BF16 graph; presence: variant -> set(feature keys at default grid);
    cross: variant -> Summary (sources for the cross-precision matrix)."""
    keys, infl, act = base.feature_table()
    order = np.argsort(-infl, kind="stable")
    keys, infl, act = keys[order], infl[order], act[order]
    out = {}
    kmax = max(cfg["topk"])
    for k in cfg["topk"]:
        out[f"top{k}_ablate"] = _feat_tuples(keys[:k], np.zeros(min(k, len(keys))))
    ks = cfg["steer_k"]
    for s in cfg["steer_scales"]:
        out[f"top{ks}_steer{s:+g}"] = _feat_tuples(keys[:ks], s * act[:ks])
    # random features matched on |activation| (outside the top-kmax)
    rng = random.Random(f"{pid}-rand")
    pool = list(range(kmax, len(keys)))
    for k in cfg["topk"]:
        chosen = []
        avail = set(pool)
        for i in range(min(k, len(keys))):
            if not avail:
                break
            cand = sorted(avail, key=lambda j: abs(abs(act[j]) - abs(act[i])))[:5]
            j = rng.choice(cand)
            chosen.append(j)
            avail.discard(j)
        out[f"rand{k}_ablate"] = _feat_tuples(keys[chosen], np.zeros(len(chosen)))
    # consensus vs fragile (RQ5)
    gi = base.meta["default_grid"]
    base_pruned = set(base.feature_keys(gi).tolist())
    others = [v for v in presence if v != "base"]
    k = cfg["primary_k"]
    if others:
        cons = [kk for kk in keys if kk in base_pruned and all(kk in presence[v] for v in others)]
        frag = [kk for kk in keys if kk in base_pruned and any(kk not in presence[v] for v in others)]
        out[f"cons{k}_ablate"] = _feat_tuples(cons[:k], np.zeros(len(cons[:k])))
        out[f"frag{k}_ablate"] = _feat_tuples(frag[:k], np.zeros(len(frag[:k])))
    # cross-precision sources
    for v, sm in cross.items():
        kk, ii, _ = sm.feature_table()
        o = np.argsort(-ii, kind="stable")[:k]
        out[f"src:{v}"] = _feat_tuples(kk[o], np.zeros(len(o)))
    return {n: iv for n, iv in out.items() if len(iv) > 0}


def certificate_spec(graph_dir: str, pids, k: int = 10) -> dict:
    """S4 v2: the certified / uncertified feature sets for every prompt, computed once from the BF16 graph
    and all gauss_s* noise-seed graphs, so the GPU run only applies a fixed, committed list."""
    from . import graphs as G
    seeds = sorted(x for x in os.listdir(graph_dir) if x.startswith("gauss_s"))
    spec = {"_meta": dict(k=k, seeds=seeds)}
    for pid in pids:
        bp = os.path.join(graph_dir, "base", f"{pid}.npz")
        if not os.path.exists(bp) or not all(os.path.exists(os.path.join(graph_dir, s, f"{pid}.npz")) for s in seeds):
            continue
        base = G.Summary(bp)
        gi = base.meta["default_grid"]
        sp = [set(G.Summary(os.path.join(graph_dir, s, f"{pid}.npz")).feature_keys(gi).tolist()) for s in seeds]
        ivs = build_certificate_interventions(base, sp, k=k)
        if ivs:
            spec[pid] = ivs                                    # {"certN_ablate": [...], "uncertN_ablate": [...]}
    return spec


def build_certificate_interventions(base, seed_presence: list, k: int = 3) -> dict:
    """Causal test of the noise-seed certificate: the k most influential *uncertified* BF16 features
    (kept by at most a third of the noise seeds) vs k *certified* ones (kept by every seed), matched
    one-to-one on influence."""
    keys, infl, _ = base.feature_table()
    gi = base.meta["default_grid"]
    pruned = set(base.feature_keys(gi).tolist())
    n = len(seed_presence)
    stab = {kk: sum(kk in s for s in seed_presence) for kk in keys if kk in pruned}
    inf = dict(zip(keys.tolist(), infl.tolist()))
    cert_pool = [kk for kk, s in stab.items() if s == n]
    cert, kept = [], []
    li = lambda kk: np.log(inf[kk] + 1e-12)
    for u in sorted([kk for kk, s in stab.items() if s <= max(1, n // 3)], key=lambda kk: -inf[kk]):
        if len(cert) == k or not cert_pool:
            break
        j = min(cert_pool, key=lambda kk: abs(li(kk) - li(u)))   # nearest-influence certified partner
        if abs(li(j) - li(u)) > np.log(2):                       # no partner within 2x influence: skip
            continue
        cert.append(j)
        kept.append(u)
        cert_pool.remove(j)
    unc = kept
    if not cert:
        return {}
    return {f"cert{len(cert)}_ablate": _feat_tuples(np.array(cert), np.zeros(len(cert))),
            f"uncert{len(unc)}_ablate": _feat_tuples(np.array(unc), np.zeros(len(unc)))}


class FinalNormCapture:
    """Keeps the last-position output of the model's final norm on every forward, so the readout
    (unembedding + softcap) can be redone in FP32. The model's own logits are BF16: near |logit| ~ 25
    they move in steps of 0.125, coarser than the effect of ablating a few features."""

    def __init__(self, model):
        self.x = None
        self.handle = model.ln_final.register_forward_hook(self._hook)

    def _hook(self, module, inputs, output):
        self.x = output[0, -1].detach()

    def close(self):
        self.handle.remove()


@torch.no_grad()
def fp32_readout(model, x, chunk: int = 16384):
    """FP32 logits over the whole vocabulary from a final-norm output x [d_model] (W_U up-cast in chunks)."""
    u = model.unembed
    u = getattr(u, "old_unembed", u)
    W = u.W_U                                                  # [d_model, d_vocab]
    xf = x.float()
    out = torch.empty(W.shape[1], dtype=torch.float32, device=x.device)
    for i in range(0, W.shape[1], chunk):
        out[i:i + chunk] = xf @ W[:, i:i + chunk].float()
    b = getattr(u, "b_U", None)
    if b is not None:
        out += b.float()
    cap = float(getattr(model.cfg, "output_logits_soft_cap", 0.0) or 0.0)
    if cap > 0:
        out = cap * torch.tanh(out / cap)
    return out


@torch.no_grad()
def run_prompt(model, cfg, toks, target: int, foil: int, interventions: dict, fp32: bool = False) -> list[dict]:
    cap = FinalNormCapture(model) if fp32 else None
    try:
        logits, acts = model.get_activations(toks)             # dense [n_layers, n_pos, d_tc]
        last = logits[0, -1].float()
        b_y, b_f = last[target].item(), last[foil].item()
        b_arg = int(last.argmax())
        if fp32:
            l32 = fp32_readout(model, cap.x)
            b32 = dict(y=l32[target].item(), f=l32[foil].item(), lp=torch.log_softmax(l32, -1)[target].item())
        rows = []
        for name, iv in interventions.items():
            ivs = [(l, p, f, v) for (l, p, f, v) in iv]
            here = torch.stack([acts[l, p, f].float() for (l, p, f, _) in ivs]) if ivs else torch.zeros(0)
            lg, _ = model.feature_intervention(toks, ivs, freeze_attention=cfg["freeze_attention"],
                                               return_activations=False)
            nl = lg[0, -1].float()
            i_y, i_f = nl[target].item(), nl[foil].item()
            r = dict(
                intervention=name, n_feats=len(ivs), n_active_here=int((here > 0).sum().item()),
                act_sum_here=float(here.abs().sum().item()),
                base_logit_y=b_y, base_logit_foil=b_f, int_logit_y=i_y, int_logit_foil=i_f,
                dlogit_y=i_y - b_y, dld=(i_y - i_f) - (b_y - b_f),
                base_argmax=b_arg, int_argmax=int(nl.argmax()), flip=int(int(nl.argmax()) != b_arg),
                base_prob_y=float(torch.softmax(last, -1)[target]), int_prob_y=float(torch.softmax(nl, -1)[target]),
            )
            if fp32:
                n32 = fp32_readout(model, cap.x)
                i32 = dict(y=n32[target].item(), f=n32[foil].item(), lp=torch.log_softmax(n32, -1)[target].item())
                r.update(base_logit_y32=b32["y"], int_logit_y32=i32["y"],
                         dlogit_y32=i32["y"] - b32["y"], dld32=(i32["y"] - i32["f"]) - (b32["y"] - b32["f"]),
                         dlogp32=i32["lp"] - b32["lp"],
                         readout_gap=abs(b32["y"] - b_y))       # FP32 vs model logit: should be well under 0.5
            rows.append(r)
        del acts
        return rows
    finally:
        if cap is not None:
            cap.close()


def save_rows(rows, path):
    tmp = path + ".tmp"
    with open(tmp, "w") as f:
        json.dump(rows, f)
    os.replace(tmp, path)
''',
# ============================== rashomon_circuits/kernel_check.py ==============================
'rashomon_circuits/kernel_check.py': r'''"""Real-kernel spot check (appendix; reviewer objection (b) "dequantized simulation != real kernels").

1. HF model in BF16 -> next-token log-probs (A).
2. Same HF model with every decoder-layer nn.Linear replaced by our simulated NF4 (quant.nf4) -> (B).
   Also checks, matrix by matrix, that quant.nf4 reproduces bitsandbytes' own dequantized weights.
3. HF model loaded with real bitsandbytes NF4 kernels (load_in_4bit) -> (C).
Reports top-1 agreement and KL for A-B, A-C, B-C, plus agreement between HF-sim and the
TransformerLens-sim behaviour (sanity check that both simulation paths agree).
"""
from __future__ import annotations

import gc
import json

import numpy as np
import torch

from . import quant


@torch.no_grad()
def _logprobs(model, tok, prompts, dev):
    out = []
    for p in prompts:
        ids = tok(p, return_tensors="pt").input_ids.to(dev)
        out.append(torch.log_softmax(model(ids).logits[0, -1].float(), -1).cpu())
    return torch.stack(out)


def _kl(p_log, q_log):
    return (p_log.exp() * (p_log - q_log)).sum(-1)


def run(cfg, prompts, tl_nf4_top1: dict | None, log=print) -> dict:
    from transformers import AutoModelForCausalLM, AutoTokenizer
    try:
        from transformers import BitsAndBytesConfig
        import bitsandbytes  # noqa: F401
    except Exception as e:
        return dict(skipped=f"bitsandbytes unavailable: {e}")
    if not torch.cuda.is_available():
        return dict(skipped="no CUDA")
    dev = "cuda"
    texts = [p["prompt"] for p in prompts]
    tok = AutoTokenizer.from_pretrained(cfg["model_name"])
    kw = dict(attn_implementation="eager") if "gemma" in cfg["model_name"] else {}
    m = AutoModelForCausalLM.from_pretrained(cfg["model_name"], torch_dtype=torch.bfloat16, device_map=dev, **kw)
    m.eval()
    A = _logprobs(m, tok, texts, dev)
    # simulated NF4 on every Linear inside the decoder layers (lm_head / embeddings stay BF16)
    max_diff, frac_equal, n_mat = 0.0, [], 0
    for name, mod in m.model.layers.named_modules():
        if isinstance(mod, torch.nn.Linear):
            W = mod.weight.data
            sim = quant.nf4(W.float(), cfg.get("nf4_blocksize", 64))
            ref = quant.nf4_bnb(W.float(), cfg.get("nf4_blocksize", 64))
            if ref is not None:
                d = (sim.to(torch.bfloat16).float() - ref.to(torch.bfloat16).float()).abs()
                max_diff = max(max_diff, float(d.max()))
                frac_equal.append(float((d == 0).float().mean()))
            mod.weight.data.copy_(sim.to(W.dtype))
            n_mat += 1
    B = _logprobs(m, tok, texts, dev)
    del m
    gc.collect()
    torch.cuda.empty_cache()
    bnb_cfg = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4",
                                 bnb_4bit_compute_dtype=torch.bfloat16, bnb_4bit_use_double_quant=False)
    m = AutoModelForCausalLM.from_pretrained(cfg["model_name"], quantization_config=bnb_cfg, device_map=dev, **kw)
    m.eval()
    C = _logprobs(m, tok, texts, dev)
    del m
    gc.collect()
    torch.cuda.empty_cache()
    a1, b1, c1 = A.argmax(-1), B.argmax(-1), C.argmax(-1)
    res = dict(
        n_prompts=len(texts), n_matrices=n_mat,
        sim_vs_bnb_weights_max_abs_diff=max_diff,
        sim_vs_bnb_weights_frac_identical=float(np.mean(frac_equal)) if frac_equal else None,
        top1_agree_bf16_sim=float((a1 == b1).float().mean()), top1_agree_bf16_real=float((a1 == c1).float().mean()),
        top1_agree_sim_real=float((b1 == c1).float().mean()),
        kl_bf16_sim=float(_kl(A, B).mean()), kl_bf16_real=float(_kl(A, C).mean()), kl_real_sim=float(_kl(C, B).mean()),
    )
    if tl_nf4_top1:
        agree = [int(b1[i]) == tl_nf4_top1.get(p["id"], -1) for i, p in enumerate(prompts)]
        res["top1_agree_hf_sim_vs_tl_sim"] = float(np.mean(agree))
    log("[kernel] " + json.dumps(res))
    return res
''',
# ============================== rashomon_circuits/metrics.py ==============================
'rashomon_circuits/metrics.py': r'''"""Graph distances and multiplicity metrics.

Distances between two summaries of the same prompt (same tokens -> same positions):
  J_E   edge Jaccard               |E_a & E_b| / |E_a | E_b|                     d_E = 1 - J_E
  J_V   feature-node Jaccard       over keyed (layer, pos, feature) nodes
  J_w   weighted edge Jaccard      sum min(|w_a|,|w_b|) / sum max(|w_a|,|w_b|)
  J_Vw  influence-weighted node Jaccard
  J_K   fixed-budget edge Jaccard  top-K edges by edge influence (controls for graph size)
  J_S   supernode edge Jaccard     features coarsened to (layer, feature_id), positions merged
Multiplicity (Marx, Calmon & Ustun 2020, adapted to mechanisms):
  ambiguity    alpha(delta) = 1/n sum_i 1[max_q d(G0(x_i), Gq(x_i)) > delta]
  discrepancy  Delta(delta) = max_q 1/n sum_i 1[d(G0(x_i), Gq(x_i)) > delta]
  explanation multiplicity M_{eps,tau} = 1/|S| sum_x 1[max_{i,j in R_eps} d(G_i, G_j) > tau]
  predictive ambiguity     A_eps = 1/N sum_i 1[exists c in R_eps: f_c(x_i) != f_0(x_i)]
"""
from __future__ import annotations

import numpy as np

from .graphs import T_FEAT, dec_key, enc_key

_EDGE_DT = np.dtype([("d", "<i8"), ("s", "<i8")])


def _edge_arr(d, s):
    a = np.empty(len(d), dtype=_EDGE_DT)
    a["d"], a["s"] = d, s
    return a


def _jaccards_from_weighted(ka, wa, kb, wb):
    """generic: ka/kb unique keys (any sortable dtype) with weights -> (J, J_weighted, n_a, n_b, n_inter)."""
    na, nb = len(ka), len(kb)
    if na == 0 and nb == 0:
        return 1.0, 1.0, 0, 0, 0
    allk = np.concatenate([ka, kb])
    u, inv = np.unique(allk, return_inverse=True)
    WA = np.zeros(len(u))
    WB = np.zeros(len(u))
    PA = np.zeros(len(u), bool)
    PB = np.zeros(len(u), bool)
    WA[inv[:na]] = np.abs(wa)
    WB[inv[na:]] = np.abs(wb)
    PA[inv[:na]] = True
    PB[inv[na:]] = True
    inter = int((PA & PB).sum())
    union = int((PA | PB).sum())
    J = inter / union if union else 1.0
    den = np.maximum(WA, WB).sum()
    Jw = float(np.minimum(WA, WB).sum() / den) if den > 0 else 1.0
    return J, Jw, na, nb, inter


def act_distance(ka, va, kb, vb, last_pos: int | None = None) -> dict:
    """Activation-level distances between the feature activations of two models on the same prompt:
    d_A = 1 - Jaccard of active (layer, pos, feature) sets, d_Aw = 1 - activation-weighted Jaccard;
    d_A_last restricts to the final position (where the answer is produced)."""
    J, Jw, na, nb, inter = _jaccards_from_weighted(ka, va, kb, vb)
    out = dict(d_A=1 - J, d_Aw=1 - Jw, n_act_a=na, n_act_b=nb)
    if last_pos is not None:
        ma = dec_key(ka)[2] == last_pos
        mb = dec_key(kb)[2] == last_pos
        Jl, Jlw, *_ = _jaccards_from_weighted(ka[ma], va[ma], kb[mb], vb[mb])
        out.update(d_A_last=1 - Jl, d_Aw_last=1 - Jlw)
    return out


def _coarsen(keys):
    t, layer, pos, feat = dec_key(keys)
    return np.where(t == T_FEAT, enc_key(t, layer, 0, feat), keys)


def _dedupe_edges(d, s, w):
    arr = _edge_arr(d, s)
    u, inv = np.unique(arr, return_inverse=True)
    W = np.zeros(len(u))
    np.add.at(W, inv, np.abs(w))
    return u, W


def compare(a, b, gi: int, budgets=(100, 500), gi_b: int | None = None) -> dict:
    """All distances between summaries a (at grid gi) and b (at grid gi_b, default gi); a = reference.
    gi_b != gi with b = a gives the CIRCUS-style re-pruning floor (N1)."""
    out = {}
    gb = gi if gi_b is None else gi_b
    da, sa, wa, _ = a.edges_at(gi)
    db, sb, wb, _ = b.edges_at(gb)
    J, Jw, na, nb, ni = _jaccards_from_weighted(_edge_arr(da, sa), wa, _edge_arr(db, sb), wb)
    out.update(J_E=J, J_w=Jw, n_edges_a=na, n_edges_b=nb, n_edges_inter=ni)
    # feature nodes
    ka, ia = a.nodes_at(gi)
    kb, ib = b.nodes_at(gb)
    fa = dec_key(ka)[0] == T_FEAT
    fb = dec_key(kb)[0] == T_FEAT
    Jv, Jvw, nfa, nfb, nfi = _jaccards_from_weighted(ka[fa], ia[fa], kb[fb], ib[fb])
    out.update(J_V=Jv, J_Vw=Jvw, n_feat_a=nfa, n_feat_b=nfb, n_feat_inter=nfi)
    # all nodes incl. error nodes
    Jall, _, _, _, _ = _jaccards_from_weighted(ka, ia, kb, ib)
    out["J_Vall"] = Jall
    # fixed edge budgets
    for K in budgets:
        d1, s1, w1, _ = a.top_edges(gi, K)
        d2, s2, w2, _ = b.top_edges(gb, K)
        out[f"J_K{K}"] = _jaccards_from_weighted(_edge_arr(d1, s1), w1, _edge_arr(d2, s2), w2)[0]
    # supernode level
    ua, WA = _dedupe_edges(_coarsen(da), _coarsen(sa), wa)
    ub, WB = _dedupe_edges(_coarsen(db), _coarsen(sb), wb)
    out["J_S"] = _jaccards_from_weighted(ua, WA, ub, WB)[0]
    # error mass
    out["err_a"] = a.meta["error_mass"]
    out["err_b"] = b.meta["error_mass"]
    out["d_err"] = b.meta["error_mass"] - a.meta["error_mass"]
    # replacement fidelity of each graph (how much of the target logit the features explain)
    out["rep_a"] = a.meta.get("replacement_score", float("nan"))
    out["rep_b"] = b.meta.get("replacement_score", float("nan"))
    out["comp_b"] = b.meta.get("completeness_score", float("nan"))
    for k in ("J_E", "J_V", "J_w", "J_Vw", "J_S", "J_Vall") + tuple(f"J_K{K}" for K in budgets):
        out["d" + k[1:]] = 1.0 - out[k]
    return out


def layer_edge_survival(a, b, gi: int, n_layers: int) -> np.ndarray:
    """fraction of reference edges (grouped by target-node layer) that survive in b. NaN = no edges."""
    da, sa, _, _ = a.edges_at(gi)
    db, sb, _, _ = b.edges_at(gi)
    ea = _edge_arr(da, sa)
    eb = _edge_arr(db, sb)
    present = np.isin(ea, eb)
    layer = dec_key(da)[1]
    out = np.full(n_layers + 1, np.nan)
    for l in range(n_layers + 1):
        m = layer == l
        if m.any():
            out[l] = present[m].mean()
    return out


def feature_presence(summ, gi):
    return set(summ.feature_keys(gi).tolist())


# ------------------------------------------------------------------ multiplicity
def ambiguity(dist: np.ndarray, delta: float) -> float:
    """dist: [n_prompts, n_variants] distances to the reference (NaN = missing)."""
    if dist.size == 0:
        return float("nan")
    mx = np.nanmax(np.where(np.isnan(dist), -np.inf, dist), axis=1)
    return float(np.mean(mx > delta))


def discrepancy(dist: np.ndarray, delta: float) -> float:
    if dist.size == 0:
        return float("nan")
    import warnings
    with np.errstate(invalid="ignore"), warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        per_q = np.nanmean(np.where(np.isnan(dist), np.nan, (dist > delta).astype(float)), axis=0)
    return float(np.nanmax(per_q))


def predictive_ambiguity(preds: np.ndarray, ref: np.ndarray) -> float:
    """preds: [n_prompts, n_configs] top-1 ids, ref: [n_prompts]"""
    if preds.size == 0:
        return float("nan")
    return float(np.mean((preds != ref[:, None]).any(axis=1)))


def explanation_multiplicity(pair_dist: np.ndarray, tau: float) -> float:
    """pair_dist: [n_prompts, n_pairs] pairwise graph distances inside the Rashomon set."""
    if pair_dist.size == 0:
        return float("nan")
    mx = np.nanmax(np.where(np.isnan(pair_dist), -np.inf, pair_dist), axis=1)
    return float(np.mean(mx > tau))
''',
# ============================== rashomon_circuits/modeling.py ==============================
'rashomon_circuits/modeling.py': r'''"""Model loading and variant switching.

One ReplacementModel (frozen transcoders) is loaded per worker. The BF16 reference weights of every
quantizable matrix are snapshotted to CPU once; switching to a variant = restore + quantize->dequantize
in place. GPTQ results are cached on disk so every stage (behaviour, graphs, interventions, FVU) sees
bit-identical weights.
"""
from __future__ import annotations

import gc
import hashlib
import json
import os
import shutil
import time

import torch

from . import quant
from .config import cache_dir

DTYPES = {"float32": torch.float32, "fp32": torch.float32, "bfloat16": torch.bfloat16,
          "bf16": torch.bfloat16, "float16": torch.float16, "fp16": torch.float16,
          "float64": torch.float64}


def host_mem() -> tuple[float, float]:
    """(this process's RSS, host RAM available) in GiB; (nan, nan) if unknown."""
    try:
        import psutil
        return psutil.Process().memory_info().rss / 2**30, psutil.virtual_memory().available / 2**30
    except Exception:
        pass
    try:
        rss = avail = float("nan")
        with open("/proc/self/status") as f:
            for line in f:
                if line.startswith("VmRSS:"):
                    rss = int(line.split()[1]) / 2**20
        with open("/proc/meminfo") as f:
            for line in f:
                if line.startswith("MemAvailable:"):
                    avail = int(line.split()[1]) / 2**20
        return rss, avail
    except Exception:
        return float("nan"), float("nan")


def trim():
    """gc + hand freed heap pages back to the OS (glibc keeps them otherwise, so a worker that peaked at
    ~15 GB while loading stays at ~15 GB RSS and starves the other worker's load)."""
    gc.collect()
    try:
        import ctypes
        ctypes.CDLL("libc.so.6").malloc_trim(0)
    except Exception:
        pass


def wait_for_ram(min_gb: float, timeout: float = 900, log=print):
    """Block until the host has ``min_gb`` GiB available (or timeout): a safety net against two workers
    each peaking during load."""
    if not min_gb:
        return
    t0 = time.time()
    _, avail = host_mem()
    if avail != avail or avail >= min_gb:     # nan -> unknown, don't wait
        return
    log(f"[mem] waiting for {min_gb:.0f} GiB free host RAM (now {avail:.1f} GiB)")
    while time.time() - t0 < timeout:
        time.sleep(5)
        _, avail = host_mem()
        if avail >= min_gb:
            break
    log(f"[mem] host RAM available {avail:.1f} GiB after {time.time() - t0:.0f}s; loading")


class FileLock:
    """Serialises heavy model loads across worker processes (avoids CPU-RAM spikes on Kaggle)."""

    def __init__(self, path, timeout=1200):
        self.path, self.timeout = path, timeout

    def __enter__(self):
        t0 = time.time()
        while True:
            try:
                self.fd = os.open(self.path, os.O_CREAT | os.O_EXCL | os.O_WRONLY)
                os.write(self.fd, str(os.getpid()).encode())
                return self
            except FileExistsError:
                if (self._owner_dead() or time.time() - os.path.getmtime(self.path) > self.timeout
                        or time.time() - t0 > self.timeout):
                    try:
                        os.remove(self.path)
                    except FileNotFoundError:
                        pass
                time.sleep(2)

    def _owner_dead(self) -> bool:
        """The holder was killed (e.g. by the OOM killer) and never released the lock."""
        try:
            pid = int(open(self.path).read().strip() or 0)
        except (OSError, ValueError):
            return False
        if pid <= 0:
            return False
        try:
            os.kill(pid, 0)
            return False
        except ProcessLookupError:
            return True
        except OSError:
            return False

    def __exit__(self, *a):
        os.close(self.fd)
        try:
            os.remove(self.path)
        except FileNotFoundError:
            pass


def _random_transcoders(model_name: str, d_tc: int, device, dtype, seed: int = 0):
    """Random JumpReLU PLTs for CPU smoke tests (any TransformerLens model)."""
    from transformer_lens import HookedTransformerConfig  # noqa: F401
    from transformer_lens.loading_from_pretrained import get_pretrained_model_config
    from circuit_tracer.transcoder import TranscoderSet
    from circuit_tracer.transcoder.single_layer_transcoder import SingleLayerTranscoder
    from circuit_tracer.transcoder.activation_functions import JumpReLU

    c = get_pretrained_model_config(model_name)
    g = torch.Generator().manual_seed(seed)
    tcs = {}
    for layer in range(c.n_layers):
        thr = torch.full((d_tc,), 1.5)
        t = SingleLayerTranscoder(c.d_model, d_tc, JumpReLU(thr, 0.1), layer, device="cpu", dtype=torch.float32)
        with torch.no_grad():
            t.W_enc.copy_(torch.randn(d_tc, c.d_model, generator=g) / c.d_model ** 0.5 * 1.2)
            t.b_enc.zero_()
            t.W_dec.copy_(torch.randn(d_tc, c.d_model, generator=g) * 0.05)
            t.b_dec.zero_()
        tcs[layer] = t.to(device, dtype)
    return TranscoderSet(tcs, feature_input_hook="ln2.hook_normalized",
                         feature_output_hook="hook_mlp_out", scan_name="random")


def load_model(cfg: dict, dtype_name: str | None = None, lazy_encoder=None, lazy_decoder=None,
               lock_dir: str | None = None, log=print):
    from circuit_tracer import ReplacementModel

    dtype = DTYPES[dtype_name or cfg["dtype"]]
    device = torch.device(cfg["device"] if torch.cuda.is_available() or cfg["device"] == "cpu" else "cpu")
    le = cfg["lazy_encoder"] if lazy_encoder is None else lazy_encoder
    ld = cfg["lazy_decoder"] if lazy_decoder is None else lazy_decoder
    lock = FileLock(os.path.join(lock_dir, "model_load.lock")) if lock_dir else None
    t0 = time.time()
    if lock:
        lock.__enter__()
    try:
        if device.type == "cuda":
            wait_for_ram(float(cfg.get("load_min_free_gb", 14)), log=log)
        ts = cfg["transcoder_set"]
        if ts.startswith("random:"):
            tcs = _random_transcoders(cfg["model_name"], int(ts.split(":")[1]), device, dtype, cfg["seed"])
            model = ReplacementModel.from_pretrained_and_transcoders(cfg["model_name"], tcs, device=device, dtype=dtype)
        else:
            model = ReplacementModel.from_pretrained(cfg["model_name"], ts, device=device, dtype=dtype,
                                                     lazy_encoder=le, lazy_decoder=ld)
        model.eval()
        trim()
    finally:
        if lock:
            lock.__exit__()
    rss, avail = host_mem()
    log(f"[load] {cfg['model_name']} + {cfg['transcoder_set']} dtype={dtype} lazy_enc={le} lazy_dec={ld} "
        f"in {time.time() - t0:.0f}s; host RSS {rss:.1f} GiB, available {avail:.1f} GiB")
    check_dtype(model, dtype, log=log, out_dir=os.path.dirname(lock_dir) if lock_dir else None)
    return model


def check_dtype(model, dtype, log=print, out_dir=None):
    """The BF16 reference must really be BF16. On a T4 (sm_75, no native BF16) PyTorch emulates BF16 matmuls
    (slower, still BF16 rounding); a silent fallback to FP16/FP32 would change what 'BF16' and N2 mean."""
    seen = {}
    qp = quant.quantizable_params(model)
    for n, info in list(qp.items())[:4]:
        seen[n] = str(info["param"].dtype)
    seen["W_E"] = str(model.W_E.dtype)
    try:
        tc = model.transcoders[0] if hasattr(model.transcoders, "__getitem__") else None
        for k in ("W_enc", "W_dec"):
            t = getattr(tc, k, None) if tc is not None else None
            if t is not None:
                seen[f"transcoder0.{k}"] = str(t.dtype)
    except Exception:
        pass
    dev = str(next(model.parameters()).device)
    info = dict(requested=str(dtype), observed=seen, device=dev, cfg_dtype=str(model.cfg.dtype))
    if torch.cuda.is_available() and dev.startswith("cuda"):
        cc = torch.cuda.get_device_capability()
        info.update(gpu=torch.cuda.get_device_name(), compute_capability=f"{cc[0]}.{cc[1]}",
                    native_bf16=cc[0] >= 8)
        x = torch.randn(64, 64, device=dev, dtype=dtype)
        info["matmul_out_dtype"] = str((x @ x).dtype)
    bad = {k: v for k, v in seen.items() if not k.startswith("transcoder") and v != str(dtype)}
    log(f"[dtype] {json.dumps(info)}")
    if out_dir:
        try:
            with open(os.path.join(out_dir, "logs", f"dtype_check_{str(dtype).split('.')[-1]}.json"), "w") as f:
                json.dump(info, f, indent=1)
        except Exception:
            pass
    if bad:
        raise RuntimeError(f"model weights are not {dtype}: {bad}")
    if info.get("native_bf16") is False and dtype == torch.bfloat16:
        log("[dtype] NOTE: this GPU has no native BF16; matmuls are emulated (correct BF16 rounding, slower)")
    return info


def _unembed_module(model):
    u = model.unembed
    return getattr(u, "old_unembed", u)


@torch.no_grad()
def lean_unembed_layout(model, log=print):
    """Before an up-cast: store W_U [d_model, d_vocab] as the transpose of a contiguous [d_vocab, d_model]
    tensor. TransformerLens' Unembed calls W_U.T.contiguous() on every forward; with this layout that is a
    no-op instead of a 2.4 GB copy (256k vocab x 2304 x fp32). Same values, so numerics are unchanged."""
    u = _unembed_module(model)
    if not u.W_U.T.is_contiguous():
        rg = u.W_U.requires_grad
        u.W_U = torch.nn.Parameter(u.W_U.data.t().contiguous().t(), requires_grad=rg)
        log("[hiprec] W_U stored transposed (no per-forward copy)")


@torch.no_grad()
def tie_unembed(model, log=print):
    """After an up-cast: Gemma ties lm_head to the embedding, so W_U == W_E.T exactly. Make W_U a view of W_E
    (shared storage): saves 2.4 GB in FP32, which is what lets the FP32 noise floor (N2) fit on a 15 GB T4."""
    u = _unembed_module(model)
    W_E = model.embed.W_E
    if u.W_U.shape == W_E.T.shape and u.W_U.dtype == W_E.dtype and torch.equal(u.W_U, W_E.T):
        rg = u.W_U.requires_grad
        u.W_U = torch.nn.Parameter(W_E.data.t(), requires_grad=rg)
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        log("[hiprec] W_U tied to W_E (shared storage)")
        return True
    log("[hiprec] W_U differs from W_E.T; kept separate")
    return False


def snapshot_weights(model, cfg: dict | None = None, log=print) -> dict:
    """BF16 reference weights on CPU. On a GPU host they go to one file in the cache dir that every worker
    memory-maps read-only: the ~4 GB snapshot is then shared page cache instead of private RAM per worker."""
    qp = quant.quantizable_params(model)
    if cfg is None or str(model.cfg.device) == "cpu" or not cfg.get("mmap_snapshot", True):
        return {n: info["param"].detach().to("cpu", copy=True) for n, info in qp.items()}
    key = json.dumps(dict(m=cfg["model_name"], d=str(model.cfg.dtype),
                          p=[(n, list(i["param"].shape)) for n, i in qp.items()]), sort_keys=True)
    path = os.path.join(cache_dir(), f"snapshot_{hashlib.md5(key.encode()).hexdigest()[:12]}.pt")
    try:
        with FileLock(path + ".lock"):      # first worker writes (transient CPU copy), the others wait and map
            if not os.path.exists(path):
                tmp = f"{path}.{os.getpid()}.tmp"
                torch.save({n: info["param"].detach().cpu() for n, info in qp.items()}, tmp)
                os.replace(tmp, path)
                trim()
        snap = torch.load(path, map_location="cpu", mmap=True, weights_only=True)
        if set(snap) != set(qp):
            raise RuntimeError("snapshot keys differ")
        log(f"[snapshot] memory-mapped {os.path.basename(path)}")
        return snap
    except Exception as e:
        log(f"[snapshot] mmap snapshot unavailable ({type(e).__name__}: {e}); keeping it in RAM")
        return {n: info["param"].detach().to("cpu", copy=True) for n, info in qp.items()}


def _gptq_cache_path(cfg, spec):
    key = json.dumps(dict(m=cfg["model_name"], d=cfg["dtype"], s=spec, n=cfg["gptq_nsamples"],
                          L=cfg["gptq_seqlen"], damp=cfg["gptq_damp"], ao=cfg["gptq_act_order"],
                          cal=cfg["calib_dataset"], seed=cfg["seed"]), sort_keys=True)
    h = hashlib.md5(key.encode()).hexdigest()[:12]
    return os.path.join(cache_dir(), f"gptq_{spec['name']}_{h}.pt")


class VariantManager:
    def __init__(self, model, cfg, log=print):
        self.model, self.cfg, self.log = model, cfg, log
        self.snapshot = snapshot_weights(model, cfg, log=log)
        self.current = "base"

    @torch.no_grad()
    def restore(self):
        for n, info in quant.quantizable_params(self.model).items():
            info["param"].data.copy_(self.snapshot[n].to(info["param"].device))
        self.current = "base"

    @torch.no_grad()
    def set(self, name: str):
        if name == self.current:
            return
        spec = self.cfg["variants"][name]
        t0 = time.time()
        kind = spec["kind"]
        if kind in ("base", "hiprec"):
            self.restore()
        elif kind in ("rtn", "nf4", "gauss", "shuffle", "qgauss"):
            quant.apply_elementwise(self.model, spec, self.snapshot, self.cfg)
        elif kind == "gptq":
            path = _gptq_cache_path(self.cfg, spec)
            qp = quant.quantizable_params(self.model)
            if os.path.exists(path):
                sd = torch.load(path, map_location="cpu", mmap=True, weights_only=True)
                for n, info in qp.items():
                    info["param"].data.copy_(sd[n].to(info["param"].device))
                self.log(f"[variant] {name}: loaded GPTQ weights from cache")
            else:
                quant.apply_gptq(self.model, spec, self.snapshot, self.cfg, log=self.log)
                sd = {n: info["param"].detach().cpu() for n, info in qp.items()}
                need = sum(t.numel() * t.element_size() for t in sd.values())
                if shutil.disk_usage(cache_dir()).free > 2 * need:
                    tmp = path + ".tmp"
                    torch.save(sd, tmp)
                    os.replace(tmp, path)
                del sd
                trim()
        else:
            raise ValueError(kind)
        self.current = name
        if self.model.cfg.device != "cpu" and torch.cuda.is_available():
            torch.cuda.empty_cache()
        self.log(f"[variant] -> {name} ({spec['label']}) in {time.time() - t0:.1f}s; "
                 f"rel. weight error {self.relative_error():.4f}")

    @torch.no_grad()
    def relative_error(self) -> float:
        num = den = 0.0
        for n, info in quant.quantizable_params(self.model).items():
            W0 = self.snapshot[n].to(info["param"].device).float()
            num += (info["param"].float() - W0).pow(2).sum().item()
            den += W0.pow(2).sum().item()
        return (num / max(den, 1e-30)) ** 0.5


# ------------------------------------------------------------------ helpers
def tokens(model, prompt: str) -> torch.Tensor:
    return model.ensure_tokenized(prompt)


@torch.no_grad()
def last_logits(model, toks: torch.Tensor) -> torch.Tensor:
    return model(toks.unsqueeze(0) if toks.ndim == 1 else toks)[0, -1].float()


def first_token_id(model, text: str):
    if text is None:
        return None
    ids = model.tokenizer(text, add_special_tokens=False).input_ids
    return int(ids[0]) if ids else None


def free(model):
    try:
        model.reset_hooks(including_permanent=True)
    except Exception:
        pass
    del model
    trim()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
''',
# ============================== rashomon_circuits/prompts.py ==============================
'rashomon_circuits/prompts.py': r'''"""Prompt families.

Every prompt is a dict: id, task, prompt, answer (expected continuation, leading space included when
it should be there), group (entity / concept / template id used for grouped CV splits so that closely
related prompts never straddle train and test), lang.

Headline tasks (proposal #1): two-hop factual recall, two-digit addition, multilingual antonyms (en/fr/zh,
in the style of the Biology paper). Extra tasks (proposal #2): single-hop recall, IOI, acronyms.
An external two-hop CSV (e.g. exported from TwoHopFact, arXiv 2402.16837) can be merged with
``RC_TWOHOP_CSV=/path/file.csv`` (columns: prompt, answer[, group]).
"""
from __future__ import annotations

import csv
import json
import os
import random

# ------------------------------------------------------------------ facts (hand-checked)
US_CITY_STATE = {
    "Dallas": "Texas", "Houston": "Texas", "El Paso": "Texas", "San Antonio": "Texas",
    "Chicago": "Illinois", "Miami": "Florida", "Tampa": "Florida", "Orlando": "Florida",
    "Seattle": "Washington", "Spokane": "Washington", "Worcester": "Massachusetts",
    "Detroit": "Michigan", "Savannah": "Georgia", "Tucson": "Arizona",
    "Colorado Springs": "Colorado", "Philadelphia": "Pennsylvania", "Pittsburgh": "Pennsylvania",
    "Los Angeles": "California", "San Francisco": "California", "San Diego": "California",
    "Las Vegas": "Nevada", "Reno": "Nevada", "New Orleans": "Louisiana", "Memphis": "Tennessee",
    "Cleveland": "Ohio", "Cincinnati": "Ohio", "Milwaukee": "Wisconsin", "Minneapolis": "Minnesota",
    "Eugene": "Oregon", "Baltimore": "Maryland", "Charlotte": "North Carolina",
    "Louisville": "Kentucky", "Omaha": "Nebraska", "Wichita": "Kansas", "Tulsa": "Oklahoma",
    "Albuquerque": "New Mexico", "Anchorage": "Alaska", "Buffalo": "New York", "Newark": "New Jersey",
    "Fargo": "North Dakota", "Sioux Falls": "South Dakota", "Billings": "Montana",
    "Cedar Rapids": "Iowa", "Bridgeport": "Connecticut", "Hilo": "Hawaii", "Provo": "Utah",
    "Laramie": "Wyoming", "Fort Wayne": "Indiana", "St. Louis": "Missouri",
    "Virginia Beach": "Virginia",
}
STATE_CAPITAL = {
    "Texas": "Austin", "Illinois": "Springfield", "Florida": "Tallahassee", "Washington": "Olympia",
    "Massachusetts": "Boston", "Michigan": "Lansing", "Georgia": "Atlanta", "Arizona": "Phoenix",
    "Colorado": "Denver", "Pennsylvania": "Harrisburg", "California": "Sacramento",
    "Nevada": "Carson City", "Louisiana": "Baton Rouge", "Tennessee": "Nashville", "Ohio": "Columbus",
    "Wisconsin": "Madison", "Minnesota": "Saint Paul", "Oregon": "Salem", "Maryland": "Annapolis",
    "North Carolina": "Raleigh", "Kentucky": "Frankfort", "Nebraska": "Lincoln", "Kansas": "Topeka",
    "Oklahoma": "Oklahoma City", "New Mexico": "Santa Fe", "Alaska": "Juneau", "New York": "Albany",
    "New Jersey": "Trenton", "North Dakota": "Bismarck", "South Dakota": "Pierre",
    "Montana": "Helena", "Iowa": "Des Moines", "Connecticut": "Hartford", "Hawaii": "Honolulu",
    "Utah": "Salt Lake City", "Wyoming": "Cheyenne", "Indiana": "Indianapolis",
    "Missouri": "Jefferson City", "Virginia": "Richmond",
}
WORLD_CITY_COUNTRY = {
    "Toronto": "Canada", "Vancouver": "Canada", "Sydney": "Australia", "Melbourne": "Australia",
    "Mumbai": "India", "Bangalore": "India", "Shanghai": "China", "Osaka": "Japan", "Kyoto": "Japan",
    "Barcelona": "Spain", "Seville": "Spain", "Milan": "Italy", "Naples": "Italy", "Munich": "Germany",
    "Hamburg": "Germany", "Lyon": "France", "Marseille": "France", "Rio de Janeiro": "Brazil",
    "Salvador": "Brazil", "Istanbul": "Turkey", "Zurich": "Switzerland", "Geneva": "Switzerland",
    "Rotterdam": "Netherlands", "Porto": "Portugal", "Krakow": "Poland", "Alexandria": "Egypt",
    "Casablanca": "Morocco", "Johannesburg": "South Africa", "Lagos": "Nigeria", "Karachi": "Pakistan",
    "Almaty": "Kazakhstan", "Novosibirsk": "Russia", "Busan": "South Korea",
    "Ho Chi Minh City": "Vietnam", "Auckland": "New Zealand", "Gothenburg": "Sweden",
    "Bergen": "Norway", "Antwerp": "Belgium", "Salzburg": "Austria", "Thessaloniki": "Greece",
    "Guadalajara": "Mexico", "Medellin": "Colombia", "Rosario": "Argentina", "Valparaiso": "Chile",
    "Cusco": "Peru", "Dubai": "the United Arab Emirates", "Jeddah": "Saudi Arabia",
    "Chiang Mai": "Thailand", "Surabaya": "Indonesia", "Mombasa": "Kenya",
}
COUNTRY_CAPITAL = {
    "Canada": "Ottawa", "Australia": "Canberra", "India": "New Delhi", "China": "Beijing",
    "Japan": "Tokyo", "Spain": "Madrid", "Italy": "Rome", "Germany": "Berlin", "France": "Paris",
    "Brazil": "Brasilia", "Turkey": "Ankara", "Switzerland": "Bern", "Netherlands": "Amsterdam",
    "Portugal": "Lisbon", "Poland": "Warsaw", "Egypt": "Cairo", "Morocco": "Rabat",
    "South Africa": "Pretoria", "Nigeria": "Abuja", "Pakistan": "Islamabad", "Kazakhstan": "Astana",
    "Russia": "Moscow", "South Korea": "Seoul", "Vietnam": "Hanoi", "New Zealand": "Wellington",
    "Sweden": "Stockholm", "Norway": "Oslo", "Belgium": "Brussels", "Austria": "Vienna",
    "Greece": "Athens", "Mexico": "Mexico City", "Colombia": "Bogota", "Argentina": "Buenos Aires",
    "Chile": "Santiago", "Peru": "Lima", "the United Arab Emirates": "Abu Dhabi",
    "Saudi Arabia": "Riyadh", "Thailand": "Bangkok", "Indonesia": "Jakarta", "Kenya": "Nairobi",
}
COUNTRY_LANGUAGE = {
    "Spain": "Spanish", "Italy": "Italian", "Germany": "German", "France": "French",
    "Brazil": "Portuguese", "Portugal": "Portuguese", "Japan": "Japanese", "China": "Chinese",
    "Turkey": "Turkish", "Netherlands": "Dutch", "Poland": "Polish", "Russia": "Russian",
    "South Korea": "Korean", "Vietnam": "Vietnamese", "Sweden": "Swedish", "Norway": "Norwegian",
    "Greece": "Greek", "Mexico": "Spanish", "Colombia": "Spanish", "Argentina": "Spanish",
    "Chile": "Spanish", "Peru": "Spanish", "Egypt": "Arabic", "Morocco": "Arabic",
    "Saudi Arabia": "Arabic", "Thailand": "Thai", "Indonesia": "Indonesian", "Austria": "German",
}
COUNTRY_CURRENCY = {
    "Japan": "yen", "China": "yuan", "India": "rupee", "Germany": "euro", "France": "euro",
    "Italy": "euro", "Spain": "euro", "Brazil": "real", "Turkey": "lira", "Switzerland": "franc",
    "Russia": "ruble", "South Korea": "won", "Mexico": "peso", "Poland": "zloty", "Sweden": "krona",
    "Norway": "krone", "Thailand": "baht", "South Africa": "rand", "Vietnam": "dong",
    "Indonesia": "rupiah", "Egypt": "pound", "Nigeria": "naira", "Pakistan": "rupee",
    "Kazakhstan": "tenge", "Australia": "dollar", "Canada": "dollar", "New Zealand": "dollar",
    "Argentina": "peso", "Colombia": "peso", "Chile": "peso", "Peru": "sol", "Saudi Arabia": "riyal",
    "the United Arab Emirates": "dirham", "Morocco": "dirham", "Kenya": "shilling",
    "Netherlands": "euro", "Portugal": "euro", "Belgium": "euro", "Austria": "euro", "Greece": "euro",
}

ANTONYMS = [  # (en, fr, zh) concept triples; group id = concept index (shared across languages)
    (("small", "big"), ("petit", "grand"), ("小", "大")),
    (("hot", "cold"), ("chaud", "froid"), ("热", "冷")),
    (("up", "down"), ("haut", "bas"), ("上", "下")),
    (("fast", "slow"), ("rapide", "lent"), ("快", "慢")),
    (("happy", "sad"), ("heureux", "triste"), ("喜", "悲")),
    (("old", "young"), ("vieux", "jeune"), ("老", "少")),
    (("good", "bad"), ("bon", "mauvais"), ("好", "坏")),
    (("open", "closed"), ("ouvert", "fermé"), ("开", "关")),
    (("rich", "poor"), ("riche", "pauvre"), ("富", "穷")),
    (("high", "low"), ("haut", "bas"), ("高", "低")),
    (("early", "late"), ("tôt", "tard"), ("早", "晚")),
    (("long", "short"), ("long", "court"), ("长", "短")),
    (("hard", "soft"), ("dur", "mou"), ("硬", "软")),
    (("full", "empty"), ("plein", "vide"), ("满", "空")),
    (("strong", "weak"), ("fort", "faible"), ("强", "弱")),
    (("clean", "dirty"), ("propre", "sale"), ("干净", "脏")),
    (("true", "false"), ("vrai", "faux"), ("真", "假")),
    (("heavy", "light"), ("lourd", "léger"), ("重", "轻")),
    (("inside", "outside"), ("dedans", "dehors"), ("内", "外")),
    (("love", "hate"), ("amour", "haine"), ("爱", "恨")),
    (("win", "lose"), ("gagner", "perdre"), ("赢", "输")),
    (("black", "white"), ("noir", "blanc"), ("黑", "白")),
    (("day", "night"), ("jour", "nuit"), ("昼", "夜")),
    (("left", "right"), ("gauche", "droite"), ("左", "右")),
    (("first", "last"), ("premier", "dernier"), ("先", "后")),
    (("buy", "sell"), ("acheter", "vendre"), ("买", "卖")),
    (("alive", "dead"), ("vivant", "mort"), ("生", "死")),
    (("near", "far"), ("près", "loin"), ("近", "远")),
    (("wide", "narrow"), ("large", "étroit"), ("宽", "窄")),
    (("friend", "enemy"), ("ami", "ennemi"), ("友", "敌")),
    (("wet", "dry"), ("mouillé", "sec"), ("湿", "干")),
    (("thick", "thin"), ("épais", "mince"), ("厚", "薄")),
    (("loud", "quiet"), ("bruyant", "silencieux"), ("吵", "静")),
    (("easy", "difficult"), ("facile", "difficile"), ("易", "难")),
    (("new", "old"), ("nouveau", "ancien"), ("新", "旧")),
    (("deep", "shallow"), ("profond", "superficiel"), ("深", "浅")),
    (("sweet", "bitter"), ("doux", "amer"), ("甜", "苦")),
    (("beautiful", "ugly"), ("beau", "laid"), ("美", "丑")),
    (("right", "wrong"), ("juste", "faux"), ("对", "错")),
    (("north", "south"), ("nord", "sud"), ("南", "北")),
]
ANTONYM_TEMPLATES = {
    "en": 'The opposite of "{w}" is "',
    "fr": 'Le contraire de "{w}" est "',
    "zh": '"{w}"的反义词是"',
}

NAMES = ["Mary", "John", "Tom", "Sarah", "James", "Anna", "David", "Lisa", "Michael", "Emma",
         "Daniel", "Laura", "Robert", "Kate", "Peter", "Alice", "Mark", "Rachel", "Paul", "Julia"]
PLACES = ["store", "park", "school", "hospital", "restaurant", "office", "station", "beach",
          "library", "garden"]
OBJECTS = ["book", "drink", "ring", "letter", "gift", "key", "ball", "cake", "phone", "flower"]
IOI_TEMPLATES = [
    "When {A} and {B} went to the {P}, {B} gave a {O} to",
    "Then, {A} and {B} were working at the {P}. {B} decided to give a {O} to",
    "After {A} and {B} arrived at the {P}, {B} handed a {O} to",
]
ACRO_WORDS = ["International", "National", "Advanced", "Digital", "Global", "Central", "Federal",
              "Strategic", "Applied", "Research", "Security", "Science", "Energy", "Health",
              "Data", "Systems", "Policy", "Analytics", "Development", "Technology", "Network",
              "Institute", "Group", "Council", "Agency", "Association", "Foundation", "Center",
              "Office", "Union", "Marine", "Quantum", "Urban", "Kinetic", "Optical", "Logistics"]


# ------------------------------------------------------------------ generators
def _twohop():
    out = []
    for city, state in US_CITY_STATE.items():
        cap = STATE_CAPITAL[state]
        if cap == city:
            continue
        out.append(dict(prompt=f"Fact: the capital of the state containing {city} is",
                        answer=f" {cap}", group=f"city:{city}", bridge=state))
    for city, country in WORLD_CITY_COUNTRY.items():
        if country in COUNTRY_CAPITAL and COUNTRY_CAPITAL[country] != city:
            out.append(dict(prompt=f"Fact: the capital of the country containing {city} is",
                            answer=f" {COUNTRY_CAPITAL[country]}", group=f"city:{city}", bridge=country))
        if country in COUNTRY_LANGUAGE:
            out.append(dict(prompt=f"Fact: the official language of the country where {city} is located is",
                            answer=f" {COUNTRY_LANGUAGE[country]}", group=f"city:{city}", bridge=country))
        if country in COUNTRY_CURRENCY:
            out.append(dict(prompt=f"Fact: the currency of the country containing {city} is the",
                            answer=f" {COUNTRY_CURRENCY[country]}", group=f"city:{city}", bridge=country))
    ext = os.environ.get("RC_TWOHOP_CSV")
    if ext and os.path.exists(ext):
        with open(ext, newline="", encoding="utf-8") as f:
            for i, row in enumerate(csv.DictReader(f)):
                out.append(dict(prompt=row["prompt"], answer=row.get("answer"),
                                group=row.get("group") or f"ext:{i}", bridge=None))
    return out


def _singlehop():
    out = []
    for state, cap in STATE_CAPITAL.items():
        out.append(dict(prompt=f"Fact: the capital of the state of {state} is", answer=f" {cap}",
                        group=f"ent:{state}"))
    for country, cap in COUNTRY_CAPITAL.items():
        out.append(dict(prompt=f"Fact: the capital of {country} is", answer=f" {cap}", group=f"ent:{country}"))
    for country, lang in COUNTRY_LANGUAGE.items():
        out.append(dict(prompt=f"Fact: the official language of {country} is", answer=f" {lang}",
                        group=f"ent:{country}"))
    return out


def _add(rng):
    out = []
    pairs = [(a, b) for a in range(10, 100) for b in range(10, 100)]
    rng.shuffle(pairs)
    for a, b in pairs[:2000]:
        out.append(dict(prompt=f"Calc: {a}+{b}=", answer=str(a + b), group=f"a{a // 10}b{b // 10}"))
    return out


def _antonym():
    out = []
    for gi, triple in enumerate(ANTONYMS):
        for lang, (w, a) in zip(("en", "fr", "zh"), triple):
            out.append(dict(prompt=ANTONYM_TEMPLATES[lang].format(w=w), answer=a, group=f"concept:{gi}",
                            lang=lang))
    return out


def _ioi(rng):
    out = []
    for ti, t in enumerate(IOI_TEMPLATES):
        for _ in range(120):
            A, B = rng.sample(NAMES, 2)
            P, O = rng.choice(PLACES), rng.choice(OBJECTS)
            out.append(dict(prompt=t.format(A=A, B=B, P=P, O=O), answer=f" {A}", group=f"tmpl:{ti}:{A}"))
    return out


def _acronym(rng):
    out = []
    for _ in range(600):
        ws = rng.sample(ACRO_WORDS, 4)
        if len({w[0] for w in ws}) < 2:
            continue
        given = "".join(w[0] for w in ws[:3])
        out.append(dict(prompt=f"The {' '.join(ws)} ({given}", answer=ws[3][0], group=f"last:{ws[3]}"))
    return out


def generate_prompts(cfg: dict) -> list[dict]:
    rng = random.Random(cfg.get("seed", 0))
    gens = dict(twohop=_twohop, singlehop=_singlehop, add=lambda: _add(rng), antonym=_antonym,
                ioi=lambda: _ioi(rng), acronym=lambda: _acronym(rng))
    tasks = list(cfg["tasks"]) + [t for t in cfg.get("extra_tasks", []) if t not in cfg["tasks"]]
    out = []
    for task in tasks:
        items = gens[task]()
        # dedupe on prompt text, then sample
        seen, uniq = set(), []
        for it in items:
            if it["prompt"] not in seen:
                seen.add(it["prompt"])
                uniq.append(it)
        rng.shuffle(uniq)
        if task == "antonym":  # keep languages balanced
            by_lang = {}
            for it in uniq:
                by_lang.setdefault(it["lang"], []).append(it)
            per = max(1, cfg["n_behavior_per_task"] // len(by_lang))
            uniq = [it for lang in sorted(by_lang) for it in by_lang[lang][:per]]
        uniq = uniq[: cfg["n_behavior_per_task"]]
        for i, it in enumerate(uniq):
            it.setdefault("lang", "en")
            it["task"] = task
            it["id"] = f"{task}-{i:04d}"
            out.append(it)
    return out


def save_prompts(prompts: list[dict], path: str):
    with open(path, "w", encoding="utf-8") as f:
        for p in prompts:
            f.write(json.dumps(p, ensure_ascii=False) + "\n")


def load_prompts(path: str) -> list[dict]:
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]
''',
# ============================== rashomon_circuits/quant.py ==============================
'rashomon_circuits/quant.py': r'''"""Weight-only quantization, simulated as quantize -> dequantize on TransformerLens weights.

Why simulate: dequantized weights loaded into the BF16 ReplacementModel isolate weight rounding from
kernel numerics, and keep every circuit-tracer hook working unchanged (proposal sec. 5).

All quantizers act on the HuggingFace ``nn.Linear`` layout ``[out_features, in_features]`` so that
group size 128 / NF4 block 64 run along the input dimension exactly like GPTQModel / bitsandbytes.
TransformerLens stores weights differently, so we convert:

    W_Q, W_K, W_V   [h, d_model, d_head] -> [h*d_head, d_model]
    W_O             [h, d_head, d_model] -> [d_model, h*d_head]
    W_in, W_gate    [d_model, d_mlp]     -> [d_mlp, d_model]
    W_out           [d_mlp, d_model]     -> [d_model, d_mlp]

Embeddings / unembedding / norms / biases stay in BF16 (standard weight-only practice).
"""
from __future__ import annotations

import math
import re

import torch

_QPARAM = re.compile(r"^blocks\.(\d+)\.(attn|mlp)\..*?(W_Q|_?W_K|_?W_V|W_O|W_in|W_gate|W_out)$")

_KIND_ID = {"W_Q": 1, "W_K": 2, "W_V": 3, "W_O": 4, "W_in": 5, "W_gate": 6, "W_out": 7}

NF4_CODE = torch.tensor([
    -1.0, -0.6961928009986877, -0.5250730514526367, -0.39491748809814453, -0.28444138169288635,
    -0.18477343022823334, -0.09105003625154495, 0.0, 0.07958029955625534, 0.16093020141124725,
    0.24611230194568634, 0.33791524171829224, 0.44070982933044434, 0.5626170039176941,
    0.7229568362236023, 1.0])


# ------------------------------------------------------------------ parameter discovery / layout
def quantizable_params(model) -> dict[str, dict]:
    """name -> {layer, component ('attn'|'mlp'), kind ('W_Q'...), param}"""
    out = {}
    for name, p in model.named_parameters():
        m = _QPARAM.match(name)
        if m and p.ndim in (2, 3):
            out[name] = dict(layer=int(m.group(1)), component=m.group(2), kind=m.group(3).lstrip("_"), param=p)
    return out


def to_linear(kind: str, W: torch.Tensor) -> torch.Tensor:
    if kind in ("W_Q", "W_K", "W_V"):
        h, dm, dh = W.shape
        return W.permute(0, 2, 1).reshape(h * dh, dm)
    if kind == "W_O":
        h, dh, dm = W.shape
        return W.permute(2, 0, 1).reshape(dm, h * dh)
    if kind in ("W_in", "W_gate", "W_out"):
        return W.t()
    raise ValueError(kind)


def from_linear(kind: str, L: torch.Tensor, shape) -> torch.Tensor:
    if kind in ("W_Q", "W_K", "W_V"):
        h, dm, dh = shape
        return L.reshape(h, dh, dm).permute(0, 2, 1).contiguous()
    if kind == "W_O":
        h, dh, dm = shape
        return L.reshape(dm, h, dh).permute(1, 2, 0).contiguous()
    if kind in ("W_in", "W_gate", "W_out"):
        return L.t().contiguous()
    raise ValueError(kind)


def in_scope(info: dict, spec: dict) -> bool:
    if spec.get("scope", "all") not in ("all", info["component"]):
        return False
    if spec.get("layers"):
        a, b = spec["layers"]
        if not (a <= info["layer"] <= b):
            return False
    return True


# ------------------------------------------------------------------ elementary quantizers ([out, in], fp32)
def _grid(bits: int):
    qmax = 2 ** (bits - 1) - 1
    return -qmax - 1, qmax


def quant_sym(x: torch.Tensor, scale: torch.Tensor, bits: int) -> torch.Tensor:
    lo, hi = _grid(bits)
    return torch.clamp(torch.round(x / scale), lo, hi) * scale


def sym_scale(x: torch.Tensor, bits: int) -> torch.Tensor:
    """symmetric absmax scale over the last dim (keepdim)."""
    _, hi = _grid(bits)
    return (x.abs().amax(dim=-1, keepdim=True) / hi).clamp(min=1e-10)


def rtn(L: torch.Tensor, bits: int, group: int = 128) -> torch.Tensor:
    """Round-to-nearest, symmetric, per-channel (group=-1) or grouped along the input dim."""
    out_f, in_f = L.shape
    if group is None or group <= 0 or group >= in_f:
        return quant_sym(L, sym_scale(L, bits), bits)
    pad = (-in_f) % group
    Lp = torch.nn.functional.pad(L, (0, pad)) if pad else L
    G = Lp.reshape(out_f, -1, group)
    Q = quant_sym(G, sym_scale(G, bits), bits).reshape(out_f, -1)
    return Q[:, :in_f]


def nf4(L: torch.Tensor, blocksize: int = 64) -> torch.Tensor:
    """bitsandbytes NF4 (no double quant): flatten row-major, absmax per block of 64, nearest code."""
    flat = L.reshape(-1)
    n = flat.numel()
    pad = (-n) % blocksize
    if pad:
        flat = torch.nn.functional.pad(flat, (0, pad))
    B = flat.reshape(-1, blocksize)
    absmax = B.abs().amax(dim=1, keepdim=True).clamp(min=1e-12)
    normed = B / absmax
    code = NF4_CODE.to(L.device, L.dtype)
    # nearest code via midpoints (exactly what bnb does with its decision tree)
    mids = (code[1:] + code[:-1]) / 2
    idx = torch.bucketize(normed, mids)
    deq = code[idx] * absmax
    return deq.reshape(-1)[:n].reshape(L.shape)


def nf4_bnb(L: torch.Tensor, blocksize: int = 64):
    """Reference path through bitsandbytes (CUDA only). Returns None when unavailable."""
    try:
        import bitsandbytes.functional as bnbf
    except Exception:
        return None
    if not L.is_cuda:
        return None
    w = L.to(torch.bfloat16).contiguous()
    q, state = bnbf.quantize_4bit(w, blocksize=blocksize, quant_type="nf4", compress_statistics=False)
    return bnbf.dequantize_4bit(q, state).to(L.dtype)


def gptq(L: torch.Tensor, H: torch.Tensor, bits: int, group: int = 128, damp: float = 0.01,
         blocksize: int = 128, act_order: bool = False) -> torch.Tensor:
    """GPTQ (Frantar et al. 2022), symmetric grid identical to ``rtn`` so RTN vs GPTQ differ only in
    the error-compensating update. ``H`` = 2/N * sum x x^T of the layer input."""
    W = L.clone().float()
    H = H.clone().float()
    cols = W.shape[1]
    dead = torch.diag(H) == 0
    H[dead, dead] = 1
    W[:, dead] = 0
    perm = None
    if act_order:
        perm = torch.argsort(torch.diag(H), descending=True)
        W, H = W[:, perm], H[perm][:, perm]
    d = damp * torch.mean(torch.diag(H))
    H += d * torch.eye(cols, device=H.device)
    for attempt in range(5):
        try:
            Hinv = torch.linalg.cholesky(H)
            Hinv = torch.cholesky_inverse(Hinv)
            Hinv = torch.linalg.cholesky(Hinv, upper=True)
            break
        except Exception:
            H += (10 ** attempt) * d * torch.eye(cols, device=H.device)
    else:
        return rtn(L, bits, group)
    Q = torch.zeros_like(W)
    per_channel = group is None or group <= 0 or group >= cols
    scale = sym_scale(W, bits) if per_channel else None
    for i1 in range(0, cols, blocksize):
        i2 = min(i1 + blocksize, cols)
        W1 = W[:, i1:i2].clone()
        Q1 = torch.zeros_like(W1)
        Err1 = torch.zeros_like(W1)
        Hinv1 = Hinv[i1:i2, i1:i2]
        for i in range(i2 - i1):
            col = i1 + i
            if not per_channel and col % group == 0:
                # group scale from the (already error-updated) weights of this group
                g_end = min(col + group, cols)
                cur = torch.cat([W1[:, i:min(i2 - i1, i + group)], W[:, i2:g_end]], dim=1) \
                    if g_end > i2 else W1[:, i:i + (g_end - col)]
                scale = sym_scale(cur, bits)
            w = W1[:, i]
            q = quant_sym(w.unsqueeze(1), scale, bits).squeeze(1)
            Q1[:, i] = q
            err = (w - q) / Hinv1[i, i]
            W1[:, i:] -= err.unsqueeze(1) @ Hinv1[i, i:].unsqueeze(0)
            Err1[:, i] = err
        Q[:, i1:i2] = Q1
        W[:, i2:] -= Err1 @ Hinv[i1:i2, i2:]
    if perm is not None:
        Q = Q[:, torch.argsort(perm)]
    return Q


# ------------------------------------------------------------------ apply to a model
@torch.no_grad()
def apply_elementwise(model, spec: dict, snapshot: dict, cfg: dict):
    """RTN / NF4 / matched-noise variants. ``snapshot`` holds the BF16 reference weights (CPU)."""
    qp = quantizable_params(model)
    for name, info in qp.items():
        p = info["param"]
        W0 = snapshot[name].to(p.device)
        if not in_scope(info, spec):
            p.data.copy_(W0)
            continue
        L0 = to_linear(info["kind"], W0.float())
        kind = spec["kind"]
        if kind == "rtn":
            Lq = rtn(L0, spec["bits"], spec["group"])
        elif kind == "nf4":
            Lq = nf4(L0, cfg.get("nf4_blocksize", 64))
        elif kind in ("gauss", "shuffle"):
            ref = cfg["variants"][spec["ref"]]
            assert ref["kind"] == "rtn", "matched-noise reference must be an RTN variant"
            E = rtn(L0, ref["bits"], ref["group"]) - L0          # the real rounding error
            g = torch.Generator(device="cpu").manual_seed(1000 + 7919 * spec["seed"] + info["layer"] * 31
                                                          + _KIND_ID[info["kind"]])  # stable across processes
            if kind == "gauss":
                xi = torch.randn(E.shape, generator=g).to(E.device)
                xi = xi * (E.norm() / xi.norm().clamp(min=1e-12))   # ||xi||_F = ||W_q - W_0||_F
            else:
                perm = torch.randperm(E.numel(), generator=g).to(E.device)
                xi = E.reshape(-1)[perm].reshape(E.shape)          # same error values, random positions
            Lq = L0 + xi
        elif kind == "qgauss":
            # deployer-side stability seed: the quantized model plus Gaussian noise whose Frobenius norm
            # matches that quantizer's own error (so Q -> Q+xi is the same size as BF16 -> Q)
            ref = cfg["variants"][spec["ref"]]
            if ref["kind"] == "rtn":
                Lb = rtn(L0, ref["bits"], ref["group"])
            elif ref["kind"] == "nf4":
                Lb = nf4(L0, cfg.get("nf4_blocksize", 64))
            else:
                raise ValueError(f"qgauss needs an elementwise reference, got {ref['kind']}")
            E = Lb - L0
            g = torch.Generator(device="cpu").manual_seed(5000 + 7919 * spec["seed"] + info["layer"] * 31
                                                          + _KIND_ID[info["kind"]])
            xi = torch.randn(E.shape, generator=g).to(E.device)
            Lq = Lb + xi * (E.norm() / xi.norm().clamp(min=1e-12))
        else:
            raise ValueError(kind)
        p.data.copy_(from_linear(info["kind"], Lq, W0.shape).to(p.dtype))


def calibration_batches(model, cfg: dict, nsamples: int, seqlen: int, split: str = "train", seed: int = 0):
    """Token batches [n, seqlen] from wikitext-2-raw-v1 (fallback: built-in text)."""
    text = None
    if cfg.get("calib_dataset", "wikitext") == "wikitext":
        try:
            from datasets import load_dataset
            ds = load_dataset("wikitext", "wikitext-2-raw-v1", split=split)
            text = "\n\n".join(t for t in ds["text"] if t.strip())
        except Exception as e:  # offline / no datasets
            print(f"[calib] wikitext unavailable ({type(e).__name__}); using built-in text", flush=True)
    if text is None:
        from . import prompts as P
        rng0 = __import__("random").Random(seed + (0 if split == "train" else 1))
        facts = [f"{c} is a city in {s}, whose capital is {P.STATE_CAPITAL[s]}." for c, s in P.US_CITY_STATE.items()]
        facts += [f"{c} is in {k}. The capital of {k} is {P.COUNTRY_CAPITAL.get(k, 'unknown')}."
                  for c, k in P.WORLD_CITY_COUNTRY.items()]
        facts += [f"{a} plus {b} equals {a + b}." for a in range(10, 60, 3) for b in range(11, 70, 7)]
        rng0.shuffle(facts)
        text = " ".join(facts * 20)
    ids = model.tokenizer(text, return_tensors="pt", add_special_tokens=False).input_ids[0]
    g = torch.Generator().manual_seed(seed + (0 if split == "train" else 12345))
    bos = model.tokenizer.bos_token_id
    batches = []
    for _ in range(nsamples):
        s = int(torch.randint(0, max(1, len(ids) - seqlen), (1,), generator=g))
        chunk = ids[s:s + seqlen - 1]
        if bos is not None:
            chunk = torch.cat([torch.tensor([bos]), chunk])
        batches.append(chunk)
    L = min(len(b) for b in batches)
    return torch.stack([b[:L] for b in batches])


@torch.no_grad()
def apply_gptq(model, spec: dict, snapshot: dict, cfg: dict, log=print):
    """Sequential GPTQ: layer l is calibrated on inputs produced by the already-quantized layers < l."""
    qp = quantizable_params(model)
    for name, info in qp.items():            # start from the reference weights
        info["param"].data.copy_(snapshot[name].to(info["param"].device))
    calib = calibration_batches(model, cfg, cfg["gptq_nsamples"], cfg["gptq_seqlen"], seed=cfg["seed"])
    dev = model.cfg.device
    n_layers = model.cfg.n_layers
    mb = max(1, 4096 // calib.shape[1])     # micro-batch rows
    by_layer: dict[int, dict] = {}
    for name, info in qp.items():
        by_layer.setdefault(info["layer"], {})[info["kind"]] = (name, info)
    for layer in range(n_layers):
        targets = {k: v for k, v in by_layer.get(layer, {}).items() if in_scope(v[1], spec)}
        if not targets:
            continue
        Hs = {"attn_in": None, "z": None, "mlp_in": None, "post": None}
        counts = {k: 0 for k in Hs}

        def acc(key, x):
            # [batch, pos, ...] -> [tokens, features]; hook_z is [b, pos, h, d_head] -> h-major flatten
            x = x.reshape(x.shape[0] * x.shape[1], -1).float()
            n = x.shape[0]
            if Hs[key] is None:
                Hs[key] = torch.zeros(x.shape[1], x.shape[1], device=x.device)
            Hs[key] *= counts[key] / (counts[key] + n)
            counts[key] += n
            x = math.sqrt(2 / counts[key]) * x
            Hs[key] += x.t() @ x

        blk = model.blocks[layer]
        h1 = blk.attn.register_forward_pre_hook(lambda m, a, kw: acc("attn_in", kw["query_input"]), with_kwargs=True)
        fwd_hooks = [
            (f"blocks.{layer}.attn.hook_z", lambda t, hook: acc("z", t)),
            (f"blocks.{layer}.mlp.hook_in", lambda t, hook: acc("mlp_in", t)),
            (f"blocks.{layer}.mlp.old_mlp.hook_post", lambda t, hook: acc("post", t)),
        ]
        try:
            for i in range(0, calib.shape[0], mb):
                toks = calib[i:i + mb].to(dev)
                model.run_with_hooks(toks, fwd_hooks=fwd_hooks, stop_at_layer=layer + 1)
        finally:
            h1.remove()
        src = {"W_Q": "attn_in", "W_K": "attn_in", "W_V": "attn_in", "W_O": "z",
               "W_in": "mlp_in", "W_gate": "mlp_in", "W_out": "post"}
        for kind, (name, info) in targets.items():
            p = info["param"]
            L0 = to_linear(kind, p.data.float())
            Lq = gptq(L0, Hs[src[kind]], spec["bits"], spec["group"], damp=cfg["gptq_damp"],
                      blocksize=cfg["gptq_blocksize"], act_order=cfg["gptq_act_order"])
            p.data.copy_(from_linear(kind, Lq, p.shape).to(p.dtype))
        del Hs
        if layer % 5 == 0 or layer == n_layers - 1:
            log(f"[gptq {spec['name']}] layer {layer + 1}/{n_layers} done")
''',
# ============================== rashomon_circuits/run.py ==============================
'rashomon_circuits/run.py': r'''"""Orchestrator.

    python -m rashomon_circuits.run --preset course --out /kaggle/working/rc_out [--gpus 2]

Stages: prompts -> behavior -> select -> graphs -> interventions -> controls (FVU, adaptation,
kernel check) -> analysis. Each GPU stage launches one worker per GPU (CUDA_VISIBLE_DEVICES pinned),
balances jobs by estimated cost, streams worker logs, and waits. Everything is resumable: rerun the
same command and finished work is skipped.
"""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time
from collections import defaultdict

from .config import graph_round_ids, load_config, make_config, paths, save_config
from .prompts import generate_prompts, load_prompts, save_prompts

STAGES = ["behavior", "select", "graphs", "interventions", "controls", "analysis"]


def say(*a):
    print(time.strftime("%H:%M:%S"), *a, flush=True)


def n_gpus():
    try:
        out = subprocess.run(["nvidia-smi", "-L"], capture_output=True, text=True, timeout=20).stdout
        return len([l for l in out.splitlines() if l.startswith("GPU")])
    except Exception:
        return 0


# ------------------------------------------------------------------ job assignment
def assign(jobs: list[tuple[str, float]], n_workers: int, last: set = frozenset()) -> list[list[str]]:
    """greedy longest-processing-time; jobs in `last` are appended at the end of their worker list."""
    bins = [[0.0, []] for _ in range(max(1, n_workers))]
    for name, cost in sorted(jobs, key=lambda x: -x[1]):
        b = min(bins, key=lambda b: b[0])
        b[0] += cost
        b[1].append(name)
    out = []
    for _, names in bins:
        out.append([n for n in names if n not in last] + [n for n in names if n in last])
    return [o for o in out if o]


def assign_rounds(round_jobs: list[list[tuple[str, float]]], n_workers: int, first: set = frozenset()) -> list[list[str]]:
    """LPT within each round, carrying worker loads across rounds, so every worker finishes round r before
    round r+1. Inside a round, jobs of variants in `first` (the FP32 noise floor) run first: the deadline never
    removes a floor before the quantized variants it is compared with."""
    loads = [0.0] * max(1, n_workers)
    lists = [[] for _ in loads]
    for jobs in round_jobs:
        add = [[] for _ in loads]
        for name, c in sorted(jobs, key=lambda x: -x[1]):
            w = min(range(len(loads)), key=lambda i: loads[i])
            loads[w] += c
            add[w].append(name)
        for w, names in enumerate(add):
            lists[w] += sorted(names, key=lambda n: n.split("#")[0] not in first)
    return [lst for lst in lists if lst]


def launch(out_dir, stage, worker_jobs, deadline, gpu_ids, P, retry=True):
    """Run one worker per job list; a worker killed by a signal (e.g. -9 from the host OOM killer) is
    relaunched once on its GPU after the others have exited and freed their RAM. Finished units are files,
    so the relaunch only does what is missing."""
    codes = _launch(out_dir, stage, worker_jobs, deadline, gpu_ids, P)
    killed = [wi for wi, c in enumerate(codes) if c is not None and c < 0]
    if retry and killed and time.time() < deadline - 120:
        say(f"[{stage}] worker(s) {killed} were killed (exit {[codes[w] for w in killed]}, likely host OOM); "
            f"retrying their jobs one worker at a time")
        for wi in killed:
            gid = [gpu_ids[wi % len(gpu_ids)]] if gpu_ids else []
            codes[wi] = _launch(out_dir, stage, [worker_jobs[wi]], deadline, gid, P, tag=f"_retry{wi}")[0]
    return codes


def _launch(out_dir, stage, worker_jobs, deadline, gpu_ids, P, tag=""):
    procs = []
    pos = defaultdict(int)
    for wi, jobs in enumerate(worker_jobs):
        lf = os.path.join(P["logs"], f"{stage}_w{wi}{tag}.log")
        pos[wi] = os.path.getsize(lf) if os.path.exists(lf) else 0   # only stream this run's lines
        env = dict(os.environ)
        if gpu_ids:
            env["CUDA_VISIBLE_DEVICES"] = str(gpu_ids[wi % len(gpu_ids)])
        env["PYTHONUNBUFFERED"] = "1"
        env.setdefault("MALLOC_ARENA_MAX", "2")       # fewer glibc arenas -> less fragmented, trimmable heap
        env.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")   # less CUDA fragmentation
        logf = lf
        fh = open(logf, "a", encoding="utf-8")
        cmd = [sys.executable, "-m", "rashomon_circuits.worker", "--out", out_dir, "--stage", stage,
               "--jobs", ",".join(jobs), "--deadline", str(deadline)]
        say(f"[{stage}] worker {wi} (gpu {env.get('CUDA_VISIBLE_DEVICES', 'cpu')}): {', '.join(jobs)}")
        procs.append((subprocess.Popen(cmd, stdout=fh, stderr=subprocess.STDOUT, env=env,
                                       cwd=os.path.dirname(os.path.dirname(os.path.abspath(__file__)))), logf, fh))
        time.sleep(3)
    while True:
        alive = False
        for wi, (p, logf, _) in enumerate(procs):
            try:
                with open(logf, encoding="utf-8", errors="replace") as f:
                    f.seek(pos[wi])
                    chunk = f.read()
                    pos[wi] = f.tell()
                for line in chunk.splitlines():
                    if line.strip() and ("Warning" not in line and "warn(" not in line):
                        print(f"  [w{wi}] {line}", flush=True)
            except FileNotFoundError:
                pass
            if p.poll() is None:
                alive = True
        if not alive:
            break
        time.sleep(5)
    codes = [p.returncode for p, _, fh in procs]
    for _, _, fh in procs:
        fh.close()
    if any(codes):
        say(f"[{stage}] WARNING: worker exit codes {codes} (see {P['logs']}); continuing with what finished")
    return codes


# ------------------------------------------------------------------ selection (CPU)
def select(cfg, P):
    prompts = {p["id"]: p for p in load_prompts(P["prompts"])}
    beh = {}
    for f in os.listdir(P["behavior"]):
        if f.endswith(".json"):
            d = json.load(open(os.path.join(P["behavior"], f)))
            beh[d["variant"]] = {r["id"]: r for r in d["rows"]}
    if "base" not in beh:
        raise RuntimeError("behavior/base.json missing - behavior stage failed")
    base = beh["base"]
    ids = [i for i in prompts if i in base]
    rates = {v: float(sum(beh[v][i]["top1"] == base[i]["top1"] for i in ids) / max(1, len(ids)))
             for v in beh}
    dropped = [v for v in beh if v != "base" and rates[v] < cfg["min_agree_rate"]]
    core = [v for v in cfg["variants_main"] if v in beh and v not in dropped
            and cfg["variants"][v]["role"] != "fragile"]
    agree = [i for i in ids if all(beh[v][i]["top1"] == base[i]["top1"] for v in core)]
    flip_vars = [v for v in cfg["flip_variants"] if v in beh and v not in dropped]
    flips = [i for i in ids if any(beh[v][i]["top1"] != base[i]["top1"] for v in flip_vars)]

    def pick(pool, n, per_task=True):
        by_task = defaultdict(list)
        for i in pool:
            by_task[prompts[i]["task"]].append(i)
        chosen = []
        for task, lst in by_task.items():
            if cfg["prefer_correct"]:
                lst = sorted(lst, key=lambda i: (-base[i]["correct"], -base[i]["top1_lp"]))
            # round-robin over groups -> entity diversity
            groups = defaultdict(list)
            for i in lst:
                groups[prompts[i]["group"]].append(i)
            order, k = [], 0
            while len(order) < len(lst):
                for g in list(groups):
                    if k < len(groups[g]):
                        order.append(groups[g][k])
                k += 1
            chosen.append(order[:n] if per_task else order)
        # interleave tasks so partial runs stay balanced
        out = []
        for k in range(max((len(c) for c in chosen), default=0)):
            for c in chosen:
                if k < len(c):
                    out.append(c[k])
        return out if per_task else out[:n]

    main = pick(agree, cfg["n_agree_per_task"])
    dallas = [i for i in main if "Dallas" in prompts[i]["prompt"]]
    if dallas:
        main.remove(dallas[0])
        main.insert(0, dallas[0])
    flip = pick([i for i in flips if i not in main], cfg["n_flip_total"], per_task=False)
    by_task = defaultdict(list)
    for i in main:
        by_task[prompts[i]["task"]].append(i)
    ablation = [i for t in by_task for i in by_task[t][: cfg["n_ablation_per_task"]]]
    adapt = [i for t in by_task for i in by_task[t][: cfg["n_adapt_per_task"]]]
    sel = dict(
        agree_rates=rates, dropped=dropped, core_variants=core, n_agree_pool=len(agree), n_flip_pool=len(flips),
        main=main, flip=flip, ablation=ablation, adapt=adapt, examples=main[: cfg["export_examples"]],
        base_top={i: dict(top1=base[i]["top1"], top2=base[i]["top2"], correct=base[i]["correct"]) for i in ids},
    )
    json.dump(sel, open(P["selection"], "w"), indent=1)
    say(f"[select] agreement rates: " + ", ".join(f"{v}={r:.3f}" for v, r in sorted(rates.items())))
    if dropped:
        say(f"[select] dropped (agreement < {cfg['min_agree_rate']}): {dropped}")
    say(f"[select] agree pool {len(agree)}, flip pool {len(flips)} -> traced main {len(main)}, flip {len(flip)}, "
        f"ablation {len(ablation)}, adapt {len(adapt)}")
    return sel


# ------------------------------------------------------------------ main
def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--preset", default="course")
    ap.add_argument("--out", required=True)
    ap.add_argument("--gpus", type=int, default=-1, help="-1 = all visible GPUs")
    ap.add_argument("--workers", type=int, default=0, help="CPU only: number of parallel workers")
    ap.add_argument("--stages", default=",".join(STAGES))
    ap.add_argument("--overrides", default="{}", help="JSON dict of config overrides")
    ap.add_argument("--fresh-config", action="store_true")
    a = ap.parse_args(argv)
    t_start = time.time()
    out = os.path.abspath(a.out)
    os.makedirs(out, exist_ok=True)
    if os.path.exists(os.path.join(out, "config.json")) and not a.fresh_config:
        cfg = load_config(out)
        ov = json.loads(a.overrides)
        if ov:
            cfg.update(ov)
            save_config(cfg, out)
        say(f"[run] resuming with existing config (preset {cfg['preset']})")
    else:
        cfg = make_config(a.preset, json.loads(a.overrides))
        save_config(cfg, out)
    P = paths(out)
    stale = os.path.join(P["logs"], "model_load.lock")      # e.g. copied in via RESUME_FROM
    if os.path.exists(stale):
        os.remove(stale)
    deadline = t_start + cfg["total_hours"] * 3600
    graph_deadline = deadline - cfg["reserve_hours_after_graphs"] * 3600
    ng = n_gpus() if a.gpus < 0 else a.gpus
    gpu_ids = list(range(ng))
    n_workers = ng if ng > 0 else max(1, a.workers)
    say(f"[run] preset={cfg['preset']} out={out} gpus={ng} workers={n_workers} "
        f"deadline in {cfg['total_hours']:.1f}h")
    if not os.path.exists(P["prompts"]):
        ps = generate_prompts(cfg)
        save_prompts(ps, P["prompts"])
        say(f"[run] wrote {len(ps)} prompts")
    stages = a.stages.split(",")
    V = cfg["variants"]
    allv = list(dict.fromkeys(cfg["variants_main"] + cfg["variants_ablation"]))

    def cost(v, base_cost):
        k = V[v]["kind"]
        return base_cost * (3 if k == "hiprec" else 1) + (base_cost * 0.5 if k == "gptq" else 0)

    if "behavior" in stages:
        jobs = [(v, cost(v, 1.0)) for v in allv]
        launch(out, "behavior", assign(jobs, n_workers, last={v for v in allv if V[v]["kind"] == "hiprec"}),
               deadline, gpu_ids, P)
    if "select" in stages or not os.path.exists(P["selection"]):
        sel = select(cfg, P)
    else:
        sel = json.load(open(P["selection"]))
    dropped = set(sel.get("dropped", []))
    if "graphs" in stages:
        R = max(1, int(cfg.get("graph_rounds", 1)))
        rounds = []
        for r in range(R):
            jobs = []
            for v in allv:
                if v in dropped:
                    continue
                n = len(graph_round_ids(sel, cfg, v, r, R))
                if n:
                    jobs.append((f"{v}#{r}/{R}", cost(v, n)))
            rounds.append(jobs)
        launch(out, "graphs", assign_rounds(rounds, n_workers, first={v for v in allv if V[v]["kind"] == "hiprec"}),
               graph_deadline, gpu_ids, P)
    if "interventions" in stages:
        ivars = [v for v in cfg["variants_main"] if V[v]["kind"] != "hiprec" and v not in dropped]
        if cfg.get("intervention_variants"):          # small H3: base + a few variants only
            ivars = [v for v in ivars if v == "base" or v in cfg["intervention_variants"]]
        launch(out, "interventions", assign([(v, cost(v, 1)) for v in ivars], n_workers), deadline, gpu_ids, P)
    if "controls" in stages:
        jobs = [(f"fvu:{v}", 1.0) for v in allv if V[v]["kind"] != "hiprec" and v not in dropped]
        jobs += [(f"adapt:{v}", 12.0) for v in cfg["adapt_variants"]]
        if cfg.get("kernel_check") and ng > 0:
            jobs.append(("kernel", 4.0))
        # FVU first (shares the frozen model), then adaptation (the model-vs-transcoder decomposition is a
        # primary result), then the kernel spot check last (runs only if time is left)
        wj = assign(jobs, n_workers)
        wj = [sorted(w, key=lambda j: (j.startswith("kernel"), j.startswith("adapt"))) for w in wj]
        launch(out, "controls", wj, deadline, gpu_ids, P)
    if "analysis" in stages:
        say("[run] analysis")
        r = subprocess.run([sys.executable, "-m", "rashomon_circuits.analysis", "--out", out],
                           cwd=os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
        if r.returncode:
            say("[run] analysis FAILED (see traceback above)")
    say(f"[run] finished in {(time.time() - t_start) / 3600:.2f} h; results in {P['results']}")


if __name__ == "__main__":
    main()
''',
# ============================== rashomon_circuits/stability.py ==============================
'rashomon_circuits/stability.py': r'''"""Stability certificates for attribution graphs (the proposed solution).

S1  noise-seed certificate on the BF16 model: a node/edge is scored by how many norm-matched Gaussian
    seeds (gauss_s*) keep it; does that predict survival into the real quantized graphs beyond the
    margin above the pruning cutoff?  Also leave-one-seed-out (does quantization look like one more seed?)
    and a reconstruction-artifact control (error mass / replacement score as covariates).
S2  pruning-threshold curve: d_E at each pruning grid point for FP32 / quantized / noise-vs-noise pairs,
    with the attribution mass retained.
S3  deployer-side certificate: seeds of noise added on top of the quantized model (q*gauss_s*); does the
    quantized model's own stability predict which of its edges also exist in BF16?

    python -m rashomon_circuits.stability --out rashomon_circuits/results/rc_out [--parts s1,s2,s3]
"""
from __future__ import annotations

import argparse
import glob
import json
import os

import numpy as np

GRID_DEFAULT = 3
TARGETS = ("int4_rtn", "nf4", "gptq4")


# ------------------------------------------------------------------ loading
class Graph:
    def __init__(self, path):
        z = np.load(path, allow_pickle=True)
        self.keys, self.infl = z["keys"], z["infl"]
        self.node_bits = z["node_bits"]
        self.e_src, self.e_dst, self.e_w = z["e_src"], z["e_dst"], z["e_w"]
        self.e_score, self.e_bits = z["e_score"], z["e_bits"]
        self.meta = json.loads(str(z["meta"]))
        self.ntype = (self.keys >> 20) // 1024 // 64

    def nodes(self, g=GRID_DEFAULT, feat_only=True):
        m = (self.node_bits & (1 << g)) > 0
        if feat_only:
            ft = np.bincount(self.ntype[m]).argmax()          # transcoder features are the majority type
            m &= self.ntype == ft
        return self.keys[m], self.infl[m]

    def edges(self, g=GRID_DEFAULT):
        m = (self.e_bits & (1 << g)) > 0
        # 64-bit hash of the (src key, dst key) pair: keys use ~40 bits, so plain shifting would overlap
        with np.errstate(over="ignore"):
            ids = (self.keys[self.e_src[m]].astype(np.uint64) * np.uint64(0x9E3779B97F4A7C15)) \
                ^ self.keys[self.e_dst[m]].astype(np.uint64)
        strength = self.e_score[m] if self.e_score[m].max() > 0 else np.abs(self.e_w[m])
        return ids, strength


def prompt_ids(G):
    return sorted(os.path.basename(p)[:-4] for p in glob.glob(f"{G}/base/*.npz") if not p.endswith(".acts.npz"))


def available(G, v, pids):
    return [p for p in pids if os.path.exists(f"{G}/{v}/{p}.npz")]


# ------------------------------------------------------------------ statistics
def _auc(y, s):
    from sklearn.metrics import roc_auc_score
    return roc_auc_score(y, s)


def margin_vs_stability(M, S, Y, n_seeds, extra=None):
    """AUROC of a cubic-in-log-margin logistic model, and of the same model plus stability-level dummies."""
    from sklearn.linear_model import LogisticRegression
    X0 = np.c_[M, M ** 2, M ** 3] if extra is None else np.c_[M, M ** 2, M ** 3, extra]
    X1 = np.c_[X0, np.eye(n_seeds + 1)[S][:, 1:]]
    f = lambda X: _auc(Y, LogisticRegression(max_iter=1000).fit(X, Y).predict_proba(X)[:, 1])
    return f(X0), f(X1)


def margin_vs_stability_oof(M, S, Y, P, n_seeds, k=5, repeats=3):
    """Prompt-grouped k-fold version of margin_vs_stability: both logistic models are fit on the training
    prompts and scored on the held-out prompts. Returns the out-of-fold probabilities of each model
    (averaged over `repeats` random prompt-to-fold assignments) so AUROCs and bootstrap CIs use only
    predictions for prompts the models never saw."""
    from sklearn.linear_model import LogisticRegression
    X0 = np.c_[M, M ** 2, M ** 3]
    X1 = np.c_[X0, np.eye(n_seeds + 1)[S][:, 1:]]
    up = np.unique(P)
    p0, p1 = np.zeros(len(Y)), np.zeros(len(Y))
    for r in range(repeats):
        fold_of = dict(zip(np.random.default_rng(100 + r).permutation(up), np.arange(len(up)) % k))
        F = np.array([fold_of[p] for p in P])
        for f in range(k):
            tr, te = F != f, F == f
            p0[te] += LogisticRegression(max_iter=1000).fit(X0[tr], Y[tr]).predict_proba(X0[te])[:, 1] / repeats
            p1[te] += LogisticRegression(max_iter=1000).fit(X1[tr], Y[tr]).predict_proba(X1[te])[:, 1] / repeats
    return p0, p1


def cv(G, out, n_boot=2000, edge_cap=400_000, k=5):
    """Prompt-grouped cross-validation of the S1 and S3 AUROC gains (out-of-fold predictions; prompt-bootstrap CI)."""
    rng = np.random.default_rng(0)
    seeds = sorted(os.path.basename(d) for d in glob.glob(f"{G}/gauss_s*"))
    jobs = [("S1", unit, "base", seeds if not t.endswith("*") else [s for s in seeds if s != t[:-1]], t.rstrip("*"))
            for unit in ("node", "edge") for t in TARGETS + (seeds[-1] + "*",)]
    for q in TARGETS:
        qs = sorted(os.path.basename(d) for d in glob.glob(f"{G}/{q}+gauss_s*"))
        if qs:
            jobs += [("S3", unit, q, qs, "base") for unit in ("node", "edge")]
    rows = []
    for part, unit, ref, cert, tgt in jobs:
        pids = available(G, tgt, available(G, ref, prompt_ids(G)))
        pids = [p for p in pids if all(os.path.exists(f"{G}/{s}/{p}.npz") for s in cert)]
        P, M, S, Y, _ = build_rows(G, pids, ref, cert, tgt, unit)
        P, M, S, Y = subsample(rng, edge_cap, P, M, S, Y, None)[:4]
        a0_in, a1_in = margin_vs_stability(M, S, Y, len(cert))
        p0, p1 = margin_vs_stability_oof(M, S, Y, P, len(cert), k=k)
        a0, a1 = _auc(Y, p0), _auc(Y, p1)
        lo, hi = clustered_gain_ci(P, Y, p0, p1, n_boot)
        held = " (held-out seed)" if part == "S1" and len(cert) < len(seeds) else ""
        r = dict(part=part, unit=unit, ref=ref, target=tgt + held, n=int(len(Y)), n_prompts=len(pids), folds=k,
                 auc_margin_in=a0_in, auc_margin_stab_in=a1_in, gain_in=a1_in - a0_in,
                 auc_margin_cv=a0, auc_margin_stab_cv=a1, gain_cv=a1 - a0, gain_cv_lo=lo, gain_cv_hi=hi)
        rows.append(r)
        print(f"[cv] {part} {unit:4s} {ref:8s}->{r['target']:26s} in-sample gain={a1_in - a0_in:+.3f}  "
              f"CV: margin={a0:.3f} +stab={a1:.3f} gain={a1 - a0:+.3f} [{lo:+.3f},{hi:+.3f}]", flush=True)
    json.dump(rows, open(os.path.join(out, "cv_stability_auroc.json"), "w"), indent=1)
    return rows


def _wauc(inv, y, w, U):
    """AUROC with row weights w, scores given as ranks `inv` into U sorted unique values (ties count 1/2)."""
    pos = np.bincount(inv[y], w[y], minlength=U)
    neg = np.bincount(inv[~y], w[~y], minlength=U)
    below = np.cumsum(neg) - neg
    return float((pos * (below + 0.5 * neg)).sum() / (pos.sum() * neg.sum()))


def clustered_gain_ci(P, Y, p0, p1, n_boot=2000, seed=0):
    """Prompt-bootstrap 95% CI of AUROC(p1) - AUROC(p0) for fixed predictions. Exact and fast: a resample is
    a multiplicity weight per prompt, and the AUROC is computed from weighted counts over pre-sorted scores."""
    rng = np.random.default_rng(seed)
    up, pidx = np.unique(P, return_inverse=True)
    Y = np.asarray(Y, bool)
    i0, i1 = (np.unique(p, return_inverse=True) for p in (p0, p1))
    vals = []
    for _ in range(n_boot):
        w = np.bincount(rng.integers(0, len(up), len(up)), minlength=len(up)).astype(float)[pidx]
        vals.append(_wauc(i1[1], Y, w, len(i1[0])) - _wauc(i0[1], Y, w, len(i0[0])))
    return np.percentile(vals, [2.5, 97.5])


def clustered_ci(P, fn, n_boot=40, seed=0):
    rng = np.random.default_rng(seed)
    up = np.unique(P)
    idx = {p: np.where(P == p)[0] for p in up}
    vals = [fn(np.concatenate([idx[p] for p in rng.choice(up, len(up))])) for _ in range(n_boot)]
    return np.percentile(vals, [2.5, 97.5])


# ------------------------------------------------------------------ S1
def build_rows(G, pids, ref, seeds, target, unit, extra_meta=False):
    """One row per node/edge of `ref`: log-margin above the cutoff, #seeds keeping it, kept by `target`."""
    P, M, S, Y, X = [], [], [], [], []
    for pid in pids:
        r = Graph(f"{G}/{ref}/{pid}.npz")
        get = (lambda g: g.nodes()[0]) if unit == "node" else (lambda g: g.edges()[0])
        ids, strength = r.nodes() if unit == "node" else r.edges()
        strength = np.maximum(strength, 1e-12)
        sets = [get(Graph(f"{G}/{s}/{pid}.npz")) for s in seeds]
        q = Graph(f"{G}/{target}/{pid}.npz")
        P.append(np.full(len(ids), pid))
        M.append(np.log(strength / strength.min()))
        S.append(sum(np.isin(ids, s) for s in sets).astype(int))
        Y.append(np.isin(ids, get(q)))
        if extra_meta:
            d_err = q.meta["error_mass"] - r.meta["error_mass"]
            d_rep = q.meta.get("replacement_score", np.nan) - r.meta.get("replacement_score", np.nan)
            X.append(np.tile([d_err, d_rep], (len(ids), 1)))
    out = [np.concatenate(a) for a in (P, M, S, Y)]
    return out + ([np.concatenate(X)] if extra_meta else [None])


def subsample(rng, n_max, *arrs):
    n = len(arrs[0])
    if n <= n_max:
        return arrs
    ii = rng.choice(n, n_max, replace=False)
    return tuple(None if a is None else a[ii] for a in arrs)


def s1(G, out, n_boot=40, edge_cap=400_000):
    rng = np.random.default_rng(0)
    seeds = sorted(os.path.basename(d) for d in glob.glob(f"{G}/gauss_s*"))
    rows = []
    for unit in ("node", "edge"):
        for target in TARGETS + (seeds[-1] + "*",):
            loo = target.endswith("*")                       # leave-one-seed-out: certify on the others
            tgt = target.rstrip("*")
            cert = [s for s in seeds if s != tgt] if loo else seeds
            pids = available(G, tgt, available(G, "base", prompt_ids(G)))
            pids = [p for p in pids if all(os.path.exists(f"{G}/{s}/{p}.npz") for s in cert)]
            P, M, S, Y, X = build_rows(G, pids, "base", cert, tgt, unit, extra_meta=not loo)
            P, M, S, Y, X = subsample(rng, edge_cap, P, M, S, Y, X)
            a0, a1 = margin_vs_stability(M, S, Y, len(cert))
            lo, hi = clustered_ci(P, lambda ii: np.subtract(*margin_vs_stability(M[ii], S[ii], Y[ii], len(cert))[::-1]),
                                  n_boot)
            r = dict(unit=unit, target=tgt + (" (held-out seed)" if loo else ""), n=int(len(Y)), n_prompts=len(pids),
                     base_rate=float(Y.mean()), auc_margin=a0, auc_margin_stab=a1, gain=a1 - a0, gain_lo=lo, gain_hi=hi,
                     tiers={f"{k}/{len(cert)}": [float(Y[S == k].mean()) if np.any(S == k) else None,
                                                 float(np.mean(S == k))] for k in range(len(cert) + 1)})
            if X is not None and not np.isnan(X).all():
                b0, b1 = margin_vs_stability(M, S, Y, len(cert), extra=X)
                r.update(gain_with_recon_controls=b1 - b0)
            rows.append(r)
            print(f"[s1] {unit:4s} {r['target']:26s} n={r['n']:7d} base={r['base_rate']:.2f} "
                  f"margin={a0:.3f} +stab={a1:.3f} gain={a1 - a0:+.3f} [{lo:+.3f},{hi:+.3f}]"
                  + (f" | gain w/ recon controls={r['gain_with_recon_controls']:+.3f}" if 'gain_with_recon_controls' in r else ""),
                  flush=True)
    json.dump(rows, open(os.path.join(out, "s1_certificate.json"), "w"), indent=1)
    return rows


# ------------------------------------------------------------------ S2
def jaccard_d(a, b):
    u = len(np.union1d(a, b))
    return 1 - len(np.intersect1d(a, b)) / u if u else 0.0


def s2(G, out, n_grids=6):
    pids = available(G, "gauss_s0", available(G, "gauss_s1", available(G, "base", prompt_ids(G))))
    pairs = [("fp32", "base"), ("int8_rtn", "base"), ("nf4", "base"), ("int4_rtn", "base"),
             ("gptq4", "base"), ("gauss_s0", "base"), ("gauss_s1", "gauss_s0")]
    res = {f"{a} vs {b}": {} for a, b in pairs}
    mass = {}
    for g in range(n_grids):
        for a, b in pairs:
            ds = [jaccard_d(Graph(f"{G}/{a}/{p}.npz").edges(g)[0], Graph(f"{G}/{b}/{p}.npz").edges(g)[0])
                  for p in available(G, a, pids)]
            res[f"{a} vs {b}"][g] = float(np.median(ds))
        ms = []
        for p in pids:
            r = Graph(f"{G}/base/{p}.npz")
            k, inf = r.nodes(g)
            ms.append(inf.sum() / r.infl[r.ntype == np.bincount(r.ntype).argmax()].sum())
        mass[g] = float(np.median(ms))
    grids = Graph(f"{G}/base/{pids[0]}.npz").meta["grids"]
    print("[s2] median d_E by pruning grid (node thr, edge thr); 'mass' = share of feature influence kept")
    print("     " + "".join(f"{str(tuple(grids[g])):>13s}" for g in range(n_grids)))
    for k, v in res.items():
        print(f"     {k:22s}" + "".join(f"{v[g]:13.3f}" for g in range(n_grids)))
    print(f"     {'mass kept':22s}" + "".join(f"{mass[g]:13.3f}" for g in range(n_grids)))
    json.dump(dict(grids=grids, d_E=res, mass=mass), open(os.path.join(out, "s2_threshold_curve.json"), "w"), indent=1)


# ------------------------------------------------------------------ S3
def s3(G, out, n_boot=40, edge_cap=400_000):
    """Deployer-side: certify the quantized graph with seeds of noise added on top of the quantized model;
    target = does the edge also exist in the BF16 graph (agreement with the reference explanation)."""
    rng = np.random.default_rng(0)
    rows = []
    for q in TARGETS:
        seeds = sorted(os.path.basename(d) for d in glob.glob(f"{G}/{q}+gauss_s*"))
        if not seeds:
            continue
        pids = available(G, q, prompt_ids(G))
        pids = [p for p in pids if all(os.path.exists(f"{G}/{s}/{p}.npz") for s in seeds)]
        if not pids:
            continue
        for unit in ("node", "edge"):
            P, M, S, Y, _ = build_rows(G, pids, q, seeds, "base", unit)
            P, M, S, Y = subsample(rng, edge_cap, P, M, S, Y)[:4]
            a0, a1 = margin_vs_stability(M, S, Y, len(seeds))
            lo, hi = clustered_ci(P, lambda ii: np.subtract(*margin_vs_stability(M[ii], S[ii], Y[ii], len(seeds))[::-1]),
                                  n_boot) if len(pids) > 2 else (np.nan, np.nan)
            r = dict(quantized=q, unit=unit, n_prompts=len(pids), n=int(len(Y)), base_rate=float(Y.mean()),
                     auc_margin=a0, auc_margin_stab=a1, gain=a1 - a0, gain_lo=lo, gain_hi=hi,
                     tiers={f"{k}/{len(seeds)}": float(Y[S == k].mean()) if np.any(S == k) else None
                            for k in range(len(seeds) + 1)})
            rows.append(r)
            print(f"[s3] {q:8s} {unit:4s} prompts={len(pids)} n={len(Y)} agree-with-BF16={Y.mean():.2f} "
                  f"margin={a0:.3f} +stab={a1:.3f} gain={a1 - a0:+.3f} [{lo:+.3f},{hi:+.3f}] tiers={r['tiers']}",
                  flush=True)
    if not rows:
        print("[s3] no quantized+noise seed graphs found (variants like int4_rtn+gauss_s0)")
    json.dump(rows, open(os.path.join(out, "s3_deployer_certificate.json"), "w"), indent=1)


def s4(out_dir, R):
    """Causal check: ablate influence-matched certified vs uncertified BF16 features in BF16 and in each
    quantized model.

    v1 (interventions/<v>@cert, k=3, model's BF16 logits): planned measure = per-prompt |effect_q - effect_BF16|.
      Null, because BF16 logits move in 0.125 steps and k=3 effects are 1-2 steps. The transfer correlation
      below was added after seeing v1: exploratory.
    v2 (interventions/<v>@cert10, k=10 from the committed cert10_spec.json, FP32 readout). PRE-REGISTERED
      primary test, per quantized model: Spearman rho(BF16 effect, quantized effect) across prompts on the
      change in FP32 log P(y), certified minus uncertified; one-sided prompt-bootstrap p, Holm over the
      three models, alpha 0.05. Secondary: paired |effect_q - effect_BF16| (Wilcoxon) on the same metric."""
    from scipy.stats import wilcoxon, spearmanr
    I = os.path.join(out_dir, "interventions")
    res = []
    for tag, primary, metrics in (("cert", "dlogp", ("dlogp", "dlogit_y", "dld")),
                                  ("cert10", "dlogp32", ("dlogp32", "dlogit_y32", "dld32"))):
        base_d = os.path.join(I, f"base@{tag}")
        if not os.path.isdir(base_d):
            print(f"[s4] no interventions/base@{tag}")
            continue
        design = "v1 (k=3, BF16 logits; transfer test exploratory)" if tag == "cert" else \
                 "v2 (k=10, FP32 readout; transfer test pre-registered)"
        print(f"[s4] {design}")

        def load(d):
            rows = {}
            for f in glob.glob(os.path.join(d, "*.json")):
                for r in json.load(open(f)):
                    r["dlogp"] = float(np.log(r["int_prob_y"]) - np.log(r["base_prob_y"]))
                    rows[(r["prompt_id"], r["intervention"][:r["intervention"].index("ert") + 3])] = r
            return rows
        B = load(base_d)
        rng = np.random.default_rng(0)
        block = []
        for d in sorted(glob.glob(os.path.join(I, f"*@{tag}"))):
            v = os.path.basename(d)[:-len(tag) - 1]
            if v == "base":
                continue
            Q = load(d)
            pids = sorted({p for p, _ in B if (p, "cert") in Q and (p, "uncert") in Q and (p, "uncert") in B})
            if len(pids) < 6:
                continue
            xb = {k: np.array([B[(p, k)][primary] for p in pids]) for k in ("cert", "uncert")}
            xq = {k: np.array([Q[(p, k)][primary] for p in pids]) for k in ("cert", "uncert")}
            rho = lambda k, i: spearmanr(xb[k][i], xq[k][i])[0]
            allp = np.arange(len(pids))
            bs = []
            for _ in range(2000):
                i = rng.integers(0, len(pids), len(pids))
                bs.append(rho("cert", i) - rho("uncert", i))
            t = dict(design=tag, variant=v, metric=f"transfer_spearman_{primary}", n_prompts=len(pids),
                     rho_certified=float(rho("cert", allp)), rho_uncertified=float(rho("uncert", allp)),
                     diff=float(rho("cert", allp) - rho("uncert", allp)),
                     diff_lo=float(np.nanpercentile(bs, 2.5)), diff_hi=float(np.nanpercentile(bs, 97.5)),
                     boot_p=float(np.mean(np.array(bs) <= 0)))
            block.append(t)
            for metric in metrics:
                c = np.array([abs(Q[(p, "cert")][metric] - B[(p, "cert")][metric]) for p in pids])
                u = np.array([abs(Q[(p, "uncert")][metric] - B[(p, "uncert")][metric]) for p in pids])
                eb_c = np.median([abs(B[(p, "cert")][metric]) for p in pids])
                eb_u = np.median([abs(B[(p, "uncert")][metric]) for p in pids])
                p = wilcoxon(c, u).pvalue if np.any(c != u) else float("nan")
                r = dict(design=tag, variant=v, metric=metric, n_prompts=len(pids),
                         median_diff_certified=float(np.median(c)), median_diff_uncertified=float(np.median(u)),
                         frac_prompts_cert_better=float(np.mean(c < u)), frac_ties=float(np.mean(c == u)),
                         wilcoxon_p=p, median_bf16_effect_cert=float(eb_c), median_bf16_effect_uncert=float(eb_u))
                res.append(r)
                print(f"[s4]   {v:9s} {metric:10s} n={len(pids)} |Δeffect| certified={r['median_diff_certified']:.4f} "
                      f"uncertified={r['median_diff_uncertified']:.4f} (cert better on {r['frac_prompts_cert_better']:.0%}, "
                      f"ties {r['frac_ties']:.0%}, p={p:.3g}) | BF16 effect cert={eb_c:.4f} uncert={eb_u:.4f}")
        # Holm over the quantized models for the transfer test
        order = np.argsort([t["boot_p"] for t in block])
        m, running = len(block), 0.0
        for rank, j in enumerate(order):
            running = max(running, min(1.0, (m - rank) * block[j]["boot_p"]))
            block[j]["holm_p"] = running
        for t in block:
            print(f"[s4]   {t['variant']:9s} transfer (Spearman, BF16 vs quantized {primary}) "
                  f"certified={t['rho_certified']:.2f} uncertified={t['rho_uncertified']:.2f} diff={t['diff']:+.2f} "
                  f"[{t['diff_lo']:+.2f},{t['diff_hi']:+.2f}] p={t['boot_p']:.3f} Holm p={t['holm_p']:.3f}")
        if tag == "cert10":
            gaps = [r.get("readout_gap", 0) for f in glob.glob(os.path.join(I, "*@cert10", "*.json"))
                    for r in json.load(open(f))]
            print(f"[s4]   FP32 readout vs model logit: max gap {max(gaps):.3f} (expected < 0.5)")
        res.extend(block)
    json.dump(res, open(os.path.join(R, "s4_certificate_causal.json"), "w"), indent=1)


def _default_out():
    """Run folder when no --out is given (e.g. the file pasted into a notebook cell): $RC_OUT, else the first
    known location that holds a graphs/ folder."""
    cands = [os.environ.get("RC_OUT", ""), "/kaggle/working/rc_out", "/content/rc_out",
             "rashomon_circuits/results/rc_out", "results/rc_out", "rc_out"] \
        + sorted(glob.glob("/kaggle/input/**/rc_out", recursive=True))
    for c in cands:
        if c and os.path.isdir(os.path.join(c, "graphs")):
            return c
    return None


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=None, help="run folder with graphs/ (default: $RC_OUT or a known location)")
    ap.add_argument("--parts", default="s1,s2,s3,s4", help="any of s1,s2,s3,s4,cv")
    ap.add_argument("--boot", type=int, default=40)
    ap.add_argument("--results", default=None, help="where to write the JSONs (default: <out>/results, "
                                                    "or a writable folder if that is read-only)")
    # parse_known_args: a notebook kernel passes its own flags (-f kernel.json) in sys.argv
    a, _ = ap.parse_known_args(argv)
    a.out = a.out or _default_out()
    if not a.out:
        raise SystemExit("stability.py: no run folder found; pass --out, set RC_OUT, "
                         "or in a notebook call main(['--out', '/path/to/rc_out'])")
    G = os.path.join(a.out, "graphs")
    R = a.results or os.path.join(a.out, "results")
    try:
        os.makedirs(R, exist_ok=True)
        open(os.path.join(R, ".write_test"), "w").close()
        os.remove(os.path.join(R, ".write_test"))
    except OSError:                                          # read-only run folder, e.g. a Kaggle input dataset
        R = "/kaggle/working/stability_results" if os.path.isdir("/kaggle/working") else os.path.abspath("stability_results")
        os.makedirs(R, exist_ok=True)
    print("stability: run folder", a.out, "| results to", R)
    parts = a.parts.split(",")
    if "s2" in parts:
        s2(G, R)
    if "s3" in parts:
        s3(G, R, a.boot)
    if "s4" in parts:
        s4(a.out, R)
    if "s1" in parts:
        s1(G, R, a.boot)
    if "cv" in parts:
        cv(G, R)


if __name__ == "__main__":
    main()
''',
# ============================== rashomon_circuits/stats.py ==============================
'rashomon_circuits/stats.py': r'''"""Statistics: paired bootstrap CIs, sign-flip permutation tests, Holm correction, Spearman with
bootstrap CI, mixed-effects regression (prompt random intercept), grouped-CV logistic AUROC, power."""
from __future__ import annotations

import math
import warnings

import numpy as np


def bootstrap_ci(x, stat=np.median, n_boot=10000, alpha=0.05, seed=0):
    x = np.asarray(x, float)
    x = x[~np.isnan(x)]
    if len(x) == 0:
        return float("nan"), float("nan"), float("nan")
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(x), size=(n_boot, len(x)))
    bs = np.apply_along_axis(stat, 1, x[idx]) if stat not in (np.mean, np.median) else \
        (x[idx].mean(1) if stat is np.mean else np.median(x[idx], axis=1))
    return float(stat(x)), float(np.quantile(bs, alpha / 2)), float(np.quantile(bs, 1 - alpha / 2))


def bootstrap_fn_ci(n, fn, n_boot=10000, alpha=0.05, seed=0):
    """CI for an arbitrary statistic of resampled prompt indices: fn(idx) -> float."""
    if n == 0:
        return float("nan"), float("nan"), float("nan")
    rng = np.random.default_rng(seed)
    point = fn(np.arange(n))
    vals = np.array([fn(rng.integers(0, n, size=n)) for _ in range(n_boot)], float)
    vals = vals[~np.isnan(vals)]
    if len(vals) == 0:
        return point, float("nan"), float("nan")
    return float(point), float(np.quantile(vals, alpha / 2)), float(np.quantile(vals, 1 - alpha / 2))


def perm_test_paired(a, b, n_perm=10000, seed=0, alternative="greater"):
    """H0: E[a-b] = 0; sign-flip permutation on paired differences. Returns (mean diff, p)."""
    a, b = np.asarray(a, float), np.asarray(b, float)
    m = ~(np.isnan(a) | np.isnan(b))
    d = a[m] - b[m]
    if len(d) == 0:
        return float("nan"), float("nan")
    obs = d.mean()
    rng = np.random.default_rng(seed)
    signs = rng.choice([-1.0, 1.0], size=(n_perm, len(d)))
    null = (signs * d).mean(1)
    if alternative == "greater":
        p = (1 + np.sum(null >= obs)) / (n_perm + 1)
    elif alternative == "less":
        p = (1 + np.sum(null <= obs)) / (n_perm + 1)
    else:
        p = (1 + np.sum(np.abs(null) >= abs(obs))) / (n_perm + 1)
    return float(obs), float(p)


def holm(pvals: dict) -> dict:
    items = [(k, v) for k, v in pvals.items() if v == v]
    items.sort(key=lambda kv: kv[1])
    m = len(items)
    out, running = {}, 0.0
    for i, (k, p) in enumerate(items):
        adj = min(1.0, (m - i) * p)
        running = max(running, adj)
        out[k] = running
    for k, v in pvals.items():
        out.setdefault(k, float("nan"))
    return out


def spearman_ci(x, y, n_boot=10000, seed=0):
    from scipy.stats import spearmanr
    x, y = np.asarray(x, float), np.asarray(y, float)
    m = ~(np.isnan(x) | np.isnan(y) | np.isinf(x) | np.isinf(y))
    x, y = x[m], y[m]
    if len(x) < 4 or np.std(x) == 0 or np.std(y) == 0:
        return dict(rho=float("nan"), lo=float("nan"), hi=float("nan"), p=float("nan"), n=int(len(x)))
    rho, p = spearmanr(x, y)
    rng = np.random.default_rng(seed)
    bs = []
    for _ in range(min(n_boot, 2000)):
        i = rng.integers(0, len(x), len(x))
        if np.std(x[i]) > 0 and np.std(y[i]) > 0:
            bs.append(spearmanr(x[i], y[i])[0])
    return dict(rho=float(rho), lo=float(np.nanquantile(bs, 0.025)) if bs else float("nan"),
                hi=float(np.nanquantile(bs, 0.975)) if bs else float("nan"), p=float(p), n=int(len(x)))


def mixed_effects(df, y, x, group):
    """y ~ x + (1 | group). Returns slope, se, p (statsmodels MixedLM); falls back to OLS cluster SE."""
    d = df[[y, x, group]].replace([np.inf, -np.inf], np.nan).dropna()
    if len(d) < 8 or d[group].nunique() < 3:
        return dict(slope=float("nan"), se=float("nan"), p=float("nan"), n=int(len(d)), method="none")
    try:
        import statsmodels.formula.api as smf
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            r = smf.mixedlm(f"{y} ~ {x}", d, groups=d[group]).fit(reml=True, method="lbfgs")
        return dict(slope=float(r.params[x]), se=float(r.bse[x]), p=float(r.pvalues[x]), n=int(len(d)), method="mixedlm")
    except Exception:
        try:
            import statsmodels.formula.api as smf
            r = smf.ols(f"{y} ~ {x}", d).fit(cov_type="cluster", cov_kwds={"groups": d[group].astype("category").cat.codes})
            return dict(slope=float(r.params[x]), se=float(r.bse[x]), p=float(r.pvalues[x]), n=int(len(d)), method="ols-cluster")
        except Exception as e:
            return dict(slope=float("nan"), se=float("nan"), p=float("nan"), n=int(len(d)), method=f"failed:{e}")


def mixed_effects_adjusted(df, y, x, covs, group):
    """y ~ x + covs + (1 | group): slope of x after controlling for covariates (e.g. FVU, KL)."""
    covs = [c for c in covs if c in df and df[c].notna().sum() > 0 and df[c].nunique() > 1]
    d = df[[y, x, group] + covs].replace([np.inf, -np.inf], np.nan).dropna()
    nan = dict(slope=float("nan"), se=float("nan"), p=float("nan"), n=int(len(d)), covariates=",".join(covs))
    if len(d) < 8 + len(covs) or d[group].nunique() < 3:
        return dict(nan, method="none")
    f = f"{y} ~ {x}" + "".join(f" + {c}" for c in covs)
    import statsmodels.formula.api as smf
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            r = smf.mixedlm(f, d, groups=d[group]).fit(reml=True, method="lbfgs")
        meth = "mixedlm"
    except Exception:
        try:
            r = smf.ols(f, d).fit(cov_type="cluster", cov_kwds={"groups": d[group].astype("category").cat.codes})
            meth = "ols-cluster"
        except Exception as e:
            return dict(nan, method=f"failed:{e}")
    return dict(slope=float(r.params[x]), se=float(r.bse[x]), p=float(r.pvalues[x]), n=int(len(d)),
                covariates=",".join(covs), method=meth)


def trend_test(D, order, n_perm=10000, seed=0):
    """Paired monotone-trend test. D: [prompts x conditions] with columns in the hypothesised increasing order.
    Per prompt, Kendall tau between condition rank and value; sign-flip permutation test that mean tau > 0
    (a Page-style test that uses every prompt as its own control)."""
    from scipy.stats import kendalltau
    D = np.asarray(D, float)
    D = D[~np.isnan(D).any(axis=1)]
    if len(D) < 3 or D.shape[1] < 2:
        return dict(n=int(len(D)), mean_tau=float("nan"), p=float("nan"))
    taus = []
    for row in D:
        t = kendalltau(np.arange(D.shape[1]), row).statistic if np.ptp(row) > 0 else 0.0
        taus.append(0.0 if t != t else t)
    taus = np.array(taus)
    m, p = perm_test_paired(taus, np.zeros_like(taus), n_perm, seed)
    return dict(n=int(len(D)), mean_tau=float(m), p=float(p), order=list(order))


def grouped_cv_auroc(X, y, groups, folds=5, seed=0):
    """Logistic regression, GroupKFold (no prompt group in both train and test). Returns AUROC,
    out-of-fold scores (for the ROC curve), and a bootstrap CI over rows."""
    from sklearn.linear_model import LogisticRegression
    from sklearn.metrics import roc_auc_score
    from sklearn.model_selection import GroupKFold
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler

    X, y, groups = np.asarray(X, float), np.asarray(y, int), np.asarray(groups)
    if len(np.unique(y)) < 2 or len(y) < 6:
        return dict(auroc=float("nan"), lo=float("nan"), hi=float("nan"), n=int(len(y)),
                    n_pos=int(y.sum()), scores=None)
    k = max(2, min(folds, len(np.unique(groups))))
    oof = np.full(len(y), np.nan)
    for tr, te in GroupKFold(n_splits=k).split(X, y, groups):
        if len(np.unique(y[tr])) < 2:
            oof[te] = y[tr].mean()
            continue
        clf = make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000, class_weight="balanced"))
        clf.fit(X[tr], y[tr])
        oof[te] = clf.predict_proba(X[te])[:, 1]
    auc = roc_auc_score(y, oof)
    rng = np.random.default_rng(seed)
    bs = []
    for _ in range(1000):
        i = rng.integers(0, len(y), len(y))
        if len(np.unique(y[i])) == 2:
            bs.append(roc_auc_score(y[i], oof[i]))
    return dict(auroc=float(auc), lo=float(np.quantile(bs, 0.025)), hi=float(np.quantile(bs, 0.975)),
                n=int(len(y)), n_pos=int(y.sum()), scores=oof)


def raw_auroc(score, y):
    from sklearn.metrics import roc_auc_score
    score, y = np.asarray(score, float), np.asarray(y, int)
    m = ~np.isnan(score)
    if len(np.unique(y[m])) < 2:
        return float("nan")
    return float(roc_auc_score(y[m], score[m]))


def power_paired_proportions(n=200, diff=0.10, discordant=0.30, alpha=0.05):
    """Approximate power of McNemar's test for a difference `diff` between two paired proportions
    with total discordance `discordant` (Connor 1987 normal approximation)."""
    from scipy.stats import norm
    pd_, psi = discordant, diff
    if psi >= pd_:
        return 1.0
    za = norm.ppf(1 - alpha / 2)
    num = math.sqrt(n * psi ** 2) - za * math.sqrt(pd_)
    den = math.sqrt(pd_ - psi ** 2)
    return float(norm.cdf(num / den))
''',
# ============================== rashomon_circuits/worker.py ==============================
'rashomon_circuits/worker.py': r'''"""Worker process: ``python -m rashomon_circuits.worker --out OUT --stage STAGE --jobs a,b,c [--deadline T]``

The orchestrator pins each worker to one GPU via CUDA_VISIBLE_DEVICES. Every unit of work writes its
own file, and existing files are skipped, so any stage can be killed and resumed.

Job names: a variant name (behavior / graphs / interventions), ``fvu:<v>``, ``adapt:<v>``, ``kernel``.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
import traceback

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "3")
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

import numpy as np  # noqa: E402
import torch  # noqa: E402

from . import graphs as G  # noqa: E402
from . import interventions as I  # noqa: E402
from .config import graph_prompt_ids, graph_round_ids, load_config, paths  # noqa: E402
from .modeling import VariantManager, first_token_id, host_mem, last_logits, load_model, trim  # noqa: E402
from .prompts import load_prompts  # noqa: E402


def log(*a):
    print(time.strftime("%H:%M:%S"), *a, flush=True)


class Ctx:
    def __init__(self, out, deadline):
        self.out = out
        self.cfg = load_config(out)
        # runs configured before a variant was added to the registry can still trace it
        from .config import variant_registry
        self.cfg["variants"] = {**variant_registry(self.cfg["n_layers"]), **self.cfg["variants"]}
        self.P = paths(out)
        self.prompts = {p["id"]: p for p in load_prompts(self.P["prompts"])}
        self.deadline = deadline
        self.model = None
        self.vm = None
        self.model_kind = None
        self.sel = json.load(open(self.P["selection"])) if os.path.exists(self.P["selection"]) else None
        self.base_lp = None

    def time_left(self):
        return self.deadline - time.time() if self.deadline else float("inf")

    # ---------------------------------------------------------------- model management
    def ensure(self, kind="main"):
        """kind: main (cfg dtype, frozen transcoders) | hiprec | adapt (non-lazy decoders, discarded after)."""
        if self.model is not None and self.model_kind == kind and kind != "adapt":
            return
        self.release()
        if kind == "main":
            self.model = load_model(self.cfg, lock_dir=self.P["logs"], log=log)
        elif kind == "hiprec":
            from .modeling import DTYPES
            from .modeling import lean_unembed_layout, tie_unembed
            m = load_model(self.cfg, lazy_encoder=True, lock_dir=self.P["logs"], log=log)
            dt = DTYPES[self.cfg["hiprec_dtype"]]
            lean_unembed_layout(m, log=log)     # .to() keeps the transposed strides
            m.to(dt)
            m.cfg.dtype = dt
            tie_unembed(m, log=log)
            from .modeling import check_dtype
            check_dtype(m, dt, log=log, out_dir=self.out)
            self.model = m
            log(f"[hiprec] up-cast to {dt}: same BF16 weights, higher-precision forward pass (N2)")
        elif kind == "adapt":
            self.model = load_model(self.cfg, lazy_encoder=False, lazy_decoder=False, lock_dir=self.P["logs"], log=log)
        self.model_kind = kind
        self.vm = VariantManager(self.model, self.cfg, log=log) if kind != "hiprec" else None
        trim()
        rss, avail = host_mem()
        gpu = f"GPU allocated {torch.cuda.memory_allocated() / 2**30:.2f} GiB; " if torch.cuda.is_available() else ""
        log(f"[mem] {gpu}host RSS {rss:.1f} GiB, available {avail:.1f} GiB")

    def release(self):
        if self.model is not None:
            try:
                self.model.reset_hooks(including_permanent=True)
            except Exception:
                pass
        self.model = None
        self.vm = None
        self.model_kind = None
        trim()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    def set_variant(self, v):
        spec = self.cfg["variants"][v]
        if spec["kind"] == "hiprec":
            self.ensure("hiprec")
        else:
            if self.model_kind not in ("main", "adapt"):
                self.ensure("main")
            self.vm.set(v)


# ==================================================================== stages
@torch.no_grad()
def _base_logprobs(ctx: Ctx) -> dict:
    """BF16 last-position log-probs for every prompt (fp16, CPU), cached per worker. Needed for the
    KL(BF16 || variant) and logit-margin covariates: top-1 agreement alone hides large distribution shifts."""
    if getattr(ctx, "base_lp", None) is None:
        if ctx.model_kind not in ("main", "adapt"):
            ctx.ensure("main")
        prev = ctx.vm.current
        ctx.vm.restore()
        m = ctx.model
        ctx.base_lp = {pid: torch.log_softmax(last_logits(m, m.ensure_tokenized(p["prompt"])), -1).to("cpu", torch.float16)
                       for pid, p in ctx.prompts.items()}
        if prev != "base":
            ctx.vm.set(prev)
    return ctx.base_lp


@torch.no_grad()
def stage_behavior(ctx: Ctx, v: str):
    out = os.path.join(ctx.P["behavior"], f"{v}.json")
    if os.path.exists(out):
        log(f"[behavior] {v}: exists, skip")
        return
    base_lp = _base_logprobs(ctx)
    ctx.set_variant(v)
    m = ctx.model
    rows = []
    t0 = time.time()
    for pid, p in ctx.prompts.items():
        toks = m.ensure_tokenized(p["prompt"])
        lg = last_logits(m, toks)
        lp = torch.log_softmax(lg, -1)
        top = torch.topk(lp, 20)
        ans = first_token_id(m, p.get("answer"))
        b = base_lp[pid].to(lp.device, torch.float32)
        bt1, bt2 = torch.topk(b, 2).indices.tolist()
        kl = float((b.exp() * (b - lp)).sum().clamp(min=0))                   # KL(BF16 || variant), nats
        tv = float(0.5 * (b.exp() - lp.exp()).abs().sum())
        rows.append(dict(
            id=pid, top1=int(top.indices[0]), top2=int(top.indices[1]),
            top1_lp=float(top.values[0]), top2_lp=float(top.values[1]),
            ans_tok=ans, ans_lp=float(lp[ans]) if ans is not None else None,
            correct=int(ans is not None and int(top.indices[0]) == ans),
            entropy=float(-(lp.exp() * lp).sum()),
            margin=float(top.values[0] - top.values[1]),                         # own top-1 vs top-2 log-prob gap
            base_target_lp=float(lp[bt1]),                                        # log p(BF16 top-1) under variant
            base_margin=float(lp[bt1] - lp[bt2]),                                 # BF16 top-1 vs BF16 top-2, under variant
            kl_from_base=kl, tv_from_base=tv,
            top20=[int(i) for i in top.indices], top20_lp=[float(x) for x in top.values],
            top1_str=m.tokenizer.decode([int(top.indices[0])]), n_tok=int(len(toks)),
        ))
    # validation loss (defines the empirical Rashomon set R_eps)
    from .quant import calibration_batches
    val = calibration_batches(m, ctx.cfg, ctx.cfg["val_nseq"], ctx.cfg["val_seqlen"], split="test",
                              seed=ctx.cfg["seed"] + 3)
    losses = []
    mb = 1 if ctx.cfg["variants"][v]["kind"] == "hiprec" else 2      # fp32 logits over a 256k vocab are large
    for i in range(0, val.shape[0], mb):
        losses.append(float(m(val[i:i + mb].to(m.cfg.device), return_type="loss").float()))
    res = dict(variant=v, rows=rows, val_loss=float(np.mean(losses)), seconds=time.time() - t0,
               rel_weight_error=ctx.vm.relative_error() if ctx.vm else 0.0)
    json.dump(res, open(out + ".tmp", "w"))
    os.replace(out + ".tmp", out)
    log(f"[behavior] {v}: {len(rows)} prompts, val loss {res['val_loss']:.4f}, "
        f"acc {np.mean([r['correct'] for r in rows]):.3f}, {time.time() - t0:.0f}s")


def stage_graphs(ctx: Ctx, v: str, suffix: str = "", ids=None, tag: str = ""):
    name = v + suffix
    d = os.path.join(ctx.P["graphs"], name)
    os.makedirs(d, exist_ok=True)
    ids = ids if ids is not None else graph_prompt_ids(ctx.sel, ctx.cfg, v)
    todo = [i for i in ids if not os.path.exists(os.path.join(d, f"{i}.npz"))]
    # activation-level view (no gradients): which transcoder features fire, for every traced prompt
    acts_todo = [i for i in ids if not os.path.exists(G.acts_path(d, i))] \
        if (not suffix and ctx.cfg.get("feature_acts", True)) else []
    log(f"[graphs] {name}: {len(ids) - len(todo)}/{len(ids)} done, {len(todo)} to go"
        + (f"; feature activations for {len(acts_todo)}" if acts_todo else ""))
    if not todo and not acts_todo:
        return
    if not suffix:
        ctx.set_variant(v)
    for pid in acts_todo:
        try:
            n = G.save_feature_acts(ctx.model, ctx.model.ensure_tokenized(ctx.prompts[pid]["prompt"]), G.acts_path(d, pid))
            if pid == acts_todo[0]:
                log(f"[acts] {name}/{pid}: {n} active features")
        except Exception as e:
            log(f"[acts] {name}/{pid}: failed ({type(e).__name__}: {e})")
            break
    if not todo:
        return
    hiprec = ctx.cfg["variants"][v]["kind"] == "hiprec"
    base_rows = ctx.sel["base_top"]
    times = []
    examples = set(ctx.sel.get("examples", []))
    export_variants = {"base", "int4_rtn", "nf4", "gptq4", "int8_rtn"}
    for n, pid in enumerate(todo):
        if ctx.time_left() < 60:
            log(f"[graphs] {name}: deadline reached after {n} prompts")
            break
        p = ctx.prompts[pid]
        toks = ctx.model.ensure_tokenized(p["prompt"])
        target = base_rows[pid]["top1"]
        export = (f"{pid}__{name}", ctx.P["examples"]) if (pid in examples and v in export_variants and not suffix) else None
        try:
            meta, secs = G.trace_and_save(ctx.model, toks, target, ctx.cfg, os.path.join(d, f"{pid}.npz"),
                                          dict(prompt_id=pid, variant=name, task=p["task"]), hiprec=hiprec,
                                          export=export, log=log)
        except torch.cuda.OutOfMemoryError:
            log(f"[graphs] {name}/{pid}: CUDA OOM -> retry with half batch + cpu offload")
            torch.cuda.empty_cache()
            c2 = dict(ctx.cfg)
            c2["attr_batch_size"] = max(16, ctx.cfg["attr_batch_size"] // 2)
            c2["attr_batch_size_hiprec"] = max(8, ctx.cfg["attr_batch_size_hiprec"] // 2)
            c2["offload"] = "cpu"
            meta, secs = G.trace_and_save(ctx.model, toks, target, c2, os.path.join(d, f"{pid}.npz"),
                                          dict(prompt_id=pid, variant=name, task=p["task"]), hiprec=hiprec, log=log)
        if hiprec:
            # circuit-tracer's cpu offload moves embed/unembed out and back one module at a time, which
            # un-ties W_U from W_E (+2.4 GB in FP32): tie them again before the next prompt
            from .modeling import tie_unembed
            tie_unembed(ctx.model, log=lambda *a: None)
        times.append(secs)
        if n < 3 or n % 10 == 0:
            log(f"[graphs] {name} {n + 1}/{len(todo)} {pid}: {secs:.1f}s, feat={meta['n_feat']}, "
                f"edges@default={meta['n_edges_default']}, err_mass={meta['error_mass']:.3f}")
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    if times:
        tp = os.path.join(ctx.P["timing"], f"graphs_{name}{'_' + tag if tag else ''}.json")
        json.dump(dict(mean=float(np.mean(times)), n=len(times), times=times), open(tp, "w"))


def stage_interventions(ctx: Ctx, v: str):
    d = os.path.join(ctx.P["interventions"], v)
    os.makedirs(d, exist_ok=True)
    gdir = ctx.P["graphs"]
    cfg = ctx.cfg
    ids = [i for i in ctx.sel["main"] if not os.path.exists(os.path.join(d, f"{i}.json"))]
    log(f"[interventions] {v}: {len(ctx.sel['main']) - len(ids)} done, {len(ids)} to go")
    if not ids:
        return
    ctx.set_variant(v)
    presence_vars = [x for x in cfg["variants_main"] if cfg["variants"][x]["role"] in ("reference", "main", "fragile")
                     and x not in ctx.sel.get("dropped", [])]
    t0 = time.time()
    for n, pid in enumerate(ids):
        if ctx.time_left() < 30:
            log("[interventions] deadline reached")
            break
        bp = os.path.join(gdir, "base", f"{pid}.npz")
        if not os.path.exists(bp):
            continue
        base = G.Summary(bp)
        gi = base.meta["default_grid"]
        presence, cross = {}, {}
        for x in presence_vars:
            f = os.path.join(gdir, x, f"{pid}.npz")
            if os.path.exists(f):
                sm = G.Summary(f) if x != "base" else base
                presence[x] = set(sm.feature_keys(gi).tolist())
                if x in cfg["cross_variants"]:
                    cross[x] = sm
        for x in cfg["cross_variants"]:
            if x not in cross:
                f = os.path.join(gdir, x, f"{pid}.npz")
                if os.path.exists(f):
                    cross[x] = G.Summary(f)
        ivs = I.build_interventions(cfg, base, presence, cross, pid)
        toks = torch.tensor(base.meta["input_tokens"], device=ctx.model.cfg.device)
        target = base.meta["target"]
        foil = ctx.sel["base_top"][pid]["top2"]
        rows = I.run_prompt(ctx.model, cfg, toks, target, foil, ivs)
        for r in rows:
            r.update(prompt_id=pid, variant=v, task=ctx.prompts[pid]["task"])
        I.save_rows(rows, os.path.join(d, f"{pid}.json"))
        if n < 2 or n % 10 == 0:
            log(f"[interventions] {v} {n + 1}/{len(ids)} {pid}: {len(rows)} interventions, "
                f"{(time.time() - t0) / (n + 1):.1f}s/prompt")


def stage_cert_interventions(ctx: Ctx, v: str):
    """Certified vs uncertified (noise-seed stability) BF16 features, matched on influence, ablated in v."""
    d = os.path.join(ctx.P["interventions"], f"{v}@cert")
    os.makedirs(d, exist_ok=True)
    gdir = ctx.P["graphs"]
    seeds = sorted(x for x in os.listdir(gdir) if x.startswith("gauss_s"))
    ids = [i for i in ctx.sel["main"] if not os.path.exists(os.path.join(d, f"{i}.json"))
           and os.path.exists(os.path.join(gdir, "base", f"{i}.npz"))
           and all(os.path.exists(os.path.join(gdir, s, f"{i}.npz")) for s in seeds)]
    log(f"[cert] {v}: {len(ids)} prompts to go, certificate from {seeds}")
    if not ids or not seeds:
        return
    ctx.set_variant(v)
    t0 = time.time()
    for n, pid in enumerate(ids):
        if ctx.time_left() < 30:
            log("[cert] deadline reached")
            break
        base = G.Summary(os.path.join(gdir, "base", f"{pid}.npz"))
        gi = base.meta["default_grid"]
        sp = [set(G.Summary(os.path.join(gdir, s, f"{pid}.npz")).feature_keys(gi).tolist()) for s in seeds]
        ivs = I.build_certificate_interventions(base, sp, k=ctx.cfg["primary_k"])
        if not ivs:
            continue
        toks = torch.tensor(base.meta["input_tokens"], device=ctx.model.cfg.device)
        rows = I.run_prompt(ctx.model, ctx.cfg, toks, base.meta["target"], ctx.sel["base_top"][pid]["top2"], ivs)
        for r in rows:
            r.update(prompt_id=pid, variant=v, task=ctx.prompts[pid]["task"])
        I.save_rows(rows, os.path.join(d, f"{pid}.json"))
        if n < 2 or n % 10 == 0:
            log(f"[cert] {v} {n + 1}/{len(ids)} {pid}: {(time.time() - t0) / (n + 1):.1f}s/prompt")


SPEC_FILE = os.path.join(os.path.dirname(os.path.abspath(__file__)), "cert10_spec.json")


def stage_cert_spec(ctx: Ctx, v: str, spec_file: str | None = None):
    """S4 v2 (pre-registered): ablate the committed certified / uncertified feature sets (k=10, from the
    7-seed certificate) in v, reading the output in FP32. Needs only the BF16 graphs' prompt metadata."""
    spec = json.load(open(spec_file or os.environ.get("RC_CERT_SPEC") or SPEC_FILE))
    tag = f"cert{spec['_meta']['k']}"
    d = os.path.join(ctx.P["interventions"], f"{v}@{tag}")
    os.makedirs(d, exist_ok=True)
    gdir = ctx.P["graphs"]
    ids = [i for i in ctx.sel["main"] if i in spec and not os.path.exists(os.path.join(d, f"{i}.json"))
           and os.path.exists(os.path.join(gdir, "base", f"{i}.npz"))]
    log(f"[{tag}] {v}: {len(ids)} prompts to go (spec from seeds {spec['_meta']['seeds']})")
    if not ids:
        return
    ctx.set_variant(v)
    t0 = time.time()
    for n, pid in enumerate(ids):
        if ctx.time_left() < 30:
            log(f"[{tag}] deadline reached")
            break
        base = G.Summary(os.path.join(gdir, "base", f"{pid}.npz"))
        ivs = {name: [tuple(t) for t in iv] for name, iv in spec[pid].items()}
        toks = torch.tensor(base.meta["input_tokens"], device=ctx.model.cfg.device)
        rows = I.run_prompt(ctx.model, ctx.cfg, toks, base.meta["target"], ctx.sel["base_top"][pid]["top2"], ivs,
                            fp32=True)
        for r in rows:
            r.update(prompt_id=pid, variant=v, task=ctx.prompts[pid]["task"])
        I.save_rows(rows, os.path.join(d, f"{pid}.json"))
        if n < 2 or n % 10 == 0:
            gap = max(r["readout_gap"] for r in rows)
            log(f"[{tag}] {v} {n + 1}/{len(ids)} {pid}: {(time.time() - t0) / (n + 1):.1f}s/prompt, "
                f"FP32-vs-model logit gap {gap:.3f}")
            if gap > 0.5:
                log(f"[{tag}] WARNING: FP32 readout differs from the model's logit by {gap:.3f} (expected < 0.5)")


def stage_faith(ctx: Ctx, v: str, freeze: bool = False, max_prompts: int | None = None):
    """Faithfulness by stability layer (faithfulness.py): single and group ablations from the committed
    faith_spec.json, applied in v; FP32 readout, pre-activations of every BF16-graph feature."""
    from . import faithfulness as F
    spec = json.load(open(os.environ.get("RC_FAITH_SPEC") or F.SPEC_FILE))
    tag = "faithfrz" if freeze else "faith"
    d = os.path.join(ctx.out, tag, v)
    os.makedirs(d, exist_ok=True)
    gdir = ctx.P["graphs"]
    ids = [i for i in ctx.sel["main"] if i in spec and os.path.exists(os.path.join(gdir, "base", f"{i}.npz"))]
    ids = ids[:max_prompts] if max_prompts else ids
    ids = [i for i in ids if not os.path.exists(os.path.join(d, f"{i}.npz"))]
    log(f"[{tag}] {v}: {len(ids)} prompts to go")
    if not ids:
        return
    ctx.set_variant(v)
    t0 = time.time()
    for n, pid in enumerate(ids):
        if ctx.time_left() < 30:
            log(f"[{tag}] deadline reached")
            break
        base = G.Summary(os.path.join(gdir, "base", f"{pid}.npz"))
        tk = base.feature_keys(base.meta["default_grid"])
        toks = torch.tensor(base.meta["input_tokens"], device=ctx.model.cfg.device)
        res = F.run_prompt(ctx.model, toks, base.meta["target"], spec[pid], tk, freeze_attention=freeze)
        F.save(res, os.path.join(d, f"{pid}.npz"))
        if n < 2 or n % 5 == 0:
            g = json.loads(str(res["groups"]))
            log(f"[{tag}] {v} {n + 1}/{len(ids)} {pid}: {(time.time() - t0) / (n + 1):.0f}s/prompt; "
                f"max |dy| {np.abs(res['dy']).max():.3f}; groups dy " +
                ", ".join(f"{k} {x['dy']:+.2f}" for k, x in g.items()))


def stage_faith32(ctx: Ctx, shard: int = 0, nshard: int = 1, batch: int = 8):
    """F-A/F-B/F-C at full precision: the faith_spec.json ablations in the FP32 up-cast model ('fp32', the
    same BF16 weights), by FP32Ablator hooks. Writes faith/fp32/<pid>.npz in run_prompt's format.
    Prompts are split over nshard workers. On the first prompt of shard 0 the hooks are checked against
    circuit-tracer's own get_activations / feature_intervention on the same model."""
    from . import faithfulness as F
    spec = json.load(open(os.environ.get("RC_FAITH_SPEC") or F.SPEC_FILE))
    d = os.path.join(ctx.out, "faith", "fp32")
    os.makedirs(d, exist_ok=True)
    gdir = ctx.P["graphs"]
    ids = [i for i in ctx.sel["main"] if i in spec and os.path.exists(os.path.join(gdir, "base", f"{i}.npz"))]
    ids = ids[shard::nshard]
    todo = [i for i in ids if not os.path.exists(os.path.join(d, f"{i}.npz"))]
    log(f"[faith32] shard {shard}/{nshard}: {len(todo)} of {len(ids)} prompts to go")
    if not todo:
        return
    ctx.set_variant("fp32")
    m = ctx.model
    assert m.cfg.dtype == torch.float32, m.cfg.dtype
    sums = {pid: G.Summary(os.path.join(gdir, "base", f"{pid}.npz")) for pid in todo}
    tks = {pid: s.feature_keys(s.meta["default_grid"]) for pid, s in sums.items()}
    allk = np.concatenate([tks[p] for p in todo] + [np.asarray(spec[p]["singles"], np.int64) for p in todo]
                          + [np.asarray(k, np.int64) for p in todo for k in spec[p]["groups"].values()])
    abl = F.FP32Ablator(m, allk, log=log)
    t0 = time.time()
    for n, pid in enumerate(todo):
        if ctx.time_left() < 30:
            log("[faith32] deadline reached")
            break
        s = sums[pid]
        toks = torch.tensor(s.meta["input_tokens"], device=m.cfg.device)
        if n == 0 and shard == 0:
            _check_faith32(m, abl, toks, s.meta["target"], tks[pid], spec[pid]["singles"])
        try:
            res = F.run_prompt_fp32(abl, toks, s.meta["target"], spec[pid], tks[pid], batch=batch)
        except torch.cuda.OutOfMemoryError:
            torch.cuda.empty_cache()
            batch = max(1, batch // 2)
            log(f"[faith32] OOM -> batch {batch}")
            res = F.run_prompt_fp32(abl, toks, s.meta["target"], spec[pid], tks[pid], batch=batch)
        F.save(res, os.path.join(d, f"{pid}.npz"))
        if n < 2 or n % 5 == 0:
            g = json.loads(str(res["groups"]))
            log(f"[faith32] {n + 1}/{len(todo)} {pid}: {(time.time() - t0) / (n + 1):.0f}s/prompt; "
                f"median |dy| {np.median(np.abs(res['dy'])):.4f}; groups dy " +
                ", ".join(f"{k} {x['dy']:+.3f}" for k, x in g.items()))


@torch.no_grad()
def _check_faith32(m, abl, toks, target, tk, singles):
    """The hook ablation must equal circuit-tracer's: clean pre-activations and 2 single ablations."""
    from . import faithfulness as F
    from .interventions import FinalNormCapture
    _, _, _, pre = abl.run(toks, target, tk, [[]])
    _, ct = m.get_activations(toks, apply_activation_function=False)
    _, tl, tp, tf = G.dec_key(np.asarray(tk, np.int64))
    ref = ct[tl, tp, tf].float().cpu().numpy()
    log(f"[faith32] check clean pre-activations: max |hook - circuit-tracer| = {np.abs(pre[0] - ref).max():.2e} "
        f"(scale {np.abs(ref).max():.1f})")
    y0, _, _, _ = abl.run(toks, target, tk, [[]])
    cap = FinalNormCapture(m)
    try:
        for k in list(singles)[:2]:
            y, _, _, pr = abl.run(toks, target, tk, [[k]])
            _, l, p_, f = G.dec_key(np.int64(k))
            _, acts = m.feature_intervention(toks, [(int(l), int(p_), int(f), 0.0)], freeze_attention=False,
                                             apply_activation_function=False, return_activations=True)
            yr, _, _ = F.raw_readout(m, cap.x, target)
            prr = acts[tl, tp, tf].float().cpu().numpy()
            log(f"[faith32] check ablation {int(k)}: dy hook {y[0] - y0[0]:+.5f} vs circuit-tracer "
                f"{yr - y0[0]:+.5f}; max |pre diff| {np.abs(pr[0] - prr).max():.2e}")
    finally:
        cap.close()


def stage_fvu(ctx: Ctx, v: str):
    from .fvu import compute_fvu
    out = os.path.join(ctx.P["fvu"], f"{v}.json")
    if os.path.exists(out):
        return
    ctx.set_variant(v)
    rows = compute_fvu(ctx.model, ctx.cfg, v, log=log)
    json.dump(rows, open(out, "w"))


def stage_adapt(ctx: Ctx, v: str):
    from .adapt import adapt_transcoders
    name = f"{v}+adapt"
    ids = ctx.sel["adapt"]
    d = os.path.join(ctx.P["graphs"], name)
    stats_p = os.path.join(ctx.P["adapt"], f"{v}.json")
    if os.path.exists(stats_p) and all(os.path.exists(os.path.join(d, f"{i}.npz")) for i in ids):
        log(f"[adapt] {v}: done, skip")
        return
    ctx.ensure("adapt")
    ctx.vm.set(v)
    rows = adapt_transcoders(ctx.model, ctx.cfg, v, log=log)
    json.dump(rows, open(stats_p, "w"))
    stage_graphs(ctx, v, suffix="+adapt", ids=ids)
    ctx.release()           # transcoders were modified: never reuse this model


def stage_kernel(ctx: Ctx):
    from .kernel_check import run
    out = os.path.join(ctx.P["kernel"], "result.json")
    if os.path.exists(out) or not ctx.cfg.get("kernel_check", True):
        return
    ctx.release()
    ids = list(ctx.prompts)[:: max(1, len(ctx.prompts) // ctx.cfg["kernel_check_nprompts"])][: ctx.cfg["kernel_check_nprompts"]]
    tl = None
    bp = os.path.join(ctx.P["behavior"], "nf4.json")
    if os.path.exists(bp):
        tl = {r["id"]: r["top1"] for r in json.load(open(bp))["rows"]}
    res = run(ctx.cfg, [ctx.prompts[i] for i in ids], tl, log=log)
    json.dump(res, open(out, "w"), indent=1)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--stage", required=True)
    ap.add_argument("--jobs", required=True)
    ap.add_argument("--deadline", type=float, default=0)
    a = ap.parse_args()
    ctx = Ctx(a.out, a.deadline)
    dev = os.environ.get("CUDA_VISIBLE_DEVICES", "cpu")
    log(f"[worker] stage={a.stage} device={dev} jobs={a.jobs} torch={torch.__version__} "
        f"cuda={torch.cuda.is_available()} bf16={torch.cuda.is_bf16_supported() if torch.cuda.is_available() else '-'}")
    failures = 0
    for job in [j for j in a.jobs.split(",") if j]:
        if ctx.time_left() < 30:
            log(f"[worker] deadline reached; skipping {job}")
            continue
        t0 = time.time()
        try:
            if a.stage == "behavior":
                stage_behavior(ctx, job)
            elif a.stage == "graphs":
                v, _, rr = job.partition("#")          # "variant#round/R" (prompt-major) or plain "variant"
                v, _, sub = v.partition("@")           # "variant@main[:N]": trace the first N main prompts
                if sub:
                    which, _, n = sub.partition(":")
                    ids = ctx.sel[which][:int(n)] if n else ctx.sel[which]
                    stage_graphs(ctx, v, ids=ids, tag=sub.replace(":", "_"))
                elif rr:
                    r, R = (int(x) for x in rr.split("/"))
                    stage_graphs(ctx, v, ids=graph_round_ids(ctx.sel, ctx.cfg, v, r, R), tag=f"r{r}")
                else:
                    stage_graphs(ctx, v)
            elif a.stage == "interventions":
                if job.startswith("cert:"):
                    stage_cert_interventions(ctx, job[5:])
                elif job.startswith("certspec:"):
                    stage_cert_spec(ctx, job[9:])
                elif job.startswith("faith:"):
                    stage_faith(ctx, job[6:])
                elif job.startswith("faith32:"):            # faith32:<shard>/<nshard>
                    sh, nsh = job[8:].split("/")
                    stage_faith32(ctx, int(sh), int(nsh))
                elif job.startswith("faithfrz:"):          # frozen-attention check on the first 5 prompts
                    stage_faith(ctx, job[9:], freeze=True, max_prompts=5)
                else:
                    stage_interventions(ctx, job)
            elif a.stage == "controls":
                kind, _, v = job.partition(":")
                if kind == "fvu":
                    stage_fvu(ctx, v)
                elif kind == "adapt":
                    stage_adapt(ctx, v)
                elif kind == "kernel":
                    stage_kernel(ctx)
            else:
                raise ValueError(a.stage)
            log(f"[worker] {a.stage}:{job} finished in {time.time() - t0:.0f}s")
        except Exception:
            failures += 1
            log(f"[worker] {a.stage}:{job} FAILED\n{traceback.format_exc()}")
            ctx.release()
    log(f"[worker] done ({failures} failures)")
    sys.exit(1 if failures else 0)


if __name__ == "__main__":
    main()
''',
# ============================== tests/test_units.py ==============================
'tests/test_units.py': r'''"""Unit tests for the numerical core (CPU, no model downloads).   python -m pytest tests -q"""
import os
import sys

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from rashomon_circuits import metrics as M  # noqa: E402
from rashomon_circuits import quant as Q  # noqa: E402
from rashomon_circuits import stats as S  # noqa: E402
from rashomon_circuits.config import make_config, variant_registry  # noqa: E402
from rashomon_circuits.graphs import dec_key, enc_key  # noqa: E402
from rashomon_circuits.prompts import generate_prompts  # noqa: E402


def test_layout_roundtrip():
    for kind, shape in [("W_Q", (8, 64, 16)), ("W_K", (4, 64, 16)), ("W_O", (8, 16, 64)),
                        ("W_in", (64, 256)), ("W_gate", (64, 256)), ("W_out", (256, 64))]:
        W = torch.randn(shape)
        L = Q.to_linear(kind, W)
        assert torch.equal(Q.from_linear(kind, L, shape), W)
    # W_Q linear layout must equal HF q_proj: out index = h*d_head + d
    W = torch.randn(2, 5, 3)
    L = Q.to_linear("W_Q", W)
    assert torch.equal(L[1 * 3 + 2], W[1, :, 2])
    W = torch.randn(2, 3, 5)  # W_O [h, d_head, d_model]; HF o_proj in index = h*d_head + d
    L = Q.to_linear("W_O", W)
    assert torch.equal(L[:, 1 * 3 + 2], W[1, 2, :])


def test_rtn_grid():
    L = torch.randn(16, 256)
    for bits in (8, 4, 3):
        Lq = Q.rtn(L, bits, 128)
        G = Lq.reshape(16, 2, 128)
        for r in range(16):
            for g in range(2):
                assert len(torch.unique(G[r, g])) <= 2 ** bits
        err = (Lq - L).norm() / L.norm()
        assert err < {8: 0.01, 4: 0.15, 3: 0.3}[bits]
    assert (Q.rtn(L, 4, -1) - L).norm() > (Q.rtn(L, 4, 128) - L).norm()  # per-channel is coarser


def test_nf4():
    L = torch.randn(32, 128)
    Lq = Q.nf4(L, 64)
    B = Lq.reshape(-1, 64)
    for b in B:
        assert len(torch.unique(b)) <= 16
    assert (Lq - L).norm() / L.norm() < 0.15
    ref = Q.nf4_bnb(L.cuda()) if torch.cuda.is_available() else None
    if ref is not None:
        # bnb quantizes the bf16-rounded weight; values on a code midpoint may flip to the
        # neighbouring code, so compare on the same input and allow a tiny mismatch rate.
        mine = Q.nf4(L.to(torch.bfloat16).float(), 64).to(torch.bfloat16).float()
        mism = ((ref.cpu().float() - mine).abs() > 1e-2).float().mean().item()
        assert mism < 0.01, mism


def test_gptq_beats_rtn_on_output_error():
    torch.manual_seed(0)
    d_in, d_out, n = 128, 64, 2048
    X = torch.randn(n, d_in) @ torch.randn(d_in, d_in) * 0.3  # correlated inputs
    W = torch.randn(d_out, d_in)
    H = 2 * X.t() @ X / n
    for bits in (4, 3):
        Wr = Q.rtn(W, bits, 64)
        Wg = Q.gptq(W, H, bits, 64)
        er = ((X @ (Wr - W).t()) ** 2).mean()
        eg = ((X @ (Wg - W).t()) ** 2).mean()
        assert eg < er, (bits, eg, er)
        G = Wg.reshape(d_out, 2, 64)
        assert all(len(torch.unique(G[r, g])) <= 2 ** bits for r in range(d_out) for g in range(2))


def test_keys_roundtrip():
    k = enc_key([0, 1, 2, 3], [25, 3, 0, 26], [12, 0, 7, 11], [16383, 0, 0, 255999])
    t, l, p, f = dec_key(k)
    assert list(t) == [0, 1, 2, 3] and list(l) == [25, 3, 0, 26] and list(p) == [12, 0, 7, 11]
    assert list(f) == [16383, 0, 0, 255999]
    assert len(set(k.tolist())) == 4


def test_jaccard_and_multiplicity():
    a = (np.array([1, 2, 3]), np.array([10, 20, 30]))
    b = (np.array([1, 2, 4]), np.array([10, 20, 40]))
    J, Jw, na, nb, ni = M._jaccards_from_weighted(M._edge_arr(*a), np.ones(3), M._edge_arr(*b), np.array([1, 0.5, 1]))
    assert ni == 2 and abs(J - 0.5) < 1e-9 and abs(Jw - 1.5 / 4) < 1e-9
    dist = np.array([[0.1, 0.6], [0.2, 0.3], [0.7, 0.1]])
    assert M.ambiguity(dist, 0.5) == 2 / 3
    assert M.discrepancy(dist, 0.5) == 1 / 3
    assert M.predictive_ambiguity(np.array([[1, 1], [1, 2]]), np.array([1, 1])) == 0.5


def test_stats():
    rng = np.random.default_rng(0)
    a = rng.normal(1, 1, 200)
    b = rng.normal(0, 1, 200)
    _, p = S.perm_test_paired(a, b, 2000)
    assert p < 0.01
    h = S.holm({"x": 0.01, "y": 0.04, "z": 0.03})
    assert abs(h["x"] - 0.03) < 1e-12 and abs(h["z"] - 0.06) < 1e-12 and abs(h["y"] - 0.06) < 1e-12
    pw = S.power_paired_proportions(200, 0.10, 0.30)
    assert 0.7 < pw < 0.95
    y = np.r_[np.zeros(50), np.ones(50)]
    X = (y + rng.normal(0, 0.5, 100))[:, None]
    r = S.grouped_cv_auroc(X, y, np.arange(100) % 20, 5)
    assert r["auroc"] > 0.8


def test_config_and_prompts():
    for preset in ("cpu_smoke", "kaggle_smoke", "course", "full", "llama_course", "qwen3_course", "clt_course"):
        cfg = make_config(preset)
        assert cfg["variants"]["base"]["role"] == "reference"
    assert "int4_L0-5" in variant_registry(26) and "int4_L18-25" in variant_registry(26)
    cfg = make_config("course")
    ps = generate_prompts(cfg)
    assert len({p["id"] for p in ps}) == len(ps)
    tasks = {p["task"] for p in ps}
    assert tasks == {"twohop", "add", "antonym"}
    assert all(p["answer"] for p in ps)
    langs = {p["lang"] for p in ps if p["task"] == "antonym"}
    assert langs == {"en", "fr", "zh"}


def test_prompt_major_scheduling():
    from rashomon_circuits.config import graph_round_ids
    from rashomon_circuits.run import assign_rounds
    cfg = make_config("course")
    sel = dict(main=[f"m{i}" for i in range(10)], flip=["f0", "f1"], ablation=["m0", "m1"])
    R = 3
    for v in ("base", "fp32", "int4_rtn", "int4_attn_only"):
        got = [i for r in range(R) for i in graph_round_ids(sel, cfg, v, r, R)]
        from rashomon_circuits.config import graph_prompt_ids
        assert sorted(got) == sorted(graph_prompt_ids(sel, cfg, v))      # rounds partition the work
    assert graph_round_ids(sel, cfg, "int4_rtn", 0, R) == ["m0", "m1", "m2", "m3"]
    assert "f0" in graph_round_ids(sel, cfg, "int4_rtn", R - 1, R)
    rounds = [[(f"{v}#{r}/{R}", 3.0 if v == "fp32" else 1.0) for v in ("base", "fp32", "int4_rtn", "nf4")] for r in range(R)]
    W = assign_rounds(rounds, 2, first={"fp32"})
    for w in W:                      # each worker: rounds in order; fp32 first inside its round
        rs = [int(j.split("#")[1].split("/")[0]) for j in w]
        assert rs == sorted(rs)
        for r in set(rs):
            js = [j for j in w if j.endswith(f"#{r}/{R}")]
            if any(j.startswith("fp32#") for j in js):
                assert js[0].startswith("fp32#")
    assert sorted(j for w in W for j in w) == sorted(n for jobs in rounds for n, _ in jobs)


def test_trend_and_adjusted_regression():
    import pandas as pd
    rng = np.random.default_rng(1)
    D = np.cumsum(rng.uniform(0.05, 0.2, size=(30, 3)), axis=1)       # increasing per prompt
    t = S.trend_test(D, ["a", "b", "c"], 2000)
    assert t["mean_tau"] > 0.9 and t["p"] < 0.01
    t2 = S.trend_test(D[:, ::-1], ["c", "b", "a"], 2000)
    assert t2["p"] > 0.5
    n = 200
    z = rng.normal(size=n)
    x = z + rng.normal(scale=0.3, size=n)
    y = 2 * z + rng.normal(scale=0.3, size=n)                          # y depends on x only through z
    df = pd.DataFrame(dict(y=y, x=x, z=z, g=np.arange(n) % 20))
    raw = S.mixed_effects(df, "y", "x", "g")
    adj = S.mixed_effects_adjusted(df, "y", "x", ["z"], "g")
    assert raw["p"] < 1e-6 and abs(adj["slope"]) < abs(raw["slope"]) / 3


def test_act_distance():
    k = enc_key(0, np.array([0, 0, 1, 1]), np.array([1, 2, 1, 2]), np.array([5, 6, 7, 8]))
    v = np.array([1.0, 2.0, 3.0, 4.0], np.float32)
    same = M.act_distance(k, v, k, v, last_pos=2)
    assert same["d_A"] == 0 and same["d_Aw"] == 0 and same["d_A_last"] == 0
    half = M.act_distance(k, v, k[:2], v[:2], last_pos=2)
    assert abs(half["d_A"] - 0.5) < 1e-9 and abs(half["d_Aw"] - 0.7) < 1e-6
    assert abs(half["d_A_last"] - 0.5) < 1e-9          # last position: {6, 8} vs {6}


def test_fp32_readout_softcap_and_chunks():
    from types import SimpleNamespace
    from rashomon_circuits.interventions import fp32_readout
    g = torch.Generator().manual_seed(0)
    W = torch.randn(16, 50, generator=g).to(torch.bfloat16)           # [d_model, d_vocab]
    b = torch.randn(50, generator=g).to(torch.bfloat16)
    x = (3 * torch.randn(16, generator=g)).to(torch.bfloat16)
    model = SimpleNamespace(unembed=SimpleNamespace(W_U=W, b_U=b), cfg=SimpleNamespace(output_logits_soft_cap=5.0))
    ref = x.double() @ W.double() + b.double()
    ref = 5.0 * torch.tanh(ref / 5.0)
    out = fp32_readout(model, x, chunk=7)                              # chunks that do not divide the vocab
    assert out.dtype == torch.float32 and torch.allclose(out.double(), ref, atol=1e-5)
    model.cfg.output_logits_soft_cap = 0.0
    assert torch.allclose(fp32_readout(model, x).double(), x.double() @ W.double() + b.double(), atol=1e-4)


def test_faithfulness_prediction():
    """Chain s -> t -> logit plus a direct s -> logit edge: zeroing s must predict the linear total effect."""
    from types import SimpleNamespace
    from rashomon_circuits.faithfulness import predict_singles
    from rashomon_circuits.graphs import T_FEAT, T_LOGIT
    keys = np.array([enc_key(T_FEAT, 0, 0, 1), enc_key(T_FEAT, 1, 0, 2), enc_key(T_LOGIT, 2, 0, 7)])
    a_s, a_t = 2.0, 4.0
    # A[dst, src]: s contributes 3 to t's pre-activation and 0.5 to the logit; t contributes 8 to the logit
    s = SimpleNamespace(e_dst=np.array([1, 2, 2]), e_src=np.array([0, 0, 1]), e_w=np.array([3.0, 0.5, 8.0]),
                        e_bits=np.array([1, 1, 1]), n_feat=2, act=np.array([a_s, a_t]), keys=keys)
    k, total, direct = predict_singles(s, 0, [keys[0]])
    assert np.allclose(direct[:, 0], [0.0, -3.0, -0.5])            # own row 0; t and logit direct
    # t moves by -3, so its logit contribution moves by -3 * 8 / a_t = -6; plus the direct -0.5
    assert np.isclose(total[2, 0], -6.5) and np.isclose(total[1, 0], -3.0)
''',
}
for rel, content in FILES.items():
    path = os.path.join(SRC, rel)
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        f.write(content)
print(f"wrote {len(FILES)} files to {SRC}")
sys.path.insert(0, SRC)

# ---------------------------------------------------------------- GPU check
sh("nvidia-smi --query-gpu=index,name,memory.total --format=csv", check=False)
import torch
NGPU = torch.cuda.device_count()
print(f"torch {torch.__version__}, CUDA GPUs visible: {NGPU}, bf16 supported: "
      f"{torch.cuda.is_bf16_supported() if NGPU else '-'}")
assert NGPU >= 1, "No GPU: set Accelerator = GPU T4 x2 in the notebook settings."
if NGPU < 2:
    print("WARNING: only one GPU visible; the run will use a single worker (about 2x slower).")

# ---------------------------------------------------------------- 4. unit tests
assert stream([sys.executable, "-m", "pytest", "tests", "-q", "-p", "no:cacheprovider"]) == 0, "unit tests failed"

# ---------------------------------------------------------------- resume
if RESUME_FROM and not os.path.exists(os.path.join(RESUME_FROM, "selection.json")):
    found = sorted(os.path.dirname(f) for f in glob.glob("/kaggle/input/**/selection.json", recursive=True)
                   if os.path.isdir(os.path.join(os.path.dirname(f), "graphs", "base")))
    if found:
        print(f"RESUME_FROM {RESUME_FROM!r} not found; using {found[0]}")
        RESUME_FROM = found[0]
if RESUME_FROM:
    assert os.path.exists(os.path.join(RESUME_FROM, "selection.json")), \
        f"RESUME_FROM={RESUME_FROM!r} is not a finished run folder (no selection.json); check the Kaggle input path"
if (EXTENSION_ONLY or S4V2_ONLY or FAITH_VARIANTS or FAITH32) and RESUME_FROM and os.path.exists(OUT) \
        and not os.path.exists(os.path.join(OUT, "graphs", "base")):
    # OUT holds an unrelated partial run (e.g. the main run started by mistake): replace it with RESUME_FROM
    print("removing partial run in", OUT)
    shutil.rmtree(OUT)
if RESUME_FROM and not os.path.exists(OUT):
    shutil.copytree(RESUME_FROM, OUT)
    print("resumed from", RESUME_FROM)
for lk in glob.glob(os.path.join(OUT, "logs", "*.lock")):     # locks copied from the earlier session
    os.remove(lk)

# ---------------------------------------------------------------- faithfulness in FP32 (F-A at full precision)
if FAITH32:
    assert os.path.exists(os.path.join(OUT, "graphs", "base")), "FAITH32 needs RESUME_FROM = a finished run"
    deadline = T0 + SESSION_HOURS * 3600 - 20 * 60
    n = max(1, min(2, NGPU))
    print(f"FAITH32: FP32 ablations on {n} GPU(s), on the run in", OUT, flush=True)
    procs = []
    for g in range(n):
        env = dict(os.environ, CUDA_VISIBLE_DEVICES=str(g))
        log = open(os.path.join(OUT, "logs", f"faith32_gpu{g}.log"), "a")
        procs.append(subprocess.Popen([sys.executable, "-m", "rashomon_circuits.worker", "--out", OUT,
                                       "--stage", "interventions", "--jobs", f"faith32:{g}/{n}", "--deadline", str(deadline)],
                                      cwd=SRC, env=env, stdout=log, stderr=subprocess.STDOUT))
        time.sleep(60)                                  # stagger the two model loads (host RAM)
    while any(p.poll() is None for p in procs):
        print(time.strftime("%H:%M"), "prompts done (of 60):", len(glob.glob(os.path.join(OUT, "faith", "fp32", "*.npz"))), flush=True)
        time.sleep(120)
    for g in range(n):
        print(f"---- faith32_gpu{g}.log (last 25 lines)")
        print("".join(open(os.path.join(OUT, "logs", f"faith32_gpu{g}.log"), errors="replace").readlines()[-25:]))
    print("prompts done:", len(glob.glob(os.path.join(OUT, "faith", "fp32", "*.npz"))), "of 60")
    tmp = "/kaggle/working/_rc_faith_fp32"
    shutil.rmtree(tmp, ignore_errors=True)
    shutil.copytree(os.path.join(OUT, "faith", "fp32"), os.path.join(tmp, "faith", "fp32"))
    os.makedirs(os.path.join(tmp, "logs"))
    for f in glob.glob(os.path.join(OUT, "logs", "faith32_gpu*.log")):
        shutil.copy(f, os.path.join(tmp, "logs"))
    shutil.make_archive("/kaggle/working/rashomon_faith_fp32", "zip", tmp)
    shutil.rmtree(tmp, ignore_errors=True)
    shutil.rmtree(OUT, ignore_errors=True)            # copy of the input dataset: keep the saved output small
    print("download /kaggle/working/rashomon_faith_fp32.zip (Output panel)")
    raise SystemExit(0)

# ---------------------------------------------------------------- faithfulness by stability layer
if FAITH_VARIANTS:
    assert os.path.exists(os.path.join(OUT, "graphs", "base")), "FAITH_VARIANTS needs RESUME_FROM = a finished run"
    deadline = T0 + SESSION_HOURS * 3600 - 20 * 60
    lanes = [[f"faith:{v}"] for v in FAITH_VARIANTS]
    if "base" in FAITH_VARIANTS:                       # frozen-attention check: 5 prompts, BF16 only
        lanes[FAITH_VARIANTS.index("base")].append("faithfrz:base")
    if NGPU < 2:
        lanes = [sum(lanes, [])]
    print("FAITH: lanes", lanes, "on the run in", OUT, flush=True)
    procs = []
    for g, jobs in enumerate(lanes):
        env = dict(os.environ, CUDA_VISIBLE_DEVICES=str(g % max(1, NGPU)))
        log = open(os.path.join(OUT, "logs", f"faith_gpu{g}.log"), "a")
        procs.append(subprocess.Popen([sys.executable, "-m", "rashomon_circuits.worker", "--out", OUT,
                                       "--stage", "interventions", "--jobs", ",".join(jobs), "--deadline", str(deadline)],
                                      cwd=SRC, env=env, stdout=log, stderr=subprocess.STDOUT))
    while any(p.poll() is None for p in procs):
        done = {v: len(glob.glob(os.path.join(OUT, "faith", v, "*.npz"))) for v in FAITH_VARIANTS}
        print(time.strftime("%H:%M"), "prompts done (of 60):", done, flush=True)
        time.sleep(300)
    for g in range(len(lanes)):
        print(f"---- faith_gpu{g}.log (last 20 lines)")
        print("".join(open(os.path.join(OUT, "logs", f"faith_gpu{g}.log"), errors="replace").readlines()[-20:]))
    tag = "_".join(FAITH_VARIANTS)
    tmp = f"/kaggle/working/_rc_faith_{tag}"
    shutil.rmtree(tmp, ignore_errors=True)
    for sub in ["logs"] + [os.path.join(k, v) for k in ("faith", "faithfrz") for v in FAITH_VARIANTS]:
        if os.path.exists(os.path.join(OUT, sub)):
            shutil.copytree(os.path.join(OUT, sub), os.path.join(tmp, sub))
    shutil.make_archive(f"/kaggle/working/rashomon_faith_{tag}", "zip", tmp)
    print(f"download /kaggle/working/rashomon_faith_{tag}.zip and unzip it into rashomon_circuits/results/rc_out")
    raise SystemExit(0)

# ---------------------------------------------------------------- S4 v2 only (pre-registered causal test)
if S4V2_ONLY:
    assert os.path.exists(os.path.join(OUT, "selection.json")), "S4V2_ONLY needs RESUME_FROM = a finished run"
    print("S4V2_ONLY: certified vs uncertified ablations (k=10, FP32 readout) in base, int4_rtn, nf4, gptq4 "
          "on the run in", OUT, flush=True)
    deadline = T0 + SESSION_HOURS * 3600 - 20 * 60
    lanes = [["certspec:base", "certspec:int4_rtn"], ["certspec:nf4", "certspec:gptq4"]]
    if NGPU < 2:
        lanes = [lanes[0] + lanes[1]]
    procs = []
    for g, jobs in enumerate(lanes):
        env = dict(os.environ, CUDA_VISIBLE_DEVICES=str(g))
        log = open(os.path.join(OUT, "logs", f"s4v2_gpu{g}.log"), "a")
        procs.append(subprocess.Popen([sys.executable, "-m", "rashomon_circuits.worker", "--out", OUT,
                                       "--stage", "interventions", "--jobs", ",".join(jobs), "--deadline", str(deadline)],
                                      cwd=SRC, env=env, stdout=log, stderr=subprocess.STDOUT))
    while any(p.poll() is None for p in procs):
        done = {v: len(glob.glob(os.path.join(OUT, "interventions", f"{v}@cert10", "*.json")))
                for v in ("base", "int4_rtn", "nf4", "gptq4")}
        print(time.strftime("%H:%M"), done, flush=True)
        time.sleep(120)
    for g in range(len(lanes)):
        print(f"---- s4v2_gpu{g}.log (last 15 lines)")
        print("".join(open(os.path.join(OUT, "logs", f"s4v2_gpu{g}.log"), errors="replace").readlines()[-15:]))
    stream([sys.executable, "-m", "rashomon_circuits.stability", "--out", OUT, "--parts", "s4"])
    tmp = "/kaggle/working/_rc_s4v2"
    shutil.rmtree(tmp, ignore_errors=True)
    for sub in ["results", "logs"] + [os.path.join("interventions", d) for d in os.listdir(os.path.join(OUT, "interventions"))
                                      if d.endswith("@cert10")]:
        if os.path.exists(os.path.join(OUT, sub)):
            shutil.copytree(os.path.join(OUT, sub), os.path.join(tmp, sub))
    shutil.make_archive("/kaggle/working/rashomon_s4v2", "zip", tmp)
    print("download /kaggle/working/rashomon_s4v2.zip and unzip it into rashomon_circuits/results/rc_out")
    raise SystemExit(0)

# ---------------------------------------------------------------- extension only (stability certificate)
if EXTENSION_ONLY:
    assert os.path.exists(os.path.join(OUT, "selection.json")), "EXTENSION_ONLY needs RESUME_FROM = a finished run"
    print("EXTENSION_ONLY: tracing noise seeds 3-6 and quantized+noise seeds on the run in", OUT, flush=True)
    deadline = T0 + SESSION_HOURS * 3600 - 20 * 60
    lanes = [["gauss_s3@main", "gauss_s4@main", "gauss_s5@main", "gauss_s6@main"],
             [f"{q}+gauss_s{s}@main" for q in ("int4_rtn", "nf4") for s in range(3)]]
    if NGPU < 2:
        lanes = [lanes[0] + lanes[1]]
    procs = []
    for g, jobs in enumerate(lanes):
        env = dict(os.environ, CUDA_VISIBLE_DEVICES=str(g))
        log = open(os.path.join(OUT, "logs", f"extension_gpu{g}.log"), "a")
        procs.append(subprocess.Popen([sys.executable, "-m", "rashomon_circuits.worker", "--out", OUT, "--stage", "graphs",
                                       "--jobs", ",".join(jobs), "--deadline", str(deadline)],
                                      cwd=SRC, env=env, stdout=log, stderr=subprocess.STDOUT))
    while any(p.poll() is None for p in procs):
        done = {v: len(glob.glob(os.path.join(OUT, "graphs", v, "*.npz"))) for j in sum(lanes, []) for v in [j.split("@")[0]]}
        print(time.strftime("%H:%M"), done, flush=True)
        time.sleep(300)
    env = dict(os.environ, CUDA_VISIBLE_DEVICES="0")
    stream([sys.executable, "-m", "rashomon_circuits.worker", "--out", OUT, "--stage", "interventions",
            "--jobs", "cert:base,cert:int4_rtn,cert:nf4,cert:gptq4", "--deadline", str(deadline)])
    stream([sys.executable, "-m", "rashomon_circuits.stability", "--out", OUT])
    tmp = "/kaggle/working/_rc_ext"
    shutil.rmtree(tmp, ignore_errors=True)
    for sub in ["results", "logs"] + [os.path.join("interventions", d) for d in os.listdir(os.path.join(OUT, "interventions"))
                                      if d.endswith("@cert")] \
               + [os.path.join("graphs", j.split("@")[0]) for j in sum(lanes, [])]:
        if os.path.exists(os.path.join(OUT, sub)):
            shutil.copytree(os.path.join(OUT, sub), os.path.join(tmp, sub))
    shutil.make_archive("/kaggle/working/rashomon_extension", "zip", tmp)
    print("download /kaggle/working/rashomon_extension.zip and unzip it into rashomon_circuits/results/rc_out")
    raise SystemExit(0)

# ---------------------------------------------------------------- 5. smoke run on real Gemma
def check_outputs(out):
    need = ["behavior/base.json", "selection.json", "graphs/base", "interventions/base", "fvu/base.json",
            "results/report.md", "results/summary.json"]
    missing = [n for n in need if not os.path.exists(os.path.join(out, n))]
    errs = []
    for lf in glob.glob(os.path.join(out, "logs", "*.log")):
        txt = open(lf, errors="replace").read()
        if "FAILED" in txt:
            errs.append(os.path.basename(lf))
    return missing, errs

smoke_secs = 0.0
if RUN_SMOKE_FIRST and PRESET != "kaggle_smoke" and not os.path.exists(os.path.join(OUT, "config.json")):
    ts = time.time()
    code = stream([sys.executable, "-m", "rashomon_circuits.run", "--preset", "kaggle_smoke", "--out", SMOKE_OUT,
                   "--overrides", json.dumps({k: v for k, v in OVERRIDES.items() if k in ("dtype",)})])
    smoke_secs = time.time() - ts
    missing, errs = check_outputs(SMOKE_OUT)
    print(f"\nSMOKE RUN finished in {smoke_secs/60:.1f} min; exit={code}; missing={missing}; logs with failures={errs}")
    if missing:
        raise RuntimeError("Smoke run is missing outputs; read the logs in " + os.path.join(SMOKE_OUT, "logs"))
    if errs:
        print("Some smoke jobs failed (see logs above). The main run continues; failed parts are reported as notes.")
    # dtype check: the BF16 reference must really be BF16 (T4 = sm_75 has no native BF16; PyTorch emulates it)
    for f in sorted(glob.glob(os.path.join(SMOKE_OUT, "logs", "dtype_check_*.json"))):
        d = json.load(open(f))
        print(f"dtype check {os.path.basename(f)}: requested {d['requested']}, observed {sorted(set(d['observed'].values()))}, "
              f"GPU {d.get('gpu')} cc {d.get('compute_capability')} native_bf16={d.get('native_bf16')} "
              f"matmul -> {d.get('matmul_out_dtype')}")
    shutil.rmtree(os.environ["RC_CACHE"], ignore_errors=True)   # smoke GPTQ weights (different calibration size)

# ---------------------------------------------------------------- auto-size the main run from the benchmark
sys.path.insert(0, SRC)
from rashomon_circuits.config import make_config
cfg = make_config(PRESET, OVERRIDES)
hours_left = SESSION_HOURS - (time.time() - T0) / 3600
ov = dict(OVERRIDES)
ov["total_hours"] = max(0.5, hours_left - 0.25)
tfiles = glob.glob(os.path.join(SMOKE_OUT, "timing", "graphs_*.json"))
if AUTO_SCALE and tfiles and PRESET == "course" and not os.path.exists(os.path.join(OUT, "config.json")):
    # seconds per BF16-path graph at 1024 nodes (FP32 and adapted-transcoder graphs excluded; FP32 is weighted 3x below)
    tf = [f for f in tfiles if "fp32" not in os.path.basename(f) and "+adapt" not in os.path.basename(f)] or tfiles
    ts_ = [json.load(open(f)) for f in tf]
    sec = sum(t["mean"] * t["n"] for t in ts_) / max(1, sum(t["n"] for t in ts_))
    sec_full = sec * cfg["max_feature_nodes"] / 1024 * 1.1          # projected at the main run's node budget
    # ---- what survives, decided by projected seconds per graph (decided before seeing any result) ----
    #   < 40 s : everything
    #   40-90 s: drop the 3-bit variants and the flip set (H4)
    #   > 90 s : also only base+INT4-RTN adaptation, interventions (H3) on INT4-RTN + GPTQ-4 only, 2048 nodes
    tier = "full" if sec_full < 40 else ("medium" if sec_full <= 90 else "minimal")
    if tier != "full":
        frag = [v for v in cfg["variants_main"] if cfg["variants"][v]["role"] == "fragile"]
        ov["variants_main"] = [v for v in cfg["variants_main"] if v not in frag]
        ov["flip_variants"], ov["n_flip_total"] = [], 0
    if tier == "minimal":
        ov["adapt_variants"] = ["base", "int4_rtn"]
        ov["intervention_variants"] = ["int4_rtn", "gptq4"]
        ov["max_feature_nodes"] = min(cfg["max_feature_nodes"], 2048)
    cfg = make_config(PRESET, ov)
    print(f"benchmark: {sec:.1f}s/graph at 1024 nodes -> ~{sec_full:.0f}s at {make_config(PRESET, OVERRIDES)['max_feature_nodes']} "
          f"nodes -> tier '{tier}'" + (f" (dropped 3-bit variants + H4 flips{'; small H3, one adaptation variant, 2048 nodes' if tier == 'minimal' else ''})" if tier != "full" else ""))
    n_main = len(cfg["variants_main"]) + 2          # fp32 counts ~3x
    n_tasks = len(cfg["tasks"]) + len(cfg["extra_tasks"])
    def n_graphs(k):
        return (k * n_tasks * n_main + cfg["n_flip_total"] * (len(cfg["flip_variants"]) + 1)
                + cfg["n_ablation_per_task"] * n_tasks * (len(cfg["variants_ablation"]) + 1)
                + cfg["n_adapt_per_task"] * n_tasks * len(cfg["adapt_variants"]))
    graph_hours = ov["total_hours"] - cfg["reserve_hours_after_graphs"]
    k = cfg["n_agree_per_task"]
    nodes = cfg["max_feature_nodes"]
    def hours(k, nodes):
        return n_graphs(k) * sec * nodes / 1024 * 1.1 / max(1, NGPU) / 3600
    # then, if still too long: prompts down to 12/task, halve the node budget (down to 1024), prompts down to 6
    while k > 12 and hours(k, nodes) > graph_hours:
        k -= 2
    while nodes > 1024 and hours(k, nodes) > graph_hours:
        nodes //= 2
    while k > 6 and hours(k, nodes) > graph_hours:
        k -= 2
    est = hours(k, nodes)
    print(f"auto-scale: n_agree_per_task {cfg['n_agree_per_task']} -> {k}, max_feature_nodes "
          f"{cfg['max_feature_nodes']} -> {nodes}; estimated graph stage {est:.1f} h of {graph_hours:.1f} h"
          + ("  (STILL OVER BUDGET: prompt-major scheduling keeps every variant on the same prompts; resume in a new"
             " session with RESUME_FROM to finish)" if est > graph_hours else ""))
    if k != cfg["n_agree_per_task"]:
        ov["n_agree_per_task"] = k
        if cfg["n_flip_total"]:
            ov["n_flip_total"] = max(10, int(cfg["n_flip_total"] * k / cfg["n_agree_per_task"]))
    if nodes != cfg["max_feature_nodes"]:
        ov["max_feature_nodes"] = nodes
    json.dump(dict(sec_per_graph_1024=sec, projected_sec=sec_full, tier=tier, overrides=ov),
              open(os.path.join(os.path.dirname(OUT), "autoscale_decision.json"), "w"), indent=1)

# ---------------------------------------------------------------- 6. main run (resumable)
code = stream([sys.executable, "-m", "rashomon_circuits.run", "--preset", PRESET, "--out", OUT,
               "--overrides", json.dumps(ov)])
missing, errs = check_outputs(OUT)
print(f"\nMAIN RUN exit={code}; missing={missing}; logs with failures={errs}")

# ---------------------------------------------------------------- 7. show results
from IPython.display import Markdown, Image, display
rep = os.path.join(OUT, "results", "report.md")
if os.path.exists(rep):
    display(Markdown(open(rep, encoding="utf-8").read()))
for png in sorted(glob.glob(os.path.join(OUT, "results", "figs", "*.png"))):
    print(os.path.basename(png))
    display(Image(filename=png))

# ---------------------------------------------------------------- 8. package for download
zip_base = "/kaggle/working/rashomon_results"
tmp = "/kaggle/working/_rc_zip"
shutil.rmtree(tmp, ignore_errors=True)
for sub in ("results", "graph_json", "logs", "behavior", "fvu", "adapt", "kernel_check", "timing"):
    if os.path.exists(os.path.join(OUT, sub)):
        shutil.copytree(os.path.join(OUT, sub), os.path.join(tmp, sub))
for f in ("config.json", "selection.json", "prompts.jsonl"):
    if os.path.exists(os.path.join(OUT, f)):
        shutil.copy(os.path.join(OUT, f), tmp)
for f in (os.path.join(os.path.dirname(OUT), "autoscale_decision.json"), os.path.join(SMOKE_OUT, "results", "report.md")):
    if os.path.exists(f):
        shutil.copy(f, os.path.join(tmp, "smoke_report.md" if f.endswith("report.md") else os.path.basename(f)))
shutil.make_archive(zip_base, "zip", tmp)
shutil.rmtree(tmp, ignore_errors=True)
print(f"\nDone in {(time.time() - T0)/3600:.2f} h. Download {zip_base}.zip (Output panel). "
      f"The full run directory {OUT} (incl. graph summaries) is kept in /kaggle/working for resuming.")
