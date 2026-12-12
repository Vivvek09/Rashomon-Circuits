"""Stability certificates for attribution graphs (the proposed solution).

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
