"""Faithfulness of attribution graphs by stability layer (experiments F-A, F-B, F-C).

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
