"""Intervention transfer (RQ3, RQ5, cross-precision matrix).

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
