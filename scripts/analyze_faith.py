"""Run from repo root: PYTHONPATH=. python scripts/analyze_faith.py <faith dir> [<faith dir> ...]
Analysis of the faithfulness-by-stability runs, as fixed in docs/faithfulness_plan.md.

F-A: Spearman(predicted, measured logit change) for stable (7/7) vs unstable (0-2/7) single-ablated features.
F-B: Spearman(path-sum predicted, measured pre-activation change of the edge's target) for feature->feature
     edges of the BF16 pruned graph whose source was ablated: edges kept by 7/7 seeds vs <=2/7.
CIs: 2000 prompt-bootstrap resamples. Pooled Spearman uses ranks computed once on the pooled tier, then
resamples per-prompt sufficient statistics (fixed-rank bootstrap); F-A is also checked by exact resampling.
"""
import glob, json, os, sys
import numpy as np
from scipy.stats import rankdata, spearmanr
from rashomon_circuits.graphs import Summary, dec_key, T_FEAT, T_LOGIT
from rashomon_circuits.faithfulness import predict_singles, node_stability, TIERS
from rashomon_circuits.stability import Graph

G = "rashomon_circuits/results/rc_out/graphs"
SEEDS = [f"gauss_s{i}" for i in range(7)]
NB = 2000
OUT = "rashomon_circuits/results/rc_out/results/faith_analysis.json"


def edge_hash(keys_src, keys_dst):
    with np.errstate(over="ignore"):
        return (keys_src.astype(np.uint64) * np.uint64(0x9E3779B97F4A7C15)) ^ keys_dst.astype(np.uint64)


_cache = {}


def graph_side(pid):
    """Per prompt (cached): BF16 predictions for every pruned feature, node and edge stability."""
    if pid in _cache:
        return _cache[pid]
    s = Summary(f"{G}/base/{pid}.npz")
    gi = s.meta["default_grid"]
    stab = node_stability(G, pid, gi, SEEDS)
    fk = s.feature_keys(gi)
    keys, total, direct = predict_singles(s, gi, fk)
    t, *_ = dec_key(keys)
    li = int(np.flatnonzero(t == T_LOGIT)[0])
    row = {int(k): i for i, k in enumerate(keys)}
    col = {int(k): j for j, k in enumerate(fk)}
    infl = dict(zip(s.keys[: s.n_feat].tolist(), s.infl[: s.n_feat].tolist()))
    # edges: feature->feature of the pruned graph, with #seeds keeping each
    d, sr, w, _ = s.edges_at(gi)
    td, *_ = dec_key(d)
    ts, *_ = dec_key(sr)
    ff = (td == T_FEAT) & (ts == T_FEAT)
    d, sr = d[ff], sr[ff]
    ids = edge_hash(sr, d)
    estab = sum(np.isin(ids, Graph(f"{G}/{sd}/{pid}.npz").edges()[0]) for sd in SEEDS).astype(int)
    out = dict(gi=gi, stab=stab, total=total, li=li, row=row, col=col, infl=infl, e_dst=d, e_src=sr, e_stab=estab)
    _cache[pid] = out
    return out


def load_variant(files):
    """Rows for F-A (features) and F-B (edges) for one variant."""
    A, B, C = [], [], []
    for p, f in enumerate(files):
        pid = os.path.basename(f)[:-4]
        g = graph_side(pid)
        z = np.load(f)
        singles = z["singles"]
        tk = {int(k): i for i, k in enumerate(z["target_keys"])}
        meas = (z["dy"] - z["dmean"]).astype(np.float64)          # graph logit node: target minus mean logit
        jj = np.array([g["col"][int(k)] for k in singles])
        pred = g["total"][g["li"], jj]
        st = np.array([g["stab"][int(k)] for k in singles])
        inf = np.array([g["infl"][int(k)] for k in singles])
        A.append(np.c_[np.full(len(singles), p), pred, meas, st, inf, z["dlogp"]])
        # edges whose source was ablated
        si = {int(k): i for i, k in enumerate(singles)}
        m = np.isin(g["e_src"], singles)
        es, ed, est = g["e_src"][m], g["e_dst"][m], g["e_stab"][m]
        r = np.array([si[int(k)] for k in es])
        epred = g["total"][[g["row"][int(k)] for k in ed], [g["col"][int(k)] for k in es]]
        emeas = z["dpre"][r, [tk[int(k)] for k in ed]].astype(np.float64)
        B.append(np.c_[np.full(len(es), p), epred, emeas, est])
        C.append(json.loads(str(z["groups"])))
    return np.concatenate(A), np.concatenate(B), C, [os.path.basename(f)[:-4] for f in files]


def suff(P, x, y, n_p):
    """Per-prompt sums for Pearson: n, sx, sy, sxx, syy, sxy."""
    S = np.zeros((n_p, 6))
    for k, v in enumerate((np.ones_like(x), x, y, x * x, y * y, x * y)):
        S[:, k] = np.bincount(P, v, minlength=n_p)
    return S


def corr_from(S):
    n, sx, sy, sxx, syy, sxy = S.T if S.ndim == 2 else S
    cov = sxy - sx * sy / n
    return cov / np.sqrt((sxx - sx ** 2 / n) * (syy - sy ** 2 / n))


def tier_contrast(P, pred, meas, stab, hi_mask, lo_mask, n_p, rng):
    """rho_hi - rho_lo pooled, with a fixed-rank prompt bootstrap CI."""
    res = {}
    Ss = {}
    for name, m in (("hi", hi_mask), ("lo", lo_mask)):
        x, y = rankdata(pred[m]), rankdata(meas[m])
        Ss[name] = suff(P[m].astype(int), x, y, n_p)
        res[f"rho_{name}"] = float(corr_from(Ss[name].sum(0)))
        res[f"n_{name}"] = int(m.sum())
    res["diff"] = res["rho_hi"] - res["rho_lo"]
    W = rng.multinomial(n_p, np.full(n_p, 1 / n_p), size=NB).astype(float)     # prompt resample counts
    d = corr_from(W @ Ss["hi"]) - corr_from(W @ Ss["lo"])
    res["ci"] = [float(np.nanpercentile(d, 2.5)), float(np.nanpercentile(d, 97.5))]
    return res


def per_prompt(P, pred, meas, hi, lo, n_p, min_n=8):
    g = []
    for p in range(n_p):
        a, b = hi & (P == p), lo & (P == p)
        if a.sum() >= min_n and b.sum() >= min_n:
            g.append(spearmanr(pred[a], meas[a])[0] - spearmanr(pred[b], meas[b])[0])
    g = np.array(g)
    g = g[np.isfinite(g)]
    return dict(median=float(np.median(g)), share_hi_ahead=float((g > 0).mean()), n_prompts=len(g))


def secondary_by_tier(P, pred, meas, stab, n_p):
    out = {}
    for name, (lo, hi) in TIERS.items():
        m = (stab >= lo) & (stab <= hi)
        x, y, pp = pred[m], meas[m], P[m]
        big = np.zeros(m.sum(), bool)
        for p in range(n_p):
            q = pp == p
            if q.any():
                big[q] = np.abs(x[q]) > np.median(np.abs(pred[P == p]))
        slope = float(np.sum(x * y) / np.sum(x * x)) if np.any(x) else np.nan
        out[name] = dict(n=int(m.sum()), rho=float(spearmanr(x, y)[0]),
                         sign_agree_big=float(np.mean(np.sign(x[big]) == np.sign(y[big]))) if big.any() else None,
                         n_big=int(big.sum()), slope_meas_on_pred=slope,
                         median_abs_pred=float(np.median(np.abs(x))), median_abs_meas=float(np.median(np.abs(y))))
    return out


def influence_matched(P, pred, meas, stab, inf, n_p, q=5):
    """rho_stable - rho_unstable within per-prompt influence quintiles."""
    qq = np.zeros(len(P), int)
    for p in range(n_p):
        m = P == p
        r = rankdata(inf[m]) / m.sum()
        qq[m] = np.minimum((r * q).astype(int), q - 1)
    hi, lo = stab == 7, stab <= 2
    rows = []
    for k in range(q):
        a, b = hi & (qq == k), lo & (qq == k)
        if a.sum() >= 30 and b.sum() >= 30:
            rows.append(dict(quintile=k, n_stable=int(a.sum()), n_unstable=int(b.sum()),
                             rho_stable=float(spearmanr(pred[a], meas[a])[0]),
                             rho_unstable=float(spearmanr(pred[b], meas[b])[0])))
    return rows


def analyse(files, rng, exact_check=False):
    A, B, groups, pids = load_variant(files)
    n_p = len(files)
    P, pred, meas, stab, inf = A[:, 0].astype(int), A[:, 1], A[:, 2], A[:, 3].astype(int), A[:, 4]
    r = {"n_prompts": n_p}
    r["FA"] = tier_contrast(P, pred, meas, stab, stab == 7, stab <= 2, n_p, rng)
    r["FA"]["per_prompt"] = per_prompt(P, pred, meas, stab == 7, stab <= 2, n_p)
    r["FA"]["rho_all"] = float(spearmanr(pred, meas)[0])
    if exact_check:
        hi, lo = stab == 7, stab <= 2
        idx = [np.flatnonzero(P == p) for p in range(n_p)]
        d = []
        for _ in range(300):
            ii = np.concatenate([idx[p] for p in rng.integers(0, n_p, n_p)])
            h, l = ii[hi[ii]], ii[lo[ii]]
            d.append(spearmanr(pred[h], meas[h])[0] - spearmanr(pred[l], meas[l])[0])
        r["FA"]["ci_exact_300"] = [float(np.percentile(d, 2.5)), float(np.percentile(d, 97.5))]
    r["FA_tiers"] = secondary_by_tier(P, pred, meas, stab, n_p)
    r["FA_influence_matched"] = influence_matched(P, pred, meas, stab, inf, n_p)
    r["FA_logp_rho_all"] = float(spearmanr(pred, A[:, 5])[0])
    PB, bp, bm, bs = B[:, 0].astype(int), B[:, 1], B[:, 2], B[:, 3].astype(int)
    r["FB"] = tier_contrast(PB, bp, bm, bs, bs == 7, bs <= 2, n_p, rng)
    r["FB"]["per_prompt"] = per_prompt(PB, bp, bm, bs == 7, bs <= 2, n_p)
    r["FB"]["rho_all"] = float(spearmanr(bp, bm)[0])
    r["FB_tiers"] = secondary_by_tier(PB, bp, bm, bs, n_p)
    # F-C: measured / predicted per group, predicted = sum of single predictions (logit node)
    fc = {}
    spec = json.load(open("rashomon_circuits/faith_spec.json"))
    for name in ("stable10", "mid10", "unstable10", "top10"):
        ratios, meas_g, pred_g = [], [], []
        for pid, gr in zip(pids, groups):
            g = graph_side(pid)
            pr = sum(g["total"][g["li"], g["col"][int(k)]] for k in spec[pid]["groups"][name])
            me = gr[name]["dy"] - gr[name]["dmean"]
            meas_g.append(me); pred_g.append(pr)
            if abs(pr) > 1e-6:
                ratios.append(me / pr)
        meas_g, pred_g = np.array(meas_g), np.array(pred_g)
        fc[name] = dict(median_ratio=float(np.median(ratios)), sign_agree=float(np.mean(np.sign(meas_g) == np.sign(pred_g))),
                        rho=float(spearmanr(pred_g, meas_g)[0]), median_abs_meas=float(np.median(np.abs(meas_g))),
                        median_abs_pred=float(np.median(np.abs(pred_g))))
    r["FC"] = fc
    return r


def main(dirs):
    runs = {}
    for d in dirs:
        for sub in ("faith", "faithfrz"):
            for v in sorted(glob.glob(f"{d}/{sub}/*")):
                runs[(sub, os.path.basename(v))] = sorted(glob.glob(f"{v}/*.npz"))
    out = {}
    for (sub, v), files in sorted(runs.items(), key=lambda kv: (kv[0][0] != "faith", kv[0][1] != "base", kv[0][1])):
        rng = np.random.default_rng(0)
        name = v if sub == "faith" else f"{v}_frozen_attn"
        print(f"== {name}: {len(files)} prompts", flush=True)
        out[name] = analyse(files, rng, exact_check=(name == "base"))
        if sub == "faithfrz":          # same prompts, attention not frozen, for comparison
            pids = {os.path.basename(f) for f in files}
            ref = [f for f in runs[("faith", v)] if os.path.basename(f) in pids]
            out[f"{v}_same{len(ref)}_unfrozen"] = analyse(ref, np.random.default_rng(0))
        r = out[name]
        print(f"  F-A rho stable {r['FA']['rho_hi']:.3f} (n={r['FA']['n_hi']}) unstable {r['FA']['rho_lo']:.3f} "
              f"(n={r['FA']['n_lo']}) diff {r['FA']['diff']:+.3f} CI {np.round(r['FA']['ci'], 3)}; all {r['FA']['rho_all']:.3f}")
        print(f"  F-B rho stable {r['FB']['rho_hi']:.3f} (n={r['FB']['n_hi']}) unstable {r['FB']['rho_lo']:.3f} "
              f"(n={r['FB']['n_lo']}) diff {r['FB']['diff']:+.3f} CI {np.round(r['FB']['ci'], 3)}; all {r['FB']['rho_all']:.3f}", flush=True)
    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    json.dump(out, open(OUT, "w"), indent=1)
    print("wrote", OUT)


if __name__ == "__main__":
    main(sys.argv[1:])
