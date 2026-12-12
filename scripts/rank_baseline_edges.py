"""Run from repo root: PYTHONPATH=. python scripts/<this file>.
Does a within-prompt rank baseline absorb the stability gain? Prompt-grouped 5-fold OOF AUROC, S1 edges."""
import numpy as np, glob, os, json
from scipy.stats import rankdata
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from rashomon_circuits.stability import build_rows, available, prompt_ids, subsample, TARGETS
G = "rashomon_circuits/results/rc_out/graphs"
seeds = sorted(os.path.basename(d) for d in glob.glob(f"{G}/gauss_s*"))
rng = np.random.default_rng(0)
out = {}
for tgt in TARGETS:
    pids = available(G, tgt, available(G, "base", prompt_ids(G)))
    pids = [p for p in pids if all(os.path.exists(f"{G}/{s}/{p}.npz") for s in seeds)]
    P, M, S, Y, _ = build_rows(G, pids, "base", seeds, tgt, "edge")
    # within-prompt rank percentile of strength (computed before subsampling, on the full graph)
    R = np.empty(len(M))
    for p in np.unique(P):
        ii = P == p
        R[ii] = rankdata(M[ii]) / ii.sum()
    idx = np.arange(len(Y)); idx = subsample(rng, 400_000, idx)[0]
    P, M, S, Y, R = P[idx], M[idx], S[idx], Y[idx], R[idx]
    D = np.eye(len(seeds) + 1)[S][:, 1:]
    lo = lambda x: np.log(np.clip(x, 1e-4, 1))
    bases = {"cubic margin (paper)": np.c_[M, M**2, M**3],
             "+ rank pct (cubic) + log rank": np.c_[M, M**2, M**3, R, R**2, R**3, lo(R), lo(1 - R + 1e-4)],
             "+ rank + margin x rank": np.c_[M, M**2, M**3, R, R**2, R**3, lo(R), M * R]}
    up = np.unique(P); fold_of = dict(zip(np.random.default_rng(100).permutation(up), np.arange(len(up)) % 5))
    F = np.array([fold_of[p] for p in P])
    res = {}
    for name, X0 in bases.items():
        X0 = (X0 - X0.mean(0)) / (X0.std(0) + 1e-9)
        X1 = np.c_[X0, D]
        p0, p1 = np.zeros(len(Y)), np.zeros(len(Y))
        for f in range(5):
            tr, te = F != f, F == f
            p0[te] = LogisticRegression(max_iter=2000).fit(X0[tr], Y[tr]).predict_proba(X0[te])[:, 1]
            p1[te] = LogisticRegression(max_iter=2000).fit(X1[tr], Y[tr]).predict_proba(X1[te])[:, 1]
        a0, a1 = roc_auc_score(Y, p0), roc_auc_score(Y, p1)
        res[name] = dict(auc_base=round(a0, 4), auc_with_stab=round(a1, 4), gain=round(a1 - a0, 4))
    out[tgt] = res
    print(tgt, json.dumps(res), flush=True)
json.dump(out, open("rashomon_circuits/results/rc_out/results/rank_baseline_edges.json", "w"), indent=1)
