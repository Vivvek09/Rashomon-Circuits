"""Run from repo root: PYTHONPATH=. python scripts/<this file>.
Per-prompt AUROC gain (frozen OOF predictions) and leave-one-task-out for S1 edges."""
import numpy as np, glob, os, json
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score, average_precision_score
from rashomon_circuits.stability import build_rows, available, prompt_ids, subsample, margin_vs_stability_oof, TARGETS
G = "rashomon_circuits/results/rc_out/graphs"
seeds = sorted(os.path.basename(d) for d in glob.glob(f"{G}/gauss_s*"))
rng = np.random.default_rng(0)
out = {}
for tgt in TARGETS:
    pids = available(G, tgt, available(G, "base", prompt_ids(G)))
    pids = [p for p in pids if all(os.path.exists(f"{G}/{s}/{p}.npz") for s in seeds)]
    P, M, S, Y, _ = build_rows(G, pids, "base", seeds, tgt, "edge")
    P, M, S, Y = subsample(rng, 400_000, P, M, S, Y, None)[:4]
    p0, p1 = margin_vs_stability_oof(M, S, Y, P, len(seeds))
    g = []
    for p in np.unique(P):
        ii = P == p
        if 0 < Y[ii].mean() < 1:
            g.append(roc_auc_score(Y[ii], p1[ii]) - roc_auc_score(Y[ii], p0[ii]))
    g = np.array(g)
    pr0, pr1 = average_precision_score(Y, p0), average_precision_score(Y, p1)
    # leave-one-task-out
    task = np.array([p.split("-")[0] for p in P])
    X0 = np.c_[M, M**2, M**3]; X1 = np.c_[X0, np.eye(len(seeds) + 1)[S][:, 1:]]
    loto = {}
    for t in np.unique(task):
        tr, te = task != t, task == t
        a0 = roc_auc_score(Y[te], LogisticRegression(max_iter=1000).fit(X0[tr], Y[tr]).predict_proba(X0[te])[:, 1])
        a1 = roc_auc_score(Y[te], LogisticRegression(max_iter=1000).fit(X1[tr], Y[tr]).predict_proba(X1[te])[:, 1])
        loto[t] = round(a1 - a0, 3)
    out[tgt] = dict(per_prompt_gain_median=float(np.median(g)), per_prompt_gain_mean=float(g.mean()),
                    prompts_positive=int((g > 0).sum()), n_prompts=len(g),
                    prauc_margin=pr0, prauc_stab=pr1, base_rate=float(Y.mean()), loto_gain=loto)
    print(tgt, json.dumps(out[tgt]), flush=True)
json.dump(out, open("rashomon_circuits/results/rc_out/results/cv_extras_edges.json", "w"), indent=1)
