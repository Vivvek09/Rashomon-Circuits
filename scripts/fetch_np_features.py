"""Neuronpedia labels and dataset examples for the explorer's feature cards (site/features.json).

    PYTHONPATH=. python scripts/fetch_np_features.py rashomon_circuits/results/rc_out site/features.json

Features: the 30 most influential of each model's graph on each main prompt, plus the 3 strongest-firing
features per layer from site/data.json (about 1,450 in all). Resumable: features
already in the output are skipped. Per feature: Neuronpedia's first explanation, the tokens it promotes most,
and its top 3 activating snippets as 16-token windows around the max, values scaled 0-9.
"""
import json
import os
import sys
import time
import urllib.request

import numpy as np

from rashomon_circuits.graphs import T_FEAT, Summary, dec_key

MODELS = ["base", "int8_rtn", "nf4", "gptq4", "int4_rtn", "gauss_s0"]
URL = "https://www.neuronpedia.org/api/feature/gemma-2-2b/{l}-gemmascope-transcoder-16k/{f}"
K, WIN, N_EX = 30, 16, 3


def wanted(out):
    G = os.path.join(out, "graphs")
    sel = json.load(open(os.path.join(out, "selection.json")))["main"]
    feats = set()
    for pid in sel:
        for v in MODELS:
            s = Summary(f"{G}/{v}/{pid}.npz")
            k, x = s.nodes_at(s.meta["default_grid"])
            t, l, _, f = dec_key(k)
            m = t == T_FEAT
            o = np.argsort(-x[m], kind="stable")[:K]
            feats |= {(int(a), int(b)) for a, b in zip(l[m][o], f[m][o])}
    # plus the 3 strongest-firing features per layer of every model, as exported for the layer chart
    site = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "site", "data.json")
    if os.path.exists(site):
        for p in json.load(open(site)):
            for rows in p["layers"].values():
                feats |= {(L, int(f)) for L, r in enumerate(rows) for _, f, _ in r[2]}
    return sorted(feats)


def compact(d):
    tok = lambda t: t.replace("▁", " ").replace("\n", "⏎")
    ex = []
    for a in d.get("activations", [])[:N_EX]:
        mx = a.get("maxValue") or max(a["values"]) or 1
        i = int(np.argmax(a["values"]))
        lo = max(0, i - WIN + 4)
        toks, vals = a["tokens"][lo:lo + WIN], a["values"][lo:lo + WIN]
        ex.append([[tok(t) for t in toks], [int(round(9 * max(v, 0) / mx)) for v in vals]])
    exps = d.get("explanations") or []
    return dict(label=(exps[0]["description"].strip() if exps else ""), top=[tok(t) for t in (d.get("pos_str") or [])[:5]], ex=ex)


def save(have, dst):
    json.dump(have, open(dst + ".tmp", "w"), separators=(",", ":"), ensure_ascii=False)
    os.replace(dst + ".tmp", dst)   # never leave a half-written file for a publish to pick up


def main(out, dst):
    have = json.load(open(dst)) if os.path.exists(dst) else {}
    todo = [lf for lf in wanted(out) if f"{lf[0]}/{lf[1]}" not in have]
    print(f"{len(have)} cached, {len(todo)} to fetch", flush=True)
    for n, (l, f) in enumerate(todo):
        req = urllib.request.Request(URL.format(l=l, f=f), headers={"User-Agent": "research-explorer/0.1"})
        for attempt in range(4):
            try:
                with urllib.request.urlopen(req, timeout=30) as r:
                    have[f"{l}/{f}"] = compact(json.load(r))
                break
            except Exception as e:  # 429 or a timeout: back off and retry
                print(f"{l}/{f}: {e}; retry {attempt + 1}", flush=True)
                time.sleep(5 * (attempt + 1))
        if n % 25 == 0 or n == len(todo) - 1:
            save(have, dst)
            print(f"{n + 1}/{len(todo)}", flush=True)
        time.sleep(0.4)
    save(have, dst)
    print(f"wrote {dst}: {len(have)} features, {os.path.getsize(dst) / 2**20:.2f} MiB")


if __name__ == "__main__":
    main(*sys.argv[1:3])
