"""Compact JSON of the traced graphs for the interactive explorer (site/index.html).

    PYTHONPATH=. python scripts/export_site_data.py rashomon_circuits/results/rc_out site/data.json

Per prompt: the union of each model's top-K features (by influence on the answer) plus token and logit
nodes, and the strongest edges among them. BF16 nodes and edges carry a stability count: how many of the
7 matched-noise graphs (gauss_s0..6) keep them in their pruned graph. Every node/edge also says whether
the BF16 pruned graph has it, plus a bitmask k over MODELS of which pruned graphs have it.
"""
import json
import os
import sys

import numpy as np
import pandas as pd

from rashomon_circuits.graphs import T_FEAT, T_LOGIT, T_TOK, Summary, dec_key

MODELS = ["base", "int8_rtn", "nf4", "gptq4", "int4_rtn", "gauss_s0"]
SEEDS = [f"gauss_s{i}" for i in range(7)]
K_NODES, K_EDGES = 50, 250
K_SUPER, K_SUPER_EDGES, MAX_BOX = 30, 30, 8
BANDS = np.array([0, 6, 13, 20])          # layer bands for supernodes: 0-5, 6-12, 13-19, 20-25


def edge_set(s, gi):
    d, src, _, _ = s.edges_at(gi)
    return set(zip(d.tolist(), src.tolist()))


def supernodes(S, gi, seed_nodes, m_nodes, acts, target):
    """Auto-grouped supernodes: the union of every model's top-K_SUPER features, grouped by (token, layer band).

    Per box: its token, band and members [layer, feat, stability, model bits, influence per model, activation per
    model]. Box edges: summed pruned-graph edge weights between boxes, per model, plus token -> box and box -> answer.
    """
    infl, members = {}, set()
    for v in MODELS:
        k, x = S[v].nodes_at(gi)
        t = dec_key(k)[0]
        m = t == T_FEAT
        infl[v] = dict(zip(k[m].tolist(), x[m].tolist()))
        members |= set(k[m][np.argsort(-x[m], kind="stable")[:K_SUPER]].tolist())
    cell = {}
    for k in members:
        _, l, p, _ = (int(x) for x in dec_key(np.int64(k)))
        cell.setdefault((p, int(np.searchsorted(BANDS, l, side="right") - 1)), []).append((l, k))
    groups = {}   # a crowded (token, band) cell is split by layer into side-by-side boxes of at most MAX_BOX
    for (p, b), lk in cell.items():
        lk.sort()
        n = -(-len(lk) // MAX_BOX)
        for c in range(n):
            groups[(p, b, c)] = [k for _, k in lk[c * len(lk) // n:(c + 1) * len(lk) // n]]
    order = sorted(groups)
    mk = np.array(sorted(members), dtype=np.int64)
    mb = np.array([order.index(next(g for g in order if k in groups[g])) for k in mk])
    boxes = []
    for (p, b, c) in order:
        ks = sorted(groups[(p, b, c)], key=lambda k: -infl["base"].get(k, 0))
        mem = []
        for k in ks:
            _, l, _, f = (int(x) for x in dec_key(np.int64(k)))
            mem.append([l, f, sum(k in st for st in seed_nodes) if k in m_nodes[0] else -1,
                        sum(1 << i for i, st in enumerate(m_nodes) if k in st),
                        [round(infl[v].get(k, 0.0), 4) for v in MODELS], [round(acts[v].get(k, 0.0), 2) for v in MODELS]])
        boxes.append(dict(p=p, b=b, c=c, m=mem))

    def ids(keys, src):
        t, _, p, f = dec_key(keys)
        i = np.clip(np.searchsorted(mk, keys), 0, len(mk) - 1)
        r = np.where(mk[i] == keys, mb[i], -1)
        if src:
            r = np.where(t == T_TOK, 1000 + p, r)          # token embedding at position p
        else:
            r = np.where((t == T_LOGIT) & (f == target), 2000, r)   # the answer logit
        return r
    E = {}
    for j, v in enumerate(MODELS):
        d, src, w, _ = S[v].edges_at(gi)
        a, c = ids(src, True), ids(d, False)
        ok = (a >= 0) & (c >= 0) & (a != c)
        for (x, y), ww in pd.Series(w[ok]).groupby([a[ok], c[ok]]).sum().items():
            E.setdefault((int(x), int(y)), [0.0] * len(MODELS))[j] = round(float(ww), 3)
    # every box -> answer edge, plus the strongest others (answer-logit weights are on a smaller scale)
    ans = [e for e in E if e[1] == 2000]
    top = ans + sorted((e for e in E if e[1] != 2000), key=lambda e: -max(abs(x) for x in E[e]))[:K_SUPER_EDGES]
    return boxes, [[a, c, E[(a, c)]] for a, c in top]


def layers(acts_full, n_layers):
    """Per model and layer: number of active features, total activation, the 3 strongest (pos, feat, act), and
    how many of BF16's 10 strongest features in that layer the model also has among its 10 strongest."""
    out, top10 = {}, {}
    for v in MODELS:
        k, a = acts_full[v]
        _, l, p, f = dec_key(k)
        rows, t10 = [], []
        for L in range(n_layers):
            i = np.where(l == L)[0]
            o = i[np.argsort(-a[i], kind="stable")]
            rows.append([int(len(i)), round(float(a[i].sum()), 1), [[int(p[j]), int(f[j]), round(float(a[j]), 2)] for j in o[:3]]])
            t10.append({(int(p[j]), int(f[j])) for j in o[:10]})
        out[v], top10[v] = rows, t10
    for v in MODELS:
        for L, r in enumerate(out[v]):
            r.append(len(top10[v][L] & top10["base"][L]))
    return out


def main(out, dst):
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained("google/gemma-2-2b")
    G = os.path.join(out, "graphs")
    sel = json.load(open(os.path.join(out, "selection.json")))
    prompts = {p["id"]: p for p in map(json.loads, open(os.path.join(out, "prompts.jsonl")))}
    beh = {r["id"]: r for r in json.load(open(os.path.join(out, "behavior", "base.json")))["rows"]}
    D = pd.read_csv(os.path.join(out, "results", "distances.csv"))
    D = D[(D.set == "main") & (D.grid == 3)]
    dE = {(r.pid, r.variant): r.d_E for r in D.itertuples()}
    site = []
    for pid in sel["main"]:
        S = {v: Summary(f"{G}/{v}/{pid}.npz") for v in MODELS}
        b = S["base"]
        gi = b.meta["default_grid"]
        base_nodes = set(b.feature_keys(gi).tolist())
        base_edges = edge_set(b, gi)
        seed_nodes = [set(Summary(f"{G}/{s}/{pid}.npz").feature_keys(gi).tolist()) for s in SEEDS]
        seed_edges = [edge_set(Summary(f"{G}/{s}/{pid}.npz"), gi) for s in SEEDS]
        idx, nodes, per_model = {}, [], {}
        # bit i set = MODELS[i]'s pruned graph has it (lets any panel show kept / lost / new vs any other)
        m_nodes = [set(S[v].feature_keys(gi).tolist()) for v in MODELS]
        m_edges = [edge_set(S[v], gi) for v in MODELS]

        def node(k):
            if k not in idx:
                t, l, p, f = (int(x) for x in dec_key(np.int64(k)))
                idx[k] = len(nodes)
                nodes.append(dict(t=t, l=l, p=p, f=f, s=sum(k in st for st in seed_nodes) if k in base_nodes else -1,
                                  k=sum(1 << i for i, st in enumerate(m_nodes) if k in st)))
            return idx[k]

        for v in MODELS:
            s = S[v]
            keys, infl = s.nodes_at(gi)
            t = dec_key(keys)[0]
            m = t == T_FEAT
            o = np.argsort(-infl[m], kind="stable")[:K_NODES]
            top = keys[m][o]
            shown = set(top.tolist()) | set(keys[(t == T_TOK) | (t == T_LOGIT)].tolist())
            d, src, w, sc = s.edges_at(gi)
            keep = np.array([(a in shown and c in shown) for a, c in zip(d.tolist(), src.tolist())], bool)
            d, src, w, sc = d[keep], src[keep], w[keep], sc[keep]
            o2 = np.argsort(-np.abs(sc), kind="stable")[:K_EDGES]
            vn = [[node(k), round(float(x), 4), int(k in base_nodes)] for k, x in zip(top.tolist(), infl[m][o].tolist())]
            for k in shown - set(top.tolist()):
                node(k)
            ve = []
            for a, c, x in zip(d[o2].tolist(), src[o2].tolist(), w[o2].tolist()):
                e = (a, c)
                stab = sum(e in st for st in seed_edges) if e in base_edges else -1
                ve.append([node(c), node(a), round(float(x), 4), int(e in base_edges), stab,
                           sum(1 << i for i, st in enumerate(m_edges) if e in st)])
            per_model[v] = dict(nodes=vn, edges=ve, p=round(s.meta["target_prob"], 3),
                                err=round(s.meta["error_mass"], 3),
                                dE=None if v == "base" else round(float(dE.get((pid, v), np.nan)), 3),
                                n_edges=s.meta["n_edges_default"], n_feat=int(len(s.feature_keys(gi))))
        # every feature of any model's pruned graph, for the background cloud: [layer, pos, feat, stability, k]
        allk = sorted(set().union(*m_nodes))
        cloud = []
        for k in allk:
            t, l, p, f = (int(x) for x in dec_key(np.int64(k)))
            cloud.append([l, p, f, sum(k in st for st in seed_nodes) if k in base_nodes else -1,
                          sum(1 << i for i, st in enumerate(m_nodes) if k in st)])
        acts_full = {}
        for v in MODELS:
            z = np.load(f"{G}/{v}/{pid}.acts.npz")
            acts_full[v] = (z["keys"], z["vals"].astype(np.float32))
        acts = {v: dict(zip(*(x.tolist() for x in acts_full[v]))) for v in MODELS}
        boxes, sedges = supernodes(S, gi, seed_nodes, m_nodes, acts, b.meta["target"])
        pr = prompts[pid]
        site.append(dict(id=pid, task=pr["task"], prompt=pr["prompt"], answer=beh[pid]["top1_str"],
                         tokens=[tok.decode([i]) for i in b.meta["input_tokens"]], n_layers=b.meta["n_layers"],
                         nodes=nodes, models=per_model, cloud=cloud,
                         boxes=boxes, sedges=sedges, layers=layers(acts_full, b.meta["n_layers"])))
        print(pid, len(nodes), "nodes", len(boxes), "boxes", flush=True)
    os.makedirs(os.path.dirname(dst) or ".", exist_ok=True)
    json.dump(site, open(dst, "w"), separators=(",", ":"), ensure_ascii=False)
    print(f"wrote {dst}: {os.path.getsize(dst) / 2**20:.1f} MiB")


if __name__ == "__main__":
    main(*sys.argv[1:3])
