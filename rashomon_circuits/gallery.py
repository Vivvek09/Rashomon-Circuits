"""Paper-style attribution-graph gallery: one figure per prompt comparing BF16 with each variant, plus a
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
