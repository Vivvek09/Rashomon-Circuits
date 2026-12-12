"""Figures for the paper that are not in results/figs: dose-response and survival by stability count.

    python paper/make_figures.py [--out rashomon_circuits/results/rc_out]

Writes paper/figs/*.pdf and copies the reused run figures next to them.
"""
import argparse
import json
import os
import shutil

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
FIGS = os.path.join(HERE, "figs")
# validated categorical order (slots 1-4); text stays in neutral inks
BLUE, ORANGE, AQUA, YELLOW = "#257de0", "#f47230", "#00b894", "#f2a600"
INK, INK2, GRID = "#222222", "#666666", "#e6e6e6"

plt.rcParams.update({
    "font.family": "serif", "font.size": 8, "axes.titlesize": 8, "axes.labelsize": 8,
    "xtick.labelsize": 7, "ytick.labelsize": 7, "legend.fontsize": 7,
    "axes.edgecolor": INK2, "axes.labelcolor": INK, "xtick.color": INK2, "ytick.color": INK2,
    "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True, "grid.color": GRID,
    "grid.linewidth": 0.6, "axes.axisbelow": True, "pdf.fonttype": 42,
})


def dose_response(R):
    beh = {json.load(open(os.path.join(R, "behavior", f)))["variant"]: json.load(open(os.path.join(R, "behavior", f)))
           for f in os.listdir(os.path.join(R, "behavior")) if f.endswith(".json")}
    d = pd.read_csv(os.path.join(R, "results", "distances.csv"))
    d = d[(d.set == "main") & (d.grid == 3)]
    groups = [  # (label, variants, colour, marker)
        ("numerical (FP32), INT8", ["fp32", "int8_rtn"], INK2, "o"),
        ("4-bit quantizers", ["nf4", "int4_rtn", "gptq4"], BLUE, "s"),
        ("INT4 on attn or MLP only", ["int4_attn_only", "int4_mlp_only"], AQUA, "D"),
        ("random noise, INT4's norm", ["gauss_s0", "gauss_s1", "gauss_s2", "shuffle_s0"], ORANGE, "^"),
    ]
    names = {"fp32": "FP32", "int8_rtn": "INT8", "nf4": "NF4", "int4_rtn": "INT4", "gptq4": "GPTQ-4",
             "int4_attn_only": "attn only", "int4_mlp_only": "MLP only"}
    fig, ax = plt.subplots(figsize=(3.25, 2.75))
    rows = []
    for label, vs, c, mk in groups:
        for i, v in enumerate(vs):
            x = d[d.variant == v].d_E.values
            e = beh[v]["rel_weight_error"]
            q1, md, q3 = np.percentile(x, [25, 50, 75])
            rows.append((v, e, md, q1, q3, len(x)))
            jitter = (i - (len(vs) - 1) / 2) * 0.0025 if label.startswith("random") else 0.0
            ax.errorbar(e + jitter, md, yerr=[[md - q1], [q3 - md]], fmt=mk, ms=4.5, color=c, mec="white", mew=0.6,
                        elinewidth=1.2, capsize=0, label=label if i == 0 else None, zorder=3)
            if v in names:
                off = {"gptq4": (5, -2), "int4_rtn": (6, -10), "nf4": (-14, 6), "fp32": (5, -6), "int8_rtn": (-4, 7),
                       "int4_attn_only": (-31, -2), "int4_mlp_only": (5, -8)}[v]
                ax.annotate(names[v], (e, md), xytext=off, textcoords="offset points", fontsize=6.5, color=INK)
    ax.axhline(0.470, color=ORANGE, lw=1, ls="--", zorder=2)
    ax.text(0.0, 0.482, "INT4-matched noise reference (95th pct.) 0.47", fontsize=6.5, color=INK, va="bottom", ha="left")
    ax.annotate("random noise", (0.127, 0.42), xytext=(6, 2), textcoords="offset points", fontsize=6.5, color=INK,
                ha="left", va="center")
    ax.axhline(0.775, color=INK2, lw=1, ls=":", zorder=2)
    ax.text(0.172, 0.787, "graph of a different prompt 0.78", fontsize=6.5, color=INK, va="bottom", ha="right")
    ax.set_xlabel("relative weight error  $\\|W_q - W\\|_F / \\|W\\|_F$")
    ax.set_ylabel("edge disagreement $d_E$ vs BF16")
    ax.set_xlim(-0.006, 0.175)
    ax.set_ylim(0, 0.88)
    ax.legend(loc="upper center", bbox_to_anchor=(0.45, -0.2), ncol=2, frameon=False, handletextpad=0.2,
              columnspacing=0.8, fontsize=6.3)
    fig.tight_layout(pad=0.3)
    fig.savefig(os.path.join(FIGS, "dose_response.pdf"))
    plt.close(fig)
    return rows


def cdf(R):
    d = pd.read_csv(os.path.join(R, "results", "distances.csv"))
    pos = d[d.set == "posctrl"].d_E.values
    d = d[(d.set == "main") & (d.grid == 3)]
    noise = d[d.variant.isin(["gauss_s0", "gauss_s1", "gauss_s2", "shuffle_s0"])].d_E.values
    fp32 = d[d.variant == "fp32"].d_E.values
    fig, ax = plt.subplots(figsize=(3.25, 2.3))
    for vals, c, lab in ((fp32, "#bbbbbb", "FP32 compute"),
                         (noise, "#fbd3bf", "random noise, INT4 norm"),
                         (pos, "#e3e3e3", "a different prompt")):
        lo, hi = np.percentile(vals, [5, 95])
        ax.axvspan(lo, hi, color=c, lw=0, zorder=1, label=lab)
    for v, lab, c, q, side in (("int8_rtn", "INT8", INK2, 0.5, 1), ("nf4", "NF4", ORANGE, 0.85, -1),
                               ("gptq4", "GPTQ-4", AQUA, 0.55, -1), ("int4_rtn", "INT4", BLUE, 0.2, 1)):
        x = np.sort(d[d.variant == v].d_E.values)
        ax.step(x, np.arange(1, len(x) + 1) / len(x), where="post", color=c, lw=1.6, zorder=3)
        xq = np.quantile(x, q)
        if v == "gptq4":
            ax.annotate(lab, (xq, q), xytext=(0.2, 0.72), textcoords="data", ha="center", va="center", fontsize=6.5,
                        color=INK, zorder=4, arrowprops=dict(arrowstyle="-", color=INK2, lw=0.6, shrinkA=1, shrinkB=1))
            continue
        ax.annotate(lab, (xq, q), xytext=(4 * side, 0), textcoords="offset points", ha="left" if side > 0 else "right",
                    va="center", fontsize=6.5, color=INK, zorder=4)
    ax.axvline(np.percentile(noise, 95), color=ORANGE, lw=1, ls="--", zorder=2)
    ax.set_xlabel("edge disagreement $d_E$ with the BF16 graph")
    ax.set_ylabel("share of prompts (CDF)")
    ax.set_xlim(0, 0.95)
    ax.legend(loc="center right", frameon=False, fontsize=6.2, handlelength=1.0, borderaxespad=0.1,
              title="5–95% range of $d_E$ for:", title_fontsize=6.2)
    fig.tight_layout(pad=0.3)
    fig.savefig(os.path.join(FIGS, "cdf_floors.pdf"))
    plt.close(fig)
    return dict(noise95=float(np.percentile(noise, 95)), pos_median=float(np.median(pos)), n_noise=len(noise),
                n_pos=len(pos))


def survival(R):
    s1 = json.load(open(os.path.join(R, "results", "s1_certificate.json")))
    series = [("int4_rtn", "INT4", BLUE, "s"), ("nf4", "NF4", ORANGE, "o"), ("gptq4", "GPTQ-4", AQUA, "D"),
              ("gauss_s6 (held-out seed)", "held-out noise seed", YELLOW, "^")]
    fig, axes = plt.subplots(1, 2, figsize=(6.75, 2.45), sharey=True)
    out = {}
    for ax, unit, title in zip(axes, ("edge", "node"), ("edges", "features (nodes)")):
        share_drawn = False
        for key, lab, c, mk in series:
            r = next(r for r in s1 if r["unit"] == unit and r["target"] == key)
            ks = sorted(r["tiers"], key=lambda t: int(t.split("/")[0]))
            n = int(ks[0].split("/")[1])
            x = np.array([int(t.split("/")[0]) for t in ks]) / n
            surv = np.array([r["tiers"][t][0] for t in ks])
            share = np.array([r["tiers"][t][1] for t in ks])
            out[(unit, key)] = (ks, surv, share)
            ax.plot(x, surv, marker=mk, ms=4.5, color=c, lw=1.6, mec="white", mew=0.6, label=lab, zorder=3)
            if not share_drawn and n == 7:
                ax.bar(x, share, width=0.1, color="#cfcfcf", zorder=1, label="share of BF16 " + title.split()[0])
                share_drawn = True
        ax.set_title(f"BF16 {title}", color=INK)
        ax.set_xlabel("stability score: fraction of noisy graphs that keep it")
        ax.set_xlim(-0.07, 1.07)
        ax.set_xticks([0, 0.25, 0.5, 0.75, 1.0])
    axes[0].set_ylabel("survives into quantized graph")
    axes[0].set_ylim(0, 1.04)
    h, lab = axes[0].get_legend_handles_labels()
    lab = lab[:-1] + ["share of all BF16 edges / features (bars)"]
    fig.legend(h, lab, loc="lower center", ncol=5, frameon=False, handletextpad=0.4, columnspacing=1.2)
    fig.tight_layout(pad=0.3, w_pad=1.0, rect=(0, 0.09, 1, 1))
    fig.savefig(os.path.join(FIGS, "survival_by_stability.pdf"))
    plt.close(fig)
    return out


MAG = "#d6127e"


def pipeline():
    """Figure 1a: how the graphs are made and compared."""
    from matplotlib.patches import FancyBboxPatch
    fig, ax = plt.subplots(figsize=(7.0, 1.6))
    ax.set_axis_off(); ax.set_xlim(0, 100); ax.set_ylim(0, 23)

    def box(x, y, w, h, title, sub, fc="white", ec=INK2):
        ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.3,rounding_size=1.2", fc=fc, ec=ec, lw=0.8))
        ax.text(x + w / 2, y + h - 1.4, title, ha="center", va="top", fontsize=7, weight="bold", color=INK)
        ax.text(x + w / 2, y + h - 4.6, sub, ha="center", va="top", fontsize=5.8, color=INK2, linespacing=1.25)

    def arrow(x0, y0, x1, y1):
        ax.annotate("", (x1, y1), (x0, y0), arrowprops=dict(arrowstyle="-|>", lw=0.8, color=INK2,
                                                             shrinkA=0, shrinkB=0, mutation_scale=7))

    box(0.5, 7.5, 13.5, 8, "Gemma-2-2B", "BF16 reference")
    box(18.2, 12.5, 23, 10, "Quantized copies", "INT8, NF4, GPTQ-4, INT4\n$\\Delta$loss < 0.01, same answer", fc="#eef5fd", ec=BLUE)
    box(18.2, 0.5, 23, 10, "Matched-noise copies", "7 Gaussian draws, error\nnorm matched to INT4", fc="#fdf1ea", ec=ORANGE)
    box(46, 5, 20, 13, "circuit-tracer", "frozen Gemma Scope\n16k transcoders,\nsame pruning (0.8, 0.98)")
    box(71, 12.5, 28.5, 10, "Compare graphs", "edge Jaccard $d_E$ to BF16;\nskeleton kept, tail replaced")
    box(71, 0.5, 28.5, 10, "Stability score", "how many of the 7 noise graphs\nkeep an edge $\\to$ 4-bit survival")
    arrow(14.6, 11.5, 17.6, 17); arrow(14.6, 11.5, 17.6, 5.5)
    arrow(41.6, 17, 45.4, 13.5); arrow(41.6, 5.5, 45.4, 9.5)
    arrow(66.6, 13.5, 70.4, 17); arrow(66.6, 9.5, 70.4, 5.5)
    fig.savefig(os.path.join(FIGS, "fig1a_pipeline.pdf"), bbox_inches="tight", pad_inches=0.02)
    plt.close(fig)


def circuit(out, pid="twohop-0031", other="int4_rtn", k_skel=40):
    """Figure 1b: every feature of one prompt's graph on a layer x token map, BF16 vs a 4-bit model.

    BF16 dots are shaded by stability (how many of the 7 matched-noise graphs keep the feature); the 4-bit
    panel marks features kept, lost and new. Dark lines: BF16's strongest edges among features and logits.
    """
    os.environ.setdefault("HF_HUB_OFFLINE", "1")
    from transformers import AutoTokenizer
    from rashomon_circuits.graphs import T_FEAT, T_LOGIT, T_TOK, Summary, dec_key
    G = os.path.join(out, "graphs")
    b, q = Summary(f"{G}/base/{pid}.npz"), Summary(f"{G}/{other}/{pid}.npz")
    gi = b.meta["default_grid"]
    tok_s = AutoTokenizer.from_pretrained("google/gemma-2-2b")
    toks = [tok_s.decode([i]) for i in b.meta["input_tokens"]]
    nl = b.meta["n_layers"]
    fb, fq = set(b.feature_keys(gi).tolist()), set(q.feature_keys(gi).tolist())
    seeds = [set(Summary(f"{G}/gauss_s{i}/{pid}.npz").feature_keys(gi).tolist()) for i in range(7)]

    def xy(k):
        t, l, p, f = (int(v) for v in dec_key(np.int64(k)))
        r = np.random.default_rng(f * 131 + l * 7 + p)  # fixed jitter per feature so both panels match
        if t == T_TOK:
            return p, -1.2
        if t == T_LOGIT:
            return p, nl + 0.4
        return p + r.uniform(-.38, .38), l + r.uniform(-.38, .38)

    def es(s):
        d, src, _, _ = s.edges_at(gi)
        return set(zip(d.tolist(), src.tolist()))
    eb, eq = es(b), es(q)
    d, src, w, sc = b.edges_at(gi)
    t_src = dec_key(src)[0]
    o = np.argsort(-np.abs(sc))
    skel = [(int(d[i]), int(src[i]), float(w[i])) for i in o if t_src[i] != T_TOK][:k_skel]
    wmax = max(abs(x) for *_, x in skel)
    # unstable features vivid (same magenta as lost/new on the right), stable ones quiet
    ramp = matplotlib.colors.LinearSegmentedColormap.from_list("stab", [MAG, "#e8a0c4", "#c9cdd1"])

    fig, axes = plt.subplots(1, 2, figsize=(7.0, 2.7), sharey=True)
    for ax, name in zip(axes, ["BF16", {"int4_rtn": "INT4-RTN", "nf4": "NF4", "gptq4": "GPTQ-4"}.get(other, other)]):
        ax.grid(False)
        for a, c, x in skel:
            (x0, y0), (x1, y1) = xy(c), xy(a)
            ax.plot([x0, x1], [y0, y1], color=INK, lw=0.3 + 1.4 * abs(x) / wmax, alpha=.55, zorder=1,
                    ls="-" if (a, c) in eq or ax is axes[0] else (0, (2, 1.5)))
        ax.set_xticks(range(len(toks)))
        ax.set_xticklabels([t if t.strip() else "␣" for t in toks], rotation=50, ha="right", rotation_mode="anchor", fontsize=6.3)
        ax.set_yticks([0, 5, 10, 15, 20, 25]); ax.set_ylim(-1.8, nl + 2.4); ax.set_xlim(-.6, len(toks) - .4)
        ax.set_title(name, fontsize=8, weight="bold", color=INK, loc="left")
        ax.text(len(toks) - 1, nl + 1.6, f"$\\to$ “{tok_s.decode([b.meta['target']]).strip()}”",
                ha="right", va="center", fontsize=7, color=INK)
    ks = sorted(fb, key=lambda k: -sum(k in s for s in seeds))  # least stable drawn last, on top
    P = np.array([xy(k) for k in ks])
    stab = np.array([sum(k in s for s in seeds) for k in ks])
    axes[0].scatter(P[:, 0], P[:, 1], s=np.where(stab < 7, 8, 5), c=stab, cmap=ramp, vmin=0, vmax=7, lw=0, zorder=2)
    kept, lost, new = sorted(fb & fq), sorted(fb - fq), sorted(fq - fb)
    for ks, kw in [(kept, dict(c="#c9cdd1", lw=0)), (lost, dict(facecolors="none", edgecolors=MAG, lw=.6)),
                   (new, dict(c=MAG, lw=0))]:
        P = np.array([xy(k) for k in ks])
        axes[1].scatter(P[:, 0], P[:, 1], s=7 if ks is not kept else 5, zorder=3 if ks is not kept else 2, **kw)
    axes[0].set_ylabel("layer")
    sm = plt.cm.ScalarMappable(cmap=ramp, norm=plt.Normalize(0, 7))
    cb = fig.colorbar(sm, cax=axes[0].inset_axes([.04, .86, .3, .035]), orientation="horizontal", ticks=range(8))
    cb.ax.set_title("noise copies keeping the feature", fontsize=6.3, color=INK2, loc="left", pad=2)
    cb.ax.tick_params(labelsize=5.5, length=0, pad=1); cb.outline.set_visible(False)
    from matplotlib.lines import Line2D
    axes[1].legend(handles=[Line2D([], [], marker="o", ls="", color="#c9cdd1", ms=3, label=f"kept ({len(kept)})"),
                            Line2D([], [], marker="o", ls="", mfc="none", mec=MAG, ms=3.5, label=f"lost ({len(lost)})"),
                            Line2D([], [], marker="o", ls="", color=MAG, ms=3.5, label=f"new ({len(new)})")],
                   loc="upper left", bbox_to_anchor=(0, .97), frameon=False, fontsize=6.3, handletextpad=.2)
    fig.tight_layout(pad=0.3, w_pad=0.8)
    fig.savefig(os.path.join(FIGS, "fig1b_circuit.pdf"))
    plt.close(fig)
    return dict(features=(len(fb), len(kept), len(lost), len(new)),
                edges=(len(eb), len(eb & eq), len(eb - eq), len(eq - eb)),
                skel_kept=sum((a, c) in eq for a, c, _ in skel), k_skel=len(skel),
                stab_lost=float(np.mean([sum(k in s for s in seeds) for k in lost])),
                stab_kept=float(np.mean([sum(k in s for s in seeds) for k in kept])))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=os.path.join(HERE, "..", "rashomon_circuits", "results", "rc_out"))
    a = ap.parse_args()
    os.makedirs(FIGS, exist_ok=True)
    rows = dose_response(a.out)
    for v, e, md, q1, q3, n in rows:
        print(f"dose  {v:15s} relW={e:.3f} d_E median={md:.3f} IQR=[{q1:.3f},{q3:.3f}] n={n}")
    print("cdf", cdf(a.out))
    surv = survival(a.out)
    for (unit, key), (ks, s, sh) in surv.items():
        print(f"surv  {unit:4s} {key:26s} " + " ".join(f"{k}:{x:.2f}({y:.0%})" for k, x, y in zip(ks, s, sh)))
    pipeline()
    if os.path.isdir(os.path.join(a.out, "graphs")):   # raw graphs (4.4 GB) are not in the release
        print("fig1b", circuit(a.out))
    src = os.path.join(a.out, "results", "figs")
    for f in ["F1_cdf_distance_floors.pdf", "F11_model_vs_lens_decomposition.pdf", "F12_activation_vs_graph.pdf",
              "F4_layer_edge_survival_heatmap.pdf", "F7_multiplicity_vs_nconfigs.pdf", "F8_transfer_matrix.pdf",
              "F3_transfer_vs_distance.pdf", "F13_supernode_twohop.png", "F0_side_by_side_graphs.pdf"]:
        if os.path.exists(os.path.join(src, f)):
            shutil.copy(os.path.join(src, f), os.path.join(FIGS, f))


if __name__ == "__main__":
    main()
