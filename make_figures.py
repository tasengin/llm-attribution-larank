"""Generate all data-driven figures reported in the paper.

Usage:
  python3 make_figures.py                # compute stats and generate all figures into figures/
  python3 make_figures.py --only f3      # generate a single figure (f2..f8)
  python3 make_figures.py --outdir out   # write to a custom directory
"""
import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from scipy import stats as _st

import figstyle as S
import paper_stats as P


def fig2_budget(outdir=None):
    sweep, base = P.load_diag_cv(dev_seed=0)
    assert sweep is not None and not sweep.empty, "Missing results_validation/dev_seed0_5fold*.csv"
    xlabel = "Macro-F1 (dev seed 0, 5-fold train CV)"
    gp, gp5 = P.load_multiclass("gp"), P.load_multiclass("gp5")

    fig, (axA, axB) = S.new_fig(ncols=2, height=2.45, gridspec_kw={"width_ratios": [1.15, 1]})

    # (a) 6-point train-only 5-fold CV sweep on dev seed 0
    sw = sweep.sort_values("f1_macro").reset_index(drop=True)
    y = np.arange(len(sw))
    is_tuned = (sw.epochs == 20) & (sw.C == 1.0) & np.isclose(sw.tau, 1e-3)
    cols = [S.SLOT1 if t else S.INK2 for t in is_tuned]
    axA.hlines(y, 0, sw.f1_macro, color=cols, linewidth=1.0, alpha=0.55, zorder=2)
    if "f1_sd" in sw.columns:
        for i, r in enumerate(sw.itertuples()):
            axA.errorbar(
                [r.f1_macro], [i], xerr=[r.f1_sd], fmt="none",
                ecolor=cols[i], elinewidth=0.9, capsize=1.8, zorder=3,
            )
    axA.scatter(sw.f1_macro, y, s=26, c=cols, marker="o", zorder=4, edgecolor=S.SURFACE, linewidth=0.6)
    ref = float(base[base.model == "linear_svm"].f1_macro.iloc[0])
    axA.axvline(ref, color=S.INK, linewidth=0.9, linestyle=(0, (3, 2)), zorder=4)
    axA.text(ref + 0.006, -0.72, f"batch linear SVM {ref:.3f}", fontsize=6.3, color=S.INK, va="center", ha="left")
    axA.set_yticks(y)
    axA.set_yticklabels(
        [f"{int(r.epochs)} ep, $C$={r.C:g}, " + r"$\tau$=" + f"$10^{{{int(np.log10(r.tau))}}}$" for r in sw.itertuples()],
        fontsize=6.3,
    )
    for i, r in enumerate(sw.itertuples()):
        pad = (r.f1_sd if (hasattr(r, "f1_sd") and np.isfinite(r.f1_sd)) else 0.0) + 0.017
        axA.text(r.f1_macro + pad, i, f"{r.fit_s:.0f}\u2009s", fontsize=5.9, color=S.INK2, va="center", ha="left")
    axA.set_xlim(0, max(sw.f1_macro.max(), ref) + 0.13)
    axA.set_ylim(-1.3, len(sw) - 0.4)
    axA.set_xlabel(xlabel)
    S.despine(axA, grid_axis="x")
    S.panel_label(axA, "a")

    # (b) 35-run paired 5 -> 20 epoch comparison (evaluation seeds 1..5)
    a = gp[gp.model == "larank"].set_index(P.RUN_KEY)["f1_macro"]
    b = gp5[gp5.model == "larank"].set_index(P.RUN_KEY)["f1_macro"]
    idx = a.index.intersection(b.index)
    for k in idx:
        up = a.loc[k] > b.loc[k]
        axB.plot([0, 1], [b.loc[k], a.loc[k]], color=S.SLOT1 if up else S.SLOT2,
                 linewidth=0.55, alpha=0.42, zorder=2, solid_capstyle="round")
    axB.scatter(np.zeros(len(idx)), b.loc[idx], s=13, c=S.INK2, marker="s", zorder=3, edgecolor=S.SURFACE, linewidth=0.4)
    axB.scatter(np.ones(len(idx)), a.loc[idx], s=13, c=S.SLOT1, marker="o", zorder=3, edgecolor=S.SURFACE, linewidth=0.4)
    for xp, vals, col in ((0, b.loc[idx], S.INK2), (1, a.loc[idx], S.SLOT1)):
        axB.plot([xp - 0.14, xp + 0.14], [vals.mean()] * 2, color=col, linewidth=1.8, zorder=4)
    d = a.loc[idx] - b.loc[idx]
    pv = _st.wilcoxon(a.loc[idx], b.loc[idx]).pvalue
    axB.set_xticks([0, 1])
    axB.set_xticklabels(["5 epochs\n(default)", "20 epochs\n(tuned)"], fontsize=7)
    axB.set_xlim(-0.42, 1.42)
    axB.set_ylabel("Macro-F1")
    axB.set_title(f"$\\Delta$=+{d.mean():.3f}, {int((d > 0).sum())}/{len(idx)} runs, $p$={pv:.1e}", fontsize=6.6, pad=4)
    S.despine(axB, grid_axis="y")
    S.panel_label(axB, "b")

    fig.tight_layout(w_pad=1.6)
    return S.save(fig, "budget", outdir=outdir)


def fig3_confusion(outdir=None):
    gp, ft = P.load_multiclass("gp"), P.load_multiclass("ft")
    pct_gp, _ = P.agg_confusion(gp)
    pct_ft, _ = P.agg_confusion(ft)
    labels = [P.CLASS_LABEL[c] for c in P.CLASSES]

    fig, axes = S.new_fig(ncols=2, height=3.05)
    cmap = S.blue_cmap()
    for ax, pct, ttl, letter in (
        (axes[0], pct_gp, "General-purpose embeddings", "a"),
        (axes[1], pct_ft, "Task-specific fine-tuned", "b"),
    ):
        ax.imshow(pct, cmap=cmap, vmin=0, vmax=100, aspect="equal")
        for i in range(7):
            for j in range(7):
                v = pct[i, j]
                ax.text(
                    j, i, f"{v:.0f}" if v >= 0.5 else "\u00b7",
                    ha="center", va="center", fontsize=5.9,
                    color=S.cell_ink(v, 100), fontweight="bold" if i == j else "normal",
                )
        ax.set_xticks(range(7))
        ax.set_yticks(range(7))
        ax.set_xticklabels(labels, rotation=45, ha="right", fontsize=6.2)
        ax.set_yticklabels(labels, fontsize=6.2)
        ax.set_title(ttl, fontsize=7.2, pad=4)
        ax.set_xlabel("Predicted", fontsize=7)
        for s in ax.spines.values():
            s.set_visible(False)
        ax.tick_params(length=0)
        ax.grid(False)
        S.panel_label(ax, letter)
    axes[0].set_ylabel("True", fontsize=7)

    fig.subplots_adjust(bottom=0.30, top=0.90, wspace=0.30)
    cb = fig.colorbar(
        plt.cm.ScalarMappable(cmap=cmap, norm=plt.Normalize(0, 100)),
        ax=axes.tolist(), orientation="horizontal", fraction=0.045, pad=0.30, aspect=42,
    )
    cb.set_label("Row-normalised %  (rows sum to 100)", fontsize=6.6)
    cb.ax.tick_params(labelsize=6.2, length=2)
    cb.outline.set_visible(False)
    return S.save(fig, "confusion", outdir=outdir)


def fig4_perclass(outdir=None):
    gp, ft = P.load_multiclass("gp"), P.load_multiclass("ft")
    a = P.per_class_f1(gp).set_index("cls")["mean"]
    b = P.per_class_f1(ft).set_index("cls")["mean"]
    order = b.sort_values().index.tolist()
    y = np.arange(len(order))

    fig, ax = S.new_fig(height=2.45, width=S.TEXTWIDTH_IN)
    for i, c in enumerate(order):
        ax.plot([a[c], b[c]], [i, i], color=S.INK2, linewidth=1.0, alpha=0.55, zorder=2)
        ax.annotate(
            "", xy=(b[c], i), xytext=(a[c], i), zorder=3,
            arrowprops=dict(arrowstyle="-|>", color=S.INK2, lw=0.0, mutation_scale=7, alpha=0.75),
        )
    ax.scatter(a[order], y, s=34, facecolor=S.SURFACE, edgecolor=S.INK2, linewidth=1.1, zorder=4, label="General-purpose")
    ax.scatter(b[order], y, s=34, color=S.SLOT1, zorder=5, label="Fine-tuned")
    for i, c in enumerate(order):
        ax.text(max(a[c], b[c]) + 0.022, i, f"+{b[c] - a[c]:.2f}", fontsize=6.2, va="center", color=S.INK)
    ax.set_yticks(y)
    ax.set_yticklabels([P.CLASS_LABEL[c] for c in order], fontsize=7)
    ax.set_xlim(0.18, 1.02)
    ax.set_xlabel("Per-class F1 (LaRank, mean over 35 runs)")
    ax.legend(loc="lower right", fontsize=6.8, ncol=2, columnspacing=1.0)
    S.despine(ax, grid_axis="x")
    fig.tight_layout()
    return S.save(fig, "perclass", outdir=outdir)


def fig5_pertopic(outdir=None):
    ft = P.load_multiclass("ft")
    s = ft[(ft.model == "larank") & (ft.split == "leave_topic_out")]
    others = ft[(ft.model.isin(["linear_svm", "logistic", "knn"])) & (ft.split == "leave_topic_out")]
    g = s.groupby("holdout")["f1_macro"]
    topics = g.mean().sort_values().index.tolist()
    short = {t: (t if len(t) <= 26 else t[:24] + "\u2026") for t in topics}
    x = np.arange(len(topics))
    mean = g.mean()[topics].to_numpy()
    lo = g.min()[topics].to_numpy()
    hi = g.max()[topics].to_numpy()
    orng = others.groupby("holdout")["f1_macro"]

    fig, ax = S.new_fig(height=2.55)
    pooled = s.f1_macro.mean()
    naive = 1.96 * s.f1_macro.std(ddof=1) / np.sqrt(len(s))
    clust, k = P.ci_clustered(s)
    ax.axhspan(pooled - clust, pooled + clust, color=S.SLOT1, alpha=0.10, zorder=1,
               label=f"clustered 95% CI ($t_{{{k - 1}}}$, $\\pm${clust:.3f})")
    ax.axhspan(pooled - naive, pooled + naive, color=S.SLOT1, alpha=0.26, zorder=2,
               label=f"naive 95% CI ($n$=30, $\\pm${naive:.3f})")
    ax.axhline(pooled, color=S.SLOT1, linewidth=1.0, zorder=3)
    ax.vlines(x, [orng.min()[t] for t in topics], [orng.max()[t] for t in topics],
              color=S.INK2, linewidth=3.2, alpha=0.30, zorder=3)
    ax.vlines(x, lo, hi, color=S.SLOT1, linewidth=1.0, zorder=4)
    ax.scatter(x, mean, s=30, color=S.SLOT1, marker="o", zorder=5, edgecolor=S.SURFACE, linewidth=0.6)
    icc, _, _ = P.icc1(s)
    ax.text(0.015, 0.955, f"ICC = {icc:.2f}", transform=ax.transAxes, fontsize=7, va="top", ha="left", color=S.INK)
    ax.set_xticks(x)
    ax.set_xticklabels([short[t] for t in topics], rotation=18, ha="right", fontsize=6.1)
    ax.set_ylabel("Macro-F1 (LaRank)")
    ax.set_xlim(-0.6, len(topics) - 0.4)
    ax.legend(loc="lower right", fontsize=6.2)
    S.despine(ax, grid_axis="y")
    fig.tight_layout()
    return S.save(fig, "pertopic", outdir=outdir)


def fig6_pairwise(outdir=None):
    pw = P.load_pairwise()
    fig, axes = S.new_fig(ncols=3, height=2.35, gridspec_kw={"width_ratios": [1, 1, 1.25]})

    def seeded(pmap, model):
        return pw[(pw.pmap == pmap) & (pw.model == model)].sort_values("seed").auc.to_numpy()

    la, sv = seeded("tppk", "larank"), seeded("tppk", "linear_svc")
    axA = axes[0]
    for i in range(len(la)):
        axA.plot([0, 1], [la[i], sv[i]], color=S.INK2, linewidth=0.6, alpha=0.45, zorder=2)
    axA.scatter(np.zeros(len(la)), la, s=20, color=S.SLOT1, marker="o", zorder=4, edgecolor=S.SURFACE, linewidth=0.5)
    axA.scatter(np.ones(len(sv)), sv, s=20, color=S.SLOT2, marker="s", zorder=4, edgecolor=S.SURFACE, linewidth=0.5)
    for xp, v, c in ((0, la, S.SLOT1), (1, sv, S.SLOT2)):
        axA.plot([xp - 0.16, xp + 0.16], [v.mean()] * 2, color=c, linewidth=1.8, zorder=5)
        axA.vlines(xp + (0.26 if xp else -0.26), v.mean() - v.std(ddof=1), v.mean() + v.std(ddof=1),
                   color=c, linewidth=1.6, zorder=5)
    vr = P.var_ratio_test(la, sv)
    axA.set_xticks([0, 1])
    axA.set_xticklabels(["LaRank", "Linear SVM"], fontsize=6.8)
    axA.set_xlim(-0.55, 1.55)
    axA.set_ylabel("AUC")
    axA.set_title(f"(a) TPPK  SD {vr['sd_a']:.3f} vs {vr['sd_b']:.3f} ({vr['sd_ratio']:.2f}$\\times$, $p$={vr['p']:.1e})",
                  fontsize=6.4, pad=5, loc="left")
    S.despine(axA)

    lam, svm_ = seeded("mlpk", "larank"), seeded("mlpk", "linear_svc")
    axB = axes[1]
    se = P.auc_null_se(1488, 1512)
    axB.axhspan(0.5 - 1.96 * se, 0.5 + 1.96 * se, color=S.INK2, alpha=0.16, zorder=1,
                label="theoretical null\n$\\pm1.96\\,$SE")
    axB.axhline(0.5, color=S.INK, linewidth=0.8, linestyle=(0, (3, 2)), zorder=2)
    rng = np.random.default_rng(0)
    for xp, v, c, mk in ((0, lam, S.SLOT1, "o"), (1, svm_, S.SLOT2, "s")):
        axB.scatter(xp + rng.uniform(-0.13, 0.13, len(v)), v, s=18, color=c, marker=mk,
                    zorder=4, edgecolor=S.SURFACE, linewidth=0.5)
        axB.plot([xp - 0.22, xp + 0.22], [v.mean()] * 2, color=c, linewidth=1.8, zorder=5)
    axB.set_xticks([0, 1])
    axB.set_xticklabels(["LaRank", "Linear SVM"], fontsize=6.8)
    axB.set_xlim(-0.55, 1.55)
    axB.set_ylabel("AUC")
    axB.set_title("(b) MLPK  both solvers at chance", fontsize=6.4, pad=5, loc="left")
    axB.legend(loc="lower center", fontsize=5.6, bbox_to_anchor=(0.5, -0.02))
    S.despine(axB)

    axC = axes[2]
    gp, gp5, ft = (P.load_multiclass(k) for k in ("gp", "gp5", "ft"))
    setts = []
    for tag, df in (("GP, 5 ep", gp5), ("GP, 20 ep", gp), ("Fine-tuned", ft)):
        s = df[df.split == "random"]
        setts.append((
            tag,
            P.var_ratio_test(
                s[s.model == "larank"].sort_values("seed").f1_macro.to_numpy(),
                s[s.model == "linear_svm"].sort_values("seed").f1_macro.to_numpy(),
            ),
        ))
    setts.append(("TPPK pairwise", vr))
    yy = np.arange(len(setts))
    for i, (tag, v) in enumerate(setts):
        c = S.SLOT1 if v["sd_ratio"] > 1 else S.SLOT2
        axC.plot(v["sd_ratio_ci"], [i, i], color=c, linewidth=1.3, zorder=3, solid_capstyle="round")
        axC.scatter([v["sd_ratio"]], [i], s=28, color=c, marker="o", zorder=4, edgecolor=S.SURFACE, linewidth=0.6)
    axC.axvline(1.0, color=S.INK, linewidth=0.9, linestyle=(0, (3, 2)), zorder=2)
    axC.set_xscale("log")
    axC.set_yticks(yy)
    axC.set_yticklabels([t for t, _ in setts], fontsize=6.5)
    axC.set_xlabel("SD ratio  (SVM / LaRank)", fontsize=6.6)
    axC.set_ylim(-0.65, len(setts) - 0.35)
    axC.set_title("(c) Stability across settings", fontsize=6.4, pad=5, loc="left")
    axC.text(0.97, 0.06, "$>$1: LaRank steadier", fontsize=5.9, ha="right", color=S.INK2, transform=axC.transAxes)
    S.despine(axC, grid_axis="x")

    fig.tight_layout(w_pad=1.9)
    return S.save(fig, "pairwise", outdir=outdir)


def fig7_sparsity_conv(outdir=None):
    fig, (axA, axB) = S.new_fig(ncols=2, height=2.3)

    regimes = [("GP, 5 ep", "gp5"), ("GP, 20 ep", "gp"), ("Fine-tuned", "ft")]
    width, xs = 0.36, np.arange(len(regimes))
    for off, split, col, lbl in (
        (-width / 2, "random", S.SLOT1, "In-domain"),
        (width / 2, "leave_topic_out", S.SLOT2, "Cross-topic"),
    ):
        vals = []
        for _, key in regimes:
            d = P.load_multiclass(key)
            d = d[(d.model == "larank") & (d.split == split)]
            vals.append(float((d.nsv / d.n_train).mean()))
        axA.bar(xs + off, vals, width, color=col, label=lbl, zorder=3, edgecolor=S.SURFACE, linewidth=0.8)
        for xv, v in zip(xs + off, vals):
            axA.text(xv, v + 0.09, f"{v:.2f}", ha="center", fontsize=6.1, color=S.INK)
    axA.axhline(1.0, color=S.INK, linewidth=0.8, linestyle=(0, (3, 2)), zorder=4)
    axA.text(2.42, 1.10, "1 entry / doc", fontsize=5.9, ha="right", color=S.INK2)
    axA.set_xticks(xs)
    axA.set_xticklabels([t for t, _ in regimes], fontsize=6.8)
    axA.set_ylabel("Support entries per training doc")
    axA.set_ylim(0, 4.45)
    axA.legend(fontsize=6.4, loc="upper right")
    S.despine(axA)
    S.panel_label(axA, "a")

    traj = P.load_trajectories()
    if traj.empty:
        axB.text(0.5, 0.5, "no trajectory data", ha="center", va="center",
                 transform=axB.transAxes, fontsize=7, color=S.INK2)
    else:
        ceiling = 2 * 8000
        for pmap, col, lbl in (("tppk", S.SLOT1, "TPPK"), ("mlpk", S.SLOT2, "MLPK")):
            t = traj[traj.pmap == pmap]
            if t.empty:
                continue
            for _, grp in t.groupby("seed"):
                axB.plot(grp.epoch, 100 * grp.nsv / ceiling, color=col, linewidth=0.45, alpha=0.30, zorder=2)
            med = t.groupby("epoch").nsv.median()
            axB.plot(med.index, 100 * med / ceiling, color=col, linewidth=1.7, zorder=4, label=lbl)
            axB.text(med.index.max() + 0.15, 100 * med.iloc[-1] / ceiling,
                     f"{100 * med.iloc[-1] / ceiling:.0f}%", fontsize=6.3, color=col, va="center")
        axB.set_xlabel("Epoch")
        axB.set_ylabel("Working set (% of $2n$ ceiling)")
        axB.set_xlim(0.5, 16.9)
        axB.legend(fontsize=6.4, loc="center left", bbox_to_anchor=(0.02, 0.42))
    S.despine(axB)

    fig.tight_layout(w_pad=1.7)
    return S.save(fig, "sparsity_conv", outdir=outdir)


def fig8_active(outdir=None):
    fig, (axA, axB) = S.new_fig(ncols=2, height=2.3)
    d = P.load_active()
    a = d[d.curve == "active"]
    m = a.pivot_table(index="n_labels", columns="strategy", values="f1_macro", aggfunc="mean")
    e = a.pivot_table(index="n_labels", columns="strategy", values="f1_macro", aggfunc=P.ci_t)

    series = (
        ("larank_active", S.SLOT1, "o", "-", "LaRank, margin acq."),
        ("larank_random", S.SLOT1, "o", (0, (3, 2)), "LaRank, random"),
        ("svm_active", S.SLOT2, "s", "-", "Batch SVM, margin acq."),
        ("svm_random", S.SLOT2, "s", (0, (3, 2)), "Batch SVM, random"),
    )
    for col, c, mk, ls, lbl in series:
        if col not in m:
            continue
        axA.errorbar(
            m.index, m[col], yerr=e[col], color=c, marker=mk, linestyle=ls,
            markersize=3.2, linewidth=1.15, capsize=1.8, elinewidth=0.6, label=lbl, zorder=3,
        )
    axA.set_xscale("log")
    axA.set_xlabel("Labels acquired")
    axA.set_ylabel("Macro-F1")
    axA.legend(fontsize=5.9, loc="lower right")
    S.despine(axA)
    S.panel_label(axA, "a")

    for act, rnd, c, mk, lbl in (
        ("larank_active", "larank_random", S.SLOT1, "o", "LaRank"),
        ("svm_active", "svm_random", S.SLOT2, "s", "Batch SVM"),
    ):
        if act not in m or rnd not in m:
            continue
        axB.plot(m.index, (m[act] - m[rnd]) * 100, color=c, marker=mk, markersize=3.2,
                 linewidth=1.15, label=lbl, zorder=3)
    axB.axhline(0, color=S.INK2, linewidth=0.7, zorder=2)
    axB.set_xscale("log")
    axB.set_xlabel("Labels acquired")
    axB.set_ylabel("Macro-F1 gain over random (pts)")
    axB.legend(fontsize=6.2, loc="upper right")
    S.despine(axB)
    S.panel_label(axB, "b")
    return S.save(fig, "active", outdir=outdir)


FIGURES = {
    "f2": fig2_budget,
    "f3": fig3_confusion,
    "f4": fig4_perclass,
    "f5": fig5_pertopic,
    "f6": fig6_pairwise,
    "f7": fig7_sparsity_conv,
    "f8": fig8_active,
}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--only", default=None, choices=sorted(FIGURES.keys()))
    ap.add_argument("--outdir", default=None, help="Output directory (default: figures/)")
    args = ap.parse_args()
    outdir = Path(args.outdir) if args.outdir else S.FIGDIR
    S.use_paper_style()
    P.stats_dump(outpath=outdir / "numbers.json")
    todo = {args.only: FIGURES[args.only]} if args.only else FIGURES
    for name, fn in todo.items():
        print(f"{name}:")
        fn(outdir=outdir)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
