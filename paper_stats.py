"""Single source of truth for every summary statistic reported in the paper.

Evaluation seeds strictly exclude the dedicated development seed (seed 0):
  - Multiclass, active learning, streaming, stylometry: EVAL_SEEDS_5 = {1, 2, 3, 4, 5}
  - Pairwise verification & preprocessing control:      EVAL_SEEDS_10 = {1, ..., 10}
  - Budget/hyperparameter validation:                   dev seed 0, train-only 5-fold CV

Running `python3 paper_stats.py` recomputes all reported quantities from the
raw CSV result files and writes `figures/numbers.json`.
"""
import glob
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

HERE = Path(__file__).resolve().parent
CLASSES = ["human", "llama", "mistral", "gpt", "claude", "palm", "falcon"]
CLASS_LABEL = {
    "human": "Human", "llama": "Llama", "mistral": "Mistral", "gpt": "GPT",
    "claude": "Claude", "palm": "PaLM", "falcon": "Falcon",
}
RUN_KEY = ["split", "holdout", "seed"]

EVAL_SEEDS_5 = {1, 2, 3, 4, 5}
EVAL_SEEDS_10 = {1, 2, 3, 4, 5, 6, 7, 8, 9, 10}

DIRS = {
    "gp": "results_full",                        # general-purpose frozen embeddings, 20 epochs
    "gp5": "results_full_5epoch_undertrained",   # general-purpose frozen embeddings, default 5 epochs
    "gp_v2": "results_full_v2",                  # general-purpose with svm_cs + rbf_svm
    "ft": "results_finetuned",                   # task-specific fine-tuned embeddings
    "ft_v2": "results_finetuned_v2",             # fine-tuned with svm_cs + rbf_svm
}


# --------------------------------------------------------------------------- #
# Loaders                                                                     #
# --------------------------------------------------------------------------- #
def load_multiclass(which, seeds=EVAL_SEEDS_5):
    """Load one multiclass sweep restricted to `seeds` (default: 1..5, excluding dev seed 0)."""
    d = DIRS.get(which, which)
    frames = [pd.read_csv(p) for p in sorted(glob.glob(str(HERE / d / "*" / "results.csv")))]
    if not frames:
        raise FileNotFoundError(f"no results under {HERE / d}")
    df = pd.concat(frames, ignore_index=True)
    for c in ("nsv", "n_epochs"):
        df[c] = pd.to_numeric(df[c], errors="coerce")
    if seeds is not None:
        df = df[df["seed"].isin(seeds)].copy()
        present = set(df["seed"].unique())
        assert 0 not in present, f"dev seed 0 leaked into {which}!"
        assert present == set(seeds), f"{which}: expected seeds {sorted(seeds)}, got {sorted(present)}"
    df["regime"] = which
    return df


def load_pairwise(seeds=EVAL_SEEDS_10):
    frames = [
        pd.read_csv(p)
        for p in sorted(glob.glob(str(HERE / "results_pairwise" / "*_seed*.csv")))
    ]
    df = pd.concat(frames, ignore_index=True).drop_duplicates(subset=["pmap", "seed", "model"])
    for c in ("nsv", "fit_time_s"):
        df[c] = pd.to_numeric(df[c], errors="coerce")
    if seeds is not None:
        df = df[df["seed"].isin(seeds)].copy()
        present = set(df["seed"].unique())
        assert 0 not in present, "dev seed 0 leaked into pairwise!"
        assert present == set(seeds), f"pairwise: expected seeds {sorted(seeds)}, got {sorted(present)}"
    return df


def load_control(seeds=EVAL_SEEDS_10):
    frames = [pd.read_csv(p) for p in sorted(glob.glob(str(HERE / "results_control" / "tppk_seed*.csv")))]
    df = pd.concat(frames, ignore_index=True).drop_duplicates(subset=["pmap", "seed", "condition"])
    if seeds is not None:
        df = df[df["seed"].isin(seeds)].copy()
        present = set(df["seed"].unique())
        assert 0 not in present, "dev seed 0 leaked into control!"
        assert present == set(seeds), f"control: expected seeds {sorted(seeds)}, got {sorted(present)}"
    return df


def load_active(seeds=EVAL_SEEDS_5):
    frames = [pd.read_csv(p) for p in sorted(glob.glob(str(HERE / "results_active" / "ft_seed*.csv")))]
    df = pd.concat(frames, ignore_index=True)
    if seeds is not None:
        df = df[df["seed"].isin(seeds)].copy()
        present = set(df["seed"].unique())
        assert 0 not in present, "dev seed 0 leaked into active!"
        assert present == set(seeds), f"active: expected seeds {sorted(seeds)}, got {sorted(present)}"
    return df


def load_streaming(seeds=EVAL_SEEDS_5):
    frames = [pd.read_csv(p) for p in sorted(glob.glob(str(HERE / "results_streaming" / "seed*.csv")))]
    df = pd.concat(frames, ignore_index=True)
    if seeds is not None:
        df = df[df["seed"].isin(seeds)].copy()
        present = set(df["seed"].unique())
        assert 0 not in present, "dev seed 0 leaked into streaming!"
        assert present == set(seeds), f"streaming: expected seeds {sorted(seeds)}, got {sorted(present)}"
    return df


def load_stylometry(seeds=EVAL_SEEDS_5):
    frames = [pd.read_csv(p) for p in sorted(glob.glob(str(HERE / "results_stylometry" / "results*.csv")))]
    df = pd.concat(frames, ignore_index=True).drop_duplicates(
        subset=["split", "holdout", "seed", "model"], keep="last"
    )
    if seeds is not None:
        df = df[df["seed"].isin(seeds)].copy()
        present = set(df["seed"].unique())
        assert 0 not in present, "dev seed 0 leaked into stylometry!"
        assert present == set(seeds), f"stylometry: expected seeds {sorted(seeds)}, got {sorted(present)}"
    return df


def load_diag_cv(dev_seed=0):
    """Train-only 5-fold stratified CV on the dedicated development seed."""
    paths = sorted(glob.glob(str(HERE / "results_validation" / f"dev_seed{dev_seed}_5fold*.csv")))
    if not paths:
        return None, None
    raw = pd.concat([pd.read_csv(p) for p in paths], ignore_index=True)
    raw = raw.drop_duplicates(subset=["dev_seed", "fold", "model", "epochs", "C", "tau"])
    lr = raw[raw.model == "larank"].copy()
    bl = raw[raw.model != "larank"].copy()
    sweep = (
        lr.groupby(["epochs", "C", "tau"], as_index=False)
        .agg(
            accuracy=("accuracy", "mean"),
            accuracy_sd=("accuracy", "std"),
            f1_macro=("f1_macro", "mean"),
            f1_sd=("f1_macro", "std"),
            nsv=("nsv", "mean"),
            fit_s=("fit_s", "mean"),
            n_folds=("fold", "nunique"),
        )
    )
    base = (
        bl.groupby("model", as_index=False)
        .agg(
            accuracy=("accuracy", "mean"),
            accuracy_sd=("accuracy", "std"),
            f1_macro=("f1_macro", "mean"),
            f1_sd=("f1_macro", "std"),
            n_folds=("fold", "nunique"),
        )
    )
    return sweep, base


def load_trajectories(seeds=EVAL_SEEDS_10):
    """Per-epoch (nsv, dual) trajectories for the pairwise runs (seeds 1..10)."""
    traj_path = HERE / "results_pairwise" / "trajectories.csv"
    if not traj_path.is_file():
        return pd.DataFrame(columns=["pmap", "seed", "epoch", "nsv", "dual"])
    df = pd.read_csv(traj_path)
    if seeds is not None:
        df = df[df["seed"].isin(seeds)].copy()
        assert 0 not in set(df["seed"].unique()), "dev seed 0 leaked into trajectories!"
    return df.drop_duplicates(subset=["pmap", "seed", "epoch"], keep="last")


def agg_confusion(df, model="larank"):
    """Row-normalized (%) confusion matrix aggregated over all runs."""
    sub = df[df.model == model]
    tot = np.zeros((7, 7), dtype=float)
    for cm in sub.confusion_matrix:
        tot += np.array(json.loads(cm), dtype=float)
    return 100 * tot / tot.sum(axis=1, keepdims=True), tot


def per_class_f1(df, model="larank"):
    sub = df[df.model == model]
    arr = np.array([json.loads(x) for x in sub.f1_per_class], dtype=float)
    return pd.DataFrame({"cls": CLASSES, "mean": arr.mean(0), "sd": arr.std(0, ddof=1)})


# --------------------------------------------------------------------------- #
# Statistics                                                                  #
# --------------------------------------------------------------------------- #
def ci_t(x, alpha=0.05):
    x = np.asarray(x, dtype=float)
    n = len(x)
    if n < 2:
        return 0.0
    return float(stats.t.ppf(1 - alpha / 2, n - 1) * x.std(ddof=1) / np.sqrt(n))


def ci_clustered(df, col="f1_macro", by="holdout", alpha=0.05):
    means = df.groupby(by)[col].mean().to_numpy()
    return float(ci_t(means, alpha)), len(means)


def icc1(df, col="f1_macro", by="holdout"):
    g = df.groupby(by)[col]
    between = g.mean().var(ddof=1)
    within = g.var(ddof=1).mean()
    return float(between / (between + within)), float(between), float(within)


def var_ratio_test(a, b, alpha=0.05):
    a, b = np.asarray(a, float), np.asarray(b, float)
    da, db = len(b) - 1, len(a) - 1
    F = b.var(ddof=1) / a.var(ddof=1)
    p = 2 * min(stats.f.cdf(F, da, db), 1 - stats.f.cdf(F, da, db))
    lo = F / stats.f.ppf(1 - alpha / 2, da, db)
    hi = F / stats.f.ppf(alpha / 2, da, db)
    return {
        "sd_a": float(a.std(ddof=1)), "sd_b": float(b.std(ddof=1)),
        "sd_ratio": float(b.std(ddof=1) / a.std(ddof=1)),
        "F": float(F), "df": [da, db], "p": float(p),
        "sd_ratio_ci": [float(np.sqrt(lo)), float(np.sqrt(hi))],
        "levene_p": float(stats.levene(a, b, center="median").pvalue),
        "bartlett_p": float(stats.bartlett(a, b).pvalue),
    }


def holm(pvals):
    p = np.asarray(pvals, float)
    order = np.argsort(p)
    m = len(p)
    adj = np.empty(m)
    running = 0.0
    for i, idx in enumerate(order):
        running = max(running, (m - i) * p[idx])
        adj[idx] = min(1.0, running)
    return adj


def paired_report(df, model_a, model_b, split, col="f1_macro"):
    a = df[(df.model == model_a) & (df.split == split)].set_index(RUN_KEY)[col]
    b = df[(df.model == model_b) & (df.split == split)].set_index(RUN_KEY)[col]
    idx = a.index.intersection(b.index)
    d = (a.loc[idx] - b.loc[idx]).to_numpy()
    out = {
        "a": model_a, "b": model_b, "split": split, "n": int(len(idx)),
        "mean_diff": float(d.mean()), "wins": int((d > 0).sum()),
        "losses": int((d < 0).sum()),
        "d_z": float(d.mean() / d.std(ddof=1)) if d.std(ddof=1) > 0 else float("nan"),
    }
    if len(idx) > 1 and np.any(d != 0):
        w = stats.wilcoxon(a.loc[idx], b.loc[idx])
        out["wilcoxon_p"] = float(w.pvalue)
        nz = d[d != 0]
        r = stats.rankdata(np.abs(nz))
        out["rank_biserial"] = float((r[nz > 0].sum() - r[nz < 0].sum()) / r.sum())
    else:
        out["wilcoxon_p"] = float("nan")
        out["rank_biserial"] = float("nan")
    return out


def auc_null_se(n_pos, n_neg):
    return float(np.sqrt((n_pos + n_neg + 1) / (12.0 * n_pos * n_neg)))


# --------------------------------------------------------------------------- #
# Summary generation                                                          #
# --------------------------------------------------------------------------- #
def _summary_block(df, models, splits):
    out = {}
    for split in splits:
        for m in models:
            s = df[(df.model == m) & (df.split == split)]
            if s.empty:
                continue
            rec = {"n": int(len(s))}
            for col in ("accuracy", "f1_macro"):
                rec[col] = {"mean": float(s[col].mean()), "ci_t": ci_t(s[col])}
            if split == "leave_topic_out":
                for col in ("accuracy", "f1_macro"):
                    ci, k = ci_clustered(s, col)
                    rec[col]["ci_clustered"] = ci
                    rec[col]["n_clusters"] = k
            if m == "larank" and s.nsv.notna().any():
                rec["nsv_mean"] = float(s.nsv.mean())
                rec["n_train_mean"] = float(s.n_train.mean())
                rec["nsv_per_train"] = float((s.nsv / s.n_train).mean())
            out[f"{split}/{m}"] = rec
    return out


def stats_dump(outpath=None):
    gp, gp5, gp_v2, ft, ft_v2 = (load_multiclass(k) for k in ("gp", "gp5", "gp_v2", "ft", "ft_v2"))
    pw = load_pairwise()
    ctrl = load_control()
    act = load_active()
    strm = load_streaming()
    stylo = load_stylometry()
    N = {"eval_seeds_5": sorted(EVAL_SEEDS_5), "eval_seeds_10": sorted(EVAL_SEEDS_10)}

    splits = ["random", "leave_topic_out"]
    N["summary_gp"] = _summary_block(gp, ["larank", "linear_svm", "logistic", "knn"], splits)
    N["summary_gp5"] = _summary_block(gp5, ["larank", "linear_svm", "logistic", "knn"], splits)
    N["summary_gp_v2"] = _summary_block(
        gp_v2, ["larank", "svm_cs", "linear_svm", "rbf_svm", "logistic", "knn"], splits
    )
    N["summary_ft"] = _summary_block(
        ft, ["larank", "linear_svm", "logistic", "knn", "finetuned_classifier"], splits
    )
    N["summary_ft_v2"] = _summary_block(
        ft_v2, ["larank", "svm_cs", "linear_svm", "rbf_svm", "logistic", "knn", "finetuned_classifier"], splits
    )

    N["objective_ft_vs_svm_cs_xtopic"] = paired_report(ft_v2, "larank", "svm_cs", "leave_topic_out")
    N["objective_gp_vs_svm_cs_xtopic"] = paired_report(gp_v2, "larank", "svm_cs", "leave_topic_out")

    # 35-run 5ep -> 20ep budget comparison (seeds 1..5)
    a = gp[gp.model == "larank"].set_index(RUN_KEY)["f1_macro"]
    b = gp5[gp5.model == "larank"].set_index(RUN_KEY)["f1_macro"]
    idx = a.index.intersection(b.index)
    d = (a.loc[idx] - b.loc[idx]).to_numpy()
    N["budget_35run"] = {
        "n": int(len(idx)), "mean_gain": float(d.mean()), "wins": int((d > 0).sum()),
        "wilcoxon_p": float(stats.wilcoxon(a.loc[idx], b.loc[idx]).pvalue),
        "d_z": float(d.mean() / d.std(ddof=1)),
        "nsv_per_train_5ep": float((gp5[gp5.model == "larank"].nsv / gp5[gp5.model == "larank"].n_train).mean()),
        "nsv_per_train_20ep": float((gp[gp.model == "larank"].nsv / gp[gp.model == "larank"].n_train).mean()),
    }
    N["budget_5ep_vs_knn"] = paired_report(gp5, "larank", "knn", "leave_topic_out")
    aa = gp5[gp5.model == "larank"].set_index(RUN_KEY)["f1_macro"].sort_index()
    bb = gp5[gp5.model == "knn"].set_index(RUN_KEY)["f1_macro"].sort_index()
    N["budget_5ep_vs_knn_all"] = {
        "mean_diff": float((aa - bb).mean()),
        "wins": int(((aa - bb) > 0).sum()),
        "n": int(len(aa)),
        "p": float(stats.wilcoxon(aa, bb).pvalue),
    }

    # Train-only 5-fold CV on dev seed 0
    cv_sw, cv_bl = load_diag_cv(dev_seed=0)
    if cv_sw is not None:
        N["diag_cv_sweep"] = cv_sw.to_dict("records")
        N["diag_cv_baselines"] = cv_bl.to_dict("records")

    # 12-test paired family + Holm adjustment
    fam = []
    for tag, df in (("gp", gp), ("ft", ft)):
        for split in splits:
            for other in ("linear_svm", "logistic", "knn"):
                r = paired_report(df, "larank", other, split)
                r["repr"] = tag
                fam.append(r)
    for r, adj in zip(fam, holm([x["wilcoxon_p"] for x in fam])):
        r["holm_p"] = float(adj)
    N["paired_family"] = fam

    # Cross-topic clustering (ICC)
    N["clustering"] = {}
    for tag, df in (("gp", gp), ("ft", ft)):
        s = df[(df.model == "larank") & (df.split == "leave_topic_out")]
        i, bw, wi = icc1(s)
        naive = 1.96 * s.f1_macro.std(ddof=1) / np.sqrt(len(s))
        cl, k = ci_clustered(s)
        N["clustering"][tag] = {
            "icc": i, "between_var": bw, "within_var": wi, "n_clusters": k,
            "ci_naive_1p96": float(naive), "ci_clustered_t": cl,
            "widening": float(cl / naive),
            "per_topic": {kk: float(vv) for kk, vv in s.groupby("holdout")["f1_macro"].mean().items()},
        }

    # Per-class F1 & confusion matrices
    N["per_class_f1"] = {
        "gp": per_class_f1(gp).set_index("cls")["mean"].round(4).to_dict(),
        "ft": per_class_f1(ft).set_index("cls")["mean"].round(4).to_dict(),
    }
    for tag, df in (("gp", gp), ("ft", ft)):
        pct, _ = agg_confusion(df)
        N[f"confusion_diag_{tag}"] = {c: float(pct[i, i]) for i, c in enumerate(CLASSES)}
        N[f"confusion_matrix_{tag}"] = pct.round(2).tolist()

    # Pairwise verification (seeds 1..10)
    N["pairwise"] = {}
    for pmap in ("tppk", "mlpk"):
        blk = {}
        for m in ("larank", "linear_svc"):
            s = pw[(pw.pmap == pmap) & (pw.model == m)].sort_values("seed")
            blk[m] = {
                "n": int(len(s)),
                "auc_mean": float(s.auc.mean()), "auc_ci_t": ci_t(s.auc),
                "auc_sd": float(s.auc.std(ddof=1)),
                "auc_min": float(s.auc.min()), "auc_max": float(s.auc.max()),
                "acc_mean": float(s.accuracy.mean()), "acc_ci_t": ci_t(s.accuracy),
                "f1_mean": float(s.f1_macro.mean()), "f1_ci_t": ci_t(s.f1_macro),
                "auc_by_seed": s.auc.round(4).tolist(),
            }
            if s.nsv.notna().any():
                blk[m]["nsv_mean"] = float(s.nsv.mean())
                blk[m]["fit_time_s_mean"] = float(s.fit_time_s.mean())
        la = pw[(pw.pmap == pmap) & (pw.model == "larank")].sort_values("seed").auc.to_numpy()
        sv = pw[(pw.pmap == pmap) & (pw.model == "linear_svc")].sort_values("seed").auc.to_numpy()
        blk["var_ratio"] = var_ratio_test(la, sv)
        blk["paired_wilcoxon_p"] = float(stats.wilcoxon(la, sv).pvalue)
        blk["larank_wins"] = int((la > sv).sum())
        blk["svc_runs_below_0.60"] = int((sv < 0.60).sum())
        blk["t_vs_half"] = {
            "larank": float(stats.ttest_1samp(la, 0.5).pvalue),
            "linear_svc": float(stats.ttest_1samp(sv, 0.5).pvalue),
        }
        blk["abs_dev_wilcoxon_p"] = float(
            stats.wilcoxon(np.abs(la - np.median(la)), np.abs(sv - np.median(sv))).pvalue
        )
        N["pairwise"][pmap] = blk
    N["pairwise"]["auc_null_se"] = auc_null_se(1488, 1512)

    # Pairwise preprocessing control (seeds 1..10)
    ctrl_out = {}
    la_tppk = pw[(pw.pmap == "tppk") & (pw.model == "larank")].sort_values("seed").auc.to_numpy()
    for cond in ("raw", "raw_logreg", "std", "std_maxiter"):
        s = ctrl[ctrl.condition == cond].sort_values("seed")
        rec = {
            "n": int(len(s)),
            "auc_mean": float(s.auc.mean()),
            "auc_sd": float(s.auc.std(ddof=1)),
            "converged_count": int(s.converged.sum()),
            "fit_time_s_mean": float(s.fit_time_s.mean()),
        }
        if cond == "raw":
            rec["var_ratio_vs_larank"] = var_ratio_test(la_tppk, s.auc.to_numpy())
        ctrl_out[cond] = rec
    N["control"] = ctrl_out

    # Streaming generator arrivals (seeds 1..5)
    strm_out = {}
    for step, grp in strm.groupby("step"):
        strm_out[str(int(step))] = {
            "n": int(len(grp)),
            "n_classes": int(grp.n_classes.iloc[0]),
            "larank_f1_mean": float(grp.larank_f1.mean()),
            "batch_f1_mean": float(grp.batch_f1.mean()),
            "diff_mean": float((grp.larank_f1 - grp.batch_f1).mean()),
            "larank_cum_s_mean": float(grp.larank_cum_s.mean()),
            "batch_cum_s_mean": float(grp.batch_cum_s.mean()),
        }
    N["streaming"] = strm_out

    # Active learning (seeds 1..5)
    act_a = act[act.curve == "active"]
    piv = act_a.pivot_table(index=["seed", "n_labels"], columns="strategy", values="f1_macro")
    act_out = {"by_budget": {}}
    for nb, grp in act_a.groupby("n_labels"):
        act_out["by_budget"][str(int(nb))] = {
            st: {"mean": float(g.f1_macro.mean()), "ci_t": ci_t(g.f1_macro)}
            for st, g in grp.groupby("strategy")
        }
    max_nb = act_a.n_labels.max()
    for name, a_col, r_col in (("larank", "larank_active", "larank_random"), ("svm", "svm_active", "svm_random")):
        sub = piv[[a_col, r_col]].dropna()
        sub_int = sub[sub.index.get_level_values("n_labels") < max_nb]
        diff = (sub_int[a_col] - sub_int[r_col]).to_numpy()
        act_out[f"{name}_paired_interior"] = {
            "n": int(len(diff)),
            "mean_diff": float(diff.mean()),
            "wins": int((diff > 0).sum()),
            "wilcoxon_p": float(stats.wilcoxon(sub_int[a_col], sub_int[r_col]).pvalue),
        }
    N["active"] = act_out

    # Stylometry / TF-IDF baselines (seeds 1..5)
    st_sum = _summary_block(stylo, ["stylo", "char_tfidf", "word_tfidf", "stylo+char"], splits)
    for m in ("stylo", "char_tfidf", "word_tfidf", "stylo+char"):
        s = stylo[(stylo.model == m) & (stylo.split == "random")]
        st_sum[f"random/{m}"]["fit_time_s_mean"] = float(s.fit_time_s.mean())
    st_paired = {}
    for split in splits:
        la_ft = ft[(ft.model == "larank") & (ft.split == split)].set_index(RUN_KEY)["f1_macro"]
        la_gp = gp[(gp.model == "larank") & (gp.split == split)].set_index(RUN_KEY)["f1_macro"]
        for m in ("word_tfidf", "char_tfidf", "stylo+char", "stylo"):
            sm = stylo[(stylo.model == m) & (stylo.split == split)].set_index(RUN_KEY)["f1_macro"]
            idx_ft = sm.index.intersection(la_ft.index)
            d_ft = (sm.loc[idx_ft] - la_ft.loc[idx_ft]).to_numpy()
            idx_gp = sm.index.intersection(la_gp.index)
            d_gp = (sm.loc[idx_gp] - la_gp.loc[idx_gp]).to_numpy()
            st_paired[f"{split}/{m}_vs_ft_larank"] = {
                "n": int(len(d_ft)), "mean_diff": float(d_ft.mean()),
                "wins_stylo": int((d_ft > 0).sum()), "wins_larank": int((d_ft < 0).sum()),
                "wilcoxon_p": float(stats.wilcoxon(sm.loc[idx_ft], la_ft.loc[idx_ft]).pvalue),
            }
            st_paired[f"{split}/{m}_vs_gp_larank"] = {
                "n": int(len(d_gp)), "mean_diff": float(d_gp.mean()),
                "wilcoxon_p": float(stats.wilcoxon(sm.loc[idx_gp], la_gp.loc[idx_gp]).pvalue),
            }
    N["stylometry"] = {"summary": st_sum, "paired": st_paired}

    # Variance ratios across all four settings
    vr = {}
    for tag, df in (("gp5_indomain", gp5), ("gp_indomain", gp), ("ft_indomain", ft)):
        s = df[df.split == "random"]
        la = s[s.model == "larank"].sort_values("seed").f1_macro.to_numpy()
        sv = s[s.model == "linear_svm"].sort_values("seed").f1_macro.to_numpy()
        vr[tag] = var_ratio_test(la, sv)
    vr["tppk_pairwise"] = N["pairwise"]["tppk"]["var_ratio"]
    N["variance_ratio"] = vr

    # Pairwise convergence trajectories (seeds 1..10)
    traj = load_trajectories()
    if not traj.empty:
        N["trajectories"] = {}
        for pmap in ("tppk", "mlpk"):
            t = traj[traj.pmap == pmap]
            if t.empty:
                continue
            fin = t[t.epoch == t.epoch.max()]
            n_pairs = 8000
            N["trajectories"][pmap] = {
                "n_runs": int(t.seed.nunique()), "n_epochs": int(t.epoch.max()),
                "final_nsv_mean": float(fin.nsv.mean()),
                "ceiling": 2 * n_pairs,
                "pct_of_ceiling": float(100 * fin.nsv.mean() / (2 * n_pairs)),
                "final_dual_mean": float(fin.dual.mean()),
            }

    outpath = Path(outpath) if outpath else HERE / "figures" / "numbers.json"
    outpath.parent.mkdir(parents=True, exist_ok=True)
    outpath.write_text(json.dumps(N, indent=2, sort_keys=True))
    print(f"wrote {outpath}")
    return N


if __name__ == "__main__":
    N = stats_dump()

    def g(*keys):
        cur = N
        for k in keys:
            cur = cur[k]
        return cur

    print(f"\n=== eval seeds: 5-seed={N['eval_seeds_5']}, 10-seed={N['eval_seeds_10']} ===")
    if "diag_cv_sweep" in N:
        print("\n=== train-only 5-fold CV (dev seed 0) ===")
        for r in N["diag_cv_sweep"]:
            print(
                f"  ep={int(r['epochs']):2d} C={r['C']:3.1f} tau={r['tau']:.0e} -> "
                f"F1={r['f1_macro']:.4f}+-{r['f1_sd']:.4f} acc={r['accuracy']:.4f} "
                f"nsv={r['nsv']:.0f} ({r['fit_s']:.1f}s)"
            )
    print("\n=== headline (general-purpose embeddings, seeds 1-5) ===")
    for m in ("larank", "linear_svm", "logistic", "knn"):
        r = g("summary_gp", f"random/{m}")
        rt = g("summary_gp", f"leave_topic_out/{m}")
        print(
            f"  {m:<11} in-dom acc {r['accuracy']['mean']:.3f}+-{r['accuracy']['ci_t']:.3f}  "
            f"F1 {r['f1_macro']['mean']:.3f}+-{r['f1_macro']['ci_t']:.3f} | "
            f"x-topic F1 {rt['f1_macro']['mean']:.3f} (clustered+-{rt['f1_macro']['ci_clustered']:.3f})"
        )
    print("\n=== fine-tuned embeddings (seeds 1-5) ===")
    for m in ("larank", "linear_svm", "logistic", "knn", "finetuned_classifier"):
        r = g("summary_ft", f"random/{m}")
        rt = g("summary_ft", f"leave_topic_out/{m}")
        print(
            f"  {m:<20} in-dom F1 {r['f1_macro']['mean']:.3f}+-{r['f1_macro']['ci_t']:.3f} | "
            f"x-topic F1 {rt['f1_macro']['mean']:.3f} (clustered+-{rt['f1_macro']['ci_clustered']:.3f})"
        )
    print("\n=== 35-run budget evidence ===")
    print(" ", g("budget_35run"))
    print("\n=== TPPK pairwise (seeds 1-10) ===")
    v = g("pairwise", "tppk", "var_ratio")
    print(f"  SD {v['sd_a']:.4f} vs {v['sd_b']:.4f} = {v['sd_ratio']:.2f}x  F={v['F']:.2f} p={v['p']:.2e}")
