import os
from typing import List, Optional

import matplotlib.pyplot as plt
import pandas as pd

# Horizons you have
HORIZONS = ["6m", "12m", "18m", "24m", "36m"]
SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))


def resolve_path(path: Optional[str], default_subdir: Optional[str] = None) -> str:
    """
    Resolve a path relative to this script so the code works no matter the CWD.
    If path is None, uses SCRIPT_DIR or SCRIPT_DIR/default_subdir.
    """
    if path is None:
        return os.path.join(SCRIPT_DIR, default_subdir) if default_subdir else SCRIPT_DIR
    if os.path.isabs(path):
        return path
    return os.path.join(SCRIPT_DIR, path)


def load_feature_importances(data_dir: str, horizons: List[str]) -> pd.DataFrame:
    dfs = []
    for h in horizons:
        path = os.path.join(data_dir, f"feature_importance_summary_{h}.csv")
        if not os.path.exists(path):
            print(f"[WARN] Missing feature importance file for horizon {h}: {path}")
            continue
        df = pd.read_csv(path)
        df["horizon"] = h
        dfs.append(df)
    if not dfs:
        raise ValueError("No feature importance files found.")
    return pd.concat(dfs, ignore_index=True)


def load_model_performance(data_dir: str, horizons: List[str]) -> pd.DataFrame:
    dfs = []
    for h in horizons:
        path = os.path.join(data_dir, f"model_performance_summary_{h}.csv")
        if not os.path.exists(path):
            print(f"[WARN] Missing model performance file for horizon {h}: {path}")
            continue
        df = pd.read_csv(path)
        df["horizon"] = h
        dfs.append(df)
    if not dfs:
        raise ValueError("No model performance files found.")
    return pd.concat(dfs, ignore_index=True)


def ensure_dir(path: str) -> None:
    os.makedirs(path, exist_ok=True)


# ---------- FEATURE IMPORTANCE VISUALS ----------

def plot_top_features_per_horizon(fi_all: pd.DataFrame, out_dir: str, top_n: int = 20) -> None:
    group_dir = os.path.join(out_dir, "feature_importance", "per_horizon_top_features")
    ensure_dir(group_dir)
    horizons = sorted(fi_all["horizon"].unique(), key=lambda x: int(x.replace("m", "")))
    for h in horizons:
        df_h = fi_all[fi_all["horizon"] == h].sort_values("importance_share", ascending=False).head(top_n)
        plt.figure(figsize=(8, max(4, 0.3 * len(df_h))))
        plt.barh(df_h["feature"], df_h["importance_share"])
        plt.gca().invert_yaxis()
        plt.xlabel("Importance share")
        plt.title(f"Top {top_n} features by importance share - {h}")
        plt.tight_layout()
        fname = os.path.join(group_dir, f"top{top_n}_features_{h}.png")
        plt.savefig(fname, dpi=200)
        plt.close()


def plot_feature_importance_heatmap(fi_all: pd.DataFrame, out_dir: str, top_k: int = 40) -> None:
    group_dir = os.path.join(out_dir, "feature_importance", "cross_horizon_heatmaps")
    ensure_dir(group_dir)
    fi_all = fi_all.copy()
    global_top = (
        fi_all.groupby("feature")["importance_share"]
        .mean()
        .sort_values(ascending=False)
        .head(top_k)
        .index
    )
    df_top = fi_all[fi_all["feature"].isin(global_top)]
    horizons = sorted(df_top["horizon"].unique(), key=lambda x: int(x.replace("m", "")))
    pivot = (
        df_top.pivot_table(
            index="feature",
            columns="horizon",
            values="importance_share",
            aggfunc="mean",
            fill_value=0.0,
        )[horizons]
    )
    plt.figure(figsize=(1.2 * len(horizons) + 3, 0.3 * len(pivot) + 3))
    im = plt.imshow(pivot.values, aspect="auto")
    plt.colorbar(im, label="Importance share")
    plt.yticks(range(len(pivot.index)), pivot.index)
    plt.xticks(range(len(horizons)), horizons)
    plt.title(f"Feature importance across horizons (top {top_k} features)")
    plt.tight_layout()
    fname = os.path.join(group_dir, f"feature_importance_heatmap_top{top_k}.png")
    plt.savefig(fname, dpi=200)
    plt.close()


def plot_feature_trends(fi_all: pd.DataFrame, out_dir: str, top_k: int = 20) -> None:
    group_dir = os.path.join(out_dir, "feature_importance", "feature_trends")
    ensure_dir(group_dir)
    fi_all = fi_all.copy()
    global_top = (
        fi_all.groupby("feature")["importance_share"]
        .mean()
        .sort_values(ascending=False)
        .head(top_k)
        .index
    )
    df_top = fi_all[fi_all["feature"].isin(global_top)]
    horizons = sorted(df_top["horizon"].unique(), key=lambda x: int(x.replace("m", "")))
    horizon_numeric = [int(h.replace("m", "")) for h in horizons]

    plt.figure(figsize=(8, 5))
    for feature, df_f in df_top.groupby("feature"):
        vals = []
        for h in horizons:
            row = df_f[df_f["horizon"] == h]
            if not row.empty:
                vals.append(row["importance_share"].iloc[0])
            else:
                vals.append(0.0)
        plt.plot(horizon_numeric, vals, marker="o", label=feature)
    plt.xlabel("Horizon (months)")
    plt.ylabel("Importance share")
    plt.title(f"Feature importance trends across horizons (top {top_k} features)")
    plt.legend(fontsize=6, ncol=2)
    plt.tight_layout()
    fname = os.path.join(group_dir, f"feature_trends_top{top_k}.png")
    plt.savefig(fname, dpi=200)
    plt.close()


# ---------- MODEL PERFORMANCE VISUALS ----------

def plot_model_performance_per_horizon(mp_all: pd.DataFrame, out_dir: str) -> None:
    group_dir_r2 = os.path.join(out_dir, "model_performance", "per_horizon_r2")
    group_dir_rmse = os.path.join(out_dir, "model_performance", "per_horizon_rmse")
    ensure_dir(group_dir_r2)
    ensure_dir(group_dir_rmse)
    horizons = sorted(mp_all["horizon"].unique(), key=lambda x: int(x.replace("m", "")))
    for h in horizons:
        df_h = mp_all[mp_all["horizon"] == h].sort_values("r2_mean", ascending=False)
        # R^2
        plt.figure(figsize=(8, 4))
        plt.errorbar(df_h["model"], df_h["r2_mean"], yerr=df_h["r2_std"], fmt="o")
        plt.xticks(rotation=45, ha="right")
        plt.ylabel("R^2 (mean +/- std)")
        plt.title(f"Model R^2 by horizon - {h}")
        plt.tight_layout()
        fname = os.path.join(group_dir_r2, f"model_r2_{h}.png")
        plt.savefig(fname, dpi=200)
        plt.close()
        # RMSE
        df_h_rmse = df_h.sort_values("rmse_mean", ascending=True)
        plt.figure(figsize=(8, 4))
        plt.errorbar(df_h_rmse["model"], df_h_rmse["rmse_mean"], yerr=df_h_rmse["rmse_std"], fmt="o")
        plt.xticks(rotation=45, ha="right")
        plt.ylabel("RMSE (mean +/- std)")
        plt.title(f"Model RMSE by horizon - {h}")
        plt.tight_layout()
        fname = os.path.join(group_dir_rmse, f"model_rmse_{h}.png")
        plt.savefig(fname, dpi=200)
        plt.close()


def plot_model_performance_trends(mp_all: pd.DataFrame, out_dir: str) -> None:
    group_dir = os.path.join(out_dir, "model_performance", "cross_horizon_trends")
    ensure_dir(group_dir)
    mp_all = mp_all.copy()
    horizons = sorted(mp_all["horizon"].unique(), key=lambda x: int(x.replace("m", "")))
    horizon_numeric = [int(h.replace("m", "")) for h in horizons]
    models = sorted(mp_all["model"].unique())

    # R^2 trends
    plt.figure(figsize=(8, 5))
    for model in models:
        df_m = mp_all[mp_all["model"] == model]
        vals = []
        for h in horizons:
            row = df_m[df_m["horizon"] == h]
            if not row.empty:
                vals.append(row["r2_mean"].iloc[0])
            else:
                vals.append(float("nan"))
        plt.plot(horizon_numeric, vals, marker="o", label=model)
    plt.xlabel("Horizon (months)")
    plt.ylabel("R^2 mean")
    plt.title("Model R^2 across horizons")
    plt.legend(fontsize=7)
    plt.tight_layout()
    fname = os.path.join(group_dir, "model_r2_trends.png")
    plt.savefig(fname, dpi=200)
    plt.close()

    # RMSE trends
    plt.figure(figsize=(8, 5))
    for model in models:
        df_m = mp_all[mp_all["model"] == model]
        vals = []
        for h in horizons:
            row = df_m[df_m["horizon"] == h]
            if not row.empty:
                vals.append(row["rmse_mean"].iloc[0])
            else:
                vals.append(float("nan"))
        plt.plot(horizon_numeric, vals, marker="o", label=model)
    plt.xlabel("Horizon (months)")
    plt.ylabel("RMSE mean")
    plt.title("Model RMSE across horizons")
    plt.legend(fontsize=7)
    plt.tight_layout()
    fname = os.path.join(group_dir, "model_rmse_trends.png")
    plt.savefig(fname, dpi=200)
    plt.close()


# ---------- CV STRATEGY VISUALS ----------

def plot_cv_strategy_usage(mp_all: pd.DataFrame, out_dir: str) -> None:
    group_dir = os.path.join(out_dir, "model_performance", "cv_strategy")
    ensure_dir(group_dir)
    mp_all = mp_all.copy()
    # Overall counts
    best_counts = mp_all["best_cv_strategy"].value_counts()
    worst_counts = mp_all["worst_cv_strategy"].value_counts()

    plt.figure(figsize=(6, 4))
    plt.bar(best_counts.index, best_counts.values)
    plt.xticks(rotation=45, ha="right")
    plt.ylabel("Count")
    plt.title("Best CV strategy counts across models & horizons")
    plt.tight_layout()
    fname = os.path.join(group_dir, "best_cv_counts_overall.png")
    plt.savefig(fname, dpi=200)
    plt.close()

    plt.figure(figsize=(6, 4))
    plt.bar(worst_counts.index, worst_counts.values)
    plt.xticks(rotation=45, ha="right")
    plt.ylabel("Count")
    plt.title("Worst CV strategy counts across models & horizons")
    plt.tight_layout()
    fname = os.path.join(group_dir, "worst_cv_counts_overall.png")
    plt.savefig(fname, dpi=200)
    plt.close()

    # Heatmap: models x strategies for "best"
    models = sorted(mp_all["model"].unique())
    strategies = sorted(set(mp_all["best_cv_strategy"].dropna().unique()) |
                        set(mp_all["worst_cv_strategy"].dropna().unique()))
    best_matrix = []
    worst_matrix = []
    for model in models:
        row_best = []
        row_worst = []
        df_m = mp_all[mp_all["model"] == model]
        for strat in strategies:
            row_best.append((df_m["best_cv_strategy"] == strat).sum())
            row_worst.append((df_m["worst_cv_strategy"] == strat).sum())
        best_matrix.append(row_best)
        worst_matrix.append(row_worst)

    # Plot best heatmap
    plt.figure(figsize=(1.2 * len(strategies) + 3, 0.4 * len(models) + 3))
    im = plt.imshow(best_matrix, aspect="auto")
    plt.colorbar(im, label="Count")
    plt.yticks(range(len(models)), models)
    plt.xticks(range(len(strategies)), strategies, rotation=45, ha="right")
    plt.title("Best CV strategy counts per model")
    plt.tight_layout()
    fname = os.path.join(group_dir, "best_cv_counts_by_model.png")
    plt.savefig(fname, dpi=200)
    plt.close()

    # Plot worst heatmap
    plt.figure(figsize=(1.2 * len(strategies) + 3, 0.4 * len(models) + 3))
    im = plt.imshow(worst_matrix, aspect="auto")
    plt.colorbar(im, label="Count")
    plt.yticks(range(len(models)), models)
    plt.xticks(range(len(strategies)), strategies, rotation=45, ha="right")
    plt.title("Worst CV strategy counts per model")
    plt.tight_layout()
    fname = os.path.join(group_dir, "worst_cv_counts_by_model.png")
    plt.savefig(fname, dpi=200)
    plt.close()


# ---------- MAIN ----------

def main(data_dir: Optional[str] = None, out_dir: Optional[str] = None, horizons: Optional[List[str]] = None) -> None:
    """
    data_dir: directory containing the CSV summaries. Defaults to the folder this script lives in.
    out_dir: where to write figures. Defaults to <script_dir>/figures.
    horizons: list of horizon suffixes to load.
    """
    if horizons is None:
        horizons = HORIZONS
    data_dir = resolve_path(data_dir)
    out_dir = resolve_path(out_dir, default_subdir="figures")

    fi_all = load_feature_importances(data_dir, horizons)
    mp_all = load_model_performance(data_dir, horizons)

    # Feature importance visuals
    plot_top_features_per_horizon(fi_all, out_dir, top_n=20)
    plot_feature_importance_heatmap(fi_all, out_dir, top_k=40)
    plot_feature_trends(fi_all, out_dir, top_k=20)

    # Model performance visuals
    plot_model_performance_per_horizon(mp_all, out_dir)
    plot_model_performance_trends(mp_all, out_dir)

    # CV strategy visuals
    plot_cv_strategy_usage(mp_all, out_dir)


if __name__ == "__main__":
    main()
