#!/usr/bin/env python3
"""
compare_segmentation_results.py

Compare two per-case segmentation CSVs (e.g., CNN vs EM) overall and per-site.

Expected columns (case-level):
  site_id, case_id, dice, iou, brier, TP, FP, TN, FN

Usage:
  python compare_segmentation_results.py \
    --cnn /path/to/CNN_per_case_results.csv \
    --em  /path/to/EM_per_case_results.csv \
    --outdir ./compare_out
"""

import os
import argparse
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy import stats


METRIC_COLS = ["dice", "iou", "brier", "hd95"]
COUNT_COLS = ["TP", "FP", "TN", "FN"]


def load_csv(path: str) -> pd.DataFrame:
    df = pd.read_csv(path)
    # normalize column names lightly (optional)
    df.columns = [c.strip() for c in df.columns]
    return df


def pick_keys(df1: pd.DataFrame, df2: pd.DataFrame):
    """Choose merge keys. Prefer (site_id, case_id) if both exist; else fall back to case_id."""
    common = set(df1.columns).intersection(df2.columns)
    if "case_id" not in common:
        raise ValueError("Both CSVs must contain a 'case_id' column to align cases.")
    keys = ["case_id"]
    if "site_id" in common:
        # Keep site_id when present so you get site-specific alignment automatically.
        keys = ["site_id", "case_id"]
    return keys


def aggregate_duplicates(df: pd.DataFrame, keys):
    """If there are multiple rows per (keys), aggregate to one row per case."""
    if not all(k in df.columns for k in keys):
        missing = [k for k in keys if k not in df.columns]
        raise ValueError(f"Missing key columns {missing} in dataframe.")
    # Only aggregate columns that exist
    agg_dict = {}
    for c in METRIC_COLS:
        if c in df.columns:
            agg_dict[c] = "mean"
    for c in COUNT_COLS:
        if c in df.columns:
            agg_dict[c] = "sum"

    # Count duplicates
    dup_counts = df.groupby(keys).size()
    n_groups = int(dup_counts.shape[0])
    n_dupe_groups = int((dup_counts > 1).sum())
    max_dupe = int(dup_counts.max()) if n_groups > 0 else 0

    if n_dupe_groups > 0:
        print(f"[WARN] Found duplicates in {n_dupe_groups}/{n_groups} case-groups "
              f"(max repeats={max_dupe}). Aggregating: mean(metrics), sum(counts).")

    df_agg = df.groupby(keys, as_index=False).agg(agg_dict)
    return df_agg


def micro_sens_spec(df: pd.DataFrame, prefix: str):
    """Compute micro sensitivity/specificity from summed TP/FP/TN/FN."""
    TP = df.get(f"TP{prefix}", pd.Series(dtype=float)).sum()
    FP = df.get(f"FP{prefix}", pd.Series(dtype=float)).sum()
    TN = df.get(f"TN{prefix}", pd.Series(dtype=float)).sum()
    FN = df.get(f"FN{prefix}", pd.Series(dtype=float)).sum()
    sens = TP / (TP + FN) if (TP + FN) > 0 else np.nan
    spec = TN / (TN + FP) if (TN + FP) > 0 else np.nan
    prec = TP / (TP + FP) if (TP + FP) > 0 else np.nan
    return float(sens), float(spec), float(prec)


def summarize_block(df: pd.DataFrame, prefix: str) -> dict:
    out = {}
    for m in METRIC_COLS:
        col = f"{m}{prefix}"
        if col in df.columns:
            out[f"{m}_mean"] = float(df[col].mean())
            out[f"{m}_std"] = float(df[col].std())
            out[f"{m}_median"] = float(df[col].median())
    sens, spec, prec = micro_sens_spec(df, prefix)
    out["sens_micro"] = sens
    out["spec_micro"] = spec
    out["prec_micro"] = prec
    out["n_cases"] = int(df.shape[0])
    return out


def paired_tests(merged: pd.DataFrame, metric: str):
    """Paired t-test and Wilcoxon on EM-CNN deltas."""
    a = merged[f"{metric}_em"].astype(float)
    b = merged[f"{metric}_cnn"].astype(float)
    delta = a - b

    # Some metrics might contain NaNs; drop paired NaNs
    mask = np.isfinite(a) & np.isfinite(b)
    a2, b2, d2 = a[mask], b[mask], delta[mask]
    if len(d2) < 2:
        return {"n": int(len(d2)), "delta_mean": np.nan, "ttest_p": np.nan, "wilcoxon_p": np.nan}

    t = stats.ttest_rel(a2, b2)
    # Wilcoxon requires non-all-zero deltas
    try:
        w = stats.wilcoxon(d2)
        w_p = float(w.pvalue)
    except Exception:
        w_p = np.nan

    return {
        "n": int(len(d2)),
        "delta_mean": float(d2.mean()),
        "delta_median": float(np.median(d2)),
        "ttest_p": float(t.pvalue),
        "wilcoxon_p": float(w_p),
    }


def make_plots(merged: pd.DataFrame, outdir: str, keys):
    os.makedirs(outdir, exist_ok=True)

    # Scatter: Dice CNN vs EM
    if "dice_cnn" in merged.columns and "dice_em" in merged.columns:
        plt.figure()
        plt.scatter(merged["dice_cnn"], merged["dice_em"], s=12)
        plt.xlabel("Dice (CNN)")
        plt.ylabel("Dice (EM)")
        plt.title("Per-case Dice: CNN vs EM")
        plt.tight_layout()
        plt.savefig(os.path.join(outdir, "scatter_dice_cnn_vs_em.png"), dpi=200)
        plt.close()

    # Boxplot of delta Dice by site (if site_id exists)
    if "site_id" in merged.columns and "dice_cnn" in merged.columns and "dice_em" in merged.columns:
        merged = merged.copy()
        merged["delta_dice"] = merged["dice_em"] - merged["dice_cnn"]
        sites = sorted(merged["site_id"].unique().tolist())

        data = [merged.loc[merged["site_id"] == s, "delta_dice"].values for s in sites]
        plt.figure()
        plt.boxplot(data, labels=[str(s) for s in sites], showfliers=False)
        plt.axhline(0.0)
        plt.xlabel("site_id")
        plt.ylabel("Delta Dice (EM − CNN)")
        plt.title("Delta Dice by Site")
        plt.tight_layout()
        plt.savefig(os.path.join(outdir, "box_delta_dice_by_site.png"), dpi=200)
        plt.close()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cnn", required=True, help="Path to CNN per-case CSV")
    ap.add_argument("--em", required=True, help="Path to EM per-case CSV")
    ap.add_argument("--outdir", default="./compare_out", help="Output directory")
    args = ap.parse_args()

    cnn = load_csv(args.cnn)
    em = load_csv(args.em)

    keys = pick_keys(cnn, em)
    print(f"[INFO] Using merge keys: {keys}")

    # Basic site coverage warnings
    if "site_id" in cnn.columns and "site_id" in em.columns:
        cnn_sites = set(cnn["site_id"].unique().tolist())
        em_sites = set(em["site_id"].unique().tolist())
        if cnn_sites != em_sites:
            print(f"[WARN] Site sets differ: CNN sites={sorted(cnn_sites)} vs EM sites={sorted(em_sites)}")
            print("       Comparison will only be on the intersection after merging.")

    # Aggregate duplicates to one row per (keys)
    cnn_a = aggregate_duplicates(cnn, keys)
    em_a = aggregate_duplicates(em, keys)

    # Rename columns with suffixes
    cnn_a = cnn_a.rename(columns={c: f"{c}_cnn" for c in METRIC_COLS + COUNT_COLS if c in cnn_a.columns})
    em_a  = em_a.rename(columns={c: f"{c}_em"  for c in METRIC_COLS + COUNT_COLS if c in em_a.columns})

    # Merge (inner join = matched cases)
    merged = cnn_a.merge(em_a, on=keys, how="inner")
    os.makedirs(args.outdir, exist_ok=True)

    # Report match rate
    print(f"[INFO] CNN cases (after agg): {cnn_a.shape[0]}")
    print(f"[INFO] EM  cases (after agg): {em_a.shape[0]}")
    print(f"[INFO] Matched cases:         {merged.shape[0]}")
    if merged.shape[0] == 0:
        raise RuntimeError("No matched cases after merging. Check keys or case_id alignment.")

    # Save merged per-case table (+ deltas)
    for m in METRIC_COLS:
        if f"{m}_cnn" in merged.columns and f"{m}_em" in merged.columns:
            merged[f"delta_{m}"] = merged[f"{m}_em"] - merged[f"{m}_cnn"]
    merged_out = os.path.join(args.outdir, "matched_per_case_merged.csv")
    merged.to_csv(merged_out, index=False)
    print(f"[OK] Saved: {merged_out}")

    # Overall summaries
    overall_rows = []
    overall_rows.append({"model": "CNN", **summarize_block(merged, "_cnn")})
    overall_rows.append({"model": "EM",  **summarize_block(merged, "_em")})

    # Paired tests on matched cases
    test_rows = []
    for m in METRIC_COLS:
        if f"{m}_cnn" in merged.columns and f"{m}_em" in merged.columns:
            tr = paired_tests(merged, m)
            tr["metric"] = m
            test_rows.append(tr)

    df_overall = pd.DataFrame(overall_rows)
    df_tests = pd.DataFrame(test_rows)

    df_overall.to_csv(os.path.join(args.outdir, "summary_overall.csv"), index=False)
    df_tests.to_csv(os.path.join(args.outdir, "paired_tests_overall.csv"), index=False)
    print(f"[OK] Saved: {os.path.join(args.outdir, 'summary_overall.csv')}")
    print(f"[OK] Saved: {os.path.join(args.outdir, 'paired_tests_overall.csv')}")

    print("\n=== Overall summary (matched cases) ===")
    print(df_overall.to_string(index=False))
    print("\n=== Paired tests (EM vs CNN) ===")
    print(df_tests.to_string(index=False))

    # Per-site summaries (if site_id exists in merged)
    if "site_id" in merged.columns:
        site_rows = []
        delta_rows = []
        for sid, g in merged.groupby("site_id"):
            site_rows.append({"site_id": sid, "model": "CNN", **summarize_block(g, "_cnn")})
            site_rows.append({"site_id": sid, "model": "EM",  **summarize_block(g, "_em")})

            # deltas per site (means/medians)
            dr = {"site_id": sid, "n_cases": int(g.shape[0])}
            for m in METRIC_COLS:
                if f"{m}_cnn" in g.columns and f"{m}_em" in g.columns:
                    d = (g[f"{m}_em"] - g[f"{m}_cnn"]).astype(float)
                    dr[f"delta_{m}_mean"] = float(d.mean())
                    dr[f"delta_{m}_median"] = float(d.median())
            delta_rows.append(dr)

        df_site = pd.DataFrame(site_rows)
        df_site_delta = pd.DataFrame(delta_rows)

        df_site.to_csv(os.path.join(args.outdir, "summary_by_site.csv"), index=False)
        df_site_delta.to_csv(os.path.join(args.outdir, "delta_by_site.csv"), index=False)

        print(f"\n[OK] Saved: {os.path.join(args.outdir, 'summary_by_site.csv')}")
        print(f"[OK] Saved: {os.path.join(args.outdir, 'delta_by_site.csv')}")
        print("\n=== Per-site summary (matched cases) ===")
        print(df_site.to_string(index=False))

    # Plots
    make_plots(merged, args.outdir, keys)
    print(f"\n[OK] Plots saved into: {args.outdir}")


if __name__ == "__main__":
    main()
