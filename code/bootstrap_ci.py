"""
bootstrap_ci.py
────────────────────────────────────────────────────────────────────────────
Bootstrap 95% Confidence Intervals for Cohen's dz
All primary contrasts: Power and LC/wPLI at WS→TS and TS→ESS1

Reference:
    Park DH. Temporal Offset Between Alpha-1 Power and Lagged Coherence
    at Sleep Onset: Early Power Decline and Delayed Connectivity Collapse.
    Clinical Neurophysiology Practice, 2026.

Method:
    10,000 bootstrap resamples with replacement
    numpy.random.default_rng(seed=42)
    95% CI: 2.5th and 97.5th percentiles of bootstrap dz distribution

Author : Doo-Heum Park, M.D., Ph.D.
Contact: dhpark@kuh.ac.kr
────────────────────────────────────────────────────────────────────────────
"""

import numpy as np
import pandas as pd

# ─── Configuration ────────────────────────────────────────────────────────────

N_BOOT   = 10_000
SEED     = 42
CI_ALPHA = 0.05    # → 95% CI


# ─── Core functions ───────────────────────────────────────────────────────────

def cohens_dz(x1: np.ndarray, x2: np.ndarray) -> float:
    """Cohen's dz for paired contrast."""
    diff = x2 - x1
    return float(np.mean(diff) / (np.std(diff, ddof=1) + 1e-12))


def bootstrap_dz_ci(x1: np.ndarray, x2: np.ndarray,
                    n_boot: int = N_BOOT, seed: int = SEED):
    """
    Bootstrap 95% CI for Cohen's dz (paired).

    Parameters
    ----------
    x1, x2  : 1-D arrays of length n (matched pairs)
    n_boot   : number of bootstrap resamples
    seed     : random seed for reproducibility

    Returns
    -------
    dz_obs   : observed Cohen's dz
    ci_lower : 2.5th percentile of bootstrap distribution
    ci_upper : 97.5th percentile of bootstrap distribution
    boot_dz  : full bootstrap distribution (n_boot,)
    """
    rng     = np.random.default_rng(seed)
    n       = len(x1)
    dz_obs  = cohens_dz(x1, x2)

    boot_dz = np.empty(n_boot)
    for b in range(n_boot):
        idx          = rng.integers(0, n, size=n)
        boot_dz[b]   = cohens_dz(x1[idx], x2[idx])

    ci_lower = float(np.percentile(boot_dz, 100 * CI_ALPHA / 2))
    ci_upper = float(np.percentile(boot_dz, 100 * (1 - CI_ALPHA / 2)))

    return dz_obs, ci_lower, ci_upper, boot_dz


def bootstrap_dz_ci_multivariate(data_s1: np.ndarray, data_s2: np.ndarray,
                                  n_boot: int = N_BOOT, seed: int = SEED):
    """
    Bootstrap CI for mean Cohen's dz across multiple features (e.g. electrodes).

    Parameters
    ----------
    data_s1 : (n_subjects, n_features)
    data_s2 : (n_subjects, n_features)

    Returns
    -------
    dz_obs   : mean dz across features
    ci_lower, ci_upper : 95% CI on mean dz
    per_feature_dz : observed dz per feature
    """
    rng    = np.random.default_rng(seed)
    n_sub  = data_s1.shape[0]

    per_feature_dz = np.array([cohens_dz(data_s1[:, f], data_s2[:, f])
                                for f in range(data_s1.shape[1])])
    dz_obs = float(per_feature_dz.mean())

    boot_mean_dz = np.empty(n_boot)
    for b in range(n_boot):
        idx = rng.integers(0, n_sub, size=n_sub)
        boot_dzs = np.array([cohens_dz(data_s1[idx, f], data_s2[idx, f])
                              for f in range(data_s1.shape[1])])
        boot_mean_dz[b] = boot_dzs.mean()

    ci_lower = float(np.percentile(boot_mean_dz, 100 * CI_ALPHA / 2))
    ci_upper = float(np.percentile(boot_mean_dz, 100 * (1 - CI_ALPHA / 2)))

    return dz_obs, ci_lower, ci_upper, per_feature_dz


# ─── Main analysis ────────────────────────────────────────────────────────────

def run_bootstrap_analysis(results_dict: dict, output_dir: str = "./results"):
    """
    Compute bootstrap 95% CIs for all primary contrasts.

    Parameters
    ----------
    results_dict : dict returned by run_pipeline() and run_wpli_pipeline()
        Expected keys:
            'power_abs' : (n_sub, 4, 30)
            'power_rel' : (n_sub, 4, 30)
            'lc_pairs'  : (n_sub, 4, 34)
            'lc_lobe'   : (n_sub, 4, 10)
            'lc_anat9'  : (n_sub, 4, 36)
            'wpli_ep'   : (n_sub, 4, 34)
            'wpli_lobe' : (n_sub, 4, 10)
            'wpli_a9'   : (n_sub, 4, 36)

    Outputs
    -------
    bootstrap_ci_summary.csv : all primary contrasts with dz [95% CI]
    """
    import os
    os.makedirs(output_dir, exist_ok=True)

    STAGES   = ["WS", "TS", "ESS1", "LSS1"]
    contrasts = [("WS","TS"), ("TS","ESS1"), ("ESS1","LSS1")]

    records = []

    for measure_name, data_key, level in [
        ("Power_abs (grand mean)",  "power_abs",  "electrode_mean"),
        ("Power_rel (grand mean)",  "power_rel",  "electrode_mean"),
        ("LC (grand mean pairs)",   "lc_pairs",   "pair_mean"),
        ("LC (lobe ROI mean)",      "lc_lobe",    "roi_mean"),
        ("LC (anat9 ROI mean)",     "lc_anat9",   "roi_mean"),
        ("wPLI (electrode pairs)",  "wpli_ep",    "pair_mean"),
        ("wPLI (lobe ROI mean)",    "wpli_lobe",  "roi_mean"),
        ("wPLI (anat9 ROI mean)",   "wpli_a9",    "roi_mean"),
    ]:
        if data_key not in results_dict:
            continue

        data = results_dict[data_key]   # (n_sub, 4, n_features)

        for s1, s2 in contrasts:
            i1, i2  = STAGES.index(s1), STAGES.index(s2)
            d1      = data[:, i1, :]   # (n_sub, n_features)
            d2      = data[:, i2, :]

            # Use grand mean (averaged across features) for CI
            grand_d1 = d1.mean(axis=1)
            grand_d2 = d2.mean(axis=1)

            dz_obs, ci_lo, ci_hi, _ = bootstrap_dz_ci(grand_d1, grand_d2)

            ci_contains_zero = (ci_lo <= 0 <= ci_hi)

            records.append({
                "measure"          : measure_name,
                "level"            : level,
                "contrast"         : f"{s1}→{s2}",
                "dz_observed"      : round(dz_obs, 4),
                "ci_lower_95"      : round(ci_lo, 4),
                "ci_upper_95"      : round(ci_hi, 4),
                "ci_contains_zero" : ci_contains_zero,
                "n_boot"           : N_BOOT,
                "seed"             : SEED,
            })

    df = pd.DataFrame(records)
    out_path = f"{output_dir}/bootstrap_ci_summary.csv"
    df.to_csv(out_path, index=False)

    # Print summary
    print("\n=== Bootstrap 95% CI Summary (primary contrasts) ===\n")
    print(df[df["contrast"].isin(["WS→TS","TS→ESS1"])].to_string(index=False))
    print(f"\nFull results saved to: {out_path}")

    # Key reported values (matching paper Table 2)
    print("\n=== Key values reported in manuscript ===")
    key_rows = df[
        (df["measure"].str.contains("Power_abs|LC \(grand")) &
        (df["contrast"].isin(["WS→TS","TS→ESS1"]))
    ]
    for _, row in key_rows.iterrows():
        zero_flag = " ← CI contains 0 (unstable)" if row["ci_contains_zero"] else ""
        print(f"  {row['measure']} {row['contrast']}: "
              f"dz={row['dz_observed']:+.2f} "
              f"[{row['ci_lower_95']:+.2f}, {row['ci_upper_95']:+.2f}]"
              f"{zero_flag}")

    return df


# ─── Standalone usage ─────────────────────────────────────────────────────────

if __name__ == "__main__":
    """
    Usage:
        python bootstrap_ci.py [results_dir] [output_dir]

    If run standalone, loads pre-saved numpy arrays from results_dir:
        power_abs.npy, power_rel.npy, lc_pairs.npy, lc_lobe.npy,
        lc_anat9.npy, wpli_ep.npy, wpli_lobe.npy, wpli_a9.npy
        shape: (n_subjects, 4, n_features)
    """
    import sys, os

    results_dir = sys.argv[1] if len(sys.argv) > 1 else "./results"
    output_dir  = sys.argv[2] if len(sys.argv) > 2 else "./results"

    keys = ["power_abs","power_rel","lc_pairs","lc_lobe","lc_anat9",
            "wpli_ep","wpli_lobe","wpli_a9"]

    results = {}
    for k in keys:
        path = os.path.join(results_dir, f"{k}.npy")
        if os.path.exists(path):
            results[k] = np.load(path)
            print(f"Loaded: {path}  shape={results[k].shape}")
        else:
            print(f"Not found (skipping): {path}")

    if results:
        run_bootstrap_analysis(results, output_dir)
    else:
        print("No data arrays found. Run lc_power_pipeline.py first.")
