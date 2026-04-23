"""
lc_power_pipeline.py
────────────────────────────────────────────────────────────────────────────
Alpha-1 Spectral Power and Lagged Coherence Analysis Pipeline
Sleep Onset Period (SOP): WS → TS → ESS1 → LSS1

Reference:
    Park DH. Temporal Offset Between Alpha-1 Power and Lagged Coherence
    at Sleep Onset: Early Power Decline and Delayed Connectivity Collapse.
    Clinical Neurophysiology Practice, 2026.

Author : Doo-Heum Park, M.D., Ph.D.
Contact: dhpark@kuh.ac.kr
────────────────────────────────────────────────────────────────────────────
LORETA-KEY .crss binary format (float32):
    - 30×30 band matrix per subject per stage
    - Diagonal  : auto-spectra Sxx (power)
    - Upper tri : Re(Sxy)
    - Lower tri : Im(Sxy)
────────────────────────────────────────────────────────────────────────────
"""

import os
import struct
import itertools
import numpy as np
import pandas as pd
from scipy import stats
from statsmodels.stats.multitest import multipletests

# ─── Configuration ────────────────────────────────────────────────────────────

N_ELECTRODES  = 30
N_SUBJECTS    = 61
STAGES        = ["WS", "TS", "ESS1", "LSS1"]
ALPHA1_BAND   = (8.0, 10.0)          # Hz
BROADBAND     = (1.0, 30.0)          # Hz  (for relative power)
FDR_Q         = 0.05
BONFERRONI_K  = 3                    # number of stage contrasts in RM-ANOVA post-hoc

# 10-20 system electrode labels (30-channel)
ELECTRODES = [
    "Fp1","Fp2","F7","F3","Fz","F4","F8",
    "T3","C3","Cz","C4","T4",
    "T5","P3","Pz","P4","T6",
    "O1","Oz","O2",
    "FC3","FCz","FC4","CP3","CPz","CP4",
    "FC1","FC2","CP1","CP2"
]

# Lobe ROI definitions (electrode indices, 0-based)
LOBE_ROI = {
    "Frontal"        : [0,1,2,3,4,5,6],
    "FrontoCentral"  : [20,21,22,26,27],
    "Central"        : [8,9,10],
    "Parietal"       : [13,14,15,23,24,25,28,29],
    "Occipital"      : [17,18,19],
}

# 34 electrode pairs used in the study
# Format: (electrode_i, electrode_j)  — indices into ELECTRODES list
ELECTRODE_PAIRS_34 = [
    # 12 inter-hemispheric
    (0,1),(2,6),(3,5),(7,11),(8,10),(13,15),(17,19),(20,22),(23,25),(26,27),(28,29),(12,16),
    # 5 left short-range
    (0,3),(3,8),(8,13),(13,17),(7,12),
    # 5 right short-range
    (1,5),(5,10),(10,15),(15,19),(11,16),
    # 6 left long-range
    (0,13),(0,17),(3,17),(2,12),(7,17),(3,13),
    # 6 right long-range
    (1,15),(1,19),(5,19),(6,16),(11,19),(5,15),
]

# Anatomical 9-ROI labels and electrode membership
ANAT9_ROI = {
    "L-DLPFC"   : [2,3,7,20],
    "R-DLPFC"   : [5,6,11,22],
    "VmPFC_Orb" : [0,1,4],
    "ACC"        : [4,9,21],
    "SPG"        : [13,14,15,23,24,25,28,29],
    "IPG"        : [8,10,23,25],
    "L-STG"     : [7,12,13],
    "R-STG"     : [11,16,15],
    "Occipital"  : [17,18,19],
}
ANAT9_PAIRS = list(itertools.combinations(ANAT9_ROI.keys(), 2))  # C(9,2) = 36


# ─── LORETA-KEY .crss reader ──────────────────────────────────────────────────

def read_crss_band(filepath: str, n_ch: int = 30) -> dict:
    """
    Read a LORETA-KEY band cross-spectral matrix (.crss float32 binary).

    Returns
    -------
    dict with keys 'Sxx', 'Re', 'Im'  — all shape (n_ch, n_ch)
        Sxx : auto-spectra (diagonal)
        Re  : real part of cross-spectra (upper triangle)
        Im  : imaginary part of cross-spectra (lower triangle)
    """
    n_elements = n_ch * n_ch
    with open(filepath, "rb") as f:
        raw = f.read(n_elements * 4)
    matrix = np.array(struct.unpack(f"{n_elements}f", raw)).reshape(n_ch, n_ch)

    Sxx = np.diag(matrix).copy()
    Re  = np.triu(matrix, k=1)   # upper triangle → Re(Sxy)
    Im  = np.tril(matrix, k=-1)  # lower triangle → Im(Sxy)

    # Symmetrise for convenience
    Re_full = Re + Re.T
    Im_full = Im - Im.T           # Im is anti-symmetric by definition

    return {"Sxx": Sxx, "Re": Re_full, "Im": Im_full}


# ─── Power computation ────────────────────────────────────────────────────────

def compute_power(crss: dict) -> np.ndarray:
    """Return absolute alpha-1 power per electrode (shape: n_ch,)."""
    return crss["Sxx"].copy()


def compute_relative_power(crss_alpha1: dict, crss_broadband: dict) -> np.ndarray:
    """Return relative alpha-1 power (alpha1 / broadband) per electrode."""
    return crss_alpha1["Sxx"] / np.maximum(crss_broadband["Sxx"], 1e-12)


# ─── Lagged Coherence computation ─────────────────────────────────────────────

def compute_lc_matrix(crss: dict) -> np.ndarray:
    """
    Compute lagged coherence for all electrode pairs.

    LC(i,j) = Im(Sxy)² / (Sxx·Syy − Re(Sxy)²)

    Returns
    -------
    lc : np.ndarray, shape (n_ch, n_ch), symmetric, diagonal = 0
    """
    Sxx = crss["Sxx"]
    Re  = crss["Re"]
    Im  = crss["Im"]

    n = len(Sxx)
    lc = np.zeros((n, n))

    for i in range(n):
        for j in range(i + 1, n):
            numerator   = Im[i, j] ** 2
            denominator = Sxx[i] * Sxx[j] - Re[i, j] ** 2
            if denominator > 1e-20:
                val = numerator / denominator
            else:
                val = 0.0
            lc[i, j] = val
            lc[j, i] = val

    return lc


def lc_electrode_pairs(lc_matrix: np.ndarray, pairs: list) -> np.ndarray:
    """Extract LC values for specified electrode pairs. Returns shape (n_pairs,)."""
    return np.array([lc_matrix[i, j] for i, j in pairs])


def lc_lobe_roi_pairs(lc_matrix: np.ndarray, lobe_roi: dict) -> dict:
    """
    Compute mean LC for each bilateral lobe ROI pair.
    Returns dict: {(roi_a, roi_b): mean_lc}
    """
    roi_names = list(lobe_roi.keys())
    result = {}
    for a, b in itertools.combinations(roi_names, 2):
        idx_a = lobe_roi[a]
        idx_b = lobe_roi[b]
        vals = [lc_matrix[i, j] for i in idx_a for j in idx_b if i != j]
        result[(a, b)] = np.mean(vals) if vals else 0.0
    return result


def lc_anat9_roi_pairs(lc_matrix: np.ndarray, anat9: dict) -> dict:
    """
    Compute mean LC for each of the 36 anatomical ROI pairs.
    Returns dict: {(roi_a, roi_b): mean_lc}
    """
    result = {}
    roi_names = list(anat9.keys())
    for a, b in itertools.combinations(roi_names, 2):
        idx_a = anat9[a]
        idx_b = anat9[b]
        vals = [lc_matrix[i, j] for i in idx_a for j in idx_b if i != j]
        result[(a, b)] = np.mean(vals) if vals else 0.0
    return result


# ─── Statistical analysis ─────────────────────────────────────────────────────

def cohens_dz(x1: np.ndarray, x2: np.ndarray) -> float:
    """Cohen's dz for paired contrast: dz = mean(diff) / sd(diff)."""
    diff = x2 - x1
    return np.mean(diff) / (np.std(diff, ddof=1) + 1e-12)


def paired_ttest(x1: np.ndarray, x2: np.ndarray):
    """Return (t, p, dz) for paired t-test."""
    t, p = stats.ttest_rel(x1, x2)
    dz   = cohens_dz(x1, x2)
    return t, p, dz


def apply_fdr(pvalues: np.ndarray, q: float = FDR_Q):
    """
    Benjamini-Hochberg FDR correction.
    Returns (reject, pvals_corrected).
    """
    reject, pvals_corr, _, _ = multipletests(pvalues, alpha=q, method="fdr_bh")
    return reject, pvals_corr


def stage_contrasts(data: np.ndarray, stage_labels: list = STAGES):
    """
    Compute all adjacent-stage paired t-tests.

    Parameters
    ----------
    data : np.ndarray, shape (n_subjects, n_stages, n_features)

    Returns
    -------
    list of dicts with keys: contrast, t, p, dz
    """
    contrasts = []
    pairs = [("WS","TS"), ("TS","ESS1"), ("ESS1","LSS1")]
    for s1, s2 in pairs:
        i1 = stage_labels.index(s1)
        i2 = stage_labels.index(s2)
        t, p, dz = paired_ttest(data[:, i1], data[:, i2])
        contrasts.append({"contrast": f"{s1}→{s2}", "t": t, "p": p, "dz": dz})
    return contrasts


# ─── Main pipeline ────────────────────────────────────────────────────────────

def run_pipeline(data_root: str, output_dir: str = "./results"):
    """
    Main analysis pipeline.

    Expected directory structure:
        data_root/
            sub-001/
                WS_alpha1.crss
                WS_broadband.crss
                TS_alpha1.crss
                TS_broadband.crss
                ESS1_alpha1.crss
                ESS1_broadband.crss
                LSS1_alpha1.crss
                LSS1_broadband.crss
            sub-002/
                ...

    Outputs (saved to output_dir):
        power_abs_results.csv
        power_rel_results.csv
        lc_electrode_pair_results.csv
        lc_lobe_roi_results.csv
        lc_anat9_roi_results.csv
    """
    os.makedirs(output_dir, exist_ok=True)

    subjects = sorted([d for d in os.listdir(data_root)
                       if os.path.isdir(os.path.join(data_root, d))])
    n_sub = len(subjects)
    print(f"Found {n_sub} subjects.")

    # Storage arrays: (n_subjects, n_stages, n_features)
    power_abs  = np.zeros((n_sub, 4, N_ELECTRODES))
    power_rel  = np.zeros((n_sub, 4, N_ELECTRODES))
    lc_pairs   = np.zeros((n_sub, 4, len(ELECTRODE_PAIRS_34)))
    lc_lobe    = np.zeros((n_sub, 4, len(list(itertools.combinations(LOBE_ROI.keys(), 2)))))
    lc_anat9   = np.zeros((n_sub, 4, 36))

    for s_idx, subj in enumerate(subjects):
        subj_dir = os.path.join(data_root, subj)
        for st_idx, stage in enumerate(STAGES):
            crss_a1 = read_crss_band(os.path.join(subj_dir, f"{stage}_alpha1.crss"))
            crss_bb = read_crss_band(os.path.join(subj_dir, f"{stage}_broadband.crss"))

            power_abs[s_idx, st_idx] = compute_power(crss_a1)
            power_rel[s_idx, st_idx] = compute_relative_power(crss_a1, crss_bb)

            lc_mat = compute_lc_matrix(crss_a1)
            lc_pairs[s_idx, st_idx] = lc_electrode_pairs(lc_mat, ELECTRODE_PAIRS_34)

            lobe_vals = lc_lobe_roi_pairs(lc_mat, LOBE_ROI)
            lc_lobe[s_idx, st_idx] = list(lobe_vals.values())

            anat_vals = lc_anat9_roi_pairs(lc_mat, ANAT9_ROI)
            lc_anat9[s_idx, st_idx] = list(anat_vals.values())

    # ── Grand-mean RM-ANOVA (electrode-averaged) ──────────────────────────────
    grand_power = power_abs.mean(axis=2)   # (n_sub, 4)
    grand_lc    = lc_pairs.mean(axis=2)    # (n_sub, 4)
    print("\nGrand-mean stage values (absolute power):")
    for i, s in enumerate(STAGES):
        print(f"  {s}: {grand_power[:,i].mean():.1f} ± {grand_power[:,i].std(ddof=1):.1f}")

    # ── Per-electrode FDR analysis (power) ────────────────────────────────────
    records = []
    for contrast_pair in [("WS","TS"), ("TS","ESS1"), ("ESS1","LSS1")]:
        s1, s2 = contrast_pair
        i1, i2 = STAGES.index(s1), STAGES.index(s2)
        pvals = []
        dzs   = []
        for e in range(N_ELECTRODES):
            t, p, dz = paired_ttest(power_abs[:, i1, e], power_abs[:, i2, e])
            pvals.append(p)
            dzs.append(dz)
        reject, _ = apply_fdr(np.array(pvals))
        for e in range(N_ELECTRODES):
            records.append({
                "electrode"   : ELECTRODES[e],
                "contrast"    : f"{s1}→{s2}",
                "dz"          : round(dzs[e], 4),
                "p_uncorr"    : round(pvals[e], 4),
                "fdr_reject"  : reject[e],
            })
    pd.DataFrame(records).to_csv(f"{output_dir}/power_abs_electrode_results.csv", index=False)
    print(f"\nSaved: {output_dir}/power_abs_electrode_results.csv")

    # ── Per-pair FDR analysis (LC) ────────────────────────────────────────────
    pair_labels = [f"{ELECTRODES[i]}-{ELECTRODES[j]}" for i, j in ELECTRODE_PAIRS_34]
    lc_records = []
    for contrast_pair in [("WS","TS"), ("TS","ESS1"), ("ESS1","LSS1")]:
        s1, s2 = contrast_pair
        i1, i2 = STAGES.index(s1), STAGES.index(s2)
        pvals, dzs = [], []
        for p_idx in range(len(ELECTRODE_PAIRS_34)):
            t, p, dz = paired_ttest(lc_pairs[:, i1, p_idx], lc_pairs[:, i2, p_idx])
            pvals.append(p)
            dzs.append(dz)
        reject, _ = apply_fdr(np.array(pvals))
        for p_idx in range(len(ELECTRODE_PAIRS_34)):
            lc_records.append({
                "pair"        : pair_labels[p_idx],
                "contrast"    : f"{s1}→{s2}",
                "dz"          : round(dzs[p_idx], 4),
                "p_uncorr"    : round(pvals[p_idx], 4),
                "fdr_reject"  : reject[p_idx],
            })
    pd.DataFrame(lc_records).to_csv(f"{output_dir}/lc_electrode_pair_results.csv", index=False)
    print(f"Saved: {output_dir}/lc_electrode_pair_results.csv")

    print("\nPipeline complete.")
    return {
        "power_abs" : power_abs,
        "power_rel" : power_rel,
        "lc_pairs"  : lc_pairs,
        "lc_lobe"   : lc_lobe,
        "lc_anat9"  : lc_anat9,
    }


if __name__ == "__main__":
    import sys
    data_root  = sys.argv[1] if len(sys.argv) > 1 else "./data"
    output_dir = sys.argv[2] if len(sys.argv) > 2 else "./results"
    run_pipeline(data_root, output_dir)
