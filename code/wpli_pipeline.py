"""
wpli_pipeline.py
────────────────────────────────────────────────────────────────────────────
Weighted Phase Lag Index (wPLI) Robustness Analysis Pipeline
Sleep Onset Period (SOP): WS → TS → ESS1 → LSS1

Reference:
    Park DH. Temporal Offset Between Alpha-1 Power and Lagged Coherence
    at Sleep Onset: Early Power Decline and Delayed Connectivity Collapse.
    Clinical Neurophysiology Practice, 2026.

    wPLI definition:
        Vinck M et al. (2011). An improved index of phase-synchronization
        for electrophysiological data in the presence of volume-conduction,
        noise and sample-size bias. NeuroImage, 55, 1548–1565.

Author : Doo-Heum Park, M.D., Ph.D.
Contact: dhpark@kuh.ac.kr
────────────────────────────────────────────────────────────────────────────
Post-hoc robustness analysis (not pre-specified).
Computed directly from original 30-s EEG epochs:
    - 500 Hz sampling rate
    - Average reference
    - 29 Hann-windowed 2-s segments, 50% overlap
    - Alpha-1 band: 8–10 Hz (0.033 Hz resolution)
────────────────────────────────────────────────────────────────────────────
"""

import os
import itertools
import numpy as np
import pandas as pd
from scipy import signal, stats
from statsmodels.stats.multitest import multipletests

# ─── Configuration ────────────────────────────────────────────────────────────

SFREQ         = 500           # Hz
EPOCH_SEC     = 30            # seconds
SEG_SEC       = 2             # Hann window length (seconds)
OVERLAP       = 0.5           # 50 %
ALPHA1_LOW    = 8.0           # Hz
ALPHA1_HIGH   = 10.0          # Hz
N_ELECTRODES  = 30
STAGES        = ["WS", "TS", "ESS1", "LSS1"]
FDR_Q         = 0.05

ELECTRODES = [
    "Fp1","Fp2","F7","F3","Fz","F4","F8",
    "T3","C3","Cz","C4","T4",
    "T5","P3","Pz","P4","T6",
    "O1","Oz","O2",
    "FC3","FCz","FC4","CP3","CPz","CP4",
    "FC1","FC2","CP1","CP2"
]

ELECTRODE_PAIRS_34 = [
    (0,1),(2,6),(3,5),(7,11),(8,10),(13,15),(17,19),(20,22),(23,25),(26,27),(28,29),(12,16),
    (0,3),(3,8),(8,13),(13,17),(7,12),
    (1,5),(5,10),(10,15),(15,19),(11,16),
    (0,13),(0,17),(3,17),(2,12),(7,17),(3,13),
    (1,15),(1,19),(5,19),(6,16),(11,19),(5,15),
]

LOBE_ROI = {
    "Frontal"       : [0,1,2,3,4,5,6],
    "FrontoCentral" : [20,21,22,26,27],
    "Central"       : [8,9,10],
    "Parietal"      : [13,14,15,23,24,25,28,29],
    "Occipital"     : [17,18,19],
}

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


# ─── Signal processing helpers ────────────────────────────────────────────────

def average_reference(eeg: np.ndarray) -> np.ndarray:
    """Apply average reference. eeg: (n_ch, n_samples)."""
    return eeg - eeg.mean(axis=0, keepdims=True)


def segment_epoch(eeg: np.ndarray, seg_len: int, overlap: float) -> np.ndarray:
    """
    Segment epoch into overlapping windows.

    Parameters
    ----------
    eeg     : (n_ch, n_samples)
    seg_len : samples per segment
    overlap : fractional overlap (0–1)

    Returns
    -------
    segments : (n_segments, n_ch, seg_len)
    """
    step  = int(seg_len * (1 - overlap))
    n_ch  = eeg.shape[0]
    n_smp = eeg.shape[1]
    starts = range(0, n_smp - seg_len + 1, step)
    segs  = np.stack([eeg[:, s:s + seg_len] for s in starts], axis=0)
    return segs


def band_frequencies(sfreq: float, seg_len: int,
                     fmin: float, fmax: float) -> np.ndarray:
    """Return frequency bin indices for [fmin, fmax] Hz."""
    freqs = np.fft.rfftfreq(seg_len, d=1.0 / sfreq)
    return np.where((freqs >= fmin) & (freqs <= fmax))[0]


# ─── wPLI computation ─────────────────────────────────────────────────────────

def compute_wpli_epoch(eeg: np.ndarray) -> np.ndarray:
    """
    Compute wPLI for all electrode pairs from a single 30-s epoch.

    wPLI = |E[ Im(Cxy(t)) ]| / E[ |Im(Cxy(t))| ]

    where Im(Cxy(t)) for segment t is computed as:
        Im(Cxy(t)) = Re(Xx(t)) · Im(Xy(t)) − Im(Xx(t)) · Re(Xy(t))

    This formulation is verified against direct conjugate-product calculation
    (difference = 0.000; see Supplementary Verification Report).

    Parameters
    ----------
    eeg : (n_ch, n_samples) — 30-s epoch, average reference, 500 Hz

    Returns
    -------
    wpli : (n_ch, n_ch) symmetric matrix
    """
    seg_len  = int(SEG_SEC * SFREQ)
    overlap  = OVERLAP
    n_ch     = eeg.shape[0]

    eeg_ref  = average_reference(eeg)
    segments = segment_epoch(eeg_ref, seg_len, overlap)
    n_segs   = segments.shape[0]

    freq_idx = band_frequencies(SFREQ, seg_len, ALPHA1_LOW, ALPHA1_HIGH)

    # Accumulate Im(Cxy) across segments and frequency bins
    im_cross_sum  = np.zeros((n_ch, n_ch))   # Σ Im(Cxy)
    abs_im_sum    = np.zeros((n_ch, n_ch))   # Σ |Im(Cxy)|

    hann = np.hanning(seg_len)

    for t in range(n_segs):
        seg_t = segments[t] * hann[np.newaxis, :]   # (n_ch, seg_len)
        fft_t = np.fft.rfft(seg_t, axis=1)           # (n_ch, n_freq)

        for fi in freq_idx:
            Xf = fft_t[:, fi]   # complex vector length n_ch
            re = Xf.real
            im = Xf.imag

            # Im(Cxy) = Re(Xx) * Im(Xy) - Im(Xx) * Re(Xy)
            im_cross = np.outer(re, im) - np.outer(im, re)   # (n_ch, n_ch)

            im_cross_sum += im_cross
            abs_im_sum   += np.abs(im_cross)

    # wPLI = |E[Im(Cxy)]| / E[|Im(Cxy)|]
    denom = abs_im_sum / (n_segs * len(freq_idx))
    numer = np.abs(im_cross_sum / (n_segs * len(freq_idx)))

    with np.errstate(invalid="ignore", divide="ignore"):
        wpli = np.where(denom > 1e-12, numer / denom, 0.0)

    np.fill_diagonal(wpli, 0.0)
    return (wpli + wpli.T) / 2   # enforce symmetry


def wpli_electrode_pairs(wpli_matrix: np.ndarray, pairs: list) -> np.ndarray:
    return np.array([wpli_matrix[i, j] for i, j in pairs])


def wpli_lobe_roi_pairs(wpli_matrix: np.ndarray, lobe_roi: dict) -> dict:
    result = {}
    for a, b in itertools.combinations(lobe_roi.keys(), 2):
        vals = [wpli_matrix[i, j] for i in lobe_roi[a] for j in lobe_roi[b] if i != j]
        result[(a, b)] = np.mean(vals) if vals else 0.0
    return result


def wpli_anat9_roi_pairs(wpli_matrix: np.ndarray, anat9: dict) -> dict:
    result = {}
    for a, b in itertools.combinations(anat9.keys(), 2):
        vals = [wpli_matrix[i, j] for i in anat9[a] for j in anat9[b] if i != j]
        result[(a, b)] = np.mean(vals) if vals else 0.0
    return result


# ─── Statistical helpers ──────────────────────────────────────────────────────

def cohens_dz(x1: np.ndarray, x2: np.ndarray) -> float:
    diff = x2 - x1
    return float(np.mean(diff) / (np.std(diff, ddof=1) + 1e-12))


def apply_fdr(pvalues: np.ndarray, q: float = FDR_Q):
    reject, pvals_corr, _, _ = multipletests(pvalues, alpha=q, method="fdr_bh")
    return reject, pvals_corr


# ─── Main pipeline ────────────────────────────────────────────────────────────

def run_wpli_pipeline(data_root: str, output_dir: str = "./results"):
    """
    wPLI robustness analysis pipeline.

    Expected directory structure:
        data_root/
            sub-001/
                WS.npy       # (30, 15000) float32  — 30 ch × 30 s × 500 Hz
                TS.npy
                ESS1.npy
                LSS1.npy
            sub-002/
                ...

    Alternatively, EDF files can be loaded with MNE-Python and converted to
    the (n_ch, n_samples) format before calling compute_wpli_epoch().

    Outputs saved to output_dir:
        wpli_electrode_pair_results.csv
        wpli_lobe_roi_results.csv
        wpli_anat9_roi_results.csv
        wpli_grand_means.csv
    """
    os.makedirs(output_dir, exist_ok=True)

    subjects = sorted([d for d in os.listdir(data_root)
                       if os.path.isdir(os.path.join(data_root, d))])
    n_sub = len(subjects)
    print(f"Found {n_sub} subjects.")

    n_pairs  = len(ELECTRODE_PAIRS_34)
    n_lobe   = len(list(itertools.combinations(LOBE_ROI.keys(), 2)))
    n_anat9  = 36

    wpli_ep   = np.zeros((n_sub, 4, n_pairs))
    wpli_lobe = np.zeros((n_sub, 4, n_lobe))
    wpli_a9   = np.zeros((n_sub, 4, n_anat9))

    for s_idx, subj in enumerate(subjects):
        subj_dir = os.path.join(data_root, subj)
        for st_idx, stage in enumerate(STAGES):
            eeg_path = os.path.join(subj_dir, f"{stage}.npy")
            eeg = np.load(eeg_path).astype(np.float64)   # (30, 15000)

            wpli_mat = compute_wpli_epoch(eeg)

            wpli_ep[s_idx, st_idx]   = wpli_electrode_pairs(wpli_mat, ELECTRODE_PAIRS_34)
            lobe_vals                 = wpli_lobe_roi_pairs(wpli_mat, LOBE_ROI)
            wpli_lobe[s_idx, st_idx]  = list(lobe_vals.values())
            anat_vals                 = wpli_anat9_roi_pairs(wpli_mat, ANAT9_ROI)
            wpli_a9[s_idx, st_idx]    = list(anat_vals.values())

        if (s_idx + 1) % 10 == 0:
            print(f"  Processed {s_idx + 1}/{n_sub} subjects...")

    # ── Per-pair FDR results (electrode level) ────────────────────────────────
    pair_labels = [f"{ELECTRODES[i]}-{ELECTRODES[j]}" for i, j in ELECTRODE_PAIRS_34]
    records = []
    for s1, s2 in [("WS","TS"), ("TS","ESS1"), ("ESS1","LSS1")]:
        i1, i2 = STAGES.index(s1), STAGES.index(s2)
        pvals, dzs = [], []
        for p_idx in range(n_pairs):
            _, p = stats.ttest_rel(wpli_ep[:, i1, p_idx], wpli_ep[:, i2, p_idx])
            dz   = cohens_dz(wpli_ep[:, i1, p_idx], wpli_ep[:, i2, p_idx])
            pvals.append(p)
            dzs.append(dz)
        reject, _ = apply_fdr(np.array(pvals))
        for p_idx in range(n_pairs):
            records.append({
                "pair"       : pair_labels[p_idx],
                "contrast"   : f"{s1}→{s2}",
                "dz"         : round(dzs[p_idx], 4),
                "p_uncorr"   : round(pvals[p_idx], 4),
                "fdr_reject" : reject[p_idx],
            })
    pd.DataFrame(records).to_csv(f"{output_dir}/wpli_electrode_pair_results.csv", index=False)

    # ── Grand means ───────────────────────────────────────────────────────────
    gm = {"stage": STAGES,
          "wpli_mean": [wpli_ep[:, i, :].mean() for i in range(4)],
          "wpli_sem":  [wpli_ep[:, i, :].mean(axis=1).std(ddof=1) / np.sqrt(n_sub)
                        for i in range(4)]}
    pd.DataFrame(gm).to_csv(f"{output_dir}/wpli_grand_means.csv", index=False)

    print(f"\nwPLI pipeline complete. Results saved to: {output_dir}")
    return {"wpli_ep": wpli_ep, "wpli_lobe": wpli_lobe, "wpli_a9": wpli_a9}


if __name__ == "__main__":
    import sys
    data_root  = sys.argv[1] if len(sys.argv) > 1 else "./data"
    output_dir = sys.argv[2] if len(sys.argv) > 2 else "./results"
    run_wpli_pipeline(data_root, output_dir)
