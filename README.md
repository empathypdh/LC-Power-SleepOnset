# LC-Power-SleepOnset

**Alpha-1 Spectral Power and Lagged Coherence at Sleep Onset — Representation-Matched Analysis Framework**

> Park DH. *Temporal Offset Between Alpha-1 Power and Lagged Coherence at Sleep Onset: Early Power Decline and Delayed Connectivity Collapse.*  
> Clinical Neurophysiology Practice, 2026. [Under Review]  
> Corresponding author: dhpark@kuh.ac.kr

---

## Overview

This repository provides a **representation-matched framework** to analyse local spectral activity and large-scale network synchrony from the exact same electrophysiological representation. By extracting both spectral power and connectivity (LC, wPLI) from identical cross-spectral matrices, this framework enables direct dissociation of power and connectivity dynamics without methodological confounds.

---

## Repository Contents

| File | Description |
|:---|:---|
| `lc_power_pipeline.py` | Alpha-1 power and lagged coherence (LC) computation; includes three-level FDR analysis (Electrode, Lobe, ROI) |
| `wpli_pipeline.py` | Weighted phase lag index (wPLI) computation for post-hoc robustness against volume conduction |
| `bootstrap_ci.py` | Bootstrap 95% confidence intervals for Cohen's *d*z (10,000 resamples, seed = 42) |
| `verification.R` | Independent R re-implementation; confirmed zero discrepancy (≤ 0.003) for all reported values |

---

## Methods Summary

- **Participants**: 61 healthy adults (34 M / 27 F; 27.2 ± 3.0 yr)  
- **EEG**: 30-channel, 10–20 system, 500 Hz, linked mastoid reference  
- **Stages**: WS → TS → ESS1 → LSS1 (30-s epochs)  
- **Primary Measures**: Alpha-1 (8–10 Hz) spectral power and lagged coherence (LC)  
- **Multi-level validation**:  
  1. Electrode-pair level (34 pairs)  
  2. Lobe ROI level (5 regions)  
  3. Anatomical 9-ROI level (36 pairs)  
- **Statistics**: Paired *t*-tests, Cohen’s *d*z, BH-FDR (q < 0.05)  

---

## Primary Results (Grand Mean Summary)

| Measure | WS → TS (Transition Entry) | TS → ESS1 (Sleep Entry) |
|:---|:---:|:---:|
| **Absolute power** | −0.76 [−1.00, −0.52]** | −0.83 [−1.09, −0.57]** |
| **Relative power** | −0.55** | −1.31** |
| **Lagged coherence** | +0.27 [−0.02, +0.56]‡ | −0.87 [−1.12, −0.62]** |
| **wPLI** | +0.13§ | −0.53** |

**Note**: ** BH-FDR confirmed.  
‡ Grand mean p = 0.042; 0/34 electrode pairs survived FDR.  
§ Robustness check confirmed delayed collapse.

---

## Important Interpretation Note

The temporal offset conclusion rests on the asymmetry of change: alpha-1 power exhibits a robust and significant decline at WS→TS, whereas global network synchrony (LC/wPLI) remains statistically stable until TS→ESS1. The small LC fluctuation at WS→TS (confidence interval includes zero) is treated as hypothesis-generating only.

---

## Data Availability

The processed statistical results and analysis code are fully provided in this repository.  
All analysis code and processed results correspond directly to the values reported in the manuscript.

Raw EEG data are not publicly shared due to IRB restrictions and participant privacy. De-identified data may be available upon reasonable scientific request, subject to institutional approval.

---

## Citation

```bibtex
@article{park2026temporal,
  title={Temporal Offset Between Alpha-1 Power and Lagged Coherence at Sleep Onset},
  author={Park, Doo-Heum},
  journal={Clinical Neurophysiology Practice},
  year={2026},
  note={Under Review}
}