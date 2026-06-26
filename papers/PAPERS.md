# Paper Library — TESS Flare Classification with MiniROCKET

Papers relevant to the project: stellar flare detection in TESS data using ROCKET-family time series classifiers.

---

## Dataset / Ground Truth

### Günther et al. 2020

**File:** `Gunther2020_TESS_Flare_Catalog_S1S2.pdf`
**arXiv:** 1901.00443 | **Journal:** AJ 159, 60 (2020)
**Title:** Stellar Flares from the First TESS Data Release: Exploring a New Sample of M Dwarfs

The **ground truth for our project**. Analyzes all 24,809 stars observed at 2-min cadence in TESS Sectors 1+2. Uses `allesfitter` (Bayesian model selection) + visual inspection to identify 1,228 flaring stars producing 8,695 flares total. 673 are M dwarfs. The largest superflare brightened a star by 16.1×. Finds that fast-rotating M dwarfs flare most frequently, and flare amplitude is independent of rotation period.

**How we use it:** `target=1` for the 1,228 TICs in this catalog, `target=0` for all others in S1+S2. This defines our binary classification problem.

**Key numbers:** 24,809 stars total → 9,678 in our JSON (subset with 2-min data) → 3,981 after PDC_NOIP<40 filter → 1,228 labeled flaring (prevalence ~14% unfiltered, ~24% filtered).

---

## ROCKET-Family Methods

### ROCKET — Dempster et al. 2019

**File:** `ROCKET_Random_Convolutional_Kernels_Dempster2020.pdf`
**arXiv:** 1910.13051 | **Venue:** ECML PKDD 2020
**Title:** ROCKET: Exceptionally Fast and Accurate Time Series Classification Using Random Convolutional Kernels

The original method. Transforms time series using 10,000 random convolutional kernels (random length, dilation, bias, padding). Extracts two features per kernel: PPV (proportion of positive values) and max. Trains a linear classifier (Ridge or Logistic) on the 20,000 features. Achieves state-of-the-art accuracy on 85 UCR benchmark datasets, ranking 1st. Orders of magnitude faster than comparable methods.

**Key insight for flares:** PPV naturally captures spike presence — a kernel with negative bias on a flare-free star gives PPV≈0; on a flaring star the flare spike pushes values positive, increasing PPV. No domain-specific feature engineering needed.

**Why not our primary:** non-deterministic (random kernels), slower than MiniROCKET. Use as **comparison baseline** in the paper.

---

### MiniROCKET — Dempster et al. 2020

**File:** `MiniROCKET_Dempster2020.pdf`
**arXiv:** 2012.08791 | **Venue:** KDD 2021
**Title:** MiniRocket: A Very Fast (Almost) Deterministic Transform for Time Series Classification

**Our primary method.** Reformulates ROCKET using a small, fixed set of kernels with deterministic dilation patterns. Up to **75× faster than ROCKET** on larger datasets. Achieves essentially the same accuracy (matches ROCKET's rank-1 position on 109 UCR datasets). Uses PPV only (not max). Almost fully deterministic — only the bias values are random, making results highly reproducible across runs.

**Why our primary:**

- 75× speed advantage → training in ~8 min vs hours for ROCKET at our scale
- Near-deterministic → paper reproducibility
- Same accuracy as ROCKET
- Authors explicitly recommend Ridge classifier
- Already implemented in `aeon` with Numba parallel JIT

**Key figure:** Transform time plot (Fig. 2) shows MiniROCKET is 10–100× faster than ROCKET across all 109 UCR datasets.

---

### MultiROCKET — Tan et al. 2022

**File:** `MultiROCKET_Tan2022.pdf`
**arXiv:** 2102.00457
**Title:** MultiRocket: Multiple Pooling Operators and Transformations for Fast and Effective Time Series Classification

Extends MiniROCKET with **multiple pooling operators** (PPV + MPV + MPVD + MIPV + others = 6 total) and applies transformations to **first-order differences** of the input series in addition to the raw series. Significantly more accurate than MiniROCKET on UCR benchmarks, competitive with HIVE-COTE 2.0 while being orders of magnitude faster.

**For our project:** The first-difference transformation is interesting for flare detection — flare onset = sharp positive derivative, flare decay = negative derivative. Could capture temporal asymmetry better than PPV alone. Worth considering as an upgrade after the baseline paper is solid.

**Status:** Not yet implemented. Consider for Project 2 (benchmark paper).

---

### HYDRA — Dempster et al. 2022

**File:** `HYDRA_Dempster2023.pdf`
**arXiv:** 2203.13652
**Title:** Hydra: Competing Convolutional Kernels for Fast and Accurate Time Series Classification

Bridges dictionary methods and ROCKET-family methods using **competing convolutional kernels** — kernels are organized in groups where the "winner" (highest activation) is identified via softmax-like competition. More accurate than dictionary methods (cBOSS, WEASEL, TDE), faster than HIVE-COTE. Can be combined with MultiROCKET for further improvement.

**For our project:** HYDRA's competition mechanism may handle the heavy-tailed flare morphology better than pure PPV, since it explicitly models which pattern is dominant at each time step. Candidate for Project 2 benchmark comparison.

**Status:** Not yet implemented.

---

### HDC-MiniROCKET — Schlegel et al. 2022

**File:** `HDC-MiniROCKET_Explicit_Time_Encoding_in_Time_Series_Classification_with_Hyperdimensional_Computing.pdf`
**Venue:** IJCNN 2022
**Title:** Explicit Time Encoding in Time Series Classification with Hyperdimensional Computing

Combines MiniROCKET with **Hyperdimensional Computing (HDC/VSA)** to add explicit temporal position encoding to the kernel features. Standard MiniROCKET's PPV pooling is permutation-invariant within a kernel's receptive field — it counts how often a pattern appears but not _when_. HDC-MiniROCKET encodes both pattern presence and temporal location, improving classification on datasets where timing matters.

**For our project:** Highly relevant. Stellar flares have temporal structure (impulsive rise, exponential decay) and timing information (flare position within the sector) could improve recall. The rise phase occurs early in the flare, decay later — temporal encoding could distinguish these from instrumental artifacts that have different temporal profiles.

**Status:** This is a key paper for extending beyond baseline MiniROCKET. Could be the central contribution of Project 2.

---

## Comparison Table: ROCKET Family

| Method             | Speed vs ROCKET | Accuracy (UCR)           | Deterministic | Pooling     | First-diff | For us               |
| ------------------ | --------------- | ------------------------ | ------------- | ----------- | ---------- | -------------------- |
| **ROCKET**         | 1× (baseline)   | rank ~1 on 85 datasets   | No            | PPV + max   | No         | Comparison baseline  |
| **MiniROCKET**     | **75× faster**  | same as ROCKET           | Almost        | PPV only    | No         | **Primary method**   |
| **MultiROCKET**    | ~10× faster     | better than MiniROCKET   | Almost        | 6 operators | Yes        | Project 2 upgrade    |
| **HYDRA**          | ~5× faster      | better than dict methods | No            | competition | No         | Project 2 comparison |
| **HDC-MiniROCKET** | ~MiniROCKET     | better on temporal tasks | Almost        | PPV + HDC   | No         | Project 2 extension  |

---

## Literature Gap — Why This Project is Original

As of June 2026, **no published paper applies MiniROCKET (or ROCKET) to TESS stellar flare classification**. The closest existing work:

- Günther et al. 2020: uses `allesfitter` + visual inspection (no ML classifier)
- Howard & MacGregor 2022: CNN-based flare _morphology_ study, not sector-wide classification
- Feinstein et al. 2020 (`altaipony`): threshold-based flare finder, not ML
- Jackman et al. 2021: flare catalog compilation, no ML

The ROCKET-family has been applied to UCR/UEA benchmark datasets (all general-purpose), but **not to any astrophysical time series problem** in the published literature. This constitutes a clear novelty claim for both papers:

- **Project 1 (FLAIR):** First application of MiniROCKET to TESS stellar flare classification, trained on Günther et al. 2020 labels, generalized to new sectors.
- **Project 2 (Benchmark):** First systematic benchmark of ROCKET-family methods on astrophysical time series, establishing which method best handles the specific characteristics of stellar photometry (non-stationary, heavy-tailed, rare transients, long series ~15k points).

---

## Papers To Add (Future)

- Vida et al. 2021 — flare detection algorithm comparison
- Tu et al. 2021 — CNN for TESS flare classification (check if exists)
- Any 2023-2025 paper applying transformers to TESS lightcurves
- HYDRA+MultiROCKET combined paper (Dempster et al. 2024, if published)
