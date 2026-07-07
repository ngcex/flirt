# FLIRT — Flare Identification via Rocket Transform [DRAFT]

Mission-wide stellar flare pipeline for TESS Sectors 1–96:
MiniRocket (ROCKET family) + Random Forest triage → AltaiPony event detection.

**Paper:** _FLIRT: Flare Identification via Rocket Transform — a mission-wide TESS stellar flare pipeline and catalogue across 96 sectors_ [DRAFT] — N. G. Cesare (Gruppo Astrofili Catanesi "Guido Ruggieri", Catania, Italy) — submitted to MNRAS.

**Catalogue:** `data/processed/flare_events_S1-96.parquet` (232,187 robust flare events,
97,459 denominator stars)

---

## Quick start

```bash
# Install uv (if needed)
curl -LsSf https://astral.sh/uv/install.sh | sh

# Clone and set up environment (all dependencies pinned in uv.lock)
git clone https://github.com/ngcex/flirt
cd flirt
uv sync

# Classify a single sector (streams FITS from STScI S3 — no local download)
uv run python run_scale_classify_s3.py --sectors 1 --workers 8
```

No raw FITS files are stored locally. The scripts stream light curves
directly from the public STScI S3 bucket (`s3://stpubdata/tess/public/tid/`),
requiring only an internet connection.

---

## Repository layout

```
├── src/tess_rocket/          # Python package (data.py, model.py, preprocess.py)
├── run_scale_classify_s3.py  # Mission-wide MiniRocket classification (S3 streaming)
├── run_scale_classify.py     # Alternative: uses lightkurve/MAST download
├── run_altaipony_scale.py    # AltaiPony event-level flare detection on pred=1 stars
├── run_purity_estimation.py  # False-positive rate estimation (catalog purity)
├── run_s29_cross.py          # Cross-sector generalisation test (Sector 29)
├── run_yang_cvz.py           # OOD test: Yang et al. 2023 CVZ-North (S14–S26)
├── scripts/
│   ├── injection_recovery.py # Injection-recovery experiment (Fig 4)
│   └── sigma_clip_baseline.py# Sigma-clip baseline comparison (Fig 3)
├── notebooks/
│   ├── minirocket.ipynb      # MiniRocket training on S1–S2 (Tables 1–3, Fig 1–2)
│   └── rocket.ipynb          # ROCKET ablation
├── models/
│   └── minirocket_RF_cross_sector.joblib  # Trained model (16 MB)
├── data/
│   ├── catalogs/             # Reference catalogs (Yang 2023 tables)
│   └── processed/
│       ├── flare_events_S1-96.parquet        # 232,187 flare events
│       └── flare_events_S1-96_stars.parquet  # 97,459 denominator rows
├── papers/main.tex           # MNRAS paper source
├── pyproject.toml            # Dependencies (uv/hatch)
└── uv.lock                   # Pinned environment
```

---

## Pipeline: script → paper output

| Step                         | Script                           | Output file                                | Paper               |
| ---------------------------- | -------------------------------- | ------------------------------------------ | ------------------- |
| 1. Train classifier          | `notebooks/minirocket.ipynb`     | `models/minirocket_RF_cross_sector.joblib` | Tables 1–3, Fig 1–2 |
| 2. Mission-wide classify     | `run_scale_classify_s3.py`       | `scale_s3_S1-96.parquet`                   | Table 4             |
| 3. Sigma-clip baseline       | `scripts/sigma_clip_baseline.py` | stdout metrics                             | Fig 3               |
| 4. Injection-recovery        | `scripts/injection_recovery.py`  | stdout + plots                             | Fig 4               |
| 5. AltaiPony event detection | `run_altaipony_scale.py`         | `flare_events_S1-96.parquet`               | Tables 5–6, Fig 5   |
| 6. Purity estimation         | `run_purity_estimation.py`       | `purity_fp_sample.parquet`                 | §6.1                |
| 7. Cross-sector test         | `run_s29_cross.py`               | `sector29_cross_results.parquet`           | Fig 6               |
| 8. OOD test (CVZ-N)          | `run_yang_cvz.py`                | `yang_cvz_results.parquet`                 | Fig 6               |

All classification scripts checkpoint atomically and are safe to kill and resume.

---

## Data availability

| Artifact                    | Location                                          | Size   |
| --------------------------- | ------------------------------------------------- | ------ |
| Flare event catalogue       | `data/processed/flare_events_S1-96.parquet`       | 17 MB  |
| Denominator star list       | `data/processed/flare_events_S1-96_stars.parquet` | 644 KB |
| Trained MiniRocket+RF model | `models/minirocket_RF_cross_sector.joblib`        | 16 MB  |

Raw TESS light curves are not redistributed. They are streamed on demand
from the public STScI S3 bucket — no registration or credentials required.

---

## Environment

Python ≥ 3.10. All dependencies are pinned in `uv.lock`.

Key packages: `aeon` (MiniRocket transform), `scikit-learn` (Random Forest),
`lightkurve` (MAST access), `altaipony` (flare event detection).

AltaiPony must be installed in a separate venv due to its
`astropy` version constraints:

```bash
python3 -m venv /tmp/altaipony_venv
/tmp/altaipony_venv/bin/pip install altaipony
```

Steps 1–4 and 6–8 run in the main `uv` environment.
Step 5 (`run_altaipony_scale.py`) uses the altaipony venv.

---

## Citation

If you use this catalogue or code, please cite:

```bibtex
@article{cesare2025flirt,
  author  = {Cesare, N. G.},
  title   = {{FLIRT}: Flare Identification via Rocket Transform ---
             a mission-wide {TESS} stellar flare pipeline and catalogue
             across 96 sectors},
  journal = {Monthly Notices of the Royal Astronomical Society},
  year    = {2025},
  note    = {submitted}
}
```

---

## License

Code: MIT License — see [LICENSE](LICENSE).
Catalogue data: [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).
