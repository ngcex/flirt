"""
Generate E_bol distribution figure and Teff demographics for the paper.
Outputs:
  papers/fig7_ebol_dist.png  — E_bol histogram (log scale)
  papers/fig8_teff_dist.png  — Teff distribution of 18,577 flaring stars
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.ticker as ticker

plt.rcParams.update(
    {
        "font.family": "serif",
        "font.size": 11,
        "axes.labelsize": 12,
        "axes.titlesize": 12,
        "figure.dpi": 150,
    }
)

ev = pd.read_parquet("data/processed/flare_events_S1-96_ebol.parquet")
tic = pd.read_parquet("data/processed/tic_stellar_params.parquet")

# Clean: positive ed_rec, positive e_bol, DWARF + Teff <= 7000K for "magnetic" sample
ev_clean = ev[(ev["ed_rec"] > 0) & (ev["e_tess_erg"] > 0)].copy()
ev_dwarf = ev_clean[
    (ev_clean["lumclass"] == "DWARF") & (ev_clean["Teff"] <= 7000)
].copy()

print(f"All events with E_bol: {len(ev_clean):,}")
print(f"DWARF Teff<=7000 events: {len(ev_dwarf):,}")
print(
    f"E_bol range (DWARF): {ev_dwarf['e_tess_erg'].min():.2e} – {ev_dwarf['e_tess_erg'].max():.2e} erg"
)
print(f"Median E_bol (DWARF): {ev_dwarf['e_tess_erg'].median():.2e} erg")

# ── Figure 7: E_bol distribution ─────────────────────────────────────────────
fig, ax = plt.subplots(figsize=(5.5, 4))

log_e = np.log10(ev_dwarf["e_tess_erg"].dropna())
bins = np.arange(log_e.min() - 0.25, log_e.max() + 0.5, 0.25)

ax.hist(log_e, bins=bins, color="#2166ac", alpha=0.85, edgecolor="white", linewidth=0.3)

ax.set_xlabel(r"$\log_{10}(E_\mathrm{TESS}\ [\mathrm{erg}])$")
ax.set_ylabel("Number of events")
ax.set_title(
    f"TESS-band flare energy distribution\n"
    f"({len(ev_dwarf):,} events, DWARF stars, $T_\\mathrm{{eff}} \\leq 7000$~K)"
)
ax.set_yscale("log")
ax.yaxis.set_major_formatter(ticker.LogFormatterSciNotation())
ax.grid(axis="y", alpha=0.3, linestyle="--")

# Mark median
med = np.median(log_e)
ax.axvline(
    med,
    color="#d6604d",
    linestyle="--",
    linewidth=1.5,
    label=f"Median $= 10^{{{med:.1f}}}$ erg",
)
ax.legend(fontsize=10)

plt.tight_layout()
plt.savefig("papers/fig7_ebol_dist.png", dpi=150, bbox_inches="tight")
plt.close()
print("Saved fig7_ebol_dist.png")

# ── Figure 8: Teff distribution of flaring stars ─────────────────────────────
tic_flaring = tic[tic["Teff"].notna()].copy()
tic_flaring["Teff"] = pd.to_numeric(tic_flaring["Teff"], errors="coerce")

fig, ax = plt.subplots(figsize=(5.5, 4))

bins_teff = np.arange(2000, 10001, 250)
ax.hist(
    tic_flaring["Teff"].dropna(),
    bins=bins_teff,
    color="#4dac26",
    alpha=0.85,
    edgecolor="white",
    linewidth=0.3,
    label=f"All ({tic_flaring['Teff'].notna().sum():,} stars with $T_\\mathrm{{eff}}$)",
)

ax.set_xlabel(r"$T_\mathrm{eff}$ [K]")
ax.set_ylabel("Number of flaring stars")
ax.set_title(
    f"Teff distribution of {len(tic):,} flaring stars\n" f"(from TESS Input Catalog)"
)
ax.set_yscale("log")
ax.yaxis.set_major_formatter(ticker.LogFormatterSciNotation())
ax.grid(axis="y", alpha=0.3, linestyle="--")

# Spectral type boundaries (approximate Teff) — label to the LEFT of each line
sp_bounds = {"M": 3900, "K": 5200, "G": 6000, "F": 7500}
for sp, teff_bound in sp_bounds.items():
    ax.axvline(teff_bound, color="gray", linestyle=":", linewidth=0.8, alpha=0.6)
    ax.text(
        teff_bound - 80, 2000, sp, fontsize=9, color="gray", va="bottom", ha="right"
    )

plt.tight_layout()
plt.savefig("papers/fig8_teff_dist.png", dpi=150, bbox_inches="tight")
plt.close()
print("Saved fig8_teff_dist.png")

# ── Print demographics for paper text ────────────────────────────────────────
print("\n--- Teff demographics (flaring stars with Teff from TIC) ---")
teff = tic_flaring["Teff"].dropna()
bins_sp = [0, 3900, 5200, 6000, 7500, 50000]
labels_sp = [
    "M (≤3900K)",
    "K (3900-5200K)",
    "G (5200-6000K)",
    "F (6000-7500K)",
    "A/hotter (>7500K)",
]
counts = pd.cut(teff, bins=bins_sp, labels=labels_sp).value_counts().sort_index()
total = len(teff)
for label, count in counts.items():
    print(f"  {label}: {count:,} ({100*count/total:.1f}%)")
print(f"  Total with Teff: {total:,} / {len(tic):,} ({100*total/len(tic):.1f}%)")

print("\n--- E_bol summary (DWARF, Teff<=7000K) ---")
log_e_all = np.log10(ev_dwarf["e_tess_erg"].dropna())
print(f"  N events: {len(log_e_all):,}")
print(f"  log E_bol 5th pct: {np.percentile(log_e_all, 5):.2f}")
print(f"  log E_bol median:  {np.percentile(log_e_all, 50):.2f}")
print(f"  log E_bol 95th:    {np.percentile(log_e_all, 95):.2f}")
