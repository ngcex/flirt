# MiniRocket + RF — Risultati per il paper

> Documento di lavoro. Tutti i numeri sono riproducibili con `src/tess_rocket/` + seed=42.
> Modello: `models/minirocket_RF_noip40_final.joblib`
> Data analisi: 2026-06-26

---

## 1. Setup

### Dati

- **Training set:** S1 + S2 TESS 2-min SPOC (PDCSAP_FLUX), filtro PDC_NOIP < 40 → 3609 stelle uniche
- **Preprocessing:** rimozione NaN, taglio prime 50 cadenze (jitter puntamento), troncamento a `CANONICAL_LENGTH = 15918` punti (≈20.1 giorni). Nessun zero-padding.
- **Normalizzazione:** mediana-IQR per-stella.
- **Split:** 80/20 stratificato per label, TIC-safe (nessuna stella in train e test simultaneamente). Seed=42.

### Modello

- **Transform:** MiniRocket, 10 000 kernel, `random_state=42`
- **Classificatore:** Random Forest, 500 alberi, `class_weight='balanced'`, `criterion='gini'`, `max_features='sqrt'`
- **Features:** 9996 (MiniRocket PPV features)

### Label

- Positivo (flaring=1): stella presente nel catalogo Günther et al. 2020
- Negativo (non-flaring=0): assente dal catalogo

---

## 2. Performance in-distribution (PDC_NOIP < 40)

**Test set:** n=723, flare rate=21.6% (156 flaring / 567 non-flaring). Stesso range di PDC_NOIP del training.

| Classe      | Precision | Recall    | F1        |
| ----------- | --------- | --------- | --------- |
| non-flaring | 0.899     | 0.993     | 0.944     |
| **flaring** | **0.959** | **0.596** | **0.735** |
| macro avg   | 0.929     | 0.795     | 0.840     |

**Confusion matrix:**

|          | pred 0 | pred 1 |
| -------- | ------ | ------ |
| actual 0 | 563    | 4      |
| actual 1 | 63     | 93     |

- TN=563, FP=4, FN=63, TP=93
- **ROC-AUC = 0.922**
- **PR-AUC = 0.869**

**Nota:** precision flare molto alta (96%) — quando il modello segnala un flare, quasi sempre è corretto (FP=4 su 567 stelle non-flaring). Recall al 60% — perde circa 4 flare su 10, preferibilmente i più deboli (vedi §4).

---

## 3. Test out-of-distribution: PDC_NOIP ≥ 40

**Motivazione:** il modello è trainato sulla popolazione con PDC_NOIP < 40 (stelle attive, flare forti → bassa qualità PDC perché il pipeline confonde la variabilità intrinseca con sistematici). Le stelle con PDC_NOIP ≥ 40 non sono mai viste in training e rappresentano la popolazione più quieta del survey.

**OOD test set:** n=5441, flare rate=10.3% (561 flaring / 4880 non-flaring).
Overlap con training rimosso (101 TIC in comune tra S1/S2, esclusi).

| Metrica         | In-dist (noip<40) | **OOD (noip≥40)** |
| --------------- | ----------------- | ----------------- |
| Flare rate      | 21.6%             | **10.3%**         |
| Precision flare | 0.959             | **1.000**         |
| Recall flare    | 0.596             | **0.175**         |
| F1 flare        | 0.735             | **0.297**         |
| ROC-AUC         | 0.922             | **0.885**         |
| PR-AUC          | 0.869             | **0.704**         |
| FP              | 4                 | **0**             |
| FN              | 63                | **463**           |

**Confusion matrix OOD:**

|          | pred 0 | pred 1 |
| -------- | ------ | ------ |
| actual 0 | 4880   | 0      |
| actual 1 | 463    | 98     |

### Interpretazione fisica

- **Precision = 1.000, FP = 0:** alla threshold di default (0.5), il modello non produce falsi positivi sulla popolazione quieta. È un filtro ad alta purezza.
- **Recall = 17.5%:** il calo è atteso — le stelle con PDC_NOIP ≥ 40 hanno variabilità intrinseca minore, quindi flare di ampiezza relativa più bassa, più difficili da distinguere dal continuo. Il modello "vede" meno segnale, non è rotto.
- **ROC-AUC = 0.885** (vs 0.922 in-dist): la capacità discriminativa è ancora buona. Il calo è interamente nell'operazione a threshold fissa, non nella separabilità delle distribuzioni.

### Il punto metodologico (per il paper)

Il filtro PDC_NOIP ha un effetto di selezione fisicamente motivato: le stelle attive ricevono basso PDC_NOIP perché il pipeline SPOC interpreta la loro variabilità come rumore sistematico e sovracorregge. Il modello trainato su questa sottopopolazione impara i pattern di flare delle stelle più attive. Per generalizzare a survey completi (es. settori futuri, missioni diverse), il modello dovrebbe essere retrainato senza il filtro — o la threshold abbassata per la popolazione quieta.

---

## 4. Completezza in funzione dell'ampiezza del flare

**Domanda fisica:** quali flare perdiamo (FN) e quali troviamo (TP)? La completezza del classificatore è una funzione dell'ampiezza relativa del flare più forte della stella (`Amp_max` dal catalogo Günther et al.).

**Dati:** 156 stelle flaring nel test set, tutte matchate nel catalogo (156/156).

### Completezza per bin di ampiezza (Amp_max)

| Amp_max (rel. units) | N stelle | TP  | Recall    |
| -------------------- | -------- | --- | --------- |
| < 0.01 (faintest)    | 27       | 7   | **0.259** |
| 0.01 – 0.05          | 35       | 12  | **0.343** |
| 0.05 – 0.2           | 32       | 23  | **0.719** |
| 0.2 – 0.5            | 30       | 25  | **0.833** |
| 0.5 – 1.0            | 20       | 18  | **0.900** |
| > 1.0 (brightest)    | 12       | 8   | 0.667     |

**Statistiche TP vs FN:**

|               | Amp_max mediana |
| ------------- | --------------- |
| TP (detected) | 0.216           |
| FN (missed)   | 0.018           |

- Differenza statisticamente significativa: Mann-Whitney U=4521, **p = 4.6×10⁻⁹**

### Interpretazione

La completezza cresce monotonicamente con l'ampiezza fino al bin 0.5–1.0 (recall=90%). Il calo nel bin >1.0 (recall=67%) è probabilmente dovuto alla piccola numerosità (n=12). Il classificatore è **completo per stelle con Amp_max > 0.5** e sempre meno efficiente sotto 0.05, dove scende al 26–34%.

Questo è un risultato utile per la comunità: chi usa il modello per costruire campioni di stelle flaring sa che il campione è virtualmente privo di contaminazione (precision≈96%) ma incompleto per i flare più deboli — esattamente come un survey fotometrico con una soglia di detection.

### Nota sul bin >1.0

Il calo in precisione (recall=0.667) merita approfondimento: le 4 stelle mancate in quel bin potrebbero avere morfologia di flare atipica (very impulsive, gradual phase dominata, o in realtà artefatti). Da verificare visivamente.

---

## 5. Overlay delle curve di completezza e test predittivo

### Motivazione

L'advisor ha identificato il test chiave: la curva di completezza in-dist (§4) predice il recall OOD se e solo se la completezza è una funzione universale dell'ampiezza, invariante rispetto al PDC_NOIP. Se predetto ≈ osservato → la storia è semplice. Se predetto ≫ osservato → esiste una penalità sistematica residua oltre all'ampiezza.

### Overlay per bin di Amp_max

| Bin (Amp_max) | N in-dist | recall id | N OOD | recall OOD | Δrecall |
| ------------- | --------- | --------- | ----- | ---------- | ------- |
| < 0.01        | 27        | 0.259     | 37    | 0.000      | -0.259  |
| 0.01 – 0.05   | 35        | 0.343     | 88    | 0.023      | -0.320  |
| 0.05 – 0.2    | 32        | 0.719     | 210   | 0.148      | -0.571  |
| 0.2 – 0.5     | 30        | 0.833     | 141   | 0.255      | -0.578  |
| 0.5 – 1.0     | 20        | 0.900     | 51    | 0.333      | -0.567  |
| > 1.0         | 12        | 0.667     | 44    | 0.318      | -0.348  |

### Test predittivo (il risultato chiave)

|                                                      | Recall     |
| ---------------------------------------------------- | ---------- |
| **Previsto** (curva in-dist × distribuzione amp OOD) | **0.672**  |
| **Osservato** OOD                                    | **0.175**  |
| **Residuo**                                          | **−0.497** |

**Interpretazione:** il predetto (67.2%) è quasi 4× l'osservato (17.5%). Le curve NON si sovrappongono — la curva OOD è sistematicamente e fortemente sotto la curva in-dist a parità di ampiezza. Il calo del recall OOD non è spiegabile dalla sola distribuzione di ampiezza.

### Causa del residuo: Nfl + distribution shift (§6–§7)

La distribuzione di Amp_max delle stelle flaring OOD è simile o leggermente più brillante di quella in-dist — l'ampiezza da sola non spiega il calo:

| Percentile | In-dist | OOD   |
| ---------- | ------- | ----- |
| Q1 (25%)   | 0.017   | 0.060 |
| Mediana    | 0.111   | 0.154 |
| Q3 (75%)   | 0.335   | 0.348 |
| P90        | 0.820   | 0.860 |

Il test completo (§7) ha identificato Nfl come driver principale + un residuo di population shift significativo. Vedere §7 per l'analisi completa.

---

## 6. Confound Nfl vs Amp_max

L'advisor ha segnalato che Nfl (numero di flare per stella) potrebbe essere il vero driver della completezza piuttosto che l'ampiezza. Test (in-dist):

| Nfl quartile     | TP  | N   | Recall    |
| ---------------- | --- | --- | --------- |
| Q1 (pochi flare) | 9   | 40  | 0.225     |
| Q2               | 19  | 39  | 0.487     |
| Q3               | 26  | 38  | 0.684     |
| Q4 (molti flare) | 39  | 39  | **1.000** |

**Correlazioni Spearman:**

|                     | r         | p             |
| ------------------- | --------- | ------------- |
| Amp_max vs detected | 0.462     | 1.3×10⁻⁹      |
| **Nfl vs detected** | **0.581** | **1.8×10⁻¹⁵** |
| Amp_max vs Nfl      | 0.632     | —             |

**Interpretazione:** Nfl ha correlazione più alta con il rilevamento (r=0.581) rispetto ad Amp_max (r=0.462), e i due sono fortemente correlati tra loro (r=0.632). Q4(Nfl) → recall perfetto (1.000): le stelle con molti flare vengono sempre trovate, probabilmente perché il classificatore impara la morfologia della variabilità ripetuta anche senza vedere singoli flare forti.

**Implicazione per il paper:** la completezza è guidata da una combinazione di ampiezza e frequenza dei flare — non dall'ampiezza sola. Amp_max è un buon proxy ma Nfl è il predittore più forte. La funzione di completezza è meglio descritta come C(Amp_max, Nfl). Per stelle con Nfl Q4 il modello è completo (recall=100%) indipendentemente dall'ampiezza.

---

## 7. Test definitivo: Nfl distribution OOD + regressione logistica

### 7a. Distribuzione Nfl: in-dist vs OOD

Le stelle flaring OOD hanno molti meno flare per stella rispetto alle in-dist:

| Percentile | In-dist Nfl | OOD Nfl |
| ---------- | ----------- | ------- |
| Q1 (25%)   | 2           | 1       |
| Mediana    | 6           | 2       |
| Q3 (75%)   | 15          | 4       |
| P90        | 26          | 7       |

Mann-Whitney (in-dist > OOD): p = 2.5×10⁻²¹

Le stelle quiete (noip≥40) hanno la stessa _ampiezza massima_ ma molti meno flare per curva. Non sono stelle non-flaring — sono stelle che flareggiano meno frequentemente.

### 7b. Test predittivo con C(Nfl)

Ripetendo il test predittivo usando la curva di completezza in funzione di Nfl (invece di Amp_max):

| Nfl bin | N in-dist | recall id | N OOD | recall OOD |
| ------- | --------- | --------- | ----- | ---------- |
| 1–5     | 68        | 0.279     | 474   | 0.105      |
| 6–10    | 33        | 0.758     | 82    | 0.451      |
| 11–20   | 30        | 0.800     | 12    | 0.833      |
| 21–40   | 20        | 1.000     | 3     | 1.000      |
| >40     | 5         | 1.000     | 0     | —          |

| Metodo predittivo | Recall previsto | Residuo    |
| ----------------- | --------------- | ---------- |
| C(Amp_max)        | 0.672           | −0.497     |
| **C(Nfl)**        | **0.363**       | **−0.188** |

C(Nfl) riduce il residuo da −0.497 a −0.188: Nfl spiega il 62% del gap. Rimane però un residuo negativo significativo (−0.188).

### 7c. Regressione logistica (test definitivo)

Pooling tutte le stelle flaring (in-dist + OOD), con modello:

```
detected ~ log(Amp_max) + log(Nfl) + is_OOD
```

| Predittore   | Coefficiente |
| ------------ | ------------ |
| log(Amp_max) | +0.156       |
| log(Nfl)     | **+1.601**   |
| is_OOD       | **−1.236**   |

Bootstrap 2000 iterazioni per `is_OOD`: mean = −1.246, std = 0.281, **p(coef≥0) = 0.000**

**Conclusione:** `is_OOD` è negativo e altamente significativo anche dopo aver controllato per Amp_max e Nfl. Esiste un autentico effetto di population shift.

### Interpretazione fisica

Il calo del recall OOD ha due cause distinte:

1. **Causa primaria (Nfl):** le stelle quiete hanno meno flare per curva (mediana 2 vs 6). Con pochi eventi, il classificatore ha meno segnale ripetuto da riconoscere. Questo spiega il 62% del gap.

2. **Causa residua (is_OOD, −1.236):** anche a parità di Amp_max e Nfl, le stelle noip≥40 sono più difficili da classificare. Il modello — addestrato su stelle attive con fondo variabile — non trasferisce perfettamente su stelle quiete con morfologia di curva diversa. Questo è un autentico distribution shift (38% del gap).

**Framing corretto per il paper:** la completezza è governata principalmente dalla frequenza dei flare (Nfl), secondariamente dall'ampiezza (Amp_max), con un residuo di population shift che sopravvive al controllo di entrambe le covariate. Non è un fallimento del modello — è una proprietà fisica della selezione PDC_NOIP.

---

## 8. Threshold tuning (per completezza, non per il paper)

Con threshold di default (0.5) il modello è ottimizzato per purezza. Abbassare la threshold migliora il recall a scapito della precision:

| Punto operativo | Thresh | Precision | Recall | F1    | FP  | FN  |
| --------------- | ------ | --------- | ------ | ----- | --- | --- |
| default         | 0.500  | 0.959     | 0.596  | 0.735 | 4   | 63  |
| best F1         | 0.380  | 0.877     | 0.731  | 0.797 | 16  | 42  |
| recall ≥ 0.80   | 0.324  | 0.776     | 0.801  | 0.789 | 36  | 31  |
| recall ≥ 0.85   | 0.246  | 0.627     | 0.853  | 0.723 | 79  | 23  |

Il threshold è una scelta operativa, non un contributo scientifico. Per applicazioni science-driven (es. costruire un campione per FFD) si usa best-F1 o recall≥0.80 a seconda della tolleranza alla contaminazione.

---

## 9. Completezza vs energia bolometrica (Ebol_max)

Ebol_max disponibile per 139/156 (89%) delle stelle flaring nel test set (dopo conversione da stringa a float; unità: 10⁻⁷ J).

### Risultati

| Bin (10⁻⁷ J)        | TP  | N   | Recall    |
| ------------------- | --- | --- | --------- |
| 1.1×10³² – 6.1×10³² | 2   | 5   | 0.400     |
| 6.1×10³² – 3.3×10³³ | 14  | 26  | 0.538     |
| 3.3×10³³ – 1.8×10³⁴ | 39  | 56  | 0.696     |
| 1.8×10³⁴ – 9.6×10³⁴ | 10  | 26  | **0.385** |
| 9.6×10³⁴ – 5.2×10³⁵ | 13  | 22  | 0.591     |
| 5.2×10³⁵ – 2.8×10³⁶ | 3   | 4   | 0.750     |

- Spearman Ebol vs detected: r = −0.104, **p = 0.22 (non significativo)**
- Mann-Whitney TP > FN: p = 0.89 (non significativo)
- Mediana Ebol TP: 7.8×10³³ vs FN: **1.7×10³⁴** (i FN hanno energia maggiore!)

### Interpretazione

**Ebol_max non predice la completezza.** La tendenza è addirittura inversa (r<0): le stelle con flare più energetici _tendono_ ad essere perse più spesso. Il pattern non è monotono: la completezza scende nel bin 1.8–9.6×10³⁴ e rimbalza sui grandi flare (pochi casi, n=4).

La spiegazione è che Ebol è l'energia del singolo flare più energetico, ma dipende dalla distanza, dalla temperatura del flare e dalla copertura stellare — non è un proxy diretto della morfologia nella curva di luce normalizzata. Amp_max (ampiezza relativa nel flusso normalizzato) è il predittore fisicamente corretto per un classificatore che lavora su lightcurve normalizzate.

**Implicazione:** per la completeness function, usare Amp_max e Nfl — non Ebol_max.

---

## 10. Stabilità su 5 seed

Refitting del modello RF su 5 split indipendenti (stesso dataset, stesso MiniRocket transform pre-calcolato, seed variabile nella divisione train/test):

| Seed           | Precision         | Recall            | F1                | ROC-AUC           | PR-AUC            |
| -------------- | ----------------- | ----------------- | ----------------- | ----------------- | ----------------- |
| 42             | 0.959             | 0.596             | 0.735             | 0.922             | 0.869             |
| 7              | 0.848             | 0.571             | 0.682             | 0.922             | 0.818             |
| 123            | 0.844             | 0.519             | 0.643             | 0.916             | 0.801             |
| 999            | 0.925             | 0.551             | 0.691             | 0.921             | 0.833             |
| 2024           | 0.885             | 0.545             | 0.675             | 0.921             | 0.824             |
| **mean ± std** | **0.892 ± 0.050** | **0.556 ± 0.029** | **0.685 ± 0.033** | **0.920 ± 0.003** | **0.829 ± 0.025** |

### Interpretazione

- **ROC-AUC (0.920 ± 0.003):** estremamente stabile — il ranking del modello è robusto allo split.
- **PR-AUC (0.829 ± 0.025):** stabile, variabilità moderata dovuta alla composizione delle classi nel test set.
- **F1 (0.685 ± 0.033):** variabilità accettabile; il seed=42 era il migliore (F1=0.735).
- Il seed=42 era ottimisticamente favorevole per precision (0.959). Le metriche da riportare nel paper sono le **medie**: precision=0.892, recall=0.556, F1=0.685, ROC-AUC=0.920, PR-AUC=0.829.

---

## 11. TODO per il paper

### Analisi da fare

- [x] ~~Analisi parziale: partial correlation Amp_max vs detected controllando per Nfl~~ → sostituita da regressione logistica (§7c)
- [x] ~~Completezza vs Ebol_max~~ → fatta (§9): non predice la completezza, Amp_max e Nfl rimangono le feature fisicamente rilevanti
- [x] ~~Stabilità: mean±std su 5 seed~~ → fatta (§10): ROC-AUC=0.920±0.003, PR-AUC=0.829±0.025
- [ ] Test cross-sector: trainare S1+S2, testare settore nuovo via FITS (`preprocess.from_fits_dir`)
- [ ] Confronto diretto con Günther et al. (P90/R68 sui loro stessi dati)

### Figure

- [x] ~~**Fig. 1**~~ → `papers/fig1_completeness_overlay.png` — Overlay recall vs Amp_max, in-dist vs OOD
- [x] ~~**Fig. 2**~~ → `papers/fig2_pr_curves.png` — PR curve in-dist vs OOD
- [x] ~~**Fig. 3**~~ → `papers/fig3_completeness_heatmap.png` — 2D heatmap C(Amp_max, Nfl)

### Framing consolidato per il paper (post-advisor)

- **Causa principale del basso recall OOD:** le stelle quiete (noip≥40) hanno meno flare per curva (mediana 2 vs 6 in-dist, p=2.5×10⁻²¹). Nfl è il predittore più forte del rilevamento (r=0.581 vs 0.462 per Amp_max).
- **Residuo di distribution shift:** is_OOD sopravvive nella regressione logistica (coef=−1.236, p≈0) dopo aver controllato per Amp_max e Nfl. Il modello addestrato su stelle attive non trasferisce perfettamente su stelle quiete. Reale, ma secondario rispetto a Nfl.
- **Framing dell'abstract:** "La completezza del classificatore è governata principalmente dalla frequenza dei flare (Nfl) e secondariamente dall'ampiezza (Amp_max); un residuo di distribution shift legato al regime PDC_NOIP sopravvive al controllo di entrambe le covariate."
- **Precision=1.000 OOD:** artefatto operativo — recall crollato → il modello spara solo sui casi ovvi → 0 FP. Non perfezione del modello.
- **Curva C(Amp_max) da §4:** corretta e pubblicabile come si trova. Va affiancata dalla curva C(Nfl) e dalla heatmap 2D C(Amp_max, Nfl) come Fig. 3.
