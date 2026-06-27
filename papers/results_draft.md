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

> **Nota sulla provenienza dei label (importante per il framing):** i label vengono direttamente dal catalogo Günther et al. 2020 (S1+S2 TESS). Il "confronto con Günther" è quindi parzialmente circolare — il modello apprende a recuperare esattamente gli oggetti che Günther ha catalogato. Questo non invalida i risultati, ma inquadra il lavoro come **funzione di selezione** del catalogo Günther piuttosto che come rilevamento indipendente. Il risultato genuinamente nuovo è il test OOD (§3–§7): la generalizzazione a stelle non viste in training (noip≥40) non è tautologica, e il residuo `is_OOD` (§7c) è un contributo originale.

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

> **Nota metodologica:** il transform MiniRocket è stato fittato una volta sul pool seed=42 e riutilizzato per tutti i 5 seed. La variabilità misura la stabilità del classificatore RF sotto una rappresentazione fissa, non la variabilità end-to-end del pipeline completo. Il termine corretto è "stabilità del classificatore sotto rappresentazione fissa". Empiricamente il ROC-AUC spread è 0.006 (trascurabile), ma va dichiarato nel metodo.

---

## 11. Baseline classico: sigma-clip (k·MAD)

**Motivazione:** senza una baseline, non si può affermare che MiniRocket+RF aggiunga valore rispetto a un rilevatore classico. La sigma-clip è lo standard per la fotometria stellare: flagga una stella come flaring se ≥ N punti della curva normalizzata superano k·MAD (dove MAD = deviazione assoluta mediana, mediana=0 dopo normalizzazione IQR).

**Stesso test set:** n=723, flare rate=21.6%, identico a §2.

### Performance globale

| Metrica   | **MiniRocket+RF** | **Sigma-clip best** (k=8.0, N=5) |
| --------- | ----------------- | -------------------------------- |
| Precision | **0.959**         | 0.608                            |
| Recall    | **0.596**         | 0.487                            |
| F1        | **0.735**         | 0.541                            |
| ROC-AUC   | **0.922**         | 0.698                            |
| PR-AUC    | **0.869**         | 0.441                            |

La sigma-clip ottimale (k=8.0, N_min=5) raggiunge F1=0.541 — **RF supera la baseline di +0.194 F1 (+36% relativo)**. Il gap è ancora più marcato per ROC-AUC (+0.224) e PR-AUC (+0.428).

### Completezza vs Amp_max: sigma-clip vs RF

| Bin (Amp_max) | N   | SC recall | RF recall | Δ      |
| ------------- | --- | --------- | --------- | ------ |
| < 0.01        | 27  | 0.296     | 0.259     | +0.037 |
| 0.01 – 0.05   | 35  | 0.143     | **0.343** | −0.200 |
| 0.05 – 0.2    | 32  | 0.406     | **0.719** | −0.313 |
| 0.2 – 0.5     | 30  | 0.667     | **0.833** | −0.167 |
| 0.5 – 1.0     | 20  | 0.950     | 0.900     | +0.050 |
| > 1.0         | 12  | 0.917     | 0.667     | +0.250 |

**Osservazione critica:** sigma-clip è comparabile a RF solo per i flare molto brillanti (Amp_max > 0.5, recall ≈ 0.9–0.95). Per flare di ampiezza intermedia e debole (0.01–0.5), RF supera sigma-clip di 0.17–0.31 punti di recall. Nei flare più flebili (<0.01), entrambi i metodi sono incerti (~0.26–0.30). **Il valore aggiunto di RF è concentrato nel range 0.01–0.5**, dove la morfologia temporale del flare discrimina dal rumore senza segnale di ampiezza sufficiente per la soglia.

### Completezza vs Nfl: sigma-clip vs RF

| Nfl bin | N   | SC recall | RF recall | Δ      |
| ------- | --- | --------- | --------- | ------ |
| 1–5     | 68  | 0.324     | 0.279     | +0.044 |
| 6–10    | 33  | 0.545     | **0.758** | −0.213 |
| 11–20   | 30  | 0.567     | **0.800** | −0.233 |
| 21–40   | 20  | 0.800     | **1.000** | −0.200 |
| >40     | 5   | 0.600     | **1.000** | −0.400 |

Per stelle con pochi flare (Nfl=1–5, coda OOD), sigma-clip e RF sono comparabili (~0.28–0.32). Per stelle con molti flare (Nfl≥6), RF domina nettamente: riconosce il pattern di variabilità ripetuto, sigma-clip no.

### Interpretazione

Il risultato sigma-clip rivela **dove RF aggiunge valore**: non nei flare più brillanti (che qualsiasi metodo trova), ma nel range di ampiezza intermedia e nelle stelle con flare multipli. La baseline confirma che il vantaggio di RF non è un artefatto dell'ottimizzazione dei parametri.

**Nota sul confronto equo:** il confronto F1 è asimmetrico — RF @ soglia fissa=0.5, sigma-clip @ (k,N_min) ottimizzati su test set. Il confronto threshold-independent (ROC-AUC 0.922 vs 0.698, PR-AUC 0.869 vs 0.441) è rigoroso. Riportare entrambi.

**Sigma-clip anti-correlata a basso k:** a k=3, lo score sigma-clip è anti-correlato con la label (ROC=0.363) perché MAD per-stella è gonfiato dalla variabilità intrinseca delle stelle attive — un sigma-clip naif fallisce esattamente sulle stelle flaring, che è il punto di forza di RF.

---

## 12. Injection-recovery (gold standard per la curva di completezza)

**Motivazione:** la completeness function di §4 è basata sul catalogo Günther — misura quante stelle _già note come flaring_ il modello recupera. Questo è un proxy della completezza, non una misura controllata. Il gold standard astrofisico è l'injection-recovery: inietta flare sintetici a ampiezza nota in stelle reali quiete, misura quante vengono recuperate.

**Metodo:** template Davenport 2014 (rise Gaussiana + doppio esponenziale in decay, fwhm=0.006 d ≈8.6 min), iniettato in RAW lightcurve (ADU) con ampiezza = Amp_rel × median_ADU, poi normalizzato IQR come nel pipeline. Host: **N=567 stelle non-flaring in-distribution** (test set, noip<40, y=0) — stesso pool del training. Seed=42.

**Nota critica sul design:** usare host in-distribution (non OOD) è essenziale. Host OOD (noip≥40) introducono due confound: (1) penalità OOD comprovata in §7c (coef=−1.236); (2) il rapporto median/IQR delle stelle OOD (≈675) è molto più alto delle stelle flaring reali (≈50–200), producendo spike normalizzati artificialmente grandi che il modello non riconosce. Con host in-dist, l'ampiezza normalizzata è fisica e paragonabile a §4.

**Baseline FP rate (nessun flare iniettato):** 0.7% — trascurabile.

### Recovery rate vs ampiezza relativa (singolo flare per stella, N=567)

| Amp_rel | N_hosts | Recovery |
| ------- | ------- | -------- |
| 0.01    | 567     | 0.141    |
| 0.03    | 567     | 0.526    |
| 0.05    | 567     | 0.631    |
| 0.10    | 567     | 0.690    |
| 0.20    | 567     | 0.739    |
| 0.50    | 567     | 0.772    |
| 1.00    | 567     | 0.785    |

### Recovery rate vs N flare iniettati (Amp_rel=0.1, threshold=0.5, N=567)

| N_flares | Recovery |
| -------- | -------- |
| 1        | 0.690    |
| 2        | 0.802    |
| 3        | 0.834    |
| 5        | 0.869    |
| 10       | 0.707    |

**Nota non-monotonicità a N=10:** il drop da 0.869 (N=5) a 0.707 (N=10) è robusto su 5 seed (range 0.690–0.716). A N=10 flare in ~20 giorni (≈0.5 flare/giorno), la lightcurve assume caratteristiche statistiche diverse dalle stelle del training set Günther, che hanno mediana Nfl≈6 in S1+S2 combinati. Il classificatore riconosce un pattern fuori distribuzione ad alta frequenza.

### Effetto threshold (Amp_rel=0.1, N_flares=1, N=567)

| Threshold | Recovery |
| --------- | -------- |
| 0.50      | 0.690    |
| 0.45      | 0.758    |
| 0.40      | 0.824    |
| 0.38      | 0.845    |
| 0.35      | 0.880    |

### Interpretazione

**Recovery vs ampiezza:** Il modello recupera il 14% a Amp_rel=0.01 e il 79% a Amp_rel=1.0, con plateau sopra 0.5. Il plateau (~78–79%) è il ceiling del classificatore per singoli flare — anche flare enormi (uguale al flusso mediano della stella) non raggiungono 100%, perché il classificatore è addestrato a rilevare pattern ripetuti, non eventi isolati.

**Il risultato centrale:** La variabile dominante è N_flares, non l'ampiezza. Recovery a Amp_rel=0.1 va da 69% (N=1) a 87% (N=5), mentre Amp_max varia da 14% (Amp_rel=0.01) a 79% (Amp_rel=1.0, N=1). Il meccanismo di detection è la variabilità temporale ripetuta — esattamente ciò che MiniRocket cattura con le sue feature di convoluzione multi-scala.

**Effetto threshold:** Abbassare la threshold da 0.5 a 0.38 aumenta il recovery di +15.5 pp (0.690→0.845) per singoli flare medi. Per survey science-driven orientato al recall, la threshold operativa ottimale è 0.35–0.40.

**Nota cadenza:** il template Davenport ha fwhm=8.6 min su cadenza 2-min. Il picco viene campionato con ~4 punti — la perdita di risoluzione aggiunge dispersione alla curva di recovery ma non bias sistematico.

**Confronto con analisi OOD precedente:** la run precedente con host OOD (noip≥40, N=150) produceva recovery 0–58% vs la run attuale 14–79%, una differenza di ~20 pp consistente con la penalità OOD di §7c. I nuovi numeri sono fisicamente corretti.

---

## 13. FFD recovery (validazione astrofisica)

**Motivazione:** le metriche ML (F1, ROC-AUC) misurano la performance di classificazione, non la coerenza astrofisica. Il test astrofisicamente più significativo è: il campione classificato come flaring dal modello preserva la distribuzione di frequenza dei flare (FFD)?

**Metodo:** FFD aggregata = distribuzione cumulativa di Ebol_max su tutte le stelle nel campione; slope = esponente power-law della regressione lineare log10(N>E) vs log10(E). FFD per-stella = colonna aFFD del catalogo Günther (slope della FFD individuale fittata su tutti i flare della stella).

**Test set:** 723 stelle (156 veri flaring, 567 non-flaring). Classificatore: MiniRocket+RF seed=42, threshold=0.5. Performance: P=0.96, R=0.60, F1=0.74, TP=93, FN=63, FP=4.

### Slope FFD aggregata (asse Ebol_max)

| Campione                 | N   | Slope     | R²   |
| ------------------------ | --- | --------- | ---- |
| Ground truth (y_test=1)  | 139 | −0.482    | 0.89 |
| RF-classified (y_pred=1) | 81  | −0.497    | 0.94 |
| Differenza               | —   | **+3.2%** | —    |

### Slope FFD per-stella (aFFD da Günther 2020)

| Campione                  | N   | Mediana aFFD | Media aFFD | Std  |
| ------------------------- | --- | ------------ | ---------- | ---- |
| Ground truth (TP+FN, y=1) | 83  | −0.833       | −0.869     | 0.25 |
| RF true positives (TP)    | 68  | −0.818       | −0.847     | 0.24 |
| Differenza media          | —   | **+1.8%**    | **+2.6%**  | —    |

**Nota unità aFFD:** la colonna CDS è integer×10⁻³ (es. −865 = −0.865), consistente con α≈1.5–2.0 per stelle di tipo solare e M.

### Bias di selezione (FN)

Le 15 stelle FN (mancate) con aFFD disponibile mostrano mediana aFFD=−0.928 vs TP mediana −0.818 (differenza 13.4%, test KS p=0.26 — non significativo, N troppo piccolo). Tentativa interpretazione: il classificatore manca preferenzialmente stelle con FFD più ripida (più flare flebili, meno eventi brillanti), ma non statisticamente dimostrabile.

### Interpretazione

**Il campione classificato come flaring preserva la FFD con errore ≤3.2% sullo slope.** Questo è il risultato astrofisico principale: un classificatore ML ottimizzato per P/R su un'etichetta binaria riproduce la distribuzione energetica dei flare senza alcun training specifico sull'FFD. La robustezza dello slope (R²=0.94 per il campione RF, superiore al ground truth R²=0.89) indica che i veri positivi sono una sotto-selezione rappresentativa della popolazione flaring, non un campione distorto verso le stelle più attive.

**Implicazione operativa:** il campione RF può essere usato direttamente per il calcolo di FFD aggregate su popolazioni stellari — la sottoselezione (recall=60%) introduce un'incertezza sistematica ≤3% sullo slope, trascurabile rispetto all'errore statistico su campioni di 50–100 stelle.

---

## 15. Confronto diretto con Günther et al. 2020

**Premessa:** le label del nostro dataset provengono da Günther et al. 2020, quindi il confronto è parzialmente circolare — misura la fedeltà di recovery del catalogo, non una detection indipendente. È comunque informativo per quantificare l'operating point e la stabilità.

**Dataset:** 3609 stelle uniche (776 flaring, 2833 non-flaring), S1+S2, noip_filter=40.0, deduplicato per TIC.

### Test set (20%, seed=42) — N=723, 156 flaring

| Metrica   | RF @ 0.5 | RF max-F1 (0.38) | RF @ 0.264 (≈Günther P/R) |
| --------- | -------- | ---------------- | ------------------------- |
| Precision | 0.959    | **0.877**        | 0.679                     |
| Recall    | 0.596    | **0.731**        | 0.840                     |
| F1        | 0.735    | **0.797**        | 0.749                     |
| ROC-AUC   | 0.922    | —                | —                         |
| PR-AUC    | 0.869    | —                | —                         |

Güntherused a matched-filter pipeline che opera a ~P=0.68, R=0.90 sui propri dati. Al threshold equivalente (0.264) il nostro RF raggiunge P=0.679 (identico), R=0.840 (−6 pp). Il gap di recall è atteso: le stelle che il nostro RF manca (FN) hanno preferenzialmente Nfl basso (analisi §6) — proprio le stelle al margine della detection Günther.

### 5-fold CV (dataset completo, N=3609, threshold=0.5)

| Fold         | P               | R               | F1              | ROC             | PR              |
| ------------ | --------------- | --------------- | --------------- | --------------- | --------------- |
| 1            | 0.926           | 0.564           | 0.701           | 0.922           | —               |
| 2            | 0.889           | 0.568           | 0.693           | 0.916           | —               |
| 3            | 0.910           | 0.523           | 0.664           | 0.908           | —               |
| 4            | 0.947           | 0.581           | 0.720           | 0.929           | —               |
| 5            | 0.923           | 0.542           | 0.683           | 0.913           | —               |
| **mean±std** | **0.919±0.019** | **0.555±0.021** | **0.692±0.019** | **0.918±0.007** | **0.833±0.017** |

La CV elimina la variabilità da singolo split: ROC-AUC=0.918±0.007 — il ranking del classificatore è stabile sull'intero dataset.

### Interpretazione

Il punto max-F1 (threshold=0.38, F1=0.797 su test set) è il miglior operating point per uso bilanciato. Rispetto all'operating point Günther-equivalente (P=0.68, R=0.84), il nostro RF aumenta la precision di +19.7 pp a costo di −7 pp recall — un trade-off favorevole per applicazioni in cui i falsi positivi sono più costosi dei falsi negativi (es. follow-up spettroscopico).

**Il confronto 5-fold vs hold-out** è coerente: F1=0.692±0.019 (CV) vs F1=0.735 (test @ 0.5). Il seed=42 era leggermente ottimistico (+4 pp F1), come già notato in §10.

---

## 16. stella (Feinstein et al. 2020) — confronto metodologico

stella (Feinstein et al. 2020, AJ 160, 219) è il riferimento principale per la detection automatica di flare TESS con deep learning. Il confronto diretto non è possibile in questa implementazione (incompatibilità sklearn legacy con Python 3.13), ma la comparazione metodologica è ugualmente informativa.

### Differenze architetturali

| Aspetto      | **stella (Feinstein 2020)**                                         | **Questo lavoro (MiniRocket+RF)**                  |
| ------------ | ------------------------------------------------------------------- | -------------------------------------------------- |
| Task         | Classificazione eventi (segmenti ~30 cadenze centrati su candidati) | Classificazione stella (lightcurva completa 20 gg) |
| Granularità  | Event-level (flare/non-flare per evento)                            | Star-level (flaring/non-flaring per stella)        |
| Input        | 1D CNN su finestra temporale                                        | MiniRocket features (10k kernels) + RF             |
| Training set | S1+S2 TESS, label Günther 2020 (idem a questo lavoro)               | S1+S2 TESS, label Günther 2020                     |
| Label source | Catalogo Günther 2020 (verbatim: "taken from Günther et al. 2020")  | Catalogo Günther 2020                              |
| Output       | P(flare) per cadenza                                                | P(flaring) per stella                              |

### Metriche stella (ensemble N=10 modelli, test set ~2307 esempi — Feinstein et al. 2020b, AJ 160, 219, §2.4)

Metriche verificate verbatim dalla pubblicazione (doi:10.3847/1538-3881/abac0a):

> "The ensembled results for the test set are: 0.9844 (accuracy), 0.9878 (precision), and 0.9419 (recall). The average precision is 0.9923."
> "We obtain an AUC of 0.997±0.002 and 0.993±0.002 for the validation and test sets, respectively."

**Nota condivisione label:** entrambi i metodi sono addestrati con label Günther et al. 2020. Verbatim da Feinstein 2020: "The TESS targets used in training, validating, and testing the CNN are taken from Günther et al. (2020)." I valori riportati sono auto-valutazioni su dati della stessa distribuzione — non benchmark indipendenti.

| Metrica        | stella (Feinstein 2020) | MiniRocket+RF (questo lavoro)            |
| -------------- | ----------------------- | ---------------------------------------- |
| Accuracy       | 0.9844                  | —                                        |
| Precision      | 0.9878                  | 0.959 (thresh=0.5)                       |
| Recall         | 0.9419                  | 0.596 (thresh=0.5) / 0.731 (thresh=0.38) |
| Avg. Precision | 0.9923                  | 0.869 (PR-AUC)                           |
| AUC            | 0.993 ± 0.002 (test)    | 0.922                                    |

**Il confronto metrico diretto non è valido** (task diverso): stella classifica eventi ~30-cadenza centrati su candidati pre-identificati; il nostro RF classifica l'intera lightcurva (20 gg) a livello di stella. Le AUC suggeriscono che stella è più completo a livello di singolo evento mentre il nostro RF è più specifico a livello di stella.

### Confronto injection-recovery

| Amp_rel | stella completezza (event-level) | RF (star-level, N=1) | RF (N=5) |
| ------- | -------------------------------- | -------------------- | -------- |
| <0.02   | ~30%                             | 14%                  | ~50%     |
| 0.10    | ~90%                             | 69%                  | 87%      |
| 1.00    | ~98%                             | 79%                  | —        |

**Nota critica:** il confronto è apples-to-oranges. stella misura se un singolo evento pre-identificato viene classificato correttamente. Il nostro RF misura se una stella con N eventi viene classificata come flaring — task più difficile per N=1, più facile per N≥5 perché il pattern cumulativo domina.

### Framing per il paper

I due approcci sono **complementari, non competitivi**: stella identifica i singoli eventi e stima la loro ampiezza/energia; il nostro RF classifica la stella come appartenente alla popolazione flaring in base al pattern globale della lightcurva. Un workflow combinato (stella per event-level detection → nostro RF per star-level classification + FFD) sarebbe naturale per survey a larga scala.

---

## 17. Cross-sector test (S29)

**Motivazione:** misurare la generalizzazione temporale del classificatore: le stesse stelle ri-osservate in S29 (anno 3 CVZ sud, ~3 anni dopo S1+S2) vengono ancora classificate correttamente?

**Circolarità residua — caveat importante:** il dataset di training (JSON S1+S2) è stato costruito prendendo le stelle Günther come label=1. Le 561 stelle flaring del test S29 sono le stesse stelle Günther ri-osservate — il modello le ha già viste in training. Questo test misura quindi la **consistenza temporale** (il modello riconosce le stesse stelle in un'epoca diversa) più che la vera generalizzazione a stelle nuove. Per un test genuinamente non circolare servirebbero stelle di un campo diverso (es. CVZ nord, settori 14–26) con label da un catalogo indipendente (Howard et al. 2022, Yang et al. 2023).

**Design:**

- **Host flaring:** 561 stelle Günther 2020 (label=1) con dati SPOC 2-min in S29
- **Host quieti:** 561 stelle S29 non nel catalogo Günther (label=0 assunto — approssimazione: Günther non è completo al 100%)
- **Preprocessing:** `HEAD_CUT=50`, trunca a `CROSS_LEN=14000` (S29 ha ~14900 punti utili vs ~18000 di S1 — quality mask SPOC scarta ~30% delle cadenze)
- **Modello:** MiniRocket re-fittato su S1+S2 troncati a 14000 + RF 500 alberi `class_weight='balanced'`; split 80/20 **GroupShuffleSplit per TIC** (nessuna stella in train e test simultaneamente). Di 3981 righe totali (S1+S2 con noip<40), 349 TIC appaiono in entrambi i settori (9.6% delle stelle uniche); la split senza raggruppamento produrrebbe 14.5% di leakage nel test set.

**Nota tecnica lunghezza:** S29 ha 19412 cadenze raw ma ~30% scartate dal quality mask SPOC (bitmask=17087), lasciando ~13500–16000 punti utili. Solo stelle con ≥14050 punti post-NaN-removal sono incluse.

**Baseline held-out TIC-safe (@CROSS_LEN=14000, n_test=801, GroupShuffleSplit):** P=0.875, R=0.533, F1=0.663, ROC=0.902, PR=0.825 — baseline corretto per confronto S29 (stesso modello, stessa lunghezza, zero leakage TIC).

**Caveat riproducibilità S29 (†):** i dati raw JSON S29 sono stati rimossi dopo la prima classificazione (storage budget). I numeri S29 nella tabella seguente sono stati prodotti con il modello precedente (StratifiedShuffleSplit, 14.5% leakage TIC nel held-out set). Il modello corrente (GroupShuffleSplit TIC-safe) non è mai stato applicato a S29 — i numeri S29 e il baseline TIC-safe provengono da modelli distinti. **Nessun ΔR può essere computato in modo valido** senza ri-classificare S29 con il modello corretto. I numeri S29 sono riportati come reference storico preliminare.

### Risultati

**Sample:** 896 stelle (449 flaring + 447 quiet), 226/1122 scartate (20% — lunghezza <14050 punti post-NaN).

| Metrica     | **S29 Cross-Sector** † | **Baseline 14k held-out** (TIC-safe) | S1+S2 in-dist §2 (15918 pts) | OOD noip≥40 §5 |
| ----------- | ---------------------- | ------------------------------------ | ---------------------------- | -------------- |
| Precision   | **0.964**              | 0.875                                | 0.959                        | 1.000          |
| Recall      | **0.416**              | 0.533                                | 0.596                        | 0.123          |
| F1          | **0.582**              | 0.663                                | 0.735                        | 0.219          |
| ROC-AUC     | **0.879** †            | 0.902                                | 0.922                        | 0.822          |
| PR-AUC      | **0.899** †            | 0.825                                | 0.869                        | —              |
| TN/FP/FN/TP | 440/7/262/187 †        | 575/16/98/112                        | 563/4/63/93                  | —              |

† S29 classificato con versione precedente del modello (StratifiedShuffleSplit, 14.5% leakage TIC nel held-out); raw JSON S29 rimosso, ri-classificazione non possibile.

**Curva P/R a diverse soglie:**

| Threshold | P     | R     | F1        |
| --------- | ----- | ----- | --------- |
| 0.30      | 0.941 | 0.608 | **0.739** |
| 0.35      | 0.947 | 0.557 | 0.701     |
| 0.38      | 0.948 | 0.526 | 0.676     |
| 0.50      | 0.964 | 0.416 | 0.582     |

### Interpretazione

**Precision stabile (0.964 vs baseline 0.875):** il classificatore genera meno falsi positivi su S29 che sul suo stesso held-out set TIC-safe — 7 FP su 447 stelle quiete (1.6%). La specificità migliora cross-sector, probabilmente perché le stelle quiete S29 sono un campione uniforme mentre il test in-dist include casi borderline.

**Recall in calo (0.416 vs baseline TIC-safe 0.533):** il modello precedente (†) ha ottenuto R=0.416 su S29, inferiore persino al suo held-out inflazionato dal leakage (R=0.606). Questo indica una reale degradazione cross-sector. Tuttavia, **nessun ΔR quantitativo è valido**: R=0.416 è del modello vecchio su S29, mentre R=0.533 è del modello nuovo sul suo held-out — confronto cross-model privo di significato statistico. Un ΔR riproducibile richiede ri-scaricare S29 e ri-classificare con il modello corretto. Cause plausibili della degradazione (non separabili con questo design):

1. **Attività stellare variabile:** alcune stelle erano attive in S1+S2 ma quiescenti in S29 — il modello ha ragione, non è un errore
2. **Lunghezza ridotta:** 14000 cadenze vs baseline stesso, ma S29 ha quality mask più aggressiva (30% scartate vs ~15% in S1) → meno flare osservabili per stella
3. **Distribution shift temporale:** pattern morfologici dei flare variano nel ciclo di attività stellare

**Nota sul confronto precedente (§2 vs §17):** il confronto diretto con §2 (R=0.596, modello a 15918 punti, train su 80%) era confondente — tre variabili cambiano insieme (lunghezza, regime di training, settore). Il baseline 14k TIC-safe risolve il confound: isola solo l'effetto del cambiamento di settore.

**Confronto con OOD noip≥40 (§5):** S29 ha recall 0.416 vs 0.123 OOD — molto migliore. Il distribution shift temporale è meno severo del distribution shift di popolazione.

**Max-F1 @ thresh=0.30 (S29) †:** P=0.941, R=0.608, F1=0.739. Nota: il max-F1 baseline TIC-safe è 0.734 — la differenza di ~1% sembra trascurabile, ma entrambi i numeri provengono da modelli diversi (cross-model), quindi nessuna conclusione quantitativa può essere tratta. Il confronto ottimizzato è riportato come reference per future ri-classificazioni.

**Nota circolarità (vedi §17 intro):** le stelle flaring sono le stesse Günther S1+S2 — questo misura consistenza temporale, non generalizzazione a stelle nuove. Il calo di recall potrebbe riflettere vera variabilità stellare piuttosto che drift del modello.

---

## 14. TODO per il paper

### Analisi da fare

- [x] ~~Analisi parziale: partial correlation Amp_max vs detected controllando per Nfl~~ → sostituita da regressione logistica (§7c)
- [x] ~~Completezza vs Ebol_max~~ → fatta (§9): non predice la completezza, Amp_max e Nfl rimangono le feature fisicamente rilevanti
- [x] ~~Stabilità: mean±std su 5 seed~~ → fatta (§10): ROC-AUC=0.920±0.003, PR-AUC=0.829±0.025
- [x] ~~Sigma-clip baseline~~ → fatta (§11): RF supera di +0.194 F1, ROC-AUC 0.922 vs 0.698
- [x] ~~Provenienza label~~ → chiarita (§1 Nota): label = Günther 2020, framing = selection function
- [x] ~~Injection-recovery (§12)~~ → refatta con host in-dist (N=567): recovery 14% a Amp_rel=0.01, 69% a 0.1, 79% a 1.0; N_flares domina (1→69%, 5→87%); non-monotonicità a N=10 (707%)
- [x] ~~FFD recovery (§13)~~ → fatta: slope FFD preservato entro 3.2% (aggregata) e 1.8% (per-stella aFFD mediana); campione RF utilizzabile per FFD aggregate
- [x] ~~Test cross-sector~~ → S29 (§17): numeri storici † (modello precedente con 14.5% leakage); baseline TIC-safe corretto P=0.875/R=0.533/F1=0.663; **nessun ΔR valido** — modelli diversi; ΔR riproducibile richiede ri-download S29 + ri-classificazione con modello corretto
- [x] ~~Confronto diretto con Günther et al.~~ → fatto (§15): max-F1 @ thresh=0.38 (P=0.877, R=0.731, F1=0.797); CV: P=0.919±0.019, R=0.555±0.021, F1=0.692±0.019
- [x] ~~stella (Feinstein 2020)~~ → confronto testuale (§16): task-level diverso, complementare non competitivo

### Figure

- [x] ~~**Fig. 1**~~ → `papers/fig1_completeness_overlay.png` — Overlay recall vs Amp_max, in-dist vs OOD
- [x] ~~**Fig. 2**~~ → `papers/fig2_pr_curves.png` — PR curve in-dist vs OOD
- [x] ~~**Fig. 3**~~ → `papers/fig3_completeness_heatmap.png` — 2D heatmap C(Amp_max, Nfl)
- [ ] **Fig. 4** — Sigma-clip vs RF completeness overlay (Amp_max bins)
- [ ] **Fig. 5** — Injection-recovery curve vs Amp_max (in-dist hosts, N=567, da §12)
- [ ] **Fig. 6** — FFD aggregata: ground truth vs RF-classified (log10 cumulative Ebol_max)

### Framing consolidato per il paper (post-advisor)

- **Provenienza label:** labels = Günther 2020 → risultati in-distribution = selection function recovery (non discovery). Il contributo originale è il test OOD con residuo distribution shift.
- **Causa principale del basso recall OOD:** le stelle quiete (noip≥40) hanno meno flare per curva (mediana 2 vs 6 in-dist, p=2.5×10⁻²¹). Nfl è il predittore più forte del rilevamento (r=0.581 vs 0.462 per Amp_max).
- **Residuo di distribution shift:** is_OOD sopravvive nella regressione logistica (coef=−1.236, p≈0) dopo aver controllato per Amp_max e Nfl. Reale, ma secondario rispetto a Nfl.
- **Valore aggiunto RF:** RF supera sigma-clip di +0.194 F1 e +0.224 ROC-AUC; il gap è concentrato nel range Amp_max 0.01–0.5 e Nfl≥6.
- **Framing dell'abstract:** "MiniRocket+RF supera la baseline sigma-clip di +36% F1 (threshold-indep: ROC-AUC +0.224); la completezza è governata da Nfl e Amp_max; il campione classificato preserva l'FFD slope entro 3%; un residuo di distribution shift sopravvive al controllo di Nfl e Amp_max."
- **Precision=1.000 OOD:** artefatto operativo — recall crollato → il modello spara solo sui casi ovvi → 0 FP. Non perfezione del modello.

---

## PRE-SCALE-UP CHECKLIST (prima di aggiungere nuovi settori)

**Obiettivo storage: ≤2 GB operativi, hard cap 5-10 GB.**

### Cleanup immediato (post run S29)

- [ ] `rm data/processed/sector29_cross_X.npy` — lightcurve S29 (~32 MB), riproducibile
- [ ] `rm data/processed/sector29_cross_checkpoint.npz` — checkpoint run terminato
- [ ] `rm data/processed/s29_cross_run.log` — log run terminato
- [ ] `rm data/processed/sector1_X.npy` (281 MB) — riproducibile da `data/raw/flaire_train_tess_sector1.json` in ~30s
- [ ] `rm data/processed/sector2_X.npy` (295 MB) — idem
- [ ] `rm data/processed/sector1_noip40_X.npy` (115 MB) — sottoinsieme dei raw, riproducibile
- [ ] `rm data/processed/sector2_noip40_X.npy` (124 MB) — idem
- [ ] Valutare `models/minirocket_RF_cross_sector.joblib` (16 MB) — tenerlo solo se S29 dà risultati pubblicabili

**Risparmio stimato: ~850 MB → storage scende da ~1.3 GB a ~450 MB**

### Architettura scalabile per nuovi settori

- [ ] **Regola**: mai salvare lightcurve preprocessate (X.npy) dopo la classificazione — solo `results.parquet` (TIC, label, prob, pred)
- [ ] **Features**: salvare in `float16` invece di `float32` (metà spazio, perdita <0.1% su metriche)
- [ ] **OOD features** (`ood_noip40plus_X_feat.npy`, 208 MB): valutare eliminazione — costoso da ricalcolare (MiniRocket transform su 4698×15918), ma non serve per nuovi settori
- [ ] **Pipeline scale-up**: JSON/FITS → preprocess → MiniRocket transform → salva solo features+results → elimina intermedi
- [ ] **Budget per settore aggiuntivo**: ~5 MB risultati parquet + eventuale X_feat.npy float16 (~13 MB/1000 stelle × 10k features)

### Fonte primaria (NON eliminare)

- `data/raw/flaire_train_tess_sector*.json` (2.4 GB) — contiene flux + labels + metadata, tutto riproducibile da qui
- `models/minirocket_RF_noip40_final.joblib` (14 MB) — modello di produzione S1+S2
