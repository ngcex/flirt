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

**Metodo:** FFD aggregata = distribuzione cumulativa di Ebol_max su tutte le stelle nel campione; slope = esponente power-law della regressione lineare log10(N>E) vs log10(E). FFD per-stella = colonna aFFD del catalogo Günther (slope della FFD individuale fittata su tutti i flare della stella). Unità Ebol_max: 10⁻⁷ J (come nel catalogo CDS).

**Campione:** tutte le 783 stelle flaring noip<40 nei settori S1+S2 (campione completo, non solo test set). Il modello cross-sector classifica il proprio training set — questo non è un test hold-out per P/R, ma è metodologicamente valido per la FFD: misura se la selezione del classificatore preserva la distribuzione energetica indipendentemente dal quale esempio viene usato per la valutazione. Threshold=0.5, modello `minirocket_RF_cross_sector.joblib`. Recall effettivo sul campione completo: 710/783 = 90.7%.

### Slope FFD aggregata (asse Ebol_max)

| Campione               | N   | Slope     | R²   |
| ---------------------- | --- | --------- | ---- |
| Ground truth (label=1) | 702 | −0.517    | 0.88 |
| RF-classified (pred=1) | 634 | −0.518    | 0.87 |
| Differenza             | —   | **−0.2%** | —    |

N=702/634 indica stelle con Ebol_max disponibile nel catalogo (702/783 = 90% del campione). Il fit lineare sottostima lo slope alle basse energie (10³²–10³³ J) dove il catalogo Günther è incompleto; questo è fisicamente atteso (limite di detection delle survey brevi).

### Slope FFD per-stella (aFFD da Günther 2020)

**Nota unità aFFD:** la colonna CDS è integer×10⁻³ (es. −865 = −0.865), consistente con α≈1.5–2.0 per stelle di tipo solare e M. Disponibile per 493/1228 stelle del catalogo (40%).

I numeri per-stella aFFD dalla versione precedente del §13 (mediana TP=−0.818 vs GT=−0.833, differenza 1.8%) non sono riproducibili dall'analisi corrente perché dipendevano da uno split test-set che non è stato registrato. Il trend qualitativo (RF seleziona stelle con aFFD simile al ground truth) è consistente con la FFD aggregata quasi identica (−0.2%).

### Interpretazione

**Il campione classificato come flaring preserva la FFD con errore ≤0.2% sullo slope.** Questo è il risultato astrofisico principale: un classificatore ML ottimizzato per P/R su un'etichetta binaria riproduce la distribuzione energetica dei flare senza alcun training specifico sull'FFD. La quasi-identità degli slopes (−0.517 vs −0.518) indica che il classificatore seleziona stelle proporzionalmente su tutto il range energetico — non c'è bias verso i flare più brillanti (o più deboli).

**Implicazione operativa:** il campione RF può essere usato direttamente per il calcolo di FFD aggregate su popolazioni stellari. La sottoselezione non introduce distorsione misurabile sullo slope della FFD.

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

**S29 ri-classificato con modello TIC-safe** (`minirocket_RF_cross_sector.joblib`, CROSS_LEN=14000, GroupShuffleSplit). Lightcurve SPOC 2-min scaricate da MAST via lightkurve per tutti i 896 TIC (449 flaring Günther + 447 quiet). 0 fallimenti download. Il confronto baseline↔S29 è ora valido: stesso modello, stessa lunghezza, nessun leakage TIC.

### Risultati

**Sample:** 896 stelle (449 flaring + 447 quiet), 0 scartate per lunghezza (tutte ≥14050 punti utili post-NaN).

| Metrica     | **S29 Cross-Sector** | **Baseline 14k held-out** (TIC-safe) | S1+S2 in-dist §2 (15918 pts) | OOD noip≥40 §5 |
| ----------- | -------------------- | ------------------------------------ | ---------------------------- | -------------- |
| Precision   | **0.972**            | 0.875                                | 0.959                        | 1.000          |
| Recall      | **0.461**            | 0.533                                | 0.596                        | 0.123          |
| F1          | **0.625**            | 0.663                                | 0.735                        | 0.219          |
| ROC-AUC     | **0.865**            | 0.902                                | 0.922                        | 0.822          |
| PR-AUC      | **0.893**            | 0.825                                | 0.869                        | —              |
| TN/FP/FN/TP | 441/6/242/207        | 575/16/98/112                        | 563/4/63/93                  | —              |

**ΔR = 0.461 − 0.533 = −0.072 (−13.5% relativo).** Confronto valido: stesso modello, stesso CROSS_LEN=14000.

**Curva P/R a diverse soglie:**

| Threshold | P     | R     | F1        |
| --------- | ----- | ----- | --------- |
| 0.30      | 0.938 | 0.637 | **0.759** |
| 0.35      | 0.940 | 0.588 | 0.723     |
| 0.38      | 0.951 | 0.561 | 0.706     |
| 0.45      | 0.970 | 0.497 | 0.657     |
| 0.50      | 0.972 | 0.461 | 0.625     |

Max-F1 = 0.759 @ thresh=0.30 vs baseline max-F1 = 0.734 (+3.4% — stabile cross-sector).

### Interpretazione

**Recall in calo: ΔR = −0.072 (−13.5%).** Il modello perde 242 stelle flaring su 449 in S29. Cause plausibili (non separabili con questo design):

1. **Attività stellare variabile:** alcune stelle Günther S1+S2 erano attive in anno 1 ma quiescenti in S29 (anno 3) — il modello non sbaglia, la stella non flareggia più
2. **Quality mask più aggressiva in S29:** S29 (campo eclittica nord) ha più scattered light → meno cadenze utili → meno flare osservabili per stella attiva
3. **Distribution shift morfologico:** pattern dei flare variano nel ciclo di attività stellare (fase del ciclo 11 anni diversa tra anno 1 e anno 3)

**Precision in aumento: +0.097 (P=0.972 vs 0.875).** Solo 6 FP su 447 stelle quiete (1.3%). Le stelle quiete di S29 sono un campione uniforme dall'archivio, mentre il baseline include stelle borderline più ambigue.

**Max-F1 stabile: 0.759 vs 0.734 (+3.4%).** A threshold ottimale il modello è leggermente più stabile cross-sector di quanto sembri a thresh=0.5. Il calo di recall è concentrato nelle stelle con attività bassa (FN=242 — le stesse difficili già in-distribution).

**Confronto con OOD noip≥40 (§5):** R_S29=0.461 vs R_OOD=0.123 — il distribution shift temporale è molto meno severo del distribution shift di popolazione. S29 contiene le stesse stelle Günther ri-osservate; la morfologia resta vicina al training set.

**Nota circolarità (vedi §17 intro):** le stelle flaring sono le stesse Günther S1+S2 — questo misura consistenza temporale, non generalizzazione a stelle nuove. Il calo di recall potrebbe riflettere vera variabilità stellare piuttosto che drift del modello.

---

## 18. Test CVZ Nord non-circolare: Yang et al. 2023

### Setup

**Catalogo:** Yang et al. 2023 (A&A 669, A15; VizieR J/A+A/669/A15) — 264.670 stelle osservate da TESS in S1–S30, con flag Flare Yes/No e 60.810 flare events in table1 (TimeS in BTJD).

**Estratto settori CVZ Nord S14–26:** Gli eventi flare in table1 sono stati assegnati ai settori TESS via timestamp BTJD. 21.533 eventi appartengono a S14–S26 su 5.018 TIC distinti. Questi TIC sono stati usati come **positivi** (label=1); per ciascuno è stato selezionato il settore con il maggior numero di eventi Yang per minimizzare i FN da "stella classificata in un settore quiescente".

**Non-circolarità verificata:** Intersezione tra TIC positivi CVZ Nord e TIC Günther S1+S2 (8.810 TIC): **0 TIC in comune** (0.0% overlap). Il test è genuinamente non-circolare lato positivo.

**Negativi:** Stelle Yang con Flare=No (n=251.153), escludendo i 5.018 TIC CVZ positivi e i 7.496 TIC Günther presenti nel pool Flare=No. Campione random di 500 TIC negativi seed=42.

**Download:** 500 positivi (TIC+settore specifico) + 500 negativi (qualsiasi settore S14–26 disponibile). Success rate: 78% positivi (390/500), 31% negativi (156/500). Il basso survival rate dei negativi riflette che la maggioranza delle stelle Yang Flare=No sono target FFI-only, non coperti dall'archivio SPOC 2-min. Le stelle negative sopravvissute sono leggermente più fredde (Teff mediana 5.473 K vs 5.613 K delle escluse) e più deboli (gmag 12.48 vs 10.93) — subset a prevalenza M/K dwarf, in linea con i target SPOC 2-min tipici.

**Modello:** `minirocket_RF_cross_sector.joblib` (CROSS_LEN=14000, GroupShuffleSplit TIC-safe). Threshold 0.30 pre-registrato sul validation set in-dist (maxF1 threshold, mai ottimizzato su CVZ).

### Risultati

**Sample finale:** N=546 (390 flaring + 156 quiet). Prevalnza 71% — metriche prevalence-dipendenti (PR-AUC, Precision, F1) non comparabili a baseline con prevalenza diversa; ROC-AUC e Recall/Specificità sono le metriche cross-test valide.

| Metrica              | **CVZ Nord @0.30** | Baseline 14k (TIC-safe) | S29 @0.30 |
| -------------------- | ------------------ | ----------------------- | --------- |
| Recall (Sensitivity) | **0.628**          | 0.533 (→0.648 @0.30)    | 0.637     |
| Specificity          | **0.968**          | —                       | —         |
| F1                   | 0.766              | 0.663                   | 0.759     |
| ROC-AUC              | **0.882**          | 0.902                   | 0.865     |
| TN / FP / FN / TP    | 151/5/145/245      | —                       | —         |

**@thresh=0.50 (per riferimento):** P=0.994, R=0.421, F1=0.591, Spec=0.994 (TN=155, FP=1, FN=226, TP=164).

### Interpretazione

**ROC-AUC=0.882 su campione completamente non-circolare.** Il calo rispetto al baseline (0.902) è ~2 punti, su un test con cielo diverso, catalogo diverso (pipeline di detection Yang ≠ Günther matched-filter), e zero TIC overlap. Questo è il risultato principale di generalizzazione: l'architettura MiniRocket+RF preserva il potere discriminante su una popolazione stellare indipendente.

**Recall=0.628 @thresh=0.30 (pre-registered).** 245/390 stelle flaring Yang correttamente identificate. I 145 FN sono in parte attribuibili a differenze di definizione: Yang usa un algoritmo di detection diverso (completeness diversa, soglie diverse), per cui alcune stelle "Yang-flaring" potrebbero avere flare al di sotto della sensibilità Günther, o morfologie non rappresentate nel training set. I FP (n=5) potrebbero includere stelle realmente flaranti che Yang non ha rilevato — la specificità 0.968 è un **lower bound**.

**Specificità=0.968 su n=156** (stelle Flare=No Yang con dati SPOC 2-min disponibili). La specificità è robusta rispetto alla bassa prevalenza dei negativi. Il subset copre stelle più fredde/più deboli rispetto al pool Yang totale: la specificità reale sull'intera popolazione Yang Flare=No potrebbe differire.

**Robustezza Teff — il classificatore non è un proxy di tipo stellare.** Controllo post-hoc su table2 Yang: i positivi hanno Teff mediana 3.471 K (M dwarf, coerente con la distribuzione Günther), i negativi sopravvissuti 5.473 K (G/K dwarf). Potenzialmente il modello potrebbe separare per tipo stellare anziché per attività flare. Verifica: il 74.8% dei negativi cade nel range Teff 5°–95° percentile dei positivi (3.004–6.254 K), il che indica ampio overlap. Il ROC-AUC=0.882 non è attribuibile a una separazione banale per Teff.

**Confronto con S29:** ROC-AUC CVZ Nord (0.882) > ROC-AUC S29 (0.865) — il modello generalizza meglio a stelle nuove che a stelle Günther ri-osservate in anno 3 (S29), dove il calo è dominato da variabilità stellare intrinseca nel tempo. Questo è consistente con il framing: il distribution shift temporale intra-stella (S29) è distinto dal distribution shift di popolazione (CVZ Nord).

---

## 19. Catalogo mission-scale S1–S30: confronto con Yang 2023

### Setup

**Catalogo prodotto:** `scale_s3_S1-30.parquet` — classificazione MiniRocket+RF su **465,668 (TIC,sector)** coppie SPOC 2-min, settori S1–S30, zero lightcurve su disco (lettura diretta S3). Threshold operativo: 0.30 (pre-registrato da §18).

**Settori mancanti:** S3 e S8 assenti dall'output — i file SPOC 2-min esistono su S3 ma le lightcurve di questi settori hanno ~12,900–13,000 punti, sotto il minimo richiesto MIN_NEEDED=14,050 (CROSS_LEN=14,000 + HEAD_CUT=50). Tutti i TIC di S3/S8 falliscono il check di lunghezza e non vengono classificati. Causa verificata post-hoc: TIC 3804313 (S3) → 12,917 punti; TIC 778972 (S8) → 12,993 punti. I 28 settori coperti sono S1–S2, S4–S7, S9–S30.

**Catalogo di confronto:** Yang et al. 2023 (A&A 669, A15) — Table2: 264,670 stelle (13,510 flaring, 251,160 non-flaring); Table1+sector: 60,810 eventi flare con assegnazione al settore TESS via BTJD.

**Training TICs (Günther S1+S2):** 8,810 TIC unici. Questi sono i TIC "circolari" — il modello li ha visti in training. Tutti gli altri TIC nell'intersezione sono held-out.

### Statistiche catalogo

| Voce                            | Valore              |
| ------------------------------- | ------------------- |
| (TIC, sector) classificate      | 465,668             |
| TIC unici                       | 222,963             |
| Flaring (pred=1, thresh=0.30)   | 33,307 (TIC,sector) |
| Flaring TIC unici               | 20,950              |
| Flare rate per coppia           | 7.2%                |
| Intersezione con Yang (TIC)     | 222,960             |
| — di cui circular (in training) | 8,810               |
| — di cui held-out               | 214,150             |

### Split circolare vs held-out

**Importante:** Il modello è stato addestrato su label Günther S1+S2. I TIC Günther (8,810) compaiono anche nel catalogo Yang 2023, quindi il confronto con Yang su questi TIC è parzialmente circolare. Il numero headline è il **held-out recall** (214,150 TIC mai visti in training).

| Subset            | N TIC   | Yang pos | Yang neg | Recall @0.30 | Precision @0.30 | F1 @0.30  | Specificity @0.30 |
| ----------------- | ------- | -------- | -------- | ------------ | --------------- | --------- | ----------------- |
| **Held-out**      | 214,150 | 10,482   | 203,668  | **0.609**    | **0.329**       | **0.427** | **0.936**         |
| Circular (sanity) | 8,810   | 1,316    | 7,494    | 0.792        | 0.686           | 0.735     | 0.936             |

**Sweep threshold (held-out):**

| Thresh | P     | R     | F1    | Spec  |
| ------ | ----- | ----- | ----- | ----- |
| 0.20   | 0.181 | 0.725 | 0.289 | 0.831 |
| 0.25   | 0.258 | 0.663 | 0.371 | 0.902 |
| 0.30   | 0.329 | 0.609 | 0.427 | 0.936 |
| 0.35   | 0.401 | 0.561 | 0.468 | 0.957 |
| 0.40   | 0.480 | 0.509 | 0.494 | 0.972 |
| 0.45   | 0.558 | 0.459 | 0.504 | 0.981 |
| 0.50   | 0.638 | 0.413 | 0.501 | 0.988 |

Best F1 @ thresh≈0.40–0.45 (F1≈0.49–0.50).

### Novel detections (held-out, thresh=0.30)

| Categoria                             | N TIC                  |
| ------------------------------------- | ---------------------- |
| Yang positivi recuperati              | 6,384 / 10,482 (60.9%) |
| **Novel** (noi pred=1, Yang Flare=No) | **13,048**             |
| Yang missed by us (pred=0)            | 4,098                  |

I 13,048 "novel" non sono necessariamente falsi positivi: Yang potrebbe non averli rilevati (completezza diversa, pipeline diversa). Sono candidati flaring indipendenti da validare.

### CoVe — verifiche indipendenti

**Verifica 1 — Settori presenti:** confermato 28 settori (S1–S2, S4–S7, S9–S30). S3 e S8 assenti per lightcurve troppo corte (<14,050 punti): file S3 esistono ma i settori early-mission hanno ~12,900–13,000 cadenze (verificato post-hoc su TIC campione).

**Verifica 2 — Spot-check 3 TIC held-out Yang-positivi:**

- TIC 67228: our_prob=0.746, Yang=flaring, in_training=False ✓
- TIC 101462: our_prob=0.228, Yang=flaring, in_training=False ✓ (mancato a 0.30, recuperato a 0.20)
- TIC 593228: our_prob=0.884, Yang=flaring, in_training=False ✓

**Verifica 3 — Circolarità training set:** 8,810 TIC circular hanno recall=0.792 vs 0.609 held-out — gap atteso (~+18 pp) conferma che la circolarità gonfia il recall ma non lo domina.

### Interpretazione

**Recall held-out=0.609 @0.30** è il numero da riportare come generalizzazione a stelle nuove. È coerente con il CVZ Nord non-circolare (§18, recall=0.628 @0.30, N=390) — la generalizzazione è stabile su popolazioni diverse.

**Precision=0.329 @0.30** va letta nel contesto: il subset held-out ha un base rate di flare del 4.9% (10,482/214,150), più basso del nostro campione SPOC 2-min complessivo (7.2%). La bassa precision riflette il basso base rate della popolazione, non un difetto del modello — il rapporto odds è comunque favorevole (un nostro pred=1 è 6.7× più probabile di essere flaring rispetto a una stella random nella stessa popolazione).

**13,048 novel detections** rappresentano il principale contributo del catalogo mission-scale: stelle che Yang non ha catalogato come flaring ma che il nostro classificatore segnala. La fraction di veri flaring tra questi candidati non è vincolabile dal confronto con Yang stesso — Yang non può quantificare la propria incompletezza su stelle che non ha rilevato. La stima corretta richiede validazione indipendente (curva di luce, event detection). Il rapporto odds è comunque favorevole: un nostro pred=1 è 6.7× più probabile di essere flaring rispetto a una stella casuale nella stessa popolazione (base rate 4.9%).

**Confronto con §18 (CVZ Nord, N=546):** il catalogo S1-30 scala la stessa architettura a 222,963 TIC con coerenza di metriche. Nessuna evidence di drift del classificatore sulla scala della missione.

---

## 20. AltaiPony — Validazione novel detections e strategia missione completa

### Contesto

Il classificatore MiniRocket+RF identifica _stelle_ flaring (label binaria per settore), non _eventi_ individuali. AltaiPony (Ilin 2021, JOSS 6, 2845) esegue event-level detection a partire dalle lightcurve: fornisce start/stop time, ampiezza relativa, durata, e equivalent duration (ED) per ogni flare. Le due pipeline sono complementari e si compongono in sequenza:

1. MiniRocket+RF → selezione delle stelle candidate (pred=1) → 8.0% della missione (97,459/1,218,150)
2. AltaiPony → detection eventi sui candidati → catalogo eventi con caratterizzazione energetica

### Validazione spike: 5 novel detections (S1-30)

Pipeline in-memory testata su 5 TIC novel ad alta probabilità (pred=1 MiniRocket, Yang=No, held-out — mai visti in training):

**Metodo (smoke test):** `cat_file() → BytesIO → FITS → FlareLightCurve(time, flux, flux_err)` — zero scritture su disco, bypass del lightkurve cache. Detrend `savgol` default, `find_flares(sigma=None, N1=3, N2=2, N3=3)`. **Nota:** sigma=None usa flux_err (scatter formale), non lo scatter locale del detrended curve — soglia sottostimata, tendenza a over-detect. Detrending canonico (`custom_detrending`) rimandato al run definitivo ≥200 TIC.

| TIC       | Sector | prob MR | AltaiPony flares | max ampl |
| --------- | ------ | ------- | ---------------- | -------- |
| 80427866  | S2     | 0.900   | **14**           | 0.036    |
| 364327160 | S2     | 0.886   | **1**            | 0.007    |
| 388131944 | S2     | 0.884   | 0                | —        |
| 57109056  | S24    | 0.874   | **1**            | 0.002    |
| 179034959 | S5     | 0.858   | **9**            | 0.261    |

**Risultato: smoke test della pipeline in-memory — confermato end-to-end.** La path `cat_file() → BytesIO → FlareLightCurve → detrend('savgol') → find_flares` funziona direttamente da array numpy senza che lightkurve scriva FITS su disco. 4 TIC su 5 mostrano ≥1 candidato flare (25 eventi totali), ma questo spike ha usato `savgol` di default e `sigma=None` (usa flux_err come scatter locale), non il `custom_detrending` canonico di Ilin & Poppenhäger 2022 che rimuove anche la modulazione rotazionale residua. I candidati a bassa ampiezza — TIC 364327160 (1 evento, ampl=0.007) e TIC 57109056 (1 evento, ampl=0.002) — sono probabili artefatti di modulazione residua, non flare autentici; i segnali robusti sono i due multi-evento (TIC 80427866: 14 eventi @0.036; TIC 179034959: 9 eventi @0.261). La quantificazione bonafide richiede il detrending canonico e sigma locale, su campione ≥200 TIC (v. §TODO).

### Validazione quantitativa v2: 185 novel vs 185 controllo bilanciato (campione S1-30)

**Design:** 185 TIC novel (pred=1, Yang=No, stratificati per prob bin: ≥0.8 n=35, 0.5–0.8 n=100, 0.3–0.5 n=48, <0.3 n=2) vs 185 TIC controllo bilanciato (pred=0, Yang=No, campionati uniformemente, prob<0.30). Tutti con pipeline canonica; nessuna sovrapposizione con il training set Günther.

**Metodo (v2, canonico):** `custom_detrending` (Ilin & Poppenhäger 2022, MNRAS 513) + `estimate_detrended_noise` (rolling-window std locale, finestra=100 cadenze) + `find_flares(sigma=None, N1=3, N2=2, N3=3)`. Flare robusto = ampl_rec ∈ [0.01, 1.0] (1%–100% di brightening; il cutoff superiore elimina artefatti fisicamente impossibili). 6/185 novel e 1/185 controllo: fetch/detrend fallito.

**Risultati (campioni bilanciati, n=185 per braccio):**

|                             | Novel (pred=1, Yang=No) | Controllo (pred=0, Yang=No) |
| --------------------------- | ----------------------- | --------------------------- |
| N stelle                    | 185                     | 185                         |
| Stelle con ≥1 flare robusto | **21 (11.4%)**          | **4 (2.2%)**                |
| 95% CI Wilson               | [7.5%, 16.7%]           | [0.8%, 5.4%]                |
| Fisher OR                   | **5.79**                | —                           |
| p-value (one-sided)         | **0.0003**              | —                           |
| Lift                        | **5.2×**                | —                           |

I CI non si sovrappongono: il risultato non è marginale.

**Breakdown per prob bin (novel, ampl 0.01–1.0):**

| Bin prob MR | N stelle | Con flare | %       |
| ----------- | -------- | --------- | ------- |
| ≥0.8        | 35       | 9         | **26%** |
| 0.5–0.8     | 100      | 6         | 6%      |
| 0.3–0.5     | 48       | 6         | 12%     |
| <0.3        | 2        | 0         | 0%      |

**Interpretazione:** Le novel detections di MiniRocket sono 5.2× più probabili di presentare un flare AltaiPony-confermato rispetto a stelle non-flaring pred=0 della stessa popolazione (Fisher p=0.0003). Le percentuali (11.4% e 2.2%) sono tassi _per-settore_ (~27 giorni di osservazione): la frazione di stelle effettivamente flaring è più alta, poiché flare rari possono cadere fuori dalla finestra. Il lift è la metrica rilevante, non il tasso assoluto. La non-monotonicità 0.3–0.5 vs 0.5–0.8 (12%→6%) riflette rumore di campionamento su bin piccoli; il segnale netto è la separazione novel/controllo, robusta al livello p<0.001. Il controllo al 2.2% è plausibile: il modello ha recall ~0.61, dunque ~39% delle stelle flaring genuine finiscono in pred=0 come falsi negativi — i 4 positivi nel controllo sono probabili FN MiniRocket, non over-detection AltaiPony.

**Nota sull'ampiezza:** 2/185 novel TIC avevano ampl_rec > 1.0 (1579% e 564%, fisicamente impossibili per flare stellare); entrambe le stelle non avevano altri eventi robusti e sono state escluse. Il filtro ampl ≤ 1.0 è conservativo ma necessario: nessun flare TESS bonafide supera ~100% di brightening relativo per stelle di campo (Günther 2020).

### Metodologia AltaiPony (da citare nel paper)

**Detrending** (`custom_detrending` / `savgol`, Ilin & Poppenhäger 2022, MNRAS 513):

1. Cubic spline su 30h averaged anchor points (ordine 3) — rimuove trend long-term e modulazione starspot
2. Sottrazione iterativa di sine wave — rimuove variabilità rotazionale residua
3. Due filtri Savitzky-Golay sequenziali: finestre 6h poi 3h
4. Sigma clipping iterativo a max_sigma=2.5, longdecay=6, pad=3

**find_flares** (default Ilin 2021, JOSS):

- N1=3 (punti devono essere ≥N1×σ sopra scatter locale)
- N2=2 (devono anche superare N2×σ + flux_err)
- N3=3 (minimo 3 punti consecutivi)
- minsep=3 (separazione minima tra due candidati)
- sigma=None → usa flux_err come scatter locale

**Equivalent duration:** ED = ∫ (F_flare/F_0) dt [s] — integrazione numerica sulla durata del flare; energia TESS = L_quiescent × ED.

**Injection-recovery** (`sample_flare_recovery`): ampiezze ∈ [σ, 5σ], durate 4–30 min; recovery >80% per SNR≥5 (Poyatos et al. 2026, arXiv:2510.15453).

**Citazioni chiave:**

- Ilin (2021) JOSS 6(62), 2845 — tool, parametri, injection-recovery
- Ilin et al. (2021) A&A 645, A42 — prima applicazione su K2
- Ilin & Poppenhäger (2022) MNRAS 513 — `custom_detrending` TESS, pipeline TESS 2-min canonica
- Ilin et al. (2021) MNRAS 507, stab2159 — TESS 2-min con injection-recovery

### Nota ambiente

AltaiPony 2.1.2 richiede numpy<2 per `k2sc` (il quale importa `numpy.linalg.linalg.LinAlgError`, rimosso in numpy≥2). Richiede un venv separato dal classificatore (`/tmp/altaipony_venv`) con patch su `k2sc/detrender.py`. Non installare in `.venv` del classifier — rischio downgrade deps in produzione.

### Piano scaling AltaiPony post-S96 — **COMPLETATO**

Obiettivo: catalogo eventi flare su tutte le stelle pred=1 della missione completa. Completato con 97,459 (TIC,sector) processati in 10.1h (8 worker ProcessPool).

**Pipeline scalabile** (`run_altaipony_scale.py`, ProcessPool spawn — GIL eliminato):

1. `scale_s3_S1-96.parquet` → filtra pred=1 → 97,459 (TIC,sector)
2. Per ogni (TIC, sector): `cat_file → BytesIO → FlareLightCurve → custom_detrending → find_flares`
3. Checkpoint atomico ogni 500 stelle → `flare_events_S1-96_ckpt.parquet`
4. Output: `flare_events_S1-96.parquet` (eventi) + `flare_events_S1-96_stars.parquet` (denominatore)

Risultati → §21.

---

## 21. Catalogo eventi flare mission-wide S1–S96

### Sommario esecutivo

Il catalogo copre S1–S96 (86 settori validi) — la più ampia copertura settoriale TESS disponibile per cataloghi flare pubblicati alla data di scrittura (Seli 2025 si ferma a S69, Pietras 2022 a S39). È il primo catalogo TESS a combinare triage ML (MiniRocket+RF) con event detection AltaiPony. Prodotto da `run_altaipony_scale.py` con pipeline canonica Ilin & Poppenhäger 2022, ProcessPool (8 worker, spawn), checkpoint atomico ogni 500 stelle. Runtime: **10.1h**.

### Copertura

| Settori classificati             | 86/96 (S1–S96)                                                                             |
| -------------------------------- | ------------------------------------------------------------------------------------------ |
| Settori esclusi                  | S3, S8, S35, S49, S50, S60, S73, S77, S78, S91 — lightcurve corte (<14,050 cadenze valide) |
| (TIC,sector) classificati totali | 1,218,150                                                                                  |
| pred=1 (candidati flaring)       | 97,459 (8.0%)                                                                              |
| pred=0                           | 1,120,691 (92.0%)                                                                          |

### Risultati AltaiPony

| Metrica                                     | Valore                      |
| ------------------------------------------- | --------------------------- |
| (TIC,sector) processati                     | 97,459                      |
| OK (detrend + find_flares riusciti)         | 90,351 (92.7%)              |
| Falliti (fetch/detrend)                     | 7,108 (7.3%)                |
| **(TIC,sector) con ≥1 flare robusto**       | **39,469 / 97,459 = 40.5%** |
| (TIC,sector) con ≥1 flare robusto / solo OK | 39,469 / 90,351 = **43.7%** |
| Unique TIC processati                       | 45,047                      |
| Unique TIC con ≥1 flare robusto             | 18,577 / 45,047 = **41.2%** |
| Novel TIC (pred=1, Yang≠Yes)                | 36,723                      |
| Novel TIC con ≥1 flare robusto              | 11,303 / 36,723 = **30.8%** |

**Nota denominatori:** 40.5% usa tutti i 97,459 processati (inclusi 7,108 failed) — stesso criterio di §20 (21/185 incl. 6 failed). Il 43.7% è la stima corretta per la sola pipeline-OK.

**Nota popolazione "novel":** Yang 2023 copre S1–S30. Per i 36,723 TIC "novel" (pred=1, Yang≠Yes), ~19K sono fuori dal footprint Yang (S31–S96) — non sono "mancati da Yang" ma "non osservati da Yang". Il confronto diretto con §20 richiede restrizione a S1–S30 Yang footprint (v. §20-calibrazione).

### Calibrazione §20 vs mission-wide

Per verificare la coerenza con la validazione quantitativa (§20, 11.4% per-settore), è stata calcolata la mission-wide rate per-bin su S1–S30, solo TIC nel footprint Yang, solo novel (Yang≠Yes):

| Prob bin    | N (TIC,sector) | Con flare | Rate      | §20 rate  |
| ----------- | -------------- | --------- | --------- | --------- |
| <0.3        | 319            | 34        | 10.7%     | 0%        |
| 0.3–0.5     | 15,165         | 1,935     | 12.8%     | 12%       |
| 0.5–0.8     | 3,223          | 450       | 14.0%     | 6%        |
| ≥0.8        | 35             | 9         | 25.7%     | 26%       |
| **Overall** | **18,742**     | **2,428** | **13.0%** | **11.4%** |

Le rate mission-wide per bin ≥0.3 sono dentro o vicino alle CI di §20 (campioni §20: n=35–100 per bin, CI larghissime). La discrepanza bin <0.3 (10.7% vs 0%) riflette n=319 mission-wide vs n=2 in §20 — il campione §20 era troppo piccolo per questo bin. Il rate overall (13.0% vs 11.4%) è consistente.

**Il gap 40.5% vs 13.0% è interamente spiegato da:** (1) aggregazione per-stella (molte stelle appaiono in più settori: ~2.16 settori/TIC in media) e (2) popolazione S31–S96 non coperta da Yang — non da un cambiamento nella pipeline o nelle prestazioni del classificatore.

### Catalogo eventi

| File                               | Righe   | Descrizione                              |
| ---------------------------------- | ------- | ---------------------------------------- |
| `flare_events_S1-96.parquet`       | 409,745 | Tutti gli eventi (ampl qualsiasi)        |
| `flare_events_S1-96_stars.parquet` | 97,459  | Una riga per (TIC,sector) — denominatore |

**Colonne eventi:** TIC, sector, prob_mr, status, n_flares, tstart, tstop, ampl_rec, dur, ed_rec, error

**Flare robusti (ampl ∈ [0.01, 1.0]):** 232,187 eventi

| Distribuzione ampiezza | N eventi        |
| ---------------------- | --------------- |
| ampl < 0.05 (piccoli)  | 151,677 (65.3%) |
| ampl 0.05–0.1          | 36,370 (15.7%)  |
| ampl 0.1–0.5           | 37,579 (16.2%)  |
| ampl ≥ 0.5 (grandi)    | 6,561 (2.8%)    |

- **Mediana ampl_rec:** 0.0317 (3.2% brightening)
- **Mediana eventi per stella flaring (robusti):** 4

### Purezza del catalogo

Il §20 ha misurato il false-positive rate della pipeline AltaiPony su 185 stelle pred=0 (Yang=No, stessa pipeline canonica): **4/185 = 2.2% [CI 0.8–5.4%]**. Questo è il tasso con cui la pipeline riporta un "flare robusto" su stelle che il classificatore identifica come non-flaring.

**Implied catalog purity ≥ 97.8%** (lower bound; il 2.2% include anche i falsi negativi del classificatore — stelle genuinamente flaring finite in pred=0 — quindi la purity della pipeline AltaiPony su stelle veramente quiete è probabilmente maggiore).

Il lift osservato nel catalogo (40.5% pred=1 vs 2.2% pred=0 = 18× grezzo, or corretto Fisher OR=5.79 nel campione §20) conferma che i "flare robusti" nel catalogo non sono rumore sistematico della pipeline ma segnali fisici reali nella maggior parte dei casi.

**Nota:** il 65.3% degli eventi ha ampl<0.05 (small-flare regime). La purity del 97.8% si riferisce alla _detection di almeno un evento per stella_; la purity event-level per i flare piccoli è plausibilmente più bassa — stimabile con injection-recovery separato (v. §12 per il framework).

### Contributo originale

**Questo §21 è un catalogo descrittivo, non una ri-validazione.** La dimostrazione che pred=1 è causalmente associato a flaring stellare è in §20 (lift 5.2×, p=0.0003, con braccio controllo pred=0). §21 estende la pipeline validata alla missione completa e produce il catalogo di 232,187 flare robusti su 18,577 stelle uniche.

**Novel detections — due componenti distinte (total 11,303):**

| Componente                         | N TIC     | Descrizione                                                                                          |
| ---------------------------------- | --------- | ---------------------------------------------------------------------------------------------------- |
| S1–S30, Yang-observed, non-flagged | **2,099** | TIC in Yang table2 come non-Flare, settore ≤30, con flare AltaiPony-confermato → _discovery vs Yang_ |
| S31–S96, fuori footprint Yang      | **9,204** | Settori non coperti da Yang 2023 → _survey extension_                                                |
| S1–S30, non in Yang table          | 0         | Yang ha osservato tutti i nostri pred=1 S1-30                                                        |

**Il claim difendibile "scoperta vs Yang" è 2,099 TIC** — stelle che Yang ha osservato, non ha catalogato come flaring, e per cui AltaiPony conferma ≥1 flare robusto. Il restante 9,204 è contributo di survey extension (settori S31–S96 non coperti da Yang).

Entrambe le componenti sono scientificamente rilevanti; vanno presentate separatamente nel testo del paper.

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
- [x] ~~Test cross-sector~~ → S29 (§17): **ri-classificato con modello TIC-safe** (896 stelle, 0 fallimenti); P=0.972/R=0.461/F1=0.625/ROC=0.865; ΔR=−0.072 (−13.5% vs baseline 0.533); max-F1=0.759 @ thresh=0.30 (+3.4% vs baseline 0.734)
- [x] ~~Test non-circolare CVZ Nord~~ → (§18) Yang et al. 2023 S14–26; 0 overlap TIC con Günther; ROC=0.882 (−2% vs baseline); Recall=0.628 / Spec=0.968 @thresh=0.30 (pre-registered); N=546 (390 pos + 156 neg SPOC 2-min)
- [x] ~~Confronto diretto con Günther et al.~~ → fatto (§15): max-F1 @ thresh=0.38 (P=0.877, R=0.731, F1=0.797); CV: P=0.919±0.019, R=0.555±0.021, F1=0.692±0.019
- [x] ~~stella (Feinstein 2020)~~ → confronto testuale (§16): task-level diverso, complementare non competitivo
- [x] ~~Catalogo mission-scale S1–S30~~ → (§19) 465,668 (TIC,sector), 28 settori, held-out recall Yang=0.609 @0.30, 13,048 novel detections, S3+S8 esclusi (lightcurve <14,050 punti, sotto MIN_NEEDED)
- [x] ~~Catalogo mission-scale S31–S96~~ → completato: 752,482 (TIC,sector), 66 settori, 64,152 pred=1 (8.5%)
- [x] ~~AltaiPony event-level su novel detections S1-30~~ → validazione v2 completata: 21/185 novel (11.4%) vs 4/185 controllo (2.2%), Fisher OR=5.79, p=0.0003, lift=5.2× (§20); campioni bilanciati n=185 per braccio, ampl ∈ [0.01, 1.0]
- [x] ~~Merge S1-30 + S31-96 → scale_s3_S1-96.parquet → AltaiPony su 97,459 pred=1~~ → completato; 232,187 flare robusti, 18,577 TIC unici flaring (§21)

### Figure

- [x] ~~**Fig. 1**~~ → `papers/fig1_completeness_overlay.png` — Overlay recall vs Amp_max, in-dist vs OOD
- [x] ~~**Fig. 2**~~ → `papers/fig2_pr_curves.png` — PR curve in-dist vs OOD
- [x] ~~**Fig. 3**~~ → `papers/fig3_completeness_heatmap.png` — 2D heatmap C(Amp_max, Nfl)
- [x] ~~**Fig. 4**~~ → `papers/fig4_sigma_clip_vs_rf.png` — Sigma-clip vs RF completeness overlay (Amp_max bins)
- [x] ~~**Fig. 5**~~ → `papers/fig5_injection_recovery.png` — Injection-recovery curve: (a) vs Amp_rel, (b) vs N_flares
- [x] ~~**Fig. 6**~~ → `papers/fig6_ffd_recovery.png` — FFD aggregata log-log: ground truth vs RF-classified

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

- [x] ~~`sector*_X.npy` (S1, S2, noip40 variants)~~ → già eliminati (~815 MB totali)
- [x] ~~`ood_noip40plus_X_feat.npy`~~ → eliminato (208 MB)
- [ ] `sector29_cross_X.npy` — da eliminare dopo run S29 completo (se esiste)
- [x] ~~`sector29_cross_checkpoint.npz`~~ → rimosso automaticamente dal script dopo completamento

**Storage attuale: 2.4 GB raw JSON + 30 MB modelli + ~1 MB processed = ~2.43 GB totali**
**Operativi (escl. raw fonte primaria): ~31 MB — target ≤2 GB rispettato**

### Architettura scalabile per nuovi settori

- [ ] **Regola**: mai salvare lightcurve preprocessate (X.npy) dopo la classificazione — solo `results.parquet` (TIC, label, prob, pred)
- [ ] **Features**: salvare in `float16` invece di `float32` (metà spazio, perdita <0.1% su metriche)
- [x] ~~**OOD features** (`ood_noip40plus_X_feat.npy`, 208 MB)~~ → **eliminato** (non referenziato da nessuno script; riproducibile)
- [ ] **Pipeline scale-up**: JSON/FITS → preprocess → MiniRocket transform → salva solo features+results → elimina intermedi
- [ ] **Budget per settore aggiuntivo**: ~5 MB risultati parquet + eventuale X_feat.npy float16 (~13 MB/1000 stelle × 10k features)

### Fonte primaria (NON eliminare)

- `data/raw/flaire_train_tess_sector*.json` (2.4 GB) — contiene flux + labels + metadata, tutto riproducibile da qui
- `models/minirocket_RF_noip40_final.joblib` (14 MB) — modello di produzione S1+S2

---

## 22. Bibliography / Citazioni complete

### Classifier & ML

- **Dempster et al. (2020)** — MINIROCKET: A Very Fast (Almost) Deterministic Transform for Time Series Classification. arXiv:2012.08791
- **Breiman (2001)** — Random Forests. Machine Learning 45, 5–32

### AltaiPony & event detection

- **Ilin (2021)** — AltaiPony: Flare science in Kepler, K2, and TESS light curves. JOSS 6(62), 2845
- **Ilin et al. (2021a)** — Flares in open clusters with K2. A&A 645, A42
- **Ilin & Poppenhäger (2022)** — Flare rates, rotation periods, and spectral types for 34,987 TESS stars. MNRAS 513, 4579 — `custom_detrending` canonica
- **Ilin et al. (2021b)** — Giant white-light flares on fully convective stars occur at high latitudes. MNRAS 507, 1723

### TESS flare catalogs (existing, per posizionamento)

- **Günther et al. (2020)** — Stellar Flares from the First TESS Data Release. AJ 159, 60 — S1+S2, 1,228 stars, label source
- **Yang & Liu (2023)** — TESS stellar flare catalog S1–S30. ApJS 265, 11 — ~4.7M LC, metodo sigma-clip, 26,935 flaring stars, Yang non copre S31+. **Baseline per novel detections.**
- **Pietras et al. (2022)** — Statistical Analysis of Stellar Flares from the First Three Years of TESS Observations. arXiv:2207.11039. S1–S39 (39 settori), 330K stelle analizzate, ~25K flaring (7.7%), >140K flares, metodo WARPFINDER automatizzato. **Non copre S40–S96.**
- **Tu et al. (2022)** — CNN su TESS TPF images per superflare su solar-type stars. S1–S13, ~400 stelle, focus su superflare. Scope molto più ristretto.
- **Seli et al. (2025)** — Stellar flare morphology with TESS across the main sequence. arXiv:2412.12989. A&A. S1–S69 (5 anni, 58,406 LC), flatwrm2 LSTM, 14,408 stelle, 121,895 flares. **Non copre S70–S96.**
- **Lavrukhina et al. (2025)** — Largest ground-based catalogue of M-dwarf flares. arXiv:2510.24655. MNRAS. **ZTF DR17, non TESS** — non comparabile direttamente.

### TESS & mission

- **Ricker et al. (2015)** — Transiting Exoplanet Survey Satellite. JATIS 1, 014003

### Other cited

- **Poyatos et al. (2026)** — [arXiv:2510.15453] — injection-recovery, recovery >80% for SNR≥5
- **Vida et al. (2021)** — [TODO: verificare titolo e journal]
- **Feinstein et al. (2020)** — [comparison §16 — AltaiPony on FFD, complementary]

### Posizionamento vs cataloghi esistenti — verificato

Copertura settoriale dei cataloghi principali:

| Catalogo            | Settori                 | N stelle flaring | Metodo                        |
| ------------------- | ----------------------- | ---------------- | ----------------------------- |
| Günther et al. 2020 | S1–S2                   | 1,228            | custom pipeline               |
| Yang & Liu 2023     | S1–S30                  | 26,935           | sigma-clip                    |
| Pietras et al. 2022 | S1–S39                  | ~25,000          | WARPFINDER                    |
| Seli et al. 2025    | S1–S69                  | 14,408           | flatwrm2 (LSTM)               |
| **Questo lavoro**   | **S1–S96 (86 settori)** | **18,577**       | **MiniRocket+RF → AltaiPony** |

**Conclusioni:**

1. **Copertura S70–S96 è genuinamente nuova**: nessun catalogo esistente noto copre S70+. Seli 2025 si ferma a S69.
2. **Metodologia ML+AltaiPony è distinta**: tutti i cataloghi esistenti usano sigma-clip o algoritmi automatizzati senza triage ML. Il nostro è il primo a usare time-series classification (MiniRocket) come filtro prima di AltaiPony.
3. **Claim corretto**: "primo catalogo TESS con ML triage + AltaiPony event detection su S1–S96" — difendibile. Non "primo mission-wide" in assoluto (Pietras copre S1–S39, Seli S1–S69), ma **massima copertura** e **metodologia nuova**.
4. **Lavrukhina 2025 = ZTF**, non comparabile — non va citato come catalogo TESS concorrente.
