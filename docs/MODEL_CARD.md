# Model Card: Dual-Mill Steel Mechanical Property Prediction Platform
## Heavy Plate Sequential Rolling & Steckel Mill Hot Rolled Coil (HRC)

---

## 1. Model Details

- **Model Name**: Dual-Mill Steel Mechanical Property & Process Optimization Suite
- **Version**: 3.0.0 (2026-12 campaign retrain)
- **Model Type**: Supervised Tabular Multi-Target Regressors & Hybrid Physical-ML Ensemble
- **Primary Architectures**: Gradient Boosted Decision Trees (CatBoost, XGBoost, LightGBM), RidgeCV Stacking Ensembles, Ordinary Least Squares (OLS), Non-Linear Constitutive Metallurgical Formulations (NLR).
- **Domain**: Thermomechanical Controlled Processing (TMCP), Heavy Plate Rolling, Reversing Steckel Hot Strip Mill.
- **License**: Proprietary Industrial Model; Open-Architecture Interface.
- **Release Date**: December 2026 (previous release: October 2026).
- **Lead Developer & Metallurgical Architecture**: Antigravity AI & PT Gunung Raja Paksi Tbk Engineering.

---

## 2. Intended Use & Target Users

### Primary Intended Uses
1. **Real-Time Rolling Simulator**: Predicting room-temperature mechanical tensile properties (**Yield Strength $YS$**, **Tensile Strength $TS$**, **Elongation $EL$**), **Charpy V-Notch Impact Toughness** (at 0 °C, −20 °C, −40 °C), and **Through-Thickness Reduction of Area ($Z$-Test)** from slab chemistry and rolling schedules before physical processing.
2. **Reverse Setpoint Optimization (Inverse Design)**: Solves for minimum-cost / minimum Carbon Equivalent ($CE_{IIW}$) chemistry and thermomechanical rolling setpoints that satisfy customer specification limits with $C_{pk} \ge 1.33$ capability buffers.
3. **Specification Compliance Decency**: Automatic compliance mapping against international standards (ASTM A 36, ASTM A 572, JIS G 3101, JIS G 3106, ASME SA 516 Gr 70, EN 10025-2).

### Out-of-Scope & Prohibited Uses
- Predicting properties of austenitic stainless steels, tool steels, or non-ferrous alloys (model physics is calibrated specifically for ferritic-pearlitic, bainitic, and microalloyed structural carbon steels).
- Predicting mechanical properties of quenched-and-tempered (Q&T) martensitic grades without furnace tempering schedule features.

---

## 3. Metallurgical Domain Physics & Feature Engineering

All machine learning models ingest engineered metallurgical descriptors derived from classical physical principles:

1. **Pickering Solid Solution Strengthening ($\sigma_{ss}$)**:
   $$\sigma_{ss}\text{ (MPa)} = 32 [\%Mn] + 84 [\%Si] + 43 [\%Ni] - 30 [\%Cr] + 38 [\%Cu] + 80 [\%Ti] + 11 [\%Mo] + 354 [\%N]$$
   > **Fitted-model caveat.** The form above is what the app's derived-metrics card and the Steckel
   > feature module use. The *fitted* heavy-plate feature module (`Plate/script/ml/features.py`)
   > was trained with $32.3Mn + 83.2Si + 354P + 38Cu + 33Ni + 11Mo - 30Cr$ (phosphorus in place of
   > nitrogen, 33 rather than 43 Ni, no Ti term) and its Ar3 carries an extra gauge term. Those
   > columns are frozen because the shipped Plate models were fitted on them; the divergence is
   > recorded in `docs/HANDOFF.md` trap 7. The NLR constitutive fits use a third, narrower set of
   > term definitions (`scripts/parse_nlr.py::term_values`) that their coefficients were fitted on.
2. **Hall-Petch Grain Size Proxy ($d_\alpha^{-1/2}$)**:
   - For Heavy Plate: Structural proxy $1 / \sqrt{\text{Plate\_T\_mm}}$ and accelerated cooling proxy $CR = \frac{FRT - T_{post}}{\text{Plate\_T\_mm}} \times (N_{headers} + 0.5)$.
   - $T_{post}$ is an input to that proxy. In the app it is estimated, unless typed by hand, as $30 + (FRT - 30)e^{-y}$ with $y = 0.0929(20/T)^{0.529} + 0.0181\,H^{0.970}(1800/W)^{0.613}(90/v)^{0.283}$, fitted on 17,182 plates (grouped-CV MAE 17.5 C; 80 % within 27 C, 95 % within 50 C; the earlier rule $FRT - 176H/T$ ran 87 C too hot). Valid for T 10-80 mm, W 1300-3050 mm, H 1-10, FRT 765-948 C, v 60-120; H = 0 (air cooling) gives FRT. Laminar speed $v$ was logged on about 500 plates and follows thickness, so its exponent is poorly identified; it is not a model feature. A typical $T_{post}$ error moves YS/TS by 1-4 MPa.
   - For Steckel Mill HRC: $1 / \sqrt{\text{Coil\_T\_mm}}$ and ROT cooling rate $CR_{ROT} = \frac{FT - CT_{avg}}{\text{Coil\_T\_mm}}$.
3. **Cumulative Logarithmic Strain ($\varepsilon$)**:
   $$\varepsilon_{total} = \ln\left(\frac{\text{Slab\_T}}{\text{Plate\_T}}\right), \quad \varepsilon_{FM} = \ln\left(\frac{\text{TB\_Thick}}{\text{Plate\_T}}\right)$$
4. **Phase Transformation Boundaries ($Ar_3$, $Ar_1$, $T_{nr}$)**:
   $$Ar_3\ (^\circ\text{C}) = 910 - 310 [\%C] - 80 [\%Mn] - 20 [\%Cu] - 15 [\%Cr] - 55 [\%Ni] - 80 [\%Mo]$$
   Evaluates finishing rolling margin $(FRT - Ar_3)$ to identify whether drafting occurred in single-phase austenite or intercritical $(\gamma + \alpha)$ two-phase region.
5. **Physical Normalizing Softening Coupling**:
   Enforces thermodynamic softening after furnace normalizing ($\sim 920^\circ\text{C}$):
   $$TS_{AN} \le TS_{BN} - \Delta TS, \quad YS_{AN} \le YS_{BN} - \Delta YS, \quad EL_{AN} \ge EL_{BN} + \Delta EL$$
   where $\Delta TS = 12.0 + 8.5 \varepsilon_{FM} + 0.35 CR_{ACC}$ reflects dislocation annihilation and recrystallization grain growth.

---

## 4. Zero Data Leakage Validation Methodology

Steel plates and coils originating from the same melt heat share identical ladle chemistry and liquid metallurgy inclusions. Standard $k$-fold cross-validation or random `train_test_split` causes massive optimistic data leakage.

- **Split Protocol**: `GroupShuffleSplit` on the normalised `Heat_ID` (80% Train, 20% Held-Out Validation, seed 42), plus a 5-fold grouped cross-validation (shuffled `GroupKFold`, seed 42) over every usable row.
- **Leakage Verification**:
  $$\text{Train\_Heats} \cap \text{Validation\_Heats} = \emptyset$$
  Every plate and coil in the validation set belongs to a ladle heat completely unseen during model training.

---

## 5. Performance Metrics & Leaderboard

**Champion rule.** For each target the champion family is the one with the highest grouped-CV R2 (rounded to 4 decimals; ties keep the order CatBoost, XGBoost, LightGBM). The 80/20 holdout is reported beside it but does not pick the winner: on the small targets it holds 15 to 35 melts and is noise (Charpy at -40 C reads -0.06 on the holdout and 0.34 in CV). `engines.champion_plan` (and `api.core.scoring.champion_plan` in the Vercel repository) apply the rule from `models/boosted_out/boosted_metrics.json`, and a test checks that the `Champion_Family` column of each `conformal_intervals.csv` agrees with it. Holdout numbers for the champion families are one draw of a small sample; compare the CV column.

### Heavy Plate Sequential Rolling Pipeline (holdout: 380 melts for the yield target)

| Target Property | Code | Unit | Champion | Rows / melts | Holdout $R^2$ | Holdout RMSE | Holdout MAE | Grouped-CV $R^2$ |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| Tensile Strength (As-Rolled / TMCP) | `TS_BN` | MPa | LightGBM | 9,134 / 1,897 | 0.9236 | 15.01 | 10.02 | 0.9322 |
| Yield Strength (As-Rolled / TMCP) | `YS_BN` | MPa | CatBoost | 9,134 / 1,897 | 0.9092 | 16.95 | 12.61 | 0.9111 |
| Elongation (As-Rolled / TMCP) | `EL_BN` | % | XGBoost | 9,108 / 1,896 | 0.6221 | 2.13 | 1.63 | 0.6371 |
| Tensile Strength (Normalized) | `TS_AN` | MPa | CatBoost | 759 / 150 | 0.5503 | 17.38 | 12.59 | 0.5788 |
| Yield Strength (Normalized) | `YS_AN` | MPa | CatBoost | 760 / 150 | 0.4777 | 15.06 | 11.97 | 0.4102 |
| Elongation (Normalized) | `EL_AN` | % | CatBoost | 759 / 150 | 0.5161 | 2.52 | 1.96 | 0.6217 |
| Charpy Impact @ 0 C | `Impact_0C` | J | XGBoost | 1,296 / 451 | 0.4670 | 46.84 | 34.35 | 0.5481 |
| Charpy Impact @ -20 C | `Impact_m20C` | J | CatBoost | 500 / 172 | 0.5816 | 56.70 | 45.74 | 0.6017 |
| Charpy Impact @ -40 C | `Impact_m40C` | J | CatBoost | 209 / 72 | -0.0637 | 96.69 | 77.85 | 0.3443 |
| Through-Thickness Reduction of Area | `Z_Test` | % | Stacking Ensemble (joblib only) | 437 / 151 | 0.4688 | 5.29 | n/a | n/a |

### Steckel Mill Hot Rolled Coil (HRC) Pipeline (holdout: 789 melts)

| Target Property | Code | Unit | Champion | Rows / melts | Holdout $R^2$ | Holdout RMSE | Holdout MAE | Grouped-CV $R^2$ |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| Tensile Strength | `TS_BN` | MPa | CatBoost | 10,226 / 3,942 | 0.7827 | 17.37 | 13.00 | 0.7904 |
| Yield Strength | `YS_BN` | MPa | LightGBM | 10,228 / 3,942 | 0.6092 | 26.55 | 20.07 | 0.6080 |
| Elongation | `EL_BN` | % | LightGBM | 10,225 / 3,942 | 0.5750 | 2.74 | 2.11 | 0.6122 |

The stacked `.joblib` ensembles (second engine) score on the same holdout: Plate TS_BN 0.9259, YS_BN 0.9099, EL_BN 0.6242, TS_AN 0.5990, YS_AN 0.4974, EL_AN 0.5646, Charpy 0.4557 / 0.5674 / 0.0010, Z_Test 0.4688; HRC TS 0.7780, YS 0.6055, EL 0.5715. Training recipes were chosen by repeated 5x5 grouped CV (a tuned recipe replaces the default only when it wins by more than 0.002 R2 on large targets, or by more than one fold standard deviation on training sets under 1,500 rows). Rows with missing process inputs are kept in the final fits (HRC and Plate); a drop test found no CV gain from excluding them.

### Known weaknesses

- Charpy at -40 C (209 rows, 72 melts) has an unstable holdout; the CV figure is the only usable one, and its interval is the widest (+/-160.5 J).
- After-normalising properties rest on 150 melts; normalised yield is the weakest of them (holdout 0.48, CV 0.41).
- Recent coils often lack chemistry; tested coils with none (323) were dropped.
- Coil coiling temperature at the bottom of the coil has gaps; 1,104 coils with no coiling temperature stay in training with the value left open.
- Shipped scores of the October 2026 release were selection-biased (champions chosen on the same holdout that scored them), so the old and new tables are not like-for-like.

---

## 6. Split-Conformal Prediction Interval Calibration

Traditional predictive models frequently misrepresent single-sample uncertainty by displaying standard errors of sample means ($1.96 \times RMSE / \sqrt{n}$), creating an artificially narrow band (±3 to 5 MPa) that captures fewer than 30% of actual production samples.

This platform implements **Inductive Split-Conformal Prediction**, computing nonconformity scores $s_i = |y_i - \hat{y}_i|$ on grouped out-of-fold predictions (every row is predicted by a model that never saw its ladle heat) to establish finite-sample valid prediction intervals:
$$\hat{C}(X_{new}) = [\hat{y}_{new} - q_{0.95}, \; \hat{y}_{new} + q_{0.95}]$$

Quantile source: the 95th percentile of the champion family's grouped out-of-fold absolute residuals over all usable rows (the Z-test row uses the joblib bundle). The coverage column below is measured on those same residuals, so it sits at 95 % by construction. The honest check is a split: with the quantile taken from the training rows only and tested on the holdout rows, 95 % coverage held on the large targets (94.5 to 95.1 %) and fell short on the small ones (normalised TS 86.2 %, normalised EL 89.8 %, Charpy at -40 C 92.3 %; normalised YS was conservative at 97.0 %).

### Calibration Audit

| Product Route | Target | Unit | N | OOF RMSE | Naive Half-Width | Naive Empirical Coverage | **95% Conformal Half-Width** | **Coverage (calibration set)** |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Plate** | `YS_BN` | MPa | 9,134 | 17.39 | 4.82 | 25.5% | **+/-33.45** | 95.0% |
| **Plate** | `TS_BN` | MPa | 9,134 | 14.81 | 4.11 | 33.0% | **+/-29.03** | 95.0% |
| **Plate** | `EL_BN` | % | 9,108 | 2.18 | 0.60 | 24.7% | **+/-4.26** | 95.0% |
| **Plate** | `YS_AN` | MPa | 760 | 16.13 | 4.47 | 26.1% | **+/-29.74** | 95.1% |
| **Plate** | `TS_AN` | MPa | 759 | 15.24 | 4.22 | 28.3% | **+/-32.15** | 95.1% |
| **Plate** | `EL_AN` | % | 759 | 2.25 | 0.62 | 23.5% | **+/-4.58** | 95.1% |
| **Plate** | `Impact_0C` | J | 1,296 | 47.47 | 13.16 | 26.2% | **+/-100.83** | 95.1% |
| **Plate** | `Impact_m20C` | J | 500 | 60.02 | 16.64 | 22.6% | **+/-117.01** | 95.2% |
| **Plate** | `Impact_m40C` | J | 209 | 81.27 | 22.53 | 19.6% | **+/-160.51** | 95.7% |
| **Plate** | `Z_Test` | % | 437 | 5.92 | 1.64 | 22.4% | **+/-12.14** | 95.2% |
| **HRC** | `YS_BN` | MPa | 10,228 | 26.33 | 7.30 | 24.8% | **+/-53.45** | 95.0% |
| **HRC** | `TS_BN` | MPa | 10,226 | 17.60 | 4.88 | 25.4% | **+/-35.77** | 95.0% |
| **HRC** | `EL_BN` | % | 10,225 | 2.78 | 0.77 | 23.6% | **+/-5.57** | 95.0% |

---

## 7. Applicability Domain & Out-of-Distribution (OOD) Envelope

The platform monitors rolling inputs in real-time against historical 1st and 99th percentiles (P01–P99):

- **Gauge Envelope**: Plate 6.0 mm – 70.0 mm (Max: 205 mm); HRC 2.5 mm – 16.0 mm.
- **Chemistry Envelope**:
  - Carbon: 0.10% – 0.21%
  - Manganese: 0.40% – 1.65%
  - Silicon: 0.12% – 0.38%
- **Metallurgy Domain Notice (Normalizing)**:
  - 100% of historical furnace-normalized plates in the training dataset are boiler and pressure vessel grades (SA 516 Gr 70, $CE \ge 0.38$).
  - When commodity mild structural steels ($CE < 0.38$, SS400 / A36) are simulated under normalized conditions, the application alerts the user that these grades are delivered strictly As-Rolled / TMCP in production mill practice.

---

## 8. Interpretability & Explainability

Prediction transparency is guaranteed via two distinct explainability mechanisms:
1. **In-App TreeSHAP Attribution**: Decomposes any individual prediction into exact additive contributions from Chemistry ($\sigma_{ss}$, $C$, $Mn$), Grain Size Hall-Petch ($1/\sqrt{t}$), Microalloying ($Nb, V, Ti$), and Thermomechanical Cooling Kinetics ($FRT - Ar_3, CR$).
2. **Whitebox Benchmarks**: Every target is benchmarked against non-blackbox models: Ordinary Least Squares (OLS) with standardized weights and explicit Non-Linear Constitutive Formulations (NLR).
