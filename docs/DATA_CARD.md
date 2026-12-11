# Data Card: Industrial Steel Rolling Mechanical Testing Datasets
## Heavy Plate Sequential Rolling & Steckel Mill Hot Rolled Coil (HRC)

---

## 1. Dataset Motivation & Origin

- **Data Provider**: PT Gunung Raja Paksi Tbk (Cikarang Barat, West Java, Indonesia).
- **Domain**: Hot-rolled structural, pressure vessel, and offshore plate and coil manufacturing.
- **Collection Period**: Industrial operational rolling campaigns through 2026.
- **Primary Purpose**: Predictive mechanical modeling, online quality assurance, alloy cost optimization, and specification compliance forecasting.

---

## 2. Dataset Composition & Scale

The data platform integrates two distinct industrial production lines:

| Dataset Dimension | Heavy Plate Mill (`Plate/`) | Steckel Hot Strip Mill (`HRC/`) |
| :--- | :--- | :--- |
| **Source Log File** | `Data Training/01. PLATE DATA ROLLING.xlsx` (sheet `2026`) | `Data Training/02. COIL DATA ROLLING.xlsx` (sheet `Process Report`) |
| **Total Ingested Records** | **27,613 plates** | **20,611 coils** |
| **Usable After Sanitising** | 27,568 plates (4 duplicates and 41 tested rows with no chemistry dropped; 71 cells rescaled, 508 blanked) | **19,106 coils** (1,182 duplicates and 323 tested rows with no chemistry dropped; 24 cells rescaled, 7,499 blanked) |
| **Raw Column Count** | 84 process & test variables | 35 process & test variables |
| **Unique Melts (Ladle Heats)** | 2,015 heats (1,897 with a usable yield value) | 5,331 heats after Heat_ID normalisation (3,942 with a usable yield value) |
| **Gauge Range** | $6.0\text{ mm} - 205.0\text{ mm}$ (99% $\le 70.0\text{ mm}$) | $2.5\text{ mm} - 16.0\text{ mm}$ |
| **Width Range** | $1,240\text{ mm} - 3,160\text{ mm}$ | $900\text{ mm} - 1,880\text{ mm}$ |
| **Primary Steel Grades** | SS400, ASTM A 36, SM490B, ASME SA 516 Gr 70 | SPHC, SS400, SM490A, ASTM A 1011 |

---

## 3. Data Schema & Feature Categories

Each record captures the complete lifecycle of a slab from liquid metallurgy to room-temperature mechanical testing:

1. **Ladle Melt Chemistry (Optical Emission Spectrometry - OES)**:
   - Base elements: Carbon ($C$), Manganese ($Mn$), Silicon ($Si$), Phosphorus ($P$), Sulfur ($S$).
   - Solution & microalloy elements: Copper ($Cu$), Nickel ($Ni$), Chromium ($Cr$), Molybdenum ($Mo$), Vanadium ($V$), Niobium ($Nb$), Titanium ($Ti$), Aluminum ($Al$), Nitrogen ($N$), Boron ($B$).
2. **Upstream Geometry**:
   - Initial slab thickness ($Slab\_T$), slab width, slab length.
   - Heavy plate transfer bar thickness ($TB\_Thick$), intermediate roughing draft.
   - Steckel intermediate transfer bar gauge ($TB\_Thick\_mm$).
3. **Thermomechanical Processing (TMCP)**:
   - Finishing mill entry temperature, Finish Rolling Temperature ($FRT$ or $FT$).
   - Heavy Plate Accelerated Cooling Header count ($N_{headers}$), laminar flow activation, and Post-Laminar water exit temperature ($T_{post}$).
   - Optional `ACC_Laminar_Speed` (workbook column "Laminar Rot Speed", unit not stated in the workbook, filled on about 500 plates). The ETL extracts it when present; it is used only by the post-laminar temperature estimate and is not a model feature.
   - Steckel Runout Table (ROT) top and bottom coiling spray temperatures ($CT_{top}, CT_{bot}$), rolling speed.
4. **Mechanical Testing Targets (Universal Testing Machine - UTM & Charpy Pendulum)**:
   - `YS_BN_MPa`: Upper/Lower Yield Strength (As-Rolled / TMCP before normalizing).
   - `TS_BN_MPa`: Ultimate Tensile Strength (As-Rolled / TMCP before normalizing).
   - `EL_BN_Pct`: Plastic Elongation percentage (gauge length $L_0 = 5.65\sqrt{S_0}$ or 200 mm).
   - `YS_AN_MPa`, `TS_AN_MPa`, `EL_AN_Pct`: Tensile properties after furnace normalizing ($910-930^\circ\text{C}$).
   - `Impact_0C_J`, `Impact_m20C_J`, `Impact_m40C_J`: Charpy V-Notch impact energy absorbing capacity.
   - `Z_Test_Pct`: Through-thickness reduction of area (Z-direction resistance to lamellar tearing).

---

## 4. Preprocessing, Audit Trail & Cleaning Rules

Raw manufacturing logs contain known human data-entry artifacts and instrumentation noise. Automated ETL applies deterministic physical cleaning rules:

1. **Fast Pure-Python Extraction**:
   - `python scripts/data/ingest_training_workbooks.py` checks the sheet layout of both workbooks, runs the ETL with `python-calamine` (Rust-based Excel engine), sanitises and writes `Plate/csv/plate_rolling_2026_cleaned.csv` and `HRC/csv/steckel_mill_cleaned.csv`. It is idempotent and prints aggregate counts only. The workbooks, the cleaned CSVs and the ingest logs are git-ignored.
2. **Decimal Point Omission Typo Auto-Correction**:
   - Typo detection: Manual operators occasionally omit decimal points during manual entry (e.g. typing `41205` instead of `412.05 MPa`).
   - Automatically detected and rescaled: if $val > \text{bound}_{max}$ and $val / 100 \in [\text{bound}_{min}, \text{bound}_{max}]$, value is safely divided by 100.
3. **Laminar Header & Column Swap Parsing**:
   - In Heavy Plate sheets, operators occasionally swap header counts and pyrometer temperatures (e.g. entering `750` in `ACC_Laminar_Header` column).
   - Regex and range parsers disentangle header text (`"2H"`, `"H4"`) and restore misallocated temperatures.
4. **Physical Bounds Enforcement**:
   - Enforces $YS < TS$ consistency; records with impossible strength inversions ($YS \ge TS$) are flagged and nullified.
   - Enforces $Coil\_T < TB\_Thick$ (positive reduction drafting).
5. **Audit Logging**:
   - All modified, rescaled, filled or nullified cells of the 2026-12 ingest are written to `Data Training/ingest_logs/` (git-ignored: the logs carry batch identifiers). `Plate/reports/cleaning_log.csv`, `Plate/reports/validation_predictions.csv`, `HRC/reports/hrc_cleaning_log.csv` and `HRC/reports/hrc_validation_predictions.csv` are the 2026-10 campaign's files and were not regenerated; the Diagnostics parity plot and the per-route notebooks still read the two validation files, so they show the older holdout.
6. **Chemistry from the same heat**:
   - A coil or plate with missing chemistry takes it from another row of the same melt when one exists (1,155 Plate cells, 89,104 HRC cells); rows with none are dropped if they were tested.

---

## 5. Melt-Grouped Data Splitting (Zero Leakage)

- **Grouping Key**: `Heat_ID` (Ladle Melt Identification), normalised so one melt written two ways is one group. The old HRC split had 182 melts on both sides after normalising; the shipped HRC scores were not materially optimistic.
- **Mechanism**: `GroupShuffleSplit(n_splits=1, test_size=0.20, random_state=42)`.
- **Integrity Assertion**:
  ```python
  train_heats = set(train_df["Heat_ID"].unique())
  val_heats = set(val_df["Heat_ID"].unique())
  assert len(train_heats.intersection(val_heats)) == 0
  ```
- **Validation Scale**:
  - Heavy Plate: 1,769 held-out validation plates from 380 independent heats (yield target; the smaller targets hold out 15 to 91 heats, normalised tensile 30, Charpy at -40 C 15).
  - Steckel Mill: 2,072 held-out validation coils from 789 independent heats.
- **Grouped CV**: every target also carries a 5-fold grouped cross-validation score over all usable rows (`cv_r2` in `models/boosted_out/boosted_metrics.json`); the champion family is chosen on it, because the holdout of the small targets is noise.

### Known weaknesses of the data

- Charpy at -40 C: 209 usable rows from 72 melts.
- After-normalising tensile properties: 150 melts, about 760 rows.
- Recent coils often lack chemistry; 323 tested coils with none were dropped.
- Coil bottom coiling temperature has many gaps (the model leans on the top reading); 1,104 coils lack a coiling temperature altogether and were kept in training with the gap left open.
- `ACC_Laminar_Header` is still a text column (`2H`, `H4`) with about 90 swapped-in temperatures, so the applicability envelope does not monitor it.

---

## 6. Repository Isolation & Privacy

- Proprietary operational campaign workbooks reside strictly in local root workspace (`Plate/raw/`, `HRC/raw/`); the cleaned per-heat tables (`Plate/csv/`, `HRC/csv/`) and their audit logs stay out of the public repository with them (`.gitignore` excludes `Plate/csv/` and `HRC/csv/`).
- The public GitHub repository contains the sanitized feature schemas, pre-trained model binaries, the mill specification list (`specification-list/`, published deliberately because the Specification check tab reads it at runtime), documentation, and the interactive Streamlit application. No per-heat record is published.
- The repository itself is what GitHub serves (there is no separate mirror folder); the private tables never enter it.
