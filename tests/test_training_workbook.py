"""The Retrain tab reads the plant's campaign workbooks directly.

Every workbook here is synthetic and built in the test: the real campaign files are confidential and
never copied into the repository. The layouts mirror the real ones (group labels in row 1; Plate
headers in row 3 under a helper row, coil headers in row 2 above a blank row; data from row 4).
"""

import io

import numpy as np
import openpyxl
import pandas as pd
import pytest

from core import training_workbook as tw
from core.mill_config import SPECS

PLATE_COLUMNS = [
    ("(PW: A) Identification", "Batch ID"), ("(PW: A) Identification", "Slab ID"),
    ("(PW: A) Identification", "Normalizing Status"), ("(PW: A) Identification", "Heat ID"),
    ("Slab Dimension", "Slab T"), ("Plate Dimension", "T Plate"), ("Plate Dimension", "W Plate"),
    ("Order No", "Spec"), ("Order No", "Rolling Type"),
    ("Roughing Mill", "TB"), ("Roughing Mill", "TB Ratio"),
    ("Finishing Mill", "Temp Before Rolling FM"), ("Finishing Mill", "Finish Temp FM"),
    ("Finishing Mill", "Laminar Header"), ("Finishing Mill", "Temperature Post Laminar"),
    ("Finishing Mill", "Last Pass Drafting"),
] + [("Slab Quality % Chemistry", el) for el in
     ("C", "Mn", "Si", "Al", "S", "P", "Nb", "V", "Mo", "Ti", "Cu", "Ni", "Cr", "N", "CE")] + [
    ("Tensile Before N", "YS"), ("Tensile Before N", "TS"), ("Tensile Before N", "EL"),
    ("Tensile After N", "YS"), ("Tensile After N", "TS"), ("Tensile After N", "EL"),
    ("Impact at 0 °C", "E Avg"), ("Impact at -20 °C", "E Avg"), ("Impact at -40 °C", "E Avg"),
    ("Z Test", "Z Avg"), ("Remarks and Trial Notes", "Remarks QC"),
]

HRC_COLUMNS = [
    ("PROCESS PLANNING", "Coil No"), ("PROCESS PLANNING", "Rolling Date"),
    ("COIL IDENTIFICATION", "Heat"), ("COIL IDENTIFICATION", "Batch ID"),
    ("COIL IDENTIFICATION", "Slab No"), ("SPECIFICATION", "Specification"),
    ("DIMENSION", "T"), ("DIMENSION", "W"), ("TB", "TB thick"),
    ("TRANSFER TEMP", "SM  / T.Bar temp"),
    ("ROLLING TEMPERATURE", "FT Average"), ("ROLLING TEMPERATURE", "CT Top"),
    ("ROLLING TEMPERATURE", "CT Bot"),
    ("Mechanical Prop (Tensile BN)", "YS"), ("Mechanical Prop (Tensile BN)", "TS"),
    ("Mechanical Prop (Tensile BN)", "EL"),
] + [("Z Test", el) for el in
     ("C", "Si", "Mn", "P", "S", "Nb", "Cu", "Cr", "Ni", "Mo", "V", "Al", "Ti", "N", "B", "Ce")]


def _plate_row(i, **over):
    row = {"Batch ID": f"B{i:05d}", "Slab ID": f"S{i:05d}", "Normalizing Status": "AR",
           "Heat ID": float(5000 + i // 4), "Slab T": 250.0, "T Plate": 16.0 + (i % 5),
           "W Plate": 2400.0, "Spec": "SPEC-A", "Rolling Type": "TMCP", "TB": 48.0,
           "TB Ratio": 2.6, "Temp Before Rolling FM": 960.0 + (i % 7), "Finish Temp FM": 830.0 + (i % 9),
           "Laminar Header": "4H", "Temperature Post Laminar": 640.0 + (i % 11),
           "Last Pass Drafting": 3.0, "C": 0.16 + (i % 5) * 0.004, "Mn": 1.2, "Si": 0.3,
           "Al": 0.03, "S": 0.004, "P": 0.012, "Nb": 0.02, "V": 0.0, "Mo": 0.0, "Ti": 0.01,
           "Cu": 0.02, "Ni": 0.02, "Cr": 0.03, "N": 0.005, "CE": 0.36,
           "YS": 380.0 + i % 40, "TS": 520.0 + i % 50, "EL": 24.0, "Remarks QC": "ok"}
    row.update(over)
    return row


def _hrc_row(i, **over):
    row = {"Coil No": f"C{i:05d}", "Rolling Date": "2026-01-02", "Heat": float(7000 + i // 3),
           "Batch ID": f"B{i}", "Slab No": f"S{i}", "Specification": "SPEC-H", "T": 5.0 + (i % 4),
           "W": 1250.0, "TB thick": 32.0, "SM  / T.Bar temp": 950.0 + i % 10,
           "FT Average": 840.0 + i % 12, "CT Top": 600.0 + i % 8, "CT Bot": 590.0 + i % 8,
           "YS": 400.0 + i % 40, "TS": 500.0 + i % 50, "EL": 26.0,
           "C": 0.17, "Si": 0.2, "Mn": 1.1, "P": 0.012, "S": 0.004, "Nb": 0.02, "Cu": 0.02,
           "Cr": 0.03, "Ni": 0.02, "Mo": 0.0, "V": 0.0, "Al": 0.03, "Ti": 0.01, "N": 0.005,
           "B": 0.0, "Ce": 0.35}
    row.update(over)
    return row


def _workbook(mill, rows, columns=None, drop=(), extra_front=True):
    """A synthetic campaign workbook; ``drop`` removes columns by header to test drift."""
    cols = list(columns or (PLATE_COLUMNS if mill == "Plate" else HRC_COLUMNS))
    cols = [c for c in cols if c[1] not in drop]
    wb = openpyxl.Workbook()
    ws = wb.active
    ws.title = "2026" if mill == "Plate" else "Process Report"
    front = 2 if extra_front else 0                  # unrelated leading columns shift every index
    last = None
    groups = [None] * front + [None] * len(cols)
    for j, (g, _) in enumerate(cols):
        if g != last:
            groups[front + j] = g
            last = g
    heads = [f"junk{k}" for k in range(front)] + [h for _, h in cols]
    ws.append(groups)
    if mill == "Plate":
        ws.append([f"$A${k}" for k in range(len(heads))])      # helper row
    ws.append(heads)
    if mill == "HRC":
        ws.append([None] * len(heads))                          # blank row 3
    for row in rows:
        ws.append([1] * front + [row.get(h) for _, h in cols])
    buf = io.BytesIO()
    wb.save(buf)
    return buf.getvalue()


def _plate(n=40, **kw):
    return _workbook("Plate", [_plate_row(i) for i in range(n)], **kw)


def _hrc(n=40, **kw):
    return _workbook("HRC", [_hrc_row(i) for i in range(n)], **kw)


# --------------------------------------------------------------------------- extraction
def test_plate_campaign_extraction():
    frame, info = tw.read_training_sheet("Plate", _plate(40), "campaign.xlsx")
    assert info["format"] == "campaign" and info["sheet"] == "2026"
    assert info["rows_read"] == 40 and info["rows_usable"] == 40
    for row in SPECS["Plate"]:
        assert row[1] in frame.columns, row[1]
    assert {"Heat_ID", "TS_Before_N_MPa", "YS_Before_N_MPa", "ACC_Headers_n", "ACC_Active"} <= set(frame)
    assert info["tested"]["TS_BN"] == 40 and info["tested"]["Z_Test"] == 0
    keys = [m["key"] for m in info["measured"]]
    assert keys[:3] == ["YS_BN", "TS_BN", "EL_BN"] and "Z_Test" not in keys
    assert info["unmatched"] and "Plate_T_mm" not in info["unmatched"]


def test_charpy_columns_sharing_a_header_are_found_by_their_group():
    # "E Avg" appears under three groups; each schema column must land under its own group
    rows = [_plate_row(i, **{"E Avg": 100.0 + i}) for i in range(10)]
    frame, info = tw.read_training_sheet("Plate", _workbook("Plate", rows), "x.xlsx")
    assert {"Impact_0C_E_Avg_J", "Impact_m20C_E_Avg_J", "Impact_m40C_E_Avg_J"} <= set(frame)
    assert info["tested"]["Impact_0C"] == info["tested"]["Impact_m40C"] == 10


def test_hrc_campaign_extraction():
    frame, info = tw.read_training_sheet("HRC", _hrc(40), "coil.xlsx")
    assert info["format"] == "campaign" and info["sheet"] == "Process Report"
    assert info["rows_read"] == 40 and info["rows_usable"] == 40
    for row in SPECS["HRC"]:
        assert row[1] in frame.columns, row[1]
    assert [m["key"] for m in info["measured"]] == ["YS_BN", "TS_BN", "EL_BN"]
    assert info["tested"] == {"YS_BN": 40, "TS_BN": 40, "EL_BN": 40}
    assert any("TB_Ratio" in d for d in info["derived"])
    assert frame["TB_Ratio"].round(3).iloc[0] == pytest.approx(32.0 / frame["Coil_T_mm"].iloc[0], abs=1e-3)


def test_accepts_a_file_like_source():
    frame, _ = tw.read_training_sheet("HRC", io.BytesIO(_hrc(5)), "coil.xlsx")
    assert len(frame) == 5


# --------------------------------------------------------------------------- errors
def test_wrong_mill_is_named():
    with pytest.raises(ValueError, match="Plate rolling workbook"):
        tw.read_training_sheet("HRC", _plate(10), "plate.xlsx")
    with pytest.raises(ValueError, match="coil"):
        tw.read_training_sheet("Plate", _hrc(10), "coil.xlsx")


def test_drifted_layout_names_the_missing_columns():
    with pytest.raises(ValueError) as err:
        tw.read_training_sheet("Plate", _plate(10, drop=("Heat ID", "Finish Temp FM")), "x.xlsx")
    assert "Heat_ID" in str(err.value) and "FM_Finish_Temp" in str(err.value)
    with pytest.raises(ValueError, match="Chem_Mn"):
        tw.read_training_sheet("HRC", _hrc(10, drop=("Mn",)), "x.xlsx")
    with pytest.raises(ValueError, match="measured property"):
        tw.read_training_sheet("HRC", _hrc(10, drop=("YS", "TS", "EL")), "x.xlsx")


def test_headers_without_data_rows_is_a_clear_error():
    with pytest.raises(ValueError, match="no data rows"):
        tw.read_training_sheet("Plate", _workbook("Plate", []), "empty.xlsx")


# --------------------------------------------------------------------------- laminar header
@pytest.mark.parametrize("text, count, active", [("2H", 2, 1), ("H4", 4, 1), ("3h", 3, 1),
                                                 ("6", 6, 1), ("8.0", 8, 1), (None, 0, 0),
                                                 ("none", 0, 0), ("0", 0, 0)])
def test_laminar_text_becomes_a_count(text, count, active):
    header = pd.Series([text], dtype=object)
    act, cnt, temp, _ = tw.parse_laminar_column(header, pd.Series([650.0]), pd.Series([830.0]))
    assert (int(cnt.iloc[0]), int(act.iloc[0])) == (count, active)


def test_laminar_temperature_typed_in_the_header_cell():
    header = pd.Series(["745", "745"], dtype=object)
    post = pd.Series([np.nan, 700.0])
    act, cnt, temp, repairs = tw.parse_laminar_column(header, post, pd.Series([830.0, 830.0]))
    assert cnt.tolist() == [0.0, 0.0] and act.tolist() == [0.0, 0.0]
    assert temp.tolist() == [745.0, 700.0]          # the typed number only fills a blank
    assert repairs["laminar_temperature_in_header_cell"] == 2


def test_blank_post_laminar_temperature_without_headers_is_the_finish_temperature():
    header = pd.Series([None, "4H"], dtype=object)
    act, cnt, temp, _ = tw.parse_laminar_column(header, pd.Series([np.nan, np.nan]),
                                                pd.Series([831.0, 831.0]))
    assert temp.iloc[0] == 831.0 and np.isnan(temp.iloc[1])


def test_laminar_columns_through_the_reader():
    rows = [_plate_row(0, **{"Laminar Header": "3H", "Temperature Post Laminar": None}),
            _plate_row(1, **{"Laminar Header": None, "Temperature Post Laminar": None}),
            _plate_row(2, **{"Laminar Header": "H2"})]
    frame, info = tw.read_training_sheet("Plate", _workbook("Plate", rows), "x.xlsx")
    assert frame["ACC_Headers_n"].tolist() == [3.0, 0.0, 2.0]
    assert frame["ACC_Active"].tolist() == [1.0, 0.0, 1.0]
    assert frame["ACC_Laminar_Header"].tolist() == [3.0, 0.0, 2.0]
    assert frame["ACC_Temp_Post_Laminar"].iloc[1] == frame["FM_Finish_Temp"].iloc[1]
    assert info["repairs"]["laminar_text_to_count"] == 2


# --------------------------------------------------------------------------- ids
def test_heat_id_is_text_without_trailing_point_zero():
    frame, _ = tw.read_training_sheet("Plate", _plate(8), "x.xlsx")
    assert frame["Heat_ID"].map(type).eq(str).all()
    assert not frame["Heat_ID"].str.endswith(".0").any()
    assert frame["Heat_ID"].iloc[0] == "5000"
    frame, _ = tw.read_training_sheet("HRC", _hrc(8), "x.xlsx")
    assert frame["Heat_ID"].iloc[0] == "7000"


def test_blank_heat_ids_become_distinct_groups():
    rows = [_plate_row(i, **{"Heat ID": None}) for i in range(6)]
    frame, info = tw.read_training_sheet("Plate", _workbook("Plate", rows), "x.xlsx")
    assert frame["Heat_ID"].nunique() == 6
    assert info["repairs"]["heat_id_missing_made_unique"] == 6


# --------------------------------------------------------------------------- repairs
def test_decimal_shift_repair_uses_the_mills_bounds():
    rows = [_plate_row(0, **{"Finish Temp FM": 8300.0}),             # /10 lands in 680-1050
            _plate_row(1, **{"TS": 52000.0}),                         # /100 lands in 280-950
            _plate_row(2, **{"Finish Temp FM": 7.0}),                 # nothing lands: blank
            _plate_row(3)]
    frame, info = tw.read_training_sheet("Plate", _workbook("Plate", rows), "x.xlsx")
    assert frame["FM_Finish_Temp"].iloc[0] == pytest.approx(830.0)
    assert frame["TS_Before_N_MPa"].iloc[1] == pytest.approx(520.0)
    assert np.isnan(frame["FM_Finish_Temp"].iloc[2])
    assert info["repairs"]["decimal_shift:FM_Finish_Temp"] == 1
    assert info["repairs"]["out_of_range_blanked:FM_Finish_Temp"] == 1


def test_plate_thickness_is_blanked_not_rescaled_and_the_row_is_dropped():
    rows = [_plate_row(0, **{"T Plate": 160.5 * 10}), _plate_row(1), _plate_row(2)]
    frame, info = tw.read_training_sheet("Plate", _workbook("Plate", rows), "x.xlsx")
    assert len(frame) == 2 and info["dropped"]["no_gauge"] == 1
    assert frame["Plate_T_mm"].notna().all() and (frame["Plate_T_mm"] < 100).all()


def test_transfer_bar_ratio_is_derived_when_missing_or_out_of_range():
    rows = [_plate_row(0, **{"TB Ratio": None, "T Plate": 16.0, "TB": 48.0}),
            _plate_row(1, **{"TB Ratio": 0.4, "T Plate": 20.0, "TB": 50.0}),
            _plate_row(2, **{"TB Ratio": 12.0, "T Plate": 20.0, "TB": 60.0}),
            _plate_row(3, **{"TB Ratio": 2.6})]
    frame, info = tw.read_training_sheet("Plate", _workbook("Plate", rows), "x.xlsx")
    assert frame["TB_Ratio"].tolist() == pytest.approx([3.0, 2.5, 3.0, 2.6])
    assert info["repairs"]["tb_ratio_from_thicknesses"] == 3


def test_coiling_temperatures_of_zero_or_out_of_range_are_missing():
    rows = [_hrc_row(0, **{"CT Top": 0.0}), _hrc_row(1, **{"CT Bot": 3.0}), _hrc_row(2)]
    frame, info = tw.read_training_sheet("HRC", _workbook("HRC", rows), "x.xlsx")
    assert np.isnan(frame["Temp_CT_Top_C"].iloc[0]) and np.isnan(frame["Temp_CT_Bot_C"].iloc[1])
    assert frame["Temp_CT_Top_C"].iloc[2] > 0
    assert info["repairs"]["out_of_range_blanked:Temp_CT_Top_C"] == 1
    assert set(info["sparse_inputs"]) == {"Temp_CT_Top_C", "Temp_CT_Bot_C"}      # 1 of 3 rows each


def test_exact_duplicate_rows_are_dropped():
    rows = [_hrc_row(0), _hrc_row(0), _hrc_row(1)]
    frame, info = tw.read_training_sheet("HRC", _workbook("HRC", rows), "x.xlsx")
    assert info["rows_read"] == 3 and len(frame) == 2 and info["dropped"]["duplicate_rows"] == 1


def test_chemistry_is_copied_within_a_heat_else_the_row_is_dropped():
    rows = [_plate_row(0, **{"Heat ID": 1.0}),
            _plate_row(1, **{"Heat ID": 1.0, "C": None, "Mn": None}),     # donor in same heat
            _plate_row(2, **{"Heat ID": 2.0, "C": None, "Mn": 0.0}),      # no donor
            _plate_row(3, **{"Heat ID": 3.0})]
    frame, info = tw.read_training_sheet("Plate", _workbook("Plate", rows), "x.xlsx")
    assert len(frame) == 3 and info["dropped"]["no_chemistry"] == 1
    assert info["repairs"]["chemistry_copied_from_same_heat"] == 1
    copied = frame[frame["Heat_ID"] == "1"]
    assert copied["Chem_Mn"].nunique() == 1 and (copied["Chem_C"] > 0).all()


def test_inputs_the_workbook_lacks_are_derived_or_filled_and_listed():
    frame, info = tw.read_training_sheet("Plate", _plate(10, drop=("W Plate", "Last Pass Drafting")),
                                         "x.xlsx")
    default_w = next(r[6] for r in SPECS["Plate"] if r[1] == "Plate_W_mm")
    assert info["filled_defaults"] == {"Plate_W_mm": default_w}
    assert (frame["Plate_W_mm"] == default_w).all()
    assert any("FM_Last_Pass_Drafting" in d for d in info["derived"])
    assert frame["FM_Last_Pass_Drafting"].notna().all()


def test_sparse_inputs_are_reported():
    rows = [_hrc_row(i, **{"CT Bot": None}) for i in range(10)]
    _, info = tw.read_training_sheet("HRC", _workbook("HRC", rows), "x.xlsx")
    assert info["sparse_inputs"]["Temp_CT_Bot_C"] == 1.0


# --------------------------------------------------------------------------- the old flat format
def _flat(mill, n=6, measured=True):
    row = {r[1]: r[6] for r in SPECS[mill]}
    frame = pd.DataFrame([dict(row, Heat_ID=f"H{i}") for i in range(n)])
    if measured:
        frame["Measured"] = [500.0 + i for i in range(n)]
    return frame


@pytest.mark.parametrize("mill", ["Plate", "HRC"])
def test_old_flat_template_and_csv_still_work(mill):
    frame = _flat(mill)
    buf = io.BytesIO()
    frame.to_excel(buf, index=False)
    out, info = tw.read_training_sheet(mill, buf.getvalue(), "flat.xlsx")
    assert info["format"] == "flat" and len(out) == 6 and info["rows_usable"] == 6
    assert [m["column"] for m in info["measured"]] == ["Measured"]
    out, info = tw.read_training_sheet(mill, frame.to_csv(index=False).encode(), "flat.csv")
    assert info["format"] == "flat" and list(out["Measured"]) == list(frame["Measured"])


def test_flat_missing_inputs_is_the_old_error():
    frame = _flat("HRC").drop(columns=["Coil_W_mm"])
    with pytest.raises(ValueError, match="input columns are missing.*Coil_W_mm"):
        tw.read_training_sheet("HRC", frame.to_csv(index=False).encode(), "flat.csv")


def test_flat_laminar_text_is_parsed():
    frame = _flat("Plate")
    frame["ACC_Laminar_Header"] = ["2H", "H4", "3h", "6", None, "1"]
    out, _ = tw.read_training_sheet("Plate", frame.to_csv(index=False).encode(), "flat.csv")
    assert out["ACC_Headers_n"].tolist() == [2.0, 4.0, 3.0, 6.0, 0.0, 1.0]


# --------------------------------------------------------------------------- target resolution
def test_target_key_resolves_to_the_campaign_column_or_measured():
    frame, info = tw.read_training_sheet("Plate", _plate(10), "x.xlsx")
    assert tw.resolve_target("Plate", "TS_BN", frame, info) == "TS_Before_N_MPa"
    assert tw.resolve_target("Plate", "EL_Before_N_pct", frame, info) == "EL_Before_N_pct"
    flat = _flat("HRC")
    assert tw.resolve_target("HRC", "TS_BN", flat) == "Measured"      # old template: one column
    with pytest.raises(ValueError, match="not in the sheet"):
        tw.resolve_target("HRC", "TS_BN", flat.drop(columns=["Measured"]))
    assert tw.target_key("Plate", "Impact_m20C_E_Avg_J") == "Impact_m20C"
    assert tw.target_key("HRC", "Measured") is None


# --------------------------------------------------------------------------- template
@pytest.mark.parametrize("mill", ["Plate", "HRC"])
def test_template_matches_every_schema_column_in_order(mill):
    data = tw.training_template_bytes(mill)
    ws = openpyxl.load_workbook(io.BytesIO(data)).active
    cfg = tw.LAYOUT[mill]
    assert ws.title == cfg["sheet"]
    rows = [[c for c in r] for r in ws.iter_rows(values_only=True)]
    found, missing = tw.find_matching_columns(mill, rows[cfg["group_row"]], rows[cfg["header_row"]])
    schema = [f["name"] for f in tw._schema(mill).SCHEMA]
    assert not missing and list(found) == schema
    assert list(found.values()) == sorted(found.values())            # one column each, in order
    assert len(rows) == cfg["header_row"] + 1                         # headers only, no data


@pytest.mark.parametrize("mill", ["Plate", "HRC"])
def test_template_round_trips_through_the_reader(mill):
    wb = openpyxl.load_workbook(io.BytesIO(tw.training_template_bytes(mill)))
    ws = wb.active
    header = [(ws.cell(row=tw.LAYOUT[mill]["header_row"] + 1, column=c).value, c)
              for c in range(1, ws.max_column + 1)]          # "TS" occurs under two groups
    filler = _plate_row if mill == "Plate" else _hrc_row
    for i in range(5):
        row = filler(i)
        for text, val in row.items():
            for head, col in header:
                if str(head).lower().replace(" ", "") == text.lower().replace(" ", ""):
                    ws.cell(row=4 + i, column=col, value=val)
    buf = io.BytesIO()
    wb.save(buf)
    frame, info = tw.read_training_sheet(mill, buf.getvalue(), "filled_template.xlsx")
    assert info["format"] == "campaign" and info["rows_read"] == 5 and not info["unmatched"]
    assert frame["Heat_ID"].notna().all() and info["tested"]["TS_BN"] == 5


# --------------------------------------------------------------------------- the fit still works on it
@pytest.mark.parametrize("mill", ["Plate", "HRC"])
def test_reader_output_goes_through_the_feature_module_and_a_small_fit(mill):
    from sklearn.linear_model import Ridge
    from core import scoring
    wb = _plate(160) if mill == "Plate" else _hrc(160)
    frame, info = tw.read_training_sheet(mill, wb, "x.xlsx")
    col = tw.resolve_target(mill, "TS_BN", frame, info)
    X = scoring.feature_matrix(mill, scoring.prepare_frame(mill, frame)).fillna(0.0)
    y = frame[col]
    assert len(X) == len(y) == 160 and np.isfinite(X.to_numpy()).all()
    Ridge(alpha=1.0).fit(X, y)


def test_laminar_speed_is_an_optional_extracted_column_not_a_feature():
    """The plate sheet's 'Laminar Rot Speed' column is read when present and never required."""
    fields = {f["name"]: f for f in tw._schema("Plate").SCHEMA}
    assert fields["ACC_Laminar_Speed"].get("optional") is True
    assert "ACC_Laminar_Speed" not in tw.LAYOUT["Plate"]["essential"]
    from core.mill_config import SPECS
    assert all(row[1] != "ACC_Laminar_Speed" for row in SPECS["Plate"])
    # a sheet that lacks the column still matches every other field
    cfg = tw.LAYOUT["Plate"]
    labels = [lab for lab in tw.template_labels("Plate") if lab[0] != "ACC_Laminar_Speed"]
    group_row = [g for _, g, _ in labels]
    header_row = [h for _, _, h in labels]
    found, missing = tw.find_matching_columns("Plate", group_row, header_row)
    assert missing == ["ACC_Laminar_Speed"]
    assert cfg["essential"][0] in found
