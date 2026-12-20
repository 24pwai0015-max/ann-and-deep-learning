"""Audit real electrical logs independently. No joins or inferred fault labels."""
import gzip
import io
import json
import struct
import zlib
from xml.etree import ElementTree as ET
from zipfile import ZipFile

import pandas as pd

from config import RAW, METRICS, prepare_directories
from datasets_real import verified

# Zenodo 21853137, compact release. Offsets and CRCs from its ZIP central directory.
# Each requested byte range contains one complete compressed ZIP member.
BMS = {
    "a": (906192, 2191003, 986942678, "2026-06-03 02:51:23.2", "2026-06-03 07:11:15.5"),
    "b": (97644834, 98881622, 116109685, "2026-06-08 05:34:21.2", "2026-06-08 09:52:18.4"),
}


def motor_table():
    # Read the numeric columns and cached strings only, without executing workbook content.
    with ZipFile(verified("motor.xlsx")) as book:
        strings = ["".join(item.itertext()) for item in ET.fromstring(book.read("xl/sharedStrings.xml"))]
        sheet = ET.fromstring(book.read("xl/worksheets/sheet1.xml"))
    rows = []
    for row in sheet.findall(".//{*}row"):
        cells = {}
        for cell in row.findall("{*}c"):
            value = cell.findtext("{*}v")
            if value is not None:
                cells[cell.get("r").rstrip("0123456789")] = (
                    strings[int(value)] if cell.get("t") == "s" else float(value)
                )
        rows.append(cells)
    return pd.DataFrame(rows[1:]).rename(columns=rows[0])


def battery_table(condition):
    first, last, crc, start, end = BMS[condition]
    block = (RAW / f"robobatt_{condition}.bin").read_bytes()
    if len(block) != last - first + 1 or block[:4] != b"PK\x03\x04":
        raise ValueError("Incomplete battery table")
    offset = 30 + sum(struct.unpack_from("<HH", block, 26))
    compressed = zlib.decompress(block[offset:], -15)
    if zlib.crc32(compressed) != crc:
        raise ValueError("Battery table failed archive CRC check")
    df = pd.read_csv(io.BytesIO(gzip.decompress(compressed)))
    times = pd.to_datetime(df["timestamp_utc"], utc=True, format="mixed")
    if not times.is_monotonic_increasing or times.duplicated().any():
        raise ValueError("Invalid battery time axis")
    # DECISION: Apply the authors' analysis bounds to exclude setup and disconnection.
    clean = times.between(pd.Timestamp(start, tz="UTC"), pd.Timestamp(end, tz="UTC"))
    return len(df), df.loc[clean].copy()


def summarize(table):
    return {"rows": len(table), "missing": int(table.isna().sum().sum()),
            "range": table.agg(["min", "median", "max"]).round(5).to_dict()}


def forecast_check(df):
    """Five-minute forecast baselines, scored once per non-overlapping future interval."""
    if not df.bin_epoch_ns.diff().dropna().eq(100_000_000).all():
        raise ValueError("Time gap in 10 Hz grid")
    # DECISION: Keep inputs strictly causal and score each routine separately.
    # This forecasts BMS-reported charge, not independently measured capacity.
    horizon = 3000
    soc = df["mean_soc_pct"]
    values = pd.DataFrame({"now": soc, "prior": soc.shift(horizon),
                           "target": soc.shift(-horizon)}).iloc[horizon:-horizon:horizon]
    if values.empty or values.isna().any().any():
        raise ValueError("Invalid forecast windows")
    expected = values.target
    extrapolation = (2 * values.now - values.prior).clip(0, 100)
    return {"forecast_windows": len(values),
            "persistence_mae_pct_points": float((values.now - expected).abs().mean()),
            "linear_trend_mae_pct_points": float((extrapolation - expected).abs().mean())}


def main():
    prepare_directories()
    motor = motor_table()
    cols = ["Voltage", "Current", "speed_rpm", "temp_mot", "temp_amb"]
    report = {"motor": summarize(motor[cols])}
    report["motor"]["fields"] = list(motor.columns)
    report["motor"]["source_files"] = motor["File"].nunique()
    report["motor"]["period"] = [motor.Date.iloc[0], motor.Date.iloc[-1]]
    for condition in BMS:
        total, df = battery_table(condition)
        fields = ["mean_pack_voltage_V", "total_output_current_A", "mean_soc_pct"]
        flags = df.filter(like="fault_state")
        report[condition] = dict(summarize(df[fields]), raw_rows=total, fields=list(df.columns),
                                 fault_fields=len(flags.columns),
                                 rows_with_fault_flag=int(flags.fillna(0).ne(0).any(axis=1).sum()),
                                 missing_fault_fields=int(flags.isna().sum().sum()),
                                 five_minute_baselines=forecast_check(df))
    (METRICS / "health_audit.json").write_text(json.dumps(report, indent=2, allow_nan=False))
    print(json.dumps({name: {k: v for k, v in stats.items() if k != "fields"}
                      for name, stats in report.items()}, indent=2))


if __name__ == "__main__":
    main()
