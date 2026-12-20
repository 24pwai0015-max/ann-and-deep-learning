"""Store exported Casa Autonoma JSON in a local SQLite history for offline analysis."""
import argparse
import hashlib
import json
import sqlite3
from pathlib import Path

DEFAULT_DB = Path(__file__).resolve().parents[1] / "outputs" / "casa_autonoma" / "runs.sqlite3"
SCHEMA = {
    "missions": "id INTEGER, item TEXT, resident TEXT, outcome TEXT, wait REAL, duration REAL, metres REAL, Wh REAL, replans INTEGER",
    "events": "time REAL, mission INTEGER, message TEXT",
    "telemetry": ("t REAL, id INTEGER, room TEXT, state TEXT, x REAL, z REAL, yaw REAL, left REAL, right REAL, "
                  "speed REAL, charge REAL, voltage REAL, current REAL, Wh REAL, metres REAL, nearest REAL, "
                  "replans INTEGER, contacts INTEGER, cargo TEXT, completed INTEGER"),
}


def archive(source, database=DEFAULT_DB):
    raw = source.read_bytes()
    data = json.loads(raw)
    if data.get("source") != "Casa Autonoma 3D simulation":
        raise ValueError("Select a JSON log exported from the 3D research monitor.")
    key = hashlib.sha256(raw).hexdigest()
    database.parent.mkdir(parents=True, exist_ok=True)
    con = sqlite3.connect(database)
    try:
        with con:
            con.execute("CREATE TABLE IF NOT EXISTS runs (run_id TEXT PRIMARY KEY, filename TEXT, imported TEXT)")
            inserted = con.execute("INSERT OR IGNORE INTO runs VALUES (?, ?, datetime('now'))", (key, source.name))
            if inserted.rowcount:
                for table, schema in SCHEMA.items():
                    # The schema and identifiers are local constants. All log values are bound parameters.
                    con.execute(f"CREATE TABLE IF NOT EXISTS {table} (run_id TEXT, {schema})")
                    cols = [field.split()[0] for field in schema.split(",")]
                    marks = ",".join(["?"] * (1 + len(cols)))
                    con.executemany(f"INSERT INTO {table} VALUES ({marks})",
                                    ((key, *(row[col] for col in cols)) for row in data[table]))
            print("Saved" if inserted.rowcount else "Already archived", key[:12], database)
            for room, seconds in con.execute(
                "SELECT room, count(*) * 0.5 FROM telemetry WHERE run_id=? GROUP BY room ORDER BY 2 DESC", (key,)
            ):
                print(f"{room:20} {seconds:7.1f} s")
            print("Closed missions", len(data["missions"]), "Readings", len(data["telemetry"]))
    finally:
        con.close()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("log", type=Path)
    parser.add_argument("--database", type=Path, default=DEFAULT_DB)
    args = parser.parse_args()
    archive(args.log, args.database)
