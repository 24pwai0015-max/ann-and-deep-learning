"""Fetch only the public files required by the two real-data experiments."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import hashlib
import subprocess
import time
from http.client import HTTPException
from urllib.request import Request, urlopen

from analytics.health_audit import BMS, battery_table
from config import RAW, prepare_directories
from datasets_real import CHECKSUMS, JPL, verified

BATTERY_URL = ("https://zenodo.org/records/21853137/files/"
               "robobatt_10hz_release_v1.0.0.zip?download=1")


def fetch(url, name, length, start=0, ranged=False):
    target = RAW / name
    if target.exists():
        if target.stat().st_size != length:
            raise ValueError(f"Existing file has unexpected size: {target}")
        return
    part = RAW / (name + ".part")
    failures = 0
    while not part.exists() or part.stat().st_size < length:
        offset = part.stat().st_size if part.exists() else 0
        headers = {"User-Agent": "DuneSense university research dataset downloader"}
        if offset or ranged:
            headers["Range"] = f"bytes={start + offset}-{start + length - 1}"
        try:
            with urlopen(Request(url, headers=headers), timeout=60) as response:
                if "Range" in headers and (response.status != 206 or not
                        response.headers.get("Content-Range", "").startswith(f"bytes {start + offset}-")):
                    raise ValueError("Server did not honor requested range")
                with part.open("ab") as out:
                    while block := response.read(65536):
                        if out.tell() + len(block) > length:
                            raise ValueError("Unexpected file size")
                        out.write(block)
                        if out.tell() % (16 * 1024**2) == 0:
                            print(name, out.tell(), "/", length, flush=True)
            if part.stat().st_size < length:
                raise OSError("Transfer ended early")
        except (OSError, HTTPException) as err:
            failures = 0 if part.exists() and part.stat().st_size > offset else failures + 1
            if failures >= 6:
                raise
            print(name, err, "retrying", flush=True)
            time.sleep(3 + failures * 2)
    if part.stat().st_size != length:
        raise ValueError("Unexpected partial file size")
    part.rename(target)


def fetch_rgb():
    """Resume at the last byte. Commit ranges to disk in order with bounded memory."""
    name = "RGB.tar.gz"
    if (RAW / name).exists():
        return
    part = RAW / (name + ".part")
    total = 978557118
    block_size = 4 * 1024**2

    def read_range(start):
        stop = min(total, start + block_size)
        data = bytearray()
        for attempt in range(8):
            offset = start + len(data)
            if offset == stop:
                return data
            result = subprocess.run(
                ["curl.exe", "--disable", "-fsSL", "--connect-timeout", "25", "--max-time", "240",
                 "--range", f"{offset}-{stop-1}", "--max-filesize", str(stop-offset),
                 JPL + name + "?download=1"], capture_output=True)
            if result.returncode in (0, 18, 28, 56):
                data.extend(result.stdout)
            if len(data) == stop - start:
                return data
            print("Resuming range", offset, result.returncode, flush=True)
            time.sleep(3 * (attempt + 1))
        raise IOError(f"Interrupted range starting at {start}")

    with part.open("ab") as out, ThreadPoolExecutor(max_workers=4) as pool:
        print("Resuming at", out.tell(), flush=True)
        offsets = iter(range(out.tell(), total, block_size))
        pending = []
        for offset in offsets:
            pending.append(pool.submit(read_range, offset))
            if len(pending) >= 5:
                out.write(pending.pop(0).result())
                out.flush()
                print(out.tell(), "/", total, flush=True)
        for future in pending:
            out.write(future.result())
    with part.open("rb") as stream:
        if hashlib.file_digest(stream, "md5").hexdigest() != CHECKSUMS[name]:
            raise ValueError("RGB checksum mismatch")
    part.rename(RAW / name)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("data", choices=("vision", "health", "all"))
    args = ap.parse_args()
    prepare_directories()
    if args.data in ("health", "all"):
        fetch("https://zenodo.org/records/4314249/files/open_DC_motor-processing%20data.xlsx",
              "motor.xlsx", 199590)
        verified("motor.xlsx")
        for key, (start, end, *_) in BMS.items():
            fetch(BATTERY_URL, f"robobatt_{key}.bin", end - start + 1, start, True)
            print("Battery record", key, battery_table(key)[0], flush=True)
    if args.data in ("vision", "all"):
        for name, length in [("train.txt", 5427), ("val.txt", 2700), ("test.txt", 2700),
                             ("Annotations.tar.gz", 2692192)]:
            fetch(JPL + name + "?download=1", name, length)
            verified(name)
            print("Verified", name, flush=True)
        fetch_rgb()
        verified("RGB.tar.gz")
        print("Verified RGB.tar.gz", flush=True)


if __name__ == "__main__":
    main()
