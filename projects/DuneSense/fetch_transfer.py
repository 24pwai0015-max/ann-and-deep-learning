"""Download selected external test inputs, without unpacking archive paths."""
from concurrent.futures import ThreadPoolExecutor
import io
import subprocess
import struct
import zipfile
import zlib

from PIL import Image

from config import RAW

INSA_URL = "https://zenodo.org/api/records/13322242/files/RGB_Camera.zip/content"
TAIL = 1427539081
ROOT = RAW / "insa"


def chunk(start, size, part, url=INSA_URL):
    failures = 0
    while not part.exists() or part.stat().st_size < size:
        n = part.stat().st_size if part.exists() else 0
        result = subprocess.run(["curl.exe", "-q", "-fsSL", "--connect-timeout", "30",
                                 "--max-time", "95", "--range", f"{start+n}-{start+size-1}",
                                 "--max-filesize", str(size-n), url], capture_output=True)
        if result.returncode in (0, 18, 28, 56) and result.stdout:
            with part.open("ab") as out:
                out.write(result.stdout)
            print(part.name, part.stat().st_size, "/", size, flush=True)
            failures = 0
        else:
            failures += 1
            if failures >= 3:
                raise IOError(result.stderr.decode(errors="replace"))
    if part.stat().st_size != size:
        raise IOError("Bad range length")
    return part.read_bytes()


def get_photo(item):
    entry, path = item
    if path.exists():
        data = path.read_bytes()
    else:
        part = RAW/("insa_"+path.stem.lower().replace("_","")+".part")
        raw = chunk(TAIL+entry.header_offset, entry.compress_size+256, part)
        n, extra = struct.unpack_from("<HH", raw, 26)
        if raw[:4] != b"PK\x03\x04" or raw[30:30+n].decode() != entry.filename:
            raise IOError("Wrong ZIP entry")
        pos = 30+n+extra
        payload = raw[pos:pos+entry.compress_size]
        data = zlib.decompress(payload, -15) if entry.compress_type == 8 else payload
    if len(data) != entry.file_size or zlib.crc32(data) != entry.CRC:
        raise IOError("CRC mismatch for " + entry.filename)
    Image.open(io.BytesIO(data)).verify()
    if not path.exists():
        path.write_bytes(data)
    print("Verified", path.name, flush=True)


def photos(numbers=(1,2)):
    ROOT.mkdir(parents=True, exist_ok=True)
    index = RAW/"insa.tail"
    if not index.exists():
        index.write_bytes(chunk(TAIL, 262144, RAW/"insa_index.part"))
    with zipfile.ZipFile(index) as archive:
        items = [(archive.getinfo(f"RGB_Camera/{folder}/{key} {i}.png"), ROOT/f"{key}_{i}.png")
                 for i in numbers for folder, key in (("SandHostun","Hostun"), ("Gravel","Gravel"))]
    with ThreadPoolExecutor(max_workers=4) as pool:
        list(pool.map(get_photo, items))


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--development", action="store_true", help="Fetch separate adaptation photos 3–6")
    photos(range(3,7) if parser.parse_args().development else (1,2))
