"""CRC-checked contiguous samples from the public Hainan University field archive."""
from concurrent.futures import ThreadPoolExecutor
import io
from pathlib import Path
import struct
import zlib
from PIL import Image
from config import RAW
from fetch_transfer import chunk

URL = "https://zenodo.org/api/records/20404766/files/dataset_v3_patches.zip/content"
DIR = RAW / "hainan"
CENTRAL = 1665384990
OFFSETS = (8130000, 3400000, 10200000, 9500000, 1070000, 320000)


def entries(offset):
    b = chunk(CENTRAL+offset, 32000, DIR/f"index{offset}.part", URL)
    i = b.index(b"PK\x01\x02")
    rows = []
    while i+46 < len(b):
        if b[i:i+4] != b"PK\x01\x02":
            raise ValueError("Invalid ZIP directory")
        crc,size,unpacked,n,extra,comment = struct.unpack_from("<IIIHHH", b, i+16)
        start = struct.unpack_from("<I", b, i+42)[0]
        if i+46+n+extra+comment > len(b):
            break
        name = b[i+46:i+46+n].decode()
        if name.endswith(".jpg"):
            rows.append((name,start,size,crc,unpacked))
        i += 46+n+extra+comment
    print(offset,rows[0],rows[-1],flush=True)
    return rows


def sample(offset):
    rows = entries(offset)[:48]
    start = rows[0][1]
    end = rows[-1][1]+rows[-1][2]+256
    if end-start > 3_000_000:
        raise ValueError("Unexpected gap")
    data = chunk(start,end-start,DIR/f"photos{offset}.part",URL)
    for name,pos,size,crc,unpacked in rows:
        _,split,label,file = name.split("/")
        if split not in ("train","val","test") or label not in ("Sand","Loam","Clay") or not file.replace("_","").replace(".jpg","").isalnum():
            raise ValueError(name)
        i = pos-start
        n,extra = struct.unpack_from("<HH",data,i+26)
        if data[i:i+4]!=b"PK\x03\x04" or data[i+30:i+30+n].decode()!=name:
            raise ValueError("Entry mismatch")
        j = i+30+n+extra
        image = zlib.decompress(data[j:j+size],-15)
        if len(image)!=unpacked or zlib.crc32(image)!=crc:
            raise ValueError("Failed checksum")
        photo = Image.open(io.BytesIO(image))
        if photo.size!=(224,224):
            raise ValueError("Bad photo size")
        photo.verify()
        target = DIR/split/label
        target.mkdir(parents=True,exist_ok=True)
        (target/file).write_bytes(image)
    print("Verified",offset,len(rows),flush=True)


if __name__ == "__main__":
    DIR.mkdir(exist_ok=True, parents=True)
    with ThreadPoolExecutor(max_workers=4) as pool:
        list(pool.map(sample, OFFSETS))
