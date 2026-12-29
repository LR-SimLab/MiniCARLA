"""Extract only XODRs from the CARLA 0.9.15 Windows distribution using byte ranges."""
import argparse
import hashlib
import io
import os
import struct
import time
import urllib.request
import zipfile
from pathlib import Path

BASE = "https://carla-releases.s3.us-east-005.backblazeb2.com/Windows/"
TOWNS = ("Town12", "Town13", "Town01", "Town02", "Town03", "Town04", "Town05",
         "Town06", "Town07", "Town10HD", "Town11", "Town15")


# Official 0.9.15 Windows release. Verify existing local sources as well as new downloads.
SHA256 = {
    "Town01": "97a7f6ac67812567e5c8ee0599cd823b23f80f30f3f97c502212e38b72e2b709",
    "Town02": "953c05f17def231239ffcadba3307628a82d0d335b67b4e29c3098f7aed1dd7d",
    "Town03": "abf177bcd9b66cfefb7ac4919f6456815f1384f4229f1343c8a6a90bbb7713c9",
    "Town04": "4dddd1560ab7812b0e89cd4a523d8b6f2b93947eafb496d9eeb83cc772116c85",
    "Town05": "7edc53b0be840e177598da7a4ed9571146d7b2595ce280d154c90f92e8a48851",
    "Town06": "a90b613175fa837fdc128ddfaf5ddad25797b128fdbd8cd945974bc21a60496e",
    "Town07": "be730652769e993e27f748ba5793dba9e49d299205146a7a8db0bcd17af877bf",
    "Town10HD": "5d883b799f634030af92be1e9d79d107845540ba04338e8c60e095be1aef7be7",
    "Town11": "52ffa8412425b87394afa6a37bf0b688c0584a24df6ae88fea53866acb91e222",
    "Town12": "26fa53d4902ac3397d35f948969f0c77c1bf023755ede2c67edf00bef817151f",
    "Town13": "5354326f2fe4d26f0dcb5c82acf462257e638278363ab7adecb97ec3aa1f426f",
    "Town15": "8e9c69cfb3e750ace3e5d6b057e46786952a073c3924f319bbabb1a166dc2c17",
}


def fetch(url, start, end):
    for attempt in range(4):
        try:
            req = urllib.request.Request(url, headers={"Range": f"bytes={start}-{end}"})
            with urllib.request.urlopen(req, timeout=60) as response:
                prefix, _, size = response.headers.get("Content-Range", "").partition("/")
                if response.status != 206 or not size.isdigit() or prefix != f"bytes {start}-{end}":
                    raise IOError("Unexpected range response")
                data = response.read()
                if len(data) != end - start + 1:
                    raise IOError("Truncated range")
                return data, int(size)
        except OSError:
            if attempt == 3:
                raise
            time.sleep(1 << attempt)


class Archive(io.RawIOBase):
    """zipfile reads the end record and central directory; coalesce small reads."""
    def __init__(self, name):
        self.url = BASE + name + "_0.9.15.zip"
        self.pos = self.cache_at = 0
        self.cache, self.size = fetch(self.url, 0, 3)
        print(self.url, self.size, flush=True)

    def seek(self, offset, whence=0):
        self.pos = (0, self.pos, self.size)[whence] + offset
        return self.pos

    def tell(self):
        return self.pos

    def seekable(self):
        return True

    def read(self, n=-1):
        start = self.pos
        self.pos = end = self.size if n < 0 else min(start + n, self.size)
        if end <= start:
            return b""
        if start < self.cache_at or end > self.cache_at + len(self.cache):
            self.cache_at = max(0, start - 256) if end == self.size else start
            self.cache, size = fetch(self.url, self.cache_at, min(self.size, max(end, start+4096))-1)
            if size != self.size:
                raise IOError("Archive changed during read")
        return self.cache[start-self.cache_at:end-self.cache_at]

    def extract(self, town, member, out):
        import zlib
        print(town, member.filename, member.file_size, flush=True)
        offset = member.header_offset
        # A fixed 30-byte local header plus name and optional ZIP64 extra fields.
        buf, _ = fetch(self.url, offset, min(self.size-1, offset+member.compress_size+4096))
        if buf[:4] != b'PK\x03\x04':
            raise IOError("Unexpected local header")
        begin = 30 + sum(struct.unpack_from("<HH", buf, 26))
        data = buf[begin:begin+member.compress_size]
        if member.compress_type == zipfile.ZIP_DEFLATED:
            data = zlib.decompress(data, -15)
        if len(data) != member.file_size or zlib.crc32(data) != member.CRC:
            raise IOError("XODR size or CRC mismatch")
        if hashlib.sha256(data).hexdigest() != SHA256[town]:
            raise IOError(f"{town}: release digest mismatch")
        tmp = out.with_suffix(".part")
        tmp.write_bytes(data)
        os.replace(tmp, out)
        print(out, hashlib.sha256(data).hexdigest(), flush=True)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--towns", nargs="+", default=list(TOWNS), choices=TOWNS)
    ap.add_argument("--out", type=Path, default=Path("data/xodr"))
    args = ap.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    missing = []
    for town in dict.fromkeys(args.towns):
        local = args.out / f"{town}.xodr"
        if not local.exists():
            missing.append(town)
        elif hashlib.sha256(local.read_bytes()).hexdigest() != SHA256[town]:
            raise IOError(f"Existing file differs from release: {local}. Select a separate --out")
        else:
            print("Verified", local, SHA256[town], flush=True)
    for archive in ("CARLA", "AdditionalMaps"):
        if not missing:
            break
        remote = Archive(archive)
        with zipfile.ZipFile(remote) as zf:
            entries = {Path(f.filename).stem: f for f in zf.infolist() if f.filename.endswith(".xodr")}
            print(len(zf.infolist()), sorted(entries), flush=True)
            for town in missing.copy():
                if town in entries:
                    remote.extract(town, entries[town], args.out / f"{town}.xodr")
                    missing.remove(town)
    if missing:
        raise SystemExit(f"Missing towns: {missing}")


if __name__ == "__main__":
    main()
