"""Downloads three MOT17 training videos, not the whole 5.9 GB zip. Licence CC BY-NC-SA 3.0: never commit them."""

import io
import zipfile
from pathlib import Path

import requests

URL = "https://motchallenge.net/data/MOT17.zip"
DATA = Path(__file__).parent / "data"
SEQS = ["MOT17-02", "MOT17-04", "MOT17-09"]  # every training sequence filmed by a camera that does not move
BLOCK = 8 << 20


class RemoteFile(io.RawIOBase):
    """A web file that zipfile can read in parts."""

    def __init__(self, url: str):
        self.url, self.pos, self.block, self.start = url, 0, b"", 0
        self.http = requests.Session()
        self.size = int(self.http.head(url, timeout=60).headers["Content-Length"])

    def seekable(self):
        return True

    def readable(self):
        return True

    def tell(self):
        return self.pos

    def seek(self, offset, whence=0):
        self.pos = offset + (0, self.pos, self.size)[whence]
        return self.pos

    def _load(self):
        for attempt in range(5):
            try:
                last = min(self.pos + BLOCK, self.size) - 1
                r = self.http.get(self.url, headers={"Range": f"bytes={self.pos}-{last}"}, timeout=120)
                if r.status_code != 206:
                    raise OSError(f"The server sent {r.status_code}, not a part of the file.")
                self.block, self.start = r.content, self.pos
                return
            except (requests.RequestException, OSError):
                if attempt == 4:
                    raise

    def readinto(self, out):
        if self.pos >= self.size:
            return 0
        if not self.start <= self.pos < self.start + len(self.block):
            self._load()
        at = self.pos - self.start
        part = self.block[at : at + len(out)]
        out[: len(part)] = part
        self.pos += len(part)
        return len(part)


def fetch() -> None:
    wanted = tuple(f"MOT17/train/{s}-FRCNN/{part}" for s in SEQS for part in ("img1/", "gt/gt.txt", "seqinfo.ini"))
    with zipfile.ZipFile(io.BufferedReader(RemoteFile(URL), 1 << 20)) as z:  # zipfile checks the CRC of every file
        for info in z.infolist():
            path = DATA / info.filename
            if (
                info.filename.startswith(wanted)
                and not info.is_dir()
                and not (path.exists() and path.stat().st_size == info.file_size)
            ):
                z.extract(info, DATA)
        print("MOT17 is ready.")


if __name__ == "__main__":
    fetch()
