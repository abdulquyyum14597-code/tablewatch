import json
import os
import shutil
import tempfile

os.environ["DATA_DIR"] = tempfile.mkdtemp()  # before the app is imported: tests never touch real data

import pytest

from app import store

TABLE = {"name": "Table 1", "kind": "table", "poly": [[0.0, 0.5], [0.5, 0.5], [0.5, 1.0], [0.0, 1.0]]}


def clothes(**share):
    """A clothing histogram: 36 colour bins, then 4 greys."""
    h = [0.0] * 40
    for k, v in share.items():
        h[{"pink": 31, "green": 13, "skin": 0, "black": 36, "grey": 38}[k]] = v
    return h


RED, BLUE = clothes(pink=1), clothes(green=1)


def person(tid, start, end, x=0.25, y=0.8, step=0.2):
    """A person who stays in one place. Their feet are at (x, y)."""
    n = round((end - start) / step)
    return [(round(start + i * step, 2), tid, x - 0.05, y - 0.3, x + 0.05, y) for i in range(n + 1)]


@pytest.fixture(autouse=True)
def empty_data():
    shutil.rmtree(store.DATA, ignore_errors=True)
    store.DATA.mkdir(parents=True)


@pytest.fixture
def video():
    """60 seconds. Customer 1 sits from 5 to 50 s. Staff 2 comes from 30 to 35 s."""

    def make(vid="v1", sample=True, boxes=None, **meta):
        boxes = boxes or person(1, 5, 50) + person(2, 30, 35, x=0.35) + person(2, 35.2, 60, x=0.9)
        base = {"name": "Test", "duration": 60, "status": "ready", "sample": sample, "created": 0}
        store.update_meta(vid, **{**base, "zones": [TABLE], "staff": [2], **meta})
        con = store.connect(vid)
        with con:
            con.executescript("DELETE FROM boxes; DELETE FROM people; DELETE FROM answers;")
            con.executemany("INSERT INTO boxes VALUES(?,?,?,?,?,?)", boxes)
            ids = {b[1] for b in boxes}
            rows = [(i, json.dumps(RED if i == 2 else BLUE), 0) for i in ids]
            con.executemany("INSERT INTO people VALUES(?,?,?)", rows)
        con.close()
        return vid

    return make
