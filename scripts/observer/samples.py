"""Local review queue. Pending samples are never used as training labels."""

import hashlib
import io
import json
from pathlib import Path
import sqlite3
import time
from uuid import uuid4

from .state import LABELS

SHAPES = (
    "minus",
    "square",
    "overlap",
    "cross",
    "play",
    "pause",
    "next",
    "previous",
    "fast",
    "switch_left",
    "switch_right",
    "checked",
    "ellipsis",
    "menu",
    "plus",
    "other",
)
CLASSES = SHAPES + ("send", "stop", "voice")
ZH = (
    "横线",
    "方框",
    "重叠方框",
    "叉号",
    "播放",
    "暂停",
    "下一项",
    "上一项",
    "快进",
    "滑块在左",
    "滑块在右",
    "已勾选",
    "更多",
    "菜单",
    "加号",
    "其他",
    "发送箭头",
    "停止方块",
    "语音入口",
)
NAMES = dict(zip(CLASSES, ZH))
ALLOWED = {"caption": ("minus", "square", "overlap", "cross"), "composer": ("send", "stop", "voice")}
MAX_ITEMS = 1500
MODEL_ID = "3c50c4e215690a21503f197b700ffc6983aa4c50f3d4761b35ae1290a3d148e8"


def data_dir():
    from local_llama import DATA, prepare

    prepare()
    from freefall.private_dir import ensure_private_dir

    path = DATA / "perception"
    ensure_private_dir(path, "Freefall icon samples")
    return path


class Store:
    def __init__(self, directory=None):
        self.path = Path(directory) if directory else data_dir()
        self.path.mkdir(parents=True, exist_ok=True)
        self.db = sqlite3.connect(self.path / "samples.sqlite", timeout=2)
        self.db.execute("PRAGMA secure_delete=ON")
        self.db.executescript("""
        CREATE TABLE IF NOT EXISTS samples(
          id INTEGER PRIMARY KEY, digest TEXT NOT NULL UNIQUE, source TEXT NOT NULL, proposed TEXT NOT NULL,
          predicted TEXT NOT NULL, score REAL, png BLOB NOT NULL, created INTEGER NOT NULL,
          session TEXT NOT NULL, verified TEXT);
        CREATE TABLE IF NOT EXISTS edges(
          id INTEGER PRIMARY KEY, session TEXT NOT NULL, created INTEGER NOT NULL,
          before_state TEXT, after_state TEXT NOT NULL, evidence INTEGER REFERENCES samples(id) ON DELETE SET NULL);
        CREATE TABLE IF NOT EXISTS heads(
          version TEXT PRIMARY KEY, created INTEGER NOT NULL, base TEXT NOT NULL,
          n INTEGER NOT NULL, centers TEXT NOT NULL, active INTEGER NOT NULL);
        PRAGMA foreign_keys=ON;
        """)
        self.session = uuid4().hex
        self.before = None

    def close(self):
        self.db.close()

    def counts(self):
        return self.db.execute("SELECT count(*),count(verified) FROM samples").fetchone()

    def capture(self, source, label, image, prediction, score):
        if label not in ALLOWED.get(source, ()) or prediction not in CLASSES:
            raise ValueError("unexpected training label")
        if not (8 <= image.width <= 96 and 8 <= image.height <= 96):
            raise ValueError("invalid icon dimensions")
        out = io.BytesIO()
        image.convert("RGB").save(out, "PNG")
        blob = out.getvalue()
        digest = hashlib.sha256(blob).hexdigest()
        old = self.db.execute("SELECT id,proposed FROM samples WHERE digest=?", (digest,)).fetchone()
        if old:
            return (old[0] if old[1] == label else None), False
        with self.db:
            if self.counts()[0] >= MAX_ITEMS:
                return None, False
            cur = self.db.execute(
                """INSERT OR IGNORE INTO samples
                (digest,source,proposed,predicted,score,png,created,session) VALUES (?,?,?,?,?,?,?,?)""",
                (digest, source, label, prediction, round(score, 4), blob, int(time.time()), self.session),
            )
            return (cur.lastrowid, True) if cur.rowcount else (None, False)

    def transition(self, state, evidence=None):
        if state not in LABELS:
            raise ValueError("unexpected state")
        if self.before == state or state == "checking":
            return
        with self.db:
            self.db.execute(
                "INSERT INTO edges(session,created,before_state,after_state,evidence) VALUES(?,?,?,?,?)",
                (self.session, int(time.time()), self.before, state, evidence),
            )
            self.db.execute("DELETE FROM edges WHERE id <= (SELECT max(id)-5000 FROM edges)")
        self.before = state

    def pending(self):
        return self.db.execute("""SELECT id,source,proposed,predicted,score,png FROM samples
                                 WHERE verified IS NULL ORDER BY id LIMIT 1""").fetchone()

    def review(self, ident, label):
        if label is not None and label not in CLASSES:
            raise ValueError("unknown label")
        with self.db:
            if label is None:
                self.db.execute("DELETE FROM samples WHERE id=? AND verified IS NULL", (ident,))
            else:
                self.db.execute("UPDATE samples SET verified=? WHERE id=? AND verified IS NULL", (label, ident))

    def train(self, model):
        # Fit class centroids on the frozen 576-D backbone. Keep the original 16-way head intact.
        import numpy as np
        from PIL import Image

        sums = {}
        n = 0
        for label, blob in self.db.execute("SELECT verified,png FROM samples WHERE verified IS NOT NULL"):
            if label not in CLASSES:
                raise ValueError("invalid label")
            with Image.open(io.BytesIO(blob)) as im:
                vec = model.features(im)[1]
            sums[label] = sums.get(label, 0) + vec
            n += 1
        if len(sums) < 2:
            raise ValueError("至少需要两个不同类别的已复核样本。")
        centers = {k: (v / max(float(np.linalg.norm(v)), 1e-8)).tolist() for k, v in sums.items()}
        version = uuid4().hex[:12]
        with self.db:
            self.db.execute(
                "INSERT INTO heads VALUES(?,?,?,?,?,0)",
                (version, int(time.time()), MODEL_ID, n, json.dumps(centers, allow_nan=False)),
            )
            self.db.execute("""DELETE FROM heads WHERE active=0 AND rowid NOT IN
                               (SELECT rowid FROM heads ORDER BY rowid DESC LIMIT 5)""")
        return version, n

    def activate(self, version):
        with self.db:
            self.db.execute("UPDATE heads SET active=0")
            if (
                version
                and not self.db.execute(
                    "UPDATE heads SET active=1 WHERE version=? AND base=?", (version, MODEL_ID)
                ).rowcount
            ):
                raise ValueError("候选版本不存在或模型已变更。")

    def load(self):
        row = self.db.execute("SELECT centers FROM heads WHERE active=1 AND base=?", (MODEL_ID,)).fetchone()
        return json.loads(row[0]) if row else {}

    def clear(self):
        with self.db:
            for table in ("edges", "samples", "heads"):
                self.db.execute("DELETE FROM " + table)
