import hashlib
import json
import sqlite3
from contextlib import closing
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).parent
DB = ROOT / "registry.sqlite3"


def datasets():
    frames = [pd.read_csv(ROOT / "data" / f"{name}.csv", parse_dates=["date"])
              for name in ("history", "new_week", "evaluation")]
    for frame in frames:
        if list(frame.columns) != ["date", "attendance", "event", "plates"] or frame.empty or frame.isna().any().any():
            raise ValueError("Check the sample CSV headers and missing values.")
        if not frame.event.isin([0, 1]).all() or (frame[["attendance", "plates"]] < 0).any().any():
            raise ValueError("Invalid attendance, event or plate count.")
    dates = pd.concat(frames).date
    if not dates.is_monotonic_increasing or dates.duplicated().any() or (dates.dt.weekday > 4).any():
        raise ValueError("Use distinct weekdays in chronological order.")
    return frames


def features(frame):
    weekdays = frame.date.dt.weekday
    return np.column_stack([np.ones(len(frame)), frame.attendance, frame.event,
                            *[(weekdays == day).astype(int) for day in range(1, 5)]])


def predict(weights, frame):
    raw = features(frame) @ weights if len(weights) > 1 else np.full(len(frame), weights[0])
    return np.maximum(0, np.rint(raw)).astype(int)


def error(weights, evaluation):
    return float(np.abs(predict(weights, evaluation) - evaluation.plates).mean())


def fingerprint(frame):
    return hashlib.sha256(frame.to_csv(index=False).encode()).hexdigest()


def run(train=False, path=DB):
    history, week, evaluation = datasets()
    with closing(sqlite3.connect(path)) as db, db:
        db.execute("BEGIN IMMEDIATE")
        db.execute("""CREATE TABLE IF NOT EXISTS runs (
            version INTEGER PRIMARY KEY, model TEXT, weights TEXT, train_hash TEXT,
            eval_hash TEXT, days INTEGER, mae REAL, promoted INTEGER, UNIQUE(model, train_hash, eval_hash))""")
        def record(model, weights, data, score, promoted):
            db.execute("INSERT INTO runs VALUES(NULL, ?, ?, ?, ?, ?, ?, ?)",
                       (model, json.dumps(weights), fingerprint(data), fingerprint(evaluation),
                        len(data), score, int(promoted)))
        if not db.execute("SELECT 1 FROM runs LIMIT 1").fetchone():
            weights = [float(history.plates.median())]
            record("Historical median", weights, history, error(weights, evaluation), True)
        active = db.execute("SELECT weights, eval_hash FROM runs WHERE promoted=1 ORDER BY version DESC LIMIT 1").fetchone()
        if active[1] != fingerprint(evaluation):
            raise ValueError("Evaluation data changed. Use the original evaluation CSV for this demo.")
        if train:
            data = pd.concat([history, week], ignore_index=True)
            exists = db.execute("SELECT 1 FROM runs WHERE model=? AND train_hash=? AND eval_hash=?",
                                ("Linear regression", fingerprint(data), active[1])).fetchone()
            if not exists:
                weights = np.linalg.lstsq(features(data), data.plates, rcond=None)[0].tolist()
                score = error(weights, evaluation)
                record("Linear regression", weights, data, score, score < error(json.loads(active[0]), evaluation))
        return pd.read_sql_query("SELECT * FROM runs ORDER BY version", db), evaluation
