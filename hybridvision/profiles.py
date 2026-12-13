import sqlite3
import numpy as np


def initialize(db):
    db.executescript("""
        CREATE TABLE IF NOT EXISTS sessions (
            id INTEGER PRIMARY KEY, person TEXT NOT NULL);
        CREATE TABLE IF NOT EXISTS examples (
            session INTEGER NOT NULL, pose INTEGER NOT NULL, vector BLOB NOT NULL,
            PRIMARY KEY(session, pose));
        CREATE TABLE IF NOT EXISTS prototypes (
            pose INTEGER PRIMARY KEY, vector BLOB NOT NULL, trained_until INTEGER NOT NULL);
    """)


def add_session(db, name, samples):
    if len(samples) != 5:
        raise ValueError("Five poses are required.")
    with db:
        db.execute("BEGIN IMMEDIATE")
        owner = db.execute("SELECT person FROM sessions LIMIT 1").fetchone()
        if owner and owner[0] != name:
            raise ValueError("Use the enrolled name for this single profile.")
        session = db.execute("INSERT INTO sessions(person) VALUES (?)", (name,)).lastrowid
        db.executemany("INSERT INTO examples VALUES (?, ?, ?)",
                       [(session, pose, vector) for pose, vector in enumerate(samples)])


def fit(db):
    with db:
        db.execute("BEGIN IMMEDIATE")
        count, latest = db.execute("SELECT count(*), max(id) FROM sessions").fetchone()
        if count < 2:
            raise ValueError("Complete two five-pose sessions.")
        fitted = []
        for pose in range(5):
            rows = db.execute("SELECT vector FROM examples WHERE pose=?", (pose,))
            vectors = [np.frombuffer(row[0], np.float32) for row in rows]
            if len(vectors) != count:
                raise ValueError("Incomplete session.")
            center = np.mean(vectors, axis=0)
            norm = np.linalg.norm(center)
            if not np.isfinite(norm) or norm < 1e-6:
                raise ValueError("Could not build a valid profile.")
            fitted.append((pose, (center / norm).astype(np.float32).tobytes(), latest))
        db.executemany("INSERT OR REPLACE INTO prototypes VALUES (?, ?, ?)", fitted)
    return count
