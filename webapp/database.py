import json
import sqlite3
from contextlib import contextmanager

class History:
    def __init__(self, path):
        self.path = path

    @contextmanager
    def connect(self):
        db = sqlite3.connect(self.path, timeout=10)
        db.row_factory = sqlite3.Row
        try:
            with db:
                yield db
        finally:
            db.close()

    def initialize(self):
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with self.connect() as db:
            db.execute("PRAGMA journal_mode=WAL")
            db.execute("""CREATE TABLE IF NOT EXISTS requests (
                id TEXT PRIMARY KEY, created_at TEXT NOT NULL,
                filename TEXT NOT NULL, kind TEXT NOT NULL,
                status TEXT NOT NULL, payload TEXT NOT NULL)""")

            for row in db.execute("SELECT payload FROM requests WHERE status='processing'").fetchall():
                value = json.loads(row[0])
                value.update(status="error", error="Обработка прервана перезапуском сервера.")
                db.execute("UPDATE requests SET status=?, payload=? WHERE id=?",
                           (value["status"], json.dumps(value, ensure_ascii=False), value["id"]))

    def save(self, item):
        with self.connect() as db:
            db.execute("""INSERT INTO requests VALUES (?, ?, ?, ?, ?, ?)
                ON CONFLICT(id) DO UPDATE SET status=excluded.status, payload=excluded.payload""",
                (item["id"], item["created_at"], item["filename"], item["kind"], item["status"], json.dumps(item, ensure_ascii=False)))

    def get(self, request_id):
        with self.connect() as db:
            row = db.execute("SELECT payload FROM requests WHERE id=?", (request_id,)).fetchone()
        return json.loads(row[0]) if row else None

    def list(self, limit=20, offset=0):
        with self.connect() as db:
            rows = db.execute("SELECT payload FROM requests ORDER BY created_at DESC, id DESC LIMIT ? OFFSET ?", (limit, offset)).fetchall()
            total = db.execute("SELECT COUNT(*) FROM requests").fetchone()[0]
        return {"items": [json.loads(row[0]) for row in rows], "total": total}

    def all(self):
        with self.connect() as db:
            return [json.loads(row[0]) for row in db.execute("SELECT payload FROM requests ORDER BY created_at DESC, id DESC")]
