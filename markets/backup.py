"""Copy markets.db to Google Drive a few seconds after a change (one copy per burst of saves)."""

import atexit
import re
import shutil
import sqlite3
import threading
import uuid
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, Optional

from .config import BACKUP_PATH, DB_PATH, connect_db

DELAY = 5.0
KEEP_DAILY = 7
_DAILY_RE = re.compile(r"^markets_(\d{4}-\d{2}-\d{2})\.db$")

_timer: Optional[threading.Timer] = None
_lock = threading.Lock()
_backup_lock = threading.Lock()
_pending = False
_status: Dict[str, Any] = {"ok": None, "at": None, "error": None}


def _now_str() -> str:
    return datetime.now().strftime("%Y-%m-%d %H:%M:%S")


def _prune_daily(daily_dir: Path, keep: int = KEEP_DAILY) -> None:
    entries = []
    for p in daily_dir.iterdir():
        m = _DAILY_RE.match(p.name)
        if m and p.is_file():
            entries.append((m.group(1), p))
    entries.sort(key=lambda item: item[0], reverse=True)
    for _, old_path in entries[keep:]:
        old_path.unlink(missing_ok=True)


def backup_now(source: Optional[Path] = None, target: Optional[Path] = None) -> bool:
    global _pending
    src_path = Path(source) if source is not None else DB_PATH
    dst_path = Path(target) if target is not None else BACKUP_PATH
    with _backup_lock:
        with _lock:
            _pending = False
        now_str = _now_str()
        if not src_path.exists() or not dst_path.parent.exists():
            err = "source missing" if not src_path.exists() else f"backup folder missing: {dst_path.parent}"
            _status.update({"ok": False, "at": now_str, "error": err})
            return False

        # Snapshot locally in small stepped chunks first so Google Drive FUSE I/O never holds a SQLite lock.
        tok = uuid.uuid4().hex[:8]
        local_tmp = src_path.with_name(f"{src_path.name}.backup.{tok}.tmp")
        gdrive_tmp = dst_path.with_name(f"{dst_path.name}.{tok}.tmp")
        daily_dir = dst_path.parent / "daily"
        today_iso = now_str[:10]
        daily_tmp = daily_dir / f"markets_{today_iso}.{tok}.tmp"
        daily_target = daily_dir / f"markets_{today_iso}.db"
        src = connect_db(src_path)
        dst = sqlite3.connect(str(local_tmp))
        try:
            try:
                src.backup(dst, pages=200, sleep=0.02)
                check = dst.execute("PRAGMA quick_check").fetchall()
                if [tuple(r) for r in check] != [("ok",)]:
                    raise RuntimeError(f"backup integrity check failed: {check}")
            finally:
                dst.close()
                src.close()

            shutil.copyfile(local_tmp, gdrive_tmp)
            gdrive_tmp.replace(dst_path)

            daily_dir.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(local_tmp, daily_tmp)
            daily_tmp.replace(daily_target)
            _prune_daily(daily_dir, KEEP_DAILY)

            _status.update({"ok": True, "at": now_str, "error": None})
            return True
        except Exception as e:
            _status.update({"ok": False, "at": now_str, "error": f"{type(e).__name__}: {e}"})
            raise
        finally:
            local_tmp.unlink(missing_ok=True)
            gdrive_tmp.unlink(missing_ok=True)
            daily_tmp.unlink(missing_ok=True)


def last_backup(target: Optional[Path] = None) -> Dict[str, Any]:
    dst_path = Path(target) if target is not None else BACKUP_PATH
    target_dir_exists = dst_path.parent.exists()
    target_exists = dst_path.exists()
    with _lock:
        pending = _pending
    ok = _status["ok"]
    at = _status["at"]
    error = _status["error"]
    if ok is None and target_exists:
        try:
            at = datetime.fromtimestamp(dst_path.stat().st_mtime).strftime("%Y-%m-%d %H:%M:%S")
            ok = True
        except OSError:
            pass
    if not target_dir_exists and error is None:
        ok = False
        error = f"Backup folder not mounted: {dst_path.parent}"
    return {
        "ok": ok,
        "at": at,
        "error": error,
        "target_dir_exists": target_dir_exists,
        "target_exists": target_exists,
        "pending": pending,
    }


def schedule_backup() -> None:
    global _timer, _pending
    with _lock:
        _pending = True
        if _timer:
            _timer.cancel()
        _timer = threading.Timer(DELAY, lambda: _safe(backup_now))
        _timer.daemon = True
        _timer.start()


def flush_backup() -> None:
    global _timer
    should_run = False
    with _lock:
        if _timer:
            _timer.cancel()
            _timer = None
        should_run = _pending
    if should_run:
        _safe(backup_now)


atexit.register(flush_backup)


def _safe(fn) -> None:
    try:
        fn()
    except Exception as e:  # noqa: BLE001 - a missed backup must never break a save
        print(f"[markets] backup failed: {type(e).__name__}: {e}")
