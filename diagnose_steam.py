"""Run in the PA4 folder: python diagnose_steam.py
Tests the real rating lookup used by the app."""
from steam_client import _fetch_app

for name, app_id in [("Hollow Knight", 367520), ("Stardew Valley", 413150), ("Portal 2", 620)]:
    try:
        g = _fetch_app(app_id, "us")
        print(f"{name}: rating={g['rating']!r} pct={g['review_pct']} loaded={g['reviews_ok']}")
    except Exception as e:  # noqa: BLE001
        print(f"{name}: ERROR {type(e).__name__}: {e}")