"""Steam Store helpers: find a game by title, return price, rating, description."""

from __future__ import annotations

import re
import time
from concurrent.futures import ThreadPoolExecutor
from difflib import SequenceMatcher
from urllib.parse import quote

import requests
from requests.adapters import HTTPAdapter

HEADERS = {
    "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 "
    "(KHTML, like Gecko) Chrome/124.0 Safari/537.36",
    "Accept-Language": "en-US,en;q=0.9",
}
SESSION = requests.Session()
SESSION.headers.update(HEADERS)
# Bigger connection pool: the app sends several requests at the same time.
SESSION.mount("https://", HTTPAdapter(pool_connections=10, pool_maxsize=20))

# Only these HTTP errors are worth retrying (throttling / temporary server trouble).
# Anything else (e.g. 404) will not fix itself, so we fail fast instead of waiting.
RETRY_STATUSES = {403, 429, 500, 502, 503, 504}


class SteamError(Exception):
    pass


def get_json(url: str, params: dict, step: str, retries: int = 3):
    """GET + parse JSON, retrying only when a retry can actually help."""
    last = ""
    for attempt in range(retries):
        retryable = True
        try:
            r = SESSION.get(url, params=params, timeout=10)
            if r.status_code == 200:
                return r.json()
            last = f"HTTP {r.status_code}: {r.text[:80]!r}"
            retryable = r.status_code in RETRY_STATUSES
        except ValueError:  # empty / non-JSON body
            last = f"HTTP 200 but non-JSON body: {r.text[:80]!r}"
            retryable = not r.history  # redirected to a web page: retrying won't help
        except requests.RequestException as e:
            last = f"{type(e).__name__}: {e}"
        if not retryable or attempt == retries - 1:
            break  # no point sleeping after the last attempt
        time.sleep(1.5 * (attempt + 1))
    raise SteamError(f"[{step}] {last}")


def _norm(s: str) -> str:
    return re.sub(r"[^a-z0-9 ]", "", s.lower().replace("&", "and")).strip()


def _is_match(query: str, name: str) -> bool:
    q, n = _norm(query), _norm(name)
    return bool(q and n) and (q in n or n in q or SequenceMatcher(None, q, n).ratio() >= 0.6)


def _search(title: str, cc: str) -> list[dict]:
    """Store search first, community search as a fallback."""
    try:
        data = get_json(
            "https://store.steampowered.com/api/storesearch/",
            {"term": title, "cc": cc, "l": "english"},
            "store search",
        )
        if data.get("items"):
            return data["items"]
        err = "store search returned no items"
    except SteamError as e:
        err = str(e)
    try:
        apps = get_json(
            f"https://steamcommunity.com/actions/SearchApps/{quote(title)}", {}, "community search"
        )
        return [{"id": int(a["appid"]), "name": a["name"]} for a in apps]
    except SteamError as e:
        raise SteamError(f"{err} | {e}") from e


def _score_label(pct: int, total: int) -> str:
    """Approximation of Steam's review label, used only for the fallback source."""
    if total < 10:
        return "Not enough reviews"
    if pct >= 95 and total >= 500:
        return "Overwhelmingly Positive"
    if pct >= 80:
        return "Very Positive" if total >= 50 else "Positive"
    if pct >= 70:
        return "Mostly Positive"
    if pct >= 40:
        return "Mixed"
    if pct >= 20:
        return "Mostly Negative"
    return "Very Negative" if total >= 50 else "Negative"


def _steamspy_summary(app_id: int) -> dict:
    """Fallback rating from SteamSpy when Steam's own review endpoint is unavailable."""
    try:
        r = SESSION.get(
            "https://steamspy.com/api.php",
            params={"request": "appdetails", "appid": app_id},
            timeout=10,
        )
        data = r.json()
        positive, negative = int(data.get("positive", 0)), int(data.get("negative", 0))
    except Exception:  # noqa: BLE001
        return {}
    total = positive + negative
    if not total:
        return {}
    pct = round(positive / total * 100)
    return {"total_reviews": total, "total_positive": positive,
            "review_score_desc": _score_label(pct, total)}


def _fetch_app(app_id: int, cc: str) -> dict | None:
    """Details, price and rating. Errors raise, so they aren't cached."""
    # Details and reviews don't depend on each other, so fetch them at the same time.
    with ThreadPoolExecutor(max_workers=2) as pool:
        details_job = pool.submit(
            get_json,
            "https://store.steampowered.com/api/appdetails",
            {"appids": app_id, "cc": cc, "l": "english"},
            "app details",
        )
        # Only query_summary (the rating totals) is used; the review texts are ignored.
        reviews_job = pool.submit(
            get_json,
            f"https://store.steampowered.com/appreviews/{app_id}",
            {"json": 1, "filter": "all", "language": "english",
             "purchase_type": "all", "num_per_page": 20},
            "reviews",
            5,
        )
        details = details_job.result()  # no details = nothing to show, so let this raise
        try:
            reviews = reviews_job.result()
        except SteamError:
            reviews = None  # keep the game even if reviews fail

    data = details.get(str(app_id), {})
    if not data.get("success"):
        return None
    d = data["data"]

    if d.get("is_free"):
        price = "Free"
    elif "price_overview" in d:
        po = d["price_overview"]
        price = po["final_formatted"]
        if po.get("discount_percent"):
            price += f" (-{po['discount_percent']}%)"
    else:
        price = "N/A"

    summary = (reviews or {}).get("query_summary", {})
    ratings_loaded = reviews is not None
    if not summary.get("total_reviews"):  # Steam gave no usable rating: try the fallback
        fallback = _steamspy_summary(app_id)
        if fallback:
            summary, ratings_loaded = fallback, True
    total, positive = summary.get("total_reviews", 0), summary.get("total_positive", 0)
    if total:
        rating = f"{round(positive / total * 100)}% {summary.get('review_score_desc', '')} ({total:,} reviews)"
    else:
        rating = "No reviews"

    return {
        "name": d["name"],
        "app_id": app_id,
        "genres": [g["description"] for g in d.get("genres", [])],
        "summary": d.get("short_description", ""),
        "price": price,
        "rating": rating.replace("  ", " ").strip(),
        "image": d.get("header_image"),
        "metacritic": (d.get("metacritic") or {}).get("score"),
        "review_pct": round(positive / total * 100) if total else None,
        "review_label": summary.get("review_score_desc", "No reviews"),
        "review_total": total,
        "url": f"https://store.steampowered.com/app/{app_id}",
        "reviews_ok": ratings_loaded,
    }


# Remembers successful lookups (title + region) so repeat searches skip Steam entirely.
# Only successes are stored, so a temporary Steam failure is never remembered.
_FOUND: dict[tuple[str, str], dict] = {}


def find_game(title: str, cc: str = "us") -> tuple[dict | None, str]:
    """Return (game_info, status_message). game_info is None when not found."""
    key = (_norm(title), cc)
    if key in _FOUND:
        return dict(_FOUND[key]), "OK (cached)"
    try:
        items = _search(title, cc)
        if not items and ":" in title:  # retry without the subtitle
            items = _search(title.split(":")[0], cc)
        matches = [i for i in items if _is_match(title, i["name"])]
        if not matches:
            seen = ", ".join(i["name"] for i in items[:3]) or "nothing"
            return None, f"No close title match (Steam returned: {seen})"
        best = max(matches, key=lambda i: SequenceMatcher(None, _norm(title), _norm(i["name"])).ratio())
        game = _fetch_app(best["id"], cc)
        if not game:
            return None, f"Found '{best['name']}' but store details unavailable"
        if game["reviews_ok"]:  # never remember a game whose rating failed to load
            _FOUND[key] = game
        return dict(game), f"OK -> {game['name']}"
    except SteamError as e:
        return None, f"Steam error {e}"
    except Exception as e:  # noqa: BLE001
        return None, f"Unexpected error: {type(e).__name__}: {e}"