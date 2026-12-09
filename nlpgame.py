from __future__ import annotations

import json
import os
import re
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pandas as pd
import streamlit as st
from dotenv import load_dotenv
from google import genai
from google.genai import types

import prompts
from steam_client import find_game

load_dotenv()  # reads .env into the environment

MODEL = os.getenv("GEMINI_MODEL", "gemini-3.5-flash-lite")
EMBED_MODEL = os.getenv("GEMINI_EMBED_MODEL", "gemini-embedding-001")
N_CANDIDATES = 12  # titles Gemini suggests
N_LOOKUPS = 8      # games to fetch from Steam before ranking
N_RESULTS = 5

COUNTRIES = {
    "United States (USD)": "us",
    "Thailand (THB)": "th",
    "United Kingdom (GBP)": "gb",
    "Europe (EUR)": "de",
    "Japan (JPY)": "jp",
}


# ------------------------------------------------------------------ Gemini ---
@st.cache_resource
def get_client() -> genai.Client:
    return genai.Client()  # reads GEMINI_API_KEY


def ask_json(prompt: str, temperature: float = 0.4):
    """Send a prompt to Gemini and parse the JSON answer."""
    response = get_client().models.generate_content(
        model=MODEL,
        contents=prompt,
        config=types.GenerateContentConfig(
            response_mime_type="application/json", temperature=temperature
        ),
    )
    text = re.sub(r"^```(?:json)?|```$", "", (response.text or "").strip(), flags=re.M).strip()
    return json.loads(text)


def suggest_games(description: str) -> tuple[dict, list[dict]]:
    """Extract the user's intent and get candidate game titles."""
    prompt = prompts.SUGGEST_GAMES.substitute(description=description, n=N_CANDIDATES)
    data = ask_json(prompt, temperature=0.7)
    intent = data.get("intent", {})
    candidates = [
        {"title": g["title"], "reason": g.get("reason", "")}
        for g in data.get("games", [])
        if isinstance(g, dict) and g.get("title")
    ]
    return intent, candidates


def rank_by_similarity(description: str, games: list[dict]) -> tuple[list[dict], str]:
    """Rank games by embedding similarity to the description (falls back to given order)."""
    try:
        texts = [description] + [f"{g['name']}. {', '.join(g['genres'])}. {g['summary']}" for g in games]
        resp = get_client().models.embed_content(model=EMBED_MODEL, contents=texts)
        vecs = np.array([e.values for e in resp.embeddings], dtype=float)
        vecs /= np.linalg.norm(vecs, axis=1, keepdims=True)
        sims = vecs[1:] @ vecs[0]
        ranked = [{**g, "match": float(s)} for g, s in zip(games, sims)]
        return sorted(ranked, key=lambda g: g["match"], reverse=True), ""
    except Exception as e:  # noqa: BLE001
        note = f"Embedding ranking skipped ({type(e).__name__}: {e}). Using Gemini's order."
        return [{**g, "match": None} for g in games], note


# --------------------------------------------------------------- DataFrame ---
def build_dataframe(games: list[dict]) -> pd.DataFrame:
    df = pd.DataFrame(
        {
            "Game": [g["name"] for g in games],
            "Rating": [g["rating"] for g in games],
            "Price": [g["price"] for g in games],
            "Description": [g["summary"] for g in games],
            "Match": [g["match"] for g in games],
            "Steam": [g["url"] for g in games],
        }
    )
    df.index = range(1, len(df) + 1)
    df.index.name = "Rank"
    return df


# ---------------------------------------------------------------------- UI ---
def centered(text: str, tag: str = "p") -> None:
    """Centered text. st.markdown is the only built-in way to align text."""
    st.markdown(f"<{tag} style='text-align:center'>{text}</{tag}>", unsafe_allow_html=True)


def render_game(game: dict, rank: int) -> None:
    """One result card: image, key numbers, description."""
    with st.container(border=True):
        col_img, col_info = st.columns([1, 2])
        with col_img:
            if game.get("image"):
                st.image(game["image"], width="stretch")
            if game.get("match") is not None:
                st.progress(min(max(game["match"], 0.0), 1.0), text=f"Match: {game['match']:.0%}")
        with col_info:
            st.subheader(f"{rank}. {game['name']}")
            if game["genres"]:
                st.caption(" · ".join(game["genres"]))
            if game.get("reason"):
                st.write(f"💡 **Why it matches:** {game['reason']}")

            c1, c2, c3 = st.columns(3)
            c1.metric("Price", game["price"])
            if game["review_pct"] is not None:
                c2.metric("Steam rating", f"{game['review_pct']}%")
                c2.caption(f"{game['review_label']} · {game['review_total']:,} reviews")
            else:
                c2.metric("Steam rating", "N/A")
            c3.metric("Metacritic", game["metacritic"] or "N/A")

        st.markdown("**📖 Description**")
        st.write(game["summary"])
        st.link_button("View on Steam", game["url"])


def main() -> None:
    st.set_page_config(page_title="Find Your Next Game", page_icon="🎮", layout="wide")

    # ---- Header: app name, top middle ----------------------------------------
    centered("🎮 Find Your Next Game <3", "h1")
    centered("<small>Developed by 6940244722 Suchanyamas Torapub</small>")
    centered("Describe the game you want to play next. It can be a genre, a theme, or simply your favortie game! We'll find 5 of the best matches on Steam.")

    if not os.getenv("GEMINI_API_KEY"):
        st.error("GEMINI_API_KEY not found. Add it to your .env file and restart the app.")
        st.stop()

    # ---- Search box + button, centered ----------------------------------------
    # A form lets the user press Enter to search, just like clicking the button.
    _, middle, _ = st.columns([1, 2, 1])
    with middle:
        with st.form("search", border=False):
            description = st.text_input(
                "Search",
                placeholder="e.g. a game like Red Dead Redemption 2",
                label_visibility="collapsed",
            ).strip()
            col_region, col_button = st.columns([3, 2])
            region = col_region.selectbox(
                "Price region",
                list(COUNTRIES),
                format_func=lambda label: f"💰 Prices in {label}",
                label_visibility="collapsed",
            )
            submitted = col_button.form_submit_button("Lets go!", type="primary", width="stretch")
    country = COUNTRIES[region]

    if not submitted:
        return
    if not description:
        st.warning("Describe the game you want first.")
        return

    # ---- Pipeline ---------------------------------------------------------------
    games, note = [], ""
    with st.status("Working...", expanded=True) as status:
        st.write("Breaking down your description...")
        try:
            intent, candidates = suggest_games(description)
        except Exception as e:  # noqa: BLE001
            status.update(label="Gemini failed", state="error")
            st.error(f"Gemini request failed: {e}")
            st.stop()

        st.write("Fetching price and rating from Steam...")
        with ThreadPoolExecutor(max_workers=4) as pool:  # all lookups at once
            results = list(pool.map(lambda c: find_game(c["title"], country), candidates))

        seen = set()
        for c, (game, _msg) in zip(candidates, results):
            if len(games) >= N_LOOKUPS:
                break
            if game and game["app_id"] not in seen:
                seen.add(game["app_id"])
                game["reason"] = c["reason"]
                games.append(game)

        if games:
            st.write("Ordering by similarity to your description...")
            games, note = rank_by_similarity(description, games)
            games = games[:N_RESULTS]
        status.update(label="Done" if games else "No games found", state="complete" if games else "error")

    if intent:
        st.caption(
            "How we understood your request: "
            + " · ".join(f"**{k}**: {', '.join(v) if isinstance(v, list) else v}" for k, v in intent.items() if v)
        )

    # ---- Results: cards first, then the table -----------------------------------
    if games:
        for rank, game in enumerate(games, start=1):
            render_game(game, rank)

        centered("Summary table", "h3")
        df = build_dataframe(games)
        st.dataframe(
            df,
            width="stretch",
            column_config={
                "Description": st.column_config.TextColumn(width="large"),
                "Match": st.column_config.ProgressColumn(min_value=0.0, max_value=1.0, format="%.2f"),
                "Steam": st.column_config.LinkColumn(display_text="Open"),
            },
        )
        # on_click="ignore" keeps the page from re-running (and losing results) on download
        st.download_button(
            "Download CSV", df.to_csv().encode("utf-8-sig"), "games.csv", "text/csv", on_click="ignore"
        )
        if note:
            st.caption(note)
    else:
        st.warning("No matching games found on Steam. Try rewording your description.")


if __name__ == "__main__":
    main()