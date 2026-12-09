"""All prompts used by the app. Edit the wording here without touching the code.

Templates use $placeholders (string.Template), so JSON braces need no escaping.
"""

from string import Template

# Placeholders: $description, $n
SUGGEST_GAMES = Template("""\
You are a video game expert and NLP assistant.
Read the user's description of the game they want.

1) Extract their intent: genres, mood/tone, key features, and keywords.
2) Suggest $n real, existing PC games (on Steam if possible) that fit.
   Mix well-known and lesser-known titles. Use exact official titles.

User description: "$description"

Return ONLY JSON in this format:
{
  "intent": {"genres": ["..."], "mood": "...", "features": ["..."], "keywords": ["..."]},
  "games": [{"title": "Exact Game Title", "reason": "One short sentence on why it fits"}]
}
""")