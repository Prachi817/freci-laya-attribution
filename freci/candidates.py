"""Train-only lexical event detector. Its test-time inputs are text and text language."""

import re
import unicodedata
from collections import Counter, defaultdict

from .common import VERSIONS, rows


def normalize(s):
    return unicodedata.normalize("NFC", s).casefold()


def train_lexicons(data, docs, split):
    counts = defaultdict(Counter)
    seen = set()
    for v in VERSIONS:
        for e in rows(data / v / "events.jsonl"):
            d = docs[v][e["document_id"]]
            if split[unicodedata.normalize("NFC", d["topic_id"])] != "train":
                continue
            trg = e["trigger"]
            if not trg or not trg.get("text"):
                continue
            key = (d["text_language"], d["text"], trg["start"], trg["end"])
            if key not in seen:
                counts[d["text_language"]][normalize(trg["text"])] += 1
                seen.add(key)
    return counts


def detect(text, lang, lexicons, limit=36):
    lex = lexicons[lang]
    found = {}
    if lang == "zh":
        for s in lex:
            if len(s) <= 20 and s in text:
                found[s] = (lex[s], text.find(s))
    else:
        tokens = list(re.finditer(r"[^\W_]+(?:[-’'][^\W_]+)*", text))
        for i, m in enumerate(tokens):
            for j in range(i, min(i + 4, len(tokens))):
                s = text[m.start() : tokens[j].end()]
                freq = lex.get(normalize(s), 0)
                if freq or (lang == "en" and j == i and len(s) > 4 and s.lower().endswith(("ed", "ing"))):
                    found.setdefault(s, (freq, m.start()))
    picked = sorted(found, key=lambda s: (-found[s][0], found[s][1], s))[:limit]
    return sorted(picked, key=lambda s: (found[s][1], s))
