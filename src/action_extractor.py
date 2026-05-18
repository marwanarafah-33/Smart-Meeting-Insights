# ============================================================
# ACTION ITEM EXTRACTOR
# Uses trained ML classifier + comprehensive rule patterns
# to catch ALL action items in a dialogue
# ============================================================

import re
import os
import joblib
import nltk
from nltk.tokenize import sent_tokenize

nltk.download("punkt",     quiet=True)
nltk.download("punkt_tab", quiet=True)

DEADLINE_PATTERNS = [
    r"\b(monday|tuesday|wednesday|thursday|friday|saturday|sunday)\b",
    r"\b(tomorrow|today|tonight)\b",
    r"\b(next week|this week|end of week|eow)\b",
    r"\b(end of day|eod|by noon|by morning|by evening)\b",
    r"\b(january|february|march|april|may|june|july|august|"
    r"september|october|november|december)\b",
    r"\b\d{1,2}[/-]\d{1,2}([/-]\d{2,4})?\b",
    r"\bin \d+ (day|week|hour)s?\b",
    r"\bby \d+ (am|pm)\b",
    r"\bafter lunch\b",
    r"\bwithin an hour\b",
    r"\bwithin \d+ (hour|minute|day)s?\b",
]

COMMON_NAMES = {
    "ahmed","sara","sarah","john","jane","mike","michael","david","emma",
    "lisa","tom","james","alice","bob","carol","dan","frank","grace","henry",
    "jack","kate","leo","mary","nick","olivia","paul","rachel","sam","tina",
    "victor","wendy","zoe","adam","brian","claire","diana","eric","fatima",
    "george","hannah","ian","julia","kevin","laura","mark","nancy","oscar",
    "peter","rose","steve","maya","omar","lina","chris","anna","ryan","jessica",
}

# Comprehensive action patterns — covers ALL common action phrases
ACTION_PATTERNS = [
    # Commitment words
    r"\bwill\b", r"\bi'll\b", r"\bwe'll\b", r"\bthey'll\b",
    r"\bgoing to\b", r"\bplanning to\b",
    # Obligation words
    r"\bshould\b", r"\bmust\b", r"\bneed to\b", r"\bneeds to\b",
    r"\bhas to\b", r"\bhave to\b", r"\brequired to\b",
    # Request words
    r"\bplease\b", r"\bcan you\b", r"\bcould you\b",
    r"\bwould you\b", r"\bmake sure\b",
    # Action verbs
    r"\bsend\b", r"\bsubmit\b", r"\bprepare\b", r"\bcomplete\b",
    r"\bfinish\b", r"\bdeliver\b", r"\breview\b", r"\bcheck\b",
    r"\bcontact\b", r"\breach out\b", r"\borganize\b", r"\bcoordinate\b",
    r"\bupdate\b", r"\bfix\b", r"\bschedule\b", r"\bbook\b",
    r"\bassign\b", r"\bhandle\b", r"\bpresent\b", r"\bdeploy\b",
    r"\bpush\b", r"\bpull\b", r"\bmerge\b", r"\btest\b",
    r"\bverify\b", r"\bconfirm\b", r"\bfollow.?up\b", r"\bchase\b",
    r"\badd\b", r"\binclude\b", r"\battach\b", r"\bshare\b",
    r"\bnotify\b", r"\binform\b", r"\bescalate\b", r"\breport\b",
    r"\bjoin\b", r"\battend\b", r"\bparticipate\b",
]


def load_ml_model():
    try:
        model = joblib.load("models/action_classifier.pkl")
        tfidf = joblib.load("models/action_tfidf.pkl")
        return model, tfidf
    except Exception:
        return None, None


def is_action_ml(sentence: str, model, tfidf) -> bool:
    vec = tfidf.transform([sentence])
    return bool(model.predict(vec)[0])


def is_action_rule(sentence: str) -> bool:
    s = sentence.lower()
    return any(re.search(p, s) for p in ACTION_PATTERNS)


def extract_deadlines(sentence: str) -> list:
    found = []
    s = sentence.lower()
    for pat in DEADLINE_PATTERNS:
        matches = re.findall(pat, s)
        for m in matches:
            if isinstance(m, tuple):
                found.extend([x for x in m if x])
            else:
                found.append(m)
    return list(set(found))


def extract_names(text: str) -> list:
    names = set()
    # Speaker labels
    for n in re.findall(r"^([A-Z][a-z]+)\s*:", text, re.MULTILINE):
        names.add(n)
    # Known names in text
    for word in re.findall(r"\b([A-Z][a-z]+)\b", text):
        if word.lower() in COMMON_NAMES:
            names.add(word)
    return sorted(names)


def extract_action_items(dialogue: str) -> dict:
    if not dialogue or not dialogue.strip():
        return {"action_items": [], "names": [], "deadlines": [], "using_ml": False}

    # Clean markdown
    dialogue = re.sub(r"\*\*([^*]+)\*\*", r"\1", dialogue)

    model, tfidf = load_ml_model()
    using_ml     = model is not None

    # Split into sentences — also split on newlines (each speaker line)
    raw_sentences = []
    for line in dialogue.split("\n"):
        line = line.strip()
        if not line:
            continue
        sents = sent_tokenize(line)
        raw_sentences.extend(sents)

    action_items  = []
    all_deadlines = []
    seen          = set()

    for sentence in raw_sentences:
        sentence = sentence.strip()
        if not sentence or len(sentence.split()) < 3:
            continue

        # Try ML first, then rule-based
        if using_ml:
            is_action = is_action_ml(sentence, model, tfidf)
            # Also run rule-based — if either says yes, include it
            if not is_action:
                is_action = is_action_rule(sentence)
        else:
            is_action = is_action_rule(sentence)

        if is_action:
            # Remove speaker prefix
            clean = re.sub(r"^[A-Za-z\s]+:\s*", "", sentence).strip()
            # Deduplicate
            clean_lower = clean.lower()
            if clean_lower in seen or len(clean.split()) < 3:
                continue
            seen.add(clean_lower)

            deadlines = extract_deadlines(sentence)
            action_items.append({"text": clean, "deadlines": deadlines})
            all_deadlines.extend(deadlines)

    names         = extract_names(dialogue)
    all_deadlines = list(set(all_deadlines))

    return {
        "action_items": action_items,
        "names":        names,
        "deadlines":    all_deadlines,
        "using_ml":     using_ml,
    }
