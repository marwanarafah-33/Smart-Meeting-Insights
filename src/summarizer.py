# ============================================================
# SUMMARIZER — Simple, Natural, Adaptive
# Reads the dialogue, scores sentences by importance,
# picks the best ones and writes them naturally.
# No hardcoded structure. No forced sections.
# ============================================================

import re
import nltk
nltk.download("punkt",     quiet=True)
nltk.download("punkt_tab", quiet=True)


def clean_input(dialogue: str) -> str:
    text = re.sub(r"\*\*([^*]+)\*\*", r"\1", dialogue)
    text = re.sub(r"\*([^*]+)\*",     r"\1", text)
    return text.strip()


def parse_dialogue(dialogue: str) -> tuple:
    messages, speakers, seen = [], [], set()
    for line in dialogue.strip().split("\n"):
        line = line.strip()
        if not line or ":" not in line:
            continue
        spk, *rest = line.split(":", 1)
        spk = spk.strip()
        txt = rest[0].strip() if rest else ""
        if txt and len(txt.split()) >= 3 and len(spk.split()) <= 4:
            messages.append((spk, txt))
            if spk not in seen:
                speakers.append(spk)
                seen.add(spk)
    return speakers, messages


def _fmt(speakers):
    if not speakers:         return "The participants"
    if len(speakers) == 1:   return speakers[0]
    if len(speakers) == 2:   return f"{speakers[0]} and {speakers[1]}"
    return ", ".join(speakers[:-1]) + f" and {speakers[-1]}"


FILLER_RE = re.compile(
    r"^(okay|sure|got it|understood|great|right|good|thanks|thank you|"
    r"alright|noted|perfect|absolutely|of course|sounds good|welcome|"
    r"hello|hi|good morning|good afternoon|see you|bye|goodbye|"
    r"fair enough|fair point|makes sense|noted|got it)[\s.!,]*$", re.I
)

def is_filler(msg: str) -> bool:
    return bool(FILLER_RE.match(msg.strip()))


def score_sentence(msg: str, i: int, total: int) -> float:
    """
    Score a sentence by how informative and important it is.
    Higher score = more worth including in the summary.
    """
    score = 0.0
    ml    = msg.lower()
    wc    = len(msg.split())

    # Skip very short or filler sentences
    if is_filler(msg) or wc < 5:
        return -10.0

    # Prefer informative sentence lengths
    if 8 <= wc <= 35:  score += 2.0
    elif wc < 5:       score -= 2.0

    # Contains a key decision or plan
    if re.search(r"\b(will|i'll|we'll|going to|shall|plan to|decided|"
                 r"agreed|confirmed|approved|let'?s|we should|everyone should)\b", ml):
        score += 3.0

    # Contains a specific concern or issue
    if re.search(r"\b(need to|needs to|must|should|have to|issue|problem|"
                 r"weak|missing|concern|struggle|improve|fix|address)\b", ml):
        score += 2.0

    # Contains specific facts (numbers, names, times)
    if re.search(r"\b\d+\b", msg):              score += 1.5
    if re.search(r"\b[A-Z][a-z]+\b", msg):      score += 0.5
    if re.search(r"\b(pm|am|morning|evening|"
                 r"tonight|tomorrow|friday|saturday|"
                 r"monday|tuesday|wednesday|thursday)\b", ml): score += 1.5

    # Contains a status update
    if re.search(r"\b(done|finished|completed|ready|already|confirmed|"
                 r"checked|working|prepared|submitted)\b", ml):
        score += 2.0

    # Contains injury/medical/evaluation info
    if re.search(r"\b(injured|injury|medical|evaluate|evaluation|"
                 r"doctor|nurse|patient|surgery|treatment)\b", ml):
        score += 2.0

    # Penalize sentences that start with filler starters
    if re.match(r"^(alright|okay|sure|well|so|yeah|yes|no|actually|"
                r"anyway|basically|honestly|right)\b", ml):
        score -= 1.5

    # First and last messages get a small bonus
    if i == 0:          score += 0.5
    if i == total - 1:  score += 1.0

    return score


def to_third_person(msg: str, speaker: str) -> str:
    """Rewrite a sentence in third person, attributed to the speaker."""
    s = msg.rstrip(".!?").strip()

    # Convert first-person pronouns
    s = re.sub(r"\bI'm\b|\bI am\b",   f"{speaker} is",  s)
    s = re.sub(r"\bI've\b|\bI have\b", f"{speaker} has", s)
    s = re.sub(r"\bI'll\b|\bI will\b", f"{speaker} will",s)
    s = re.sub(r"\bI'd\b|\bI would\b", f"{speaker} would",s)
    s = re.sub(r"\bI\b",               speaker,           s)
    s = re.sub(r"\bwe're\b|\bwe are\b","the team is",     s)
    s = re.sub(r"\bwe've\b|\bwe have\b","the team has",   s)
    s = re.sub(r"\bwe'll\b|\bwe will\b","the team will",  s)
    s = re.sub(r"\bwe\b",              "the team",        s)
    s = re.sub(r"\bmy\b",              f"{speaker}'s",    s)
    s = re.sub(r"\bour\b",             "the team's",      s)

    return s.strip() + "."


def summarize(dialogue: str) -> tuple:
    """
    Main summarizer. Returns (summary_text, dialogue_type).

    Approach:
    1. Parse the dialogue into (speaker, message) pairs
    2. Score every sentence by importance
    3. Pick the top 4-5 most informative sentences
    4. Rewrite them in third person
    5. Build a natural paragraph — no forced sections
    """
    if not dialogue or not dialogue.strip():
        return "No text provided.", "general"

    clean              = clean_input(dialogue)
    speakers, messages = parse_dialogue(clean)

    if not messages:
        return "Could not parse the dialogue.", "general"

    spk_str = _fmt(speakers)
    total   = len(messages)

    # Detect casual vs operational
    all_text = " ".join(m for _, m in messages).lower()
    is_casual = sum(1 for k in ["haha","lol","funny","coffee","weekend",
                                 "crazy","love","hang","whiskers","exhausting",
                                 "excuse","neighbor","cooking"] if k in all_text) >= 2

    # Score all sentences
    scored = []
    for i, (spk, msg) in enumerate(messages):
        s = score_sentence(msg, i, total)
        scored.append((s, i, spk, msg))

    # Sort by score, pick top sentences
    scored.sort(key=lambda x: x[0], reverse=True)

    # How many sentences to include
    n_pick = 4 if total <= 10 else 5

    # Pick top n, restore original order
    top = sorted(scored[:n_pick], key=lambda x: x[1])

    # Build summary sentences in third person
    summary_sentences = []
    for _, i, spk, msg in top:
        sentence = to_third_person(msg, spk)
        # Capitalize first letter
        sentence = sentence[0].upper() + sentence[1:]
        summary_sentences.append(sentence)

    # Opening line — who participated and general context
    first_content = next((msg for _, msg in messages
                          if not is_filler(msg) and len(msg.split()) >= 5), "")

    if is_casual:
        opening = f"{spk_str} had a casual conversation."
    else:
        opening = f"{spk_str} discussed the following."

    # Join everything into a natural paragraph
    body = " ".join(summary_sentences)
    full_summary = f"{opening} {body}"

    dtype = "casual" if is_casual else "operational"
    return full_summary, dtype
