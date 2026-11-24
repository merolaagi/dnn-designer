"""What Muse knows about you: a short list of facts you wrote or told it to remember.

Every Muse request and every conversation with an agent starts with this list, so you do not
repeat your store's name, which tenant is yours, who your fuel supplier is or how you like
answers. Nothing is added unless you say so: write a line yourself, or tell Muse
"remember: …" (and "forget: …" to take one out). Each account has its own list.

Benchmarks do not read it, so their scores stay comparable.
"""

from __future__ import annotations

import json
import re
import threading
import time
import uuid
from pathlib import Path
from typing import Any, Dict, List, Optional

import agentlab as AL

MAX_FACTS = 60
MAX_CHARS = 300
_LOCK = threading.Lock()
_REMEMBER = re.compile(r"^\s*(?:please\s+)?(?:remember|note|keep in mind)(?:\s+that)?\s*[:,\-]?\s+(.+)$", re.I | re.S)
_FORGET = re.compile(r"^\s*(?:please\s+)?forget(?:\s+that)?\s*[:,\-]?\s+(.+)$", re.I | re.S)
_STOP = set("the a an my our is are was of to and that this it in on for at with i we me".split())


def _path() -> Path:
    return AL._dir() / "profile.json"


def listing() -> List[Dict[str, Any]]:
    try:
        return json.loads(_path().read_text())
    except (OSError, ValueError):
        return []


def _store(facts: List[Dict[str, Any]]) -> None:
    _path().write_text(json.dumps(facts, indent=1))


def _clean(text: str) -> str:
    text = re.sub(r"\s+", " ", str(text or "")).strip().rstrip(".") + "."
    if len(text) < 3:
        raise ValueError("Write the fact first.")
    if len(text) > MAX_CHARS:
        raise ValueError(f"Keep each fact under {MAX_CHARS} characters: split a long one in two.")
    return text[0].upper() + text[1:]


def add(text: str, by: str = "you") -> Dict[str, Any]:
    text = _clean(text)
    with _LOCK:
        facts = listing()
        if any(f["text"].lower() == text.lower() for f in facts):
            return next(f for f in facts if f["text"].lower() == text.lower())
        if len(facts) >= MAX_FACTS:
            raise ValueError(f"The profile holds {MAX_FACTS} facts: remove one first.")
        fact = {"id": "pf" + uuid.uuid4().hex[:8], "text": text, "by": by, "t": time.time()}
        facts.append(fact)
        _store(facts)
    return fact


def update(fact_id: str, text: str) -> Dict[str, Any]:
    text = _clean(text)
    with _LOCK:
        facts = listing()
        for f in facts:
            if f["id"] == fact_id:
                f.update(text=text, t=time.time())
                _store(facts)
                return f
    raise KeyError(fact_id)


def remove(fact_id: str) -> Dict[str, Any]:
    with _LOCK:
        facts = listing()
        kept = [f for f in facts if f["id"] != fact_id]
        if len(kept) == len(facts):
            raise KeyError(fact_id)
        _store(kept)
    return {"ok": True}


def _words(text: str) -> set:
    return {w for w in re.findall(r"[a-z0-9#]+", text.lower()) if w not in _STOP and len(w) > 1}


def forget(about: str) -> List[Dict[str, Any]]:
    """Remove the facts that best match the words given: those sharing most of them."""
    want = _words(about)
    if not want:
        return []
    with _LOCK:
        facts = listing()
        scored = [(len(want & _words(f["text"])) / len(want), f) for f in facts]
        best = max((s for s, _ in scored), default=0)
        if best < 0.5:
            return []
        gone = [f for s, f in scored if s == best]
        _store([f for f in facts if f not in gone])
    return gone


def command(text: str, source: Optional[Dict[str, Any]] = None) -> Optional[str]:
    """If the message is "remember: …" or "forget: …", do it and return the reply; otherwise None."""
    m = _REMEMBER.match(text or "")
    if m and "?" not in m.group(1)[-2:]:
        try:
            fact = add_from(m.group(1), "muse", source)
        except ValueError as exc:
            return str(exc)
        return f"Noted. From now on every request starts with this:\n\n- {fact['text']}\n\nChange or remove it under **Me** (or Settings → What Muse knows about you)."
    m = _FORGET.match(text or "")
    if m:
        gone = forget(m.group(1))
        if not gone:
            return "I found nothing like that in what I know about you. The list is under **Me**."
        return "Forgotten:\n\n" + "\n".join(f"- {f['text']}" for f in gone)
    return None


def as_text() -> str:
    facts = listing()
    if not facts:
        return ""
    return ("About the person you are working for (their own profile; follow it unless this request says "
            "otherwise):\n" + "\n".join(f"- {f['text']}" for f in facts))


def today() -> str:
    """Today's date and time where the Mac is. Without it a model answers as if it were the year it was trained."""
    return time.strftime("Today is %A, %B %-d, %Y; the time is %-I:%M %p (%Z). Anything current (prices, news, "
                         "schedules) must come from a tool, not from memory.")


VOICE = ("Write your answer to the person directly, as \"you\" (by their first name now and then if you know it), "
         "warmly and plainly, like a capable assistant who knows them. Never call them \"the user\". Never name your "
         "tools or blocks (say \"I can book it\", not \"using the book_flight tool\").")


def with_profile(task: str) -> str:
    about = as_text()
    return f"{task}\n\n{today()}\n{VOICE}" + (f"\n\n{about}" if about else "")


# --------------------------------------------------------------------------
# facts worth keeping, noticed in what you write
# --------------------------------------------------------------------------

_KEEP_PATTERNS = [
    (re.compile(r"\bmy (?:name is|name's) ([A-Z][\w'-]+(?: [A-Z][\w'-]+)?)"), "My name is {0}"),
    (re.compile(r"\bcall me ([A-Z][\w'-]+)"), "Call me {0}"),
    (re.compile(r"\b(?:my|our) ((?:fuel |gas |main |grocery |beer |tobacco |snack )?(?:supplier|vendor|distributor|jobber|bank|"
                r"accountant|bookkeeper|manager|landlord|internet provider|isp|pos|pos system|insurance(?: company)?)) "
                r"(?:is|are) ([^.,;!?\n]{2,60})", re.I), "My {0} is {1}"),
    (re.compile(r"\bmy (?:home |nearest |usual )?airport is ([A-Z]{3}|[A-Z][\w .'-]{2,40})"), "My home airport is {0}"),
    (re.compile(r"\b(?:my|our) store (?:is|is called|is named) ([^.,;!?\n]{2,60})", re.I), "My store is {0}"),
    (re.compile(r"\bwe (?:are|'re) open ([^.;!?\n]{3,60})", re.I), "The store is open {0}"),
    (re.compile(r"\bi (?:prefer|like) (?:my )?(answers?|replies|reports?|numbers|summaries) ([^.;!?\n]{3,80})", re.I),
     "I prefer {0} {1}"),
    (re.compile(r"\b(?:always|please always) (give|show|use|include|round|put) ([^.;!?\n]{3,80})", re.I), "Always {0} {1}"),
    (re.compile(r"\bnever (give|show|use|include|send) ([^.;!?\n]{3,80})", re.I), "Never {0} {1}"),
    (re.compile(r"\bi(?: am|'m) (?:the )?(owner|operator|manager|franchisee) of ([^.,;!?\n]{2,60})", re.I), "I am the {0} of {1}"),
]


def suggestions(text: str, limit: int = 2) -> List[str]:
    """Lines from a message that look like lasting facts about you, not yet in the profile. Nothing is saved:
    the app shows them as "Keep" chips under the message."""
    text = str(text or "")
    if _REMEMBER.match(text) or _FORGET.match(text) or len(text) > 2000:
        return []
    have = " ".join(f["text"].lower() for f in listing())
    out: List[str] = []
    for pattern, shape in _KEEP_PATTERNS:
        for m in pattern.finditer(text):
            parts = [re.split(r"\s+(?:and|but|so|because|since|who|which|if|when)\s+", re.sub(r"\s+", " ", g).strip(), 1)[0]
                     .rstrip(" .") for g in m.groups()]
            if any(len(p) < 2 for p in parts) or any(re.search(r"\b(it|this|that|what|which|who)\b$", p, re.I) for p in parts):
                continue
            line = shape.format(*parts)
            line = line[0].upper() + line[1:] + "."
            if line.lower().rstrip(".") not in have and line not in out and len(line) <= MAX_CHARS:
                out.append(line)
    return out[:limit]


# --------------------------------------------------------------------------
# where each fact came from, and facts learned from what you say
# --------------------------------------------------------------------------
# A fact saved from a chat keeps a link to the message it came from (the chat, the time, your words),
# so the list in Settings shows why each one is there. Facts are learned only from your own messages,
# never from pages, emails, photos or tool results the agents read: those can be written by anyone.

_SENSITIVE = re.compile(r"(?<!\d)(?:\d[ -]?){12,18}\d(?!\d)|\b\d{3}-\d{2}-\d{4}\b|\bpass(word|code)\b|\bpin\b|"
                        r"\b(cvv|ssn|social security)\b|\b(diagnos\w*|prescri\w*|therapy|medication)\b", re.I)
LEARN_MAX = 3


def _settings_path() -> Path:
    return AL._dir() / "profile-settings.json"


def settings() -> Dict[str, Any]:
    try:
        saved = json.loads(_settings_path().read_text())
    except (OSError, ValueError):
        saved = {}
    return {"learn": bool(saved.get("learn", True))}


def save_settings(change: Dict[str, Any]) -> Dict[str, Any]:
    s = {**settings(), **{k: bool(v) for k, v in change.items() if k in ("learn",)}}
    _settings_path().write_text(json.dumps(s))
    return s


def source_of(conv_id: str, at: Optional[float] = None) -> Optional[Dict[str, Any]]:
    """The message a fact came from: the chat, when, and your words (cut to 300 characters)."""
    try:
        conv = AL.conversation(conv_id)
    except Exception:  # noqa: BLE001
        return None
    turns = conv.get("turns") or []
    turn = min(turns, key=lambda t: abs((t.get("at") or 0) - at)) if (turns and at) else (turns[-1] if turns else None)
    if not turn:
        return None
    return {"conv": conv_id, "at": turn.get("at"), "said": AL._one_line(turn.get("task") or "", 300),
            "chat": conv.get("title") or ""}


def add_from(text: str, by: str, source: Optional[Dict[str, Any]]) -> Dict[str, Any]:
    if _SENSITIVE.search(text or ""):
        raise ValueError("That looks like a password, number or health detail: those are not kept in what Muse knows.")
    fact = add(text, by)
    if source:
        with _LOCK:
            facts = listing()
            for f in facts:
                if f["id"] == fact["id"] and not f.get("source"):
                    f["source"] = source
                    fact = f
            _store(facts)
    return fact


LEARN_PROMPT = """Here is a message the person just wrote to their assistant, and what the assistant already knows about them.

What it knows:
{known}

Their message:
\"\"\"{text}\"\"\"

List only lasting facts about the person that they themselves state in this message and that will help next time:
who does what for them ("Anna, not Bob, handles invoices"), their preferences, their business, accounts and people.
Not passing things (today's errand, a one-off request), not guesses, not anything quoted from an email or a page,
nothing about health, money balances, passwords or numbers. If a fact corrects one they already have, give the id of
the old one to replace. Write each fact in the first person, short ("My accountant is Priya Shah").

Answer with JSON only: {{"add": ["..."], "replace": [{{"id": "pf...", "text": "..."}}]}}. Usually both lists are empty."""


def learn(text: str, conv_id: str = "", at: Optional[float] = None, complete=None) -> List[Dict[str, Any]]:
    """Notice lasting facts in your own message and keep them, linked to it. Returns what changed."""
    text = str(text or "").strip()
    if not settings()["learn"] or len(text) < 12 or len(text) > 4000 or _REMEMBER.match(text) or _FORGET.match(text):
        return []
    if complete is None:
        import providers
        d = providers.load()["defaults"]
        pid = d.get("provider") or ""
        model = d.get("model") or (providers.CATALOG.get(pid, {}).get("suggested") or [""])[0]
        if not pid or not model:
            return []
        complete = lambda system, prompt: providers.complete(pid, model, system, prompt, max_tokens=400)["text"]  # noqa: E731
    facts = listing()
    known = "\n".join(f"{f['id']}: {f['text']}" for f in facts) or "(nothing yet)"
    try:
        raw = complete("You keep a short, accurate list of facts about a person. You answer with JSON only.",
                       LEARN_PROMPT.format(known=known, text=text[:4000]))
        m = re.search(r"\{.*\}", raw or "", re.S)
        out = json.loads(m.group(0)) if m else {}
    except Exception:  # noqa: BLE001 - learning is a nicety: never break the chat over it
        return []
    source = {"conv": conv_id, "at": at or time.time(), "said": AL._one_line(text, 300)} if conv_id else None
    changed = []
    ids = {f["id"] for f in facts}
    for r in (out.get("replace") or [])[:LEARN_MAX]:
        if isinstance(r, dict) and r.get("id") in ids and isinstance(r.get("text"), str) and not _SENSITIVE.search(r["text"]):
            try:
                f = update(r["id"], r["text"])
            except (KeyError, ValueError):
                continue
            with _LOCK:
                all_ = listing()
                for x in all_:
                    if x["id"] == f["id"]:
                        x.update(by="learned", source=source)
                        f = x
                _store(all_)
            changed.append({**f, "change": "replaced"})
    for line in (out.get("add") or [])[:LEARN_MAX]:
        if not isinstance(line, str):
            continue
        try:
            before = len(listing())
            f = add_from(line, "learned", source)
        except ValueError:
            continue
        if len(listing()) > before:
            changed.append({**f, "change": "added"})
    return changed


def learn_later(text: str, conv_id: str, at: float) -> None:
    """Learn in the background, after the message is on its way."""
    import contextvars
    threading.Thread(target=contextvars.copy_context().run, args=(learn, text, conv_id, at), daemon=True).start()


# --------------------------------------------------------------------------
# how you write: learned from your sent emails, without names or numbers
# --------------------------------------------------------------------------

STYLE_PROMPT = """Below are emails the person sent (names, addresses and numbers already taken out). Describe how they
write, so drafts written for them sound like them: greeting and sign-off, length, tone and formality, sentence length,
words and phrases they use often, how direct they are, punctuation habits. 6 to 10 short bullet points. Do not quote
whole sentences and do not mention any person, company or number.

{emails}"""


def _style_path() -> Path:
    return AL._dir() / "writing-style.json"


def style() -> Dict[str, Any]:
    try:
        return json.loads(_style_path().read_text())
    except (OSError, ValueError):
        return {}


def _scrub(body: str) -> str:
    body = re.split(r"\n(?:On .{5,120} wrote:|-----Original Message-----|From: )", body)[0]   # their words, not the quote
    body = "\n".join(l for l in body.splitlines() if not l.startswith(">"))
    body = re.sub(r"[\w.+-]+@[\w-]+\.[\w.]{2,}", "[email]", body)
    body = re.sub(r"https?://\S+", "[link]", body)
    body = re.sub(r"\d[\d,.:/$%-]*", "[n]", body)
    body = re.sub(r"\b(Hi|Hello|Hey|Dear|Thanks|Thank you|Regards|Best|Cheers),?\s+[A-Z][\w'-]+", r"\1 [name]", body)
    body = re.sub(r"(?m)^([A-Z][\w'-]+)\s*$", "[name]", body)            # a name alone on a line: a signature
    return body.strip()[:1200]


def learn_style(sent: Optional[List[str]] = None, complete=None) -> Dict[str, Any]:
    """Read your recent sent emails (names and numbers taken out first) and keep notes on how you write."""
    if sent is None:
        import mail
        rows = mail.search("in:sent newer_than:180d", limit=25)
        sent = [mail.read(r["id"]).get("body") or "" for r in rows]
    bodies = [b for b in (_scrub(x) for x in sent) if len(b) > 40][:25]
    if len(bodies) < 3:
        raise ValueError("I need at least 3 sent emails with some writing in them to learn how you write.")
    if complete is None:
        import providers
        d = providers.load()["defaults"]
        complete = lambda system, prompt: providers.complete(d["provider"], d["model"], system, prompt,  # noqa: E731
                                                             max_tokens=600)["text"]
    notes = complete("You describe writing style precisely and briefly.",
                     STYLE_PROMPT.format(emails="\n\n---\n\n".join(bodies))).strip()
    notes = re.sub(r"[\w.+-]+@[\w-]+\.[\w.]{2,}", "", notes)[:1500]
    s = {"notes": notes, "from": len(bodies), "t": time.time()}
    _style_path().write_text(json.dumps(s, indent=1))
    return s


def clear_style() -> None:
    _style_path().unlink(missing_ok=True)


def style_text() -> str:
    s = style()
    return ("\n\nHow the person writes (learned from their sent emails; write drafts in this voice):\n" + s["notes"]) \
        if s.get("notes") else ""
