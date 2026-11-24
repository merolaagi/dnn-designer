"""Website steps: what worked on each site, so the next errand there goes straight through.

When the Booking, Support or Shopping agent finishes an errand on a site (cancelling a plan on
comcast.com, checking out at target.com), it saves the steps that worked: where to click, what the
boxes are called, what to watch out for. The next time it is on that site it reads them first.
When a site changes and the steps no longer match, the agent saves the new ones, and the old
version is kept (the last five) so nothing is lost.

Steps are plain notes for the agent, never passwords, card numbers, codes or the person's details:
anything that looks like one is refused.
"""

from __future__ import annotations

import json
import re
import threading
import time
import urllib.parse
from pathlib import Path
from typing import Any, Dict, List, Optional

import agentlab as AL

MAX_STEPS = 4000
MAX_TASKS = 12           # kinds of errand kept per site
KEEP_OLD = 5
_LOCK = threading.Lock()
_SECRET = re.compile(r"(?<!\d)(?:\d[ -]?){12,18}\d(?!\d)|\bpass(word|code)\s*[:=]\s*\S+|\b\d{3}-\d{2}-\d{4}\b|"
                     r"\bcvv\s*[:=]?\s*\d{3,4}\b|\botp\s*[:=]?\s*\d{4,8}\b", re.I)


from vault import domain_of  # noqa: E402  (shared with the vault)


def _dir() -> Path:
    path = AL._dir() / "sites"
    path.mkdir(parents=True, exist_ok=True)
    return path


def _path(domain: str) -> Path:
    return _dir() / (domain_of(domain) + ".json")


def _load(domain: str) -> Dict[str, Any]:
    try:
        return json.loads(_path(domain).read_text())
    except (OSError, ValueError):
        return {"domain": domain_of(domain), "tasks": {}}


def _task_key(task: str) -> str:
    words = [w for w in re.findall(r"[a-z]+", str(task or "").lower())
             if w not in {"the", "a", "an", "my", "to", "on", "at", "for", "of", "and", "in"}]
    return " ".join(words[:6]) or "general"


def save(domain: str, task: str, steps: str, worked: bool = True) -> Dict[str, Any]:
    steps = str(steps or "").strip()
    if len(steps) < 20:
        raise ValueError("Write the steps out: where you went, what you clicked, what the boxes were called.")
    if len(steps) > MAX_STEPS:
        raise ValueError(f"Keep the steps under {MAX_STEPS} characters: the route and the traps, not the whole page.")
    if _SECRET.search(steps):
        raise ValueError("The steps hold something like a card number, password or code. Leave those out: write "
                         "'the person types the password' instead.")
    key = _task_key(task)
    with _LOCK:
        data = _load(domain)
        old = data["tasks"].get(key)
        entry = {"task": str(task or key)[:200], "steps": steps, "worked": bool(worked), "saved": time.time(),
                 "uses": (old or {}).get("uses", 0), "older": []}
        if old:
            entry["older"] = ([{k: old[k] for k in ("steps", "saved", "worked")}] + old.get("older", []))[:KEEP_OLD]
        data["tasks"][key] = entry
        if len(data["tasks"]) > MAX_TASKS:
            stale = sorted(data["tasks"], key=lambda k: data["tasks"][k]["saved"])[0]
            data["tasks"].pop(stale)
        _path(domain).write_text(json.dumps(data, indent=1))
    return {"domain": data["domain"], "task": entry["task"], "replaced": bool(old)}


def recall(domain: str, task: str = "") -> str:
    """The saved steps for this site, the closest errand first."""
    data = _load(domain)
    if not data["tasks"]:
        return (f"No steps are saved for {data['domain']} yet. Work it out, and when the errand is done save what "
                "worked with save_site_steps.")
    want = set(_task_key(task).split())
    order = sorted(data["tasks"].items(), key=lambda kv: (-len(want & set(kv[0].split())), -kv[1]["saved"]))
    with _LOCK:
        fresh = _load(domain)
        if order and order[0][0] in fresh["tasks"]:
            fresh["tasks"][order[0][0]]["uses"] = fresh["tasks"][order[0][0]].get("uses", 0) + 1
            fresh["tasks"][order[0][0]]["used"] = time.time()
            _path(domain).write_text(json.dumps(fresh, indent=1))
    lines = [f"Steps saved for {data['domain']} (follow them, but if the page no longer matches, work it out and "
             "save the new steps):"]
    for _, e in order[:3]:
        lines.append(f"\n— {e['task']} (saved {time.strftime('%Y-%m-%d', time.localtime(e['saved']))}"
                     f"{'' if e.get('worked', True) else ', did not finish'}):\n{e['steps']}")
    return "\n".join(lines)


def listing() -> List[Dict[str, Any]]:
    out = []
    for p in sorted(_dir().glob("*.json")):
        try:
            d = json.loads(p.read_text())
        except (OSError, ValueError):
            continue
        for key, e in d.get("tasks", {}).items():
            out.append({"domain": d["domain"], "key": key, "task": e["task"], "steps": e["steps"], "saved": e["saved"],
                        "uses": e.get("uses", 0), "versions": 1 + len(e.get("older", []))})
    return sorted(out, key=lambda e: -e["saved"])


def forget(domain: str, key: Optional[str] = None) -> None:
    with _LOCK:
        if key is None:
            _path(domain).unlink(missing_ok=True)
            return
        data = _load(domain)
        if key not in data["tasks"]:
            raise KeyError(key)
        data["tasks"].pop(key)
        _path(domain).write_text(json.dumps(data, indent=1))


GUIDE = ("Before you start on a site, call site_steps with its address: if steps were saved from an earlier errand "
         "there, follow them. When the errand is done (or you found the way through), call save_site_steps with the "
         "site, the errand, and the steps that worked: the pages, the buttons and boxes by their labels, and the "
         "traps (a retention offer, a hidden menu). Never put passwords, card numbers, codes or the person's details "
         "in them. If the saved steps no longer matched the site, save the new ones.")
