"""Saathi as a connector for Claude (and Claude Duet): Claude can ask Saathi's agents on your Mac.

Turn it on in Settings → Claude connector. You get an address with a long secret in it,
https://<your public address>/mcp/<secret>, which you add once in Claude → Settings → Connectors →
Add custom connector. From then on Claude (and Claude Duet, which uses the apps connected to your
Claude account) can call the tools you switched on:

  ask_saathi      a question or errand for Muse, answered by your agents (store figures, email,
                  shopping, trips, explainers…), in its own conversation called "Claude"
  check_answer    the answer to a question that took longer than about a minute
  my_inbox        what your schedules, watches and alerts reported lately
  my_cart         your cart across stores, by store
  my_trips        your trips and what is next
  recent_files    the files Saathi made or kept

Nothing here pays, sends, cancels or deletes. If Muse needs an approval while answering, it waits for
you in Saathi, as always: Claude is told so, and cannot approve it.

The secret in the address is the key: anyone who has the address can call these tools, so keep it
private; "New address" makes a new one and the old one stops working at once. Only the connector
path is let through your public address; with the public address off, everything else stays shut.
Every call is logged (Settings shows the last ones), and there is a limit of 120 calls an hour.
"""

from __future__ import annotations

import hmac
import json
import secrets
import threading
import time
from pathlib import Path
from typing import Any, Dict, List, Optional

HERE = Path(__file__).resolve().parent
WAIT = 50                       # seconds ask_saathi waits before handing back a turn id (Claude and Cloudflare cut long calls)
PER_HOUR = 120
_LOCK = threading.Lock()
_CALLS: List[float] = []

TOOLS = [
    {"name": "ask_saathi", "description": "Ask Saathi, the person's own assistant running on their Mac, a question or "
     "give it an errand. Its agents can read the person's store figures (University Chevron sales, fuel, deliveries), "
     "their email, shopping and cart, trips, bills and files, and explain things with pages. It answers in words. "
     "If it needs the person's approval for something, it waits for them in the Saathi app.",
     "inputSchema": {"type": "object", "properties": {"question": {"type": "string"}}, "required": ["question"]}},
    {"name": "check_answer", "description": "The answer to an ask_saathi question that was still being worked on.",
     "inputSchema": {"type": "object", "properties": {"turn": {"type": "string"}}, "required": ["turn"]}},
    {"name": "my_inbox", "description": "What the person's schedules, price watches and alerts reported lately.",
     "inputSchema": {"type": "object", "properties": {"limit": {"type": "integer"}}}},
    {"name": "my_cart", "description": "The person's shopping cart across stores, by store, with prices.",
     "inputSchema": {"type": "object", "properties": {}}},
    {"name": "my_trips", "description": "The person's trips: where, when, and what is next.",
     "inputSchema": {"type": "object", "properties": {}}},
    {"name": "recent_files", "description": "Files Saathi made or kept for the person (reports, explainers, scans).",
     "inputSchema": {"type": "object", "properties": {"limit": {"type": "integer"}}}},
]
NAMES = [t["name"] for t in TOOLS]


def _path() -> Path:
    (HERE / "data").mkdir(exist_ok=True)
    return HERE / "data" / "connector.json"


def config() -> Dict[str, Any]:
    try:
        c = json.loads(_path().read_text())
    except (OSError, ValueError):
        c = {}
    c.setdefault("enabled", False)
    c.setdefault("tools", list(NAMES))
    c.setdefault("log", [])
    return c


def _save(c: Dict[str, Any]) -> None:
    _path().write_text(json.dumps(c, indent=1))
    try:
        _path().chmod(0o600)
    except OSError:
        pass


def view() -> Dict[str, Any]:
    c = config()
    base = (c.get("base") or "").rstrip("/")
    return {"enabled": c["enabled"], "tools": c["tools"], "all_tools": [{"name": t["name"], "about": t["description"]}
                                                                        for t in TOOLS],
            "base": base, "url": f"{base}/mcp/{c['token']}" if base and c.get("token") else None,
            "path": f"/mcp/{c['token']}" if c.get("token") else None, "log": c["log"][-15:][::-1]}


def update(change: Dict[str, Any], account: Optional[str] = None) -> Dict[str, Any]:
    with _LOCK:
        c = config()
        if "enabled" in change:
            c["enabled"] = bool(change["enabled"])
            if c["enabled"] and not c.get("token"):
                c["token"] = secrets.token_urlsafe(32)
            if c["enabled"]:
                c["account"] = account
        if "tools" in change:
            c["tools"] = [t for t in change["tools"] if t in NAMES]
        if "base" in change:
            base = str(change["base"] or "").strip().rstrip("/")
            if base and not base.startswith("https://"):
                raise ValueError("The public address starts with https:// (your Cloudflare address, say).")
            c["base"] = base
        if change.get("new_address"):
            c["token"] = secrets.token_urlsafe(32)
        _save(c)
    return view()


def allowed(token: str) -> bool:
    """Is this the connector's address, and is the connector on? (Checked before anything else runs.)"""
    c = config()
    return bool(c["enabled"] and c.get("token") and hmac.compare_digest(str(token), c["token"]))


def _log(tool: str, ok: bool, note: str = "") -> None:
    with _LOCK:
        c = config()
        c["log"] = (c["log"] + [{"t": time.time(), "tool": tool, "ok": ok, "note": note[:160]}])[-60:]
        _save(c)


def _limited() -> bool:
    now = time.time()
    with _LOCK:
        _CALLS[:] = [t for t in _CALLS if now - t < 3600]
        if len(_CALLS) >= PER_HOUR:
            return True
        _CALLS.append(now)
    return False


# --------------------------------------------------------------------------
# the tools
# --------------------------------------------------------------------------

def _conversation() -> str:
    import agentlab as AL
    c = config()
    if c.get("conv"):
        try:
            AL.conversation(c["conv"])
            return c["conv"]
        except Exception:  # noqa: BLE001
            pass
    conv = AL.new_conversation({"kind": "muse", "key": "muse"}, "live")
    conv["title"] = "Claude"
    AL._conv_save(conv)
    with _LOCK:
        cur = config()
        cur["conv"] = conv["id"]
        _save(cur)
    return conv["id"]


def _turn_text(turn: Dict[str, Any], at: float) -> Optional[str]:
    status = turn.get("status")
    if status == "done":
        return turn.get("answer") or "Done."
    if status == "stopped":
        return "The person stopped this in Saathi."
    if status == "error":
        return "Saathi couldn't do it: " + str(turn.get("error") or "an error")[:400]
    return None


def _wait_for(conv_id: str, at: float, wait: float) -> Dict[str, Any]:
    import agentlab as AL
    deadline = time.time() + wait
    while True:
        conv = AL.conversation(conv_id)
        idx = next((i for i in range(len(conv["turns"]) - 1, -1, -1) if (conv["turns"][i].get("at") or 0) >= at - 1), None)
        turn = conv["turns"][idx] if idx is not None else None
        if turn:
            text = _turn_text(turn, at)
            if text:
                return {"done": True, "text": text}
            run = turn.get("run")
            if run:
                try:
                    if AL._record(run).get("status") == "waiting":
                        return {"done": False, "text": "Saathi is waiting for the person's approval in the Saathi app "
                                f"before it can finish. Call check_answer with turn {conv_id}:{idx} later."}
                except Exception:  # noqa: BLE001
                    pass
        if time.time() >= deadline:
            return {"done": False, "text": f"Still working on it. Call check_answer with turn {conv_id}:{idx} in a "
                                            "minute or two."}
        time.sleep(1.5)


def call(name: str, args: Dict[str, Any], wait: float = WAIT) -> str:
    c = config()
    if name not in NAMES or name not in c["tools"]:
        raise ValueError(f"{name} is switched off in Saathi.")
    import agentlab as AL
    if name == "ask_saathi":
        q = str(args.get("question") or "").strip()
        if not q:
            raise ValueError("Ask a question.")
        conv_id = _conversation()
        at = time.time()
        AL.say(conv_id, q[:4000], "live")
        return _wait_for(conv_id, at, wait)["text"]
    if name == "check_answer":
        conv_id, _, idx = str(args.get("turn") or "").partition(":")
        if conv_id != config().get("conv") or not idx.isdigit():
            raise ValueError("That turn is not one of Claude's questions.")
        conv = AL.conversation(conv_id)
        turn = conv["turns"][int(idx)] if int(idx) < len(conv["turns"]) else None
        if not turn:
            raise ValueError("No such turn.")
        return _turn_text(turn, 0) or "Still working on it."
    if name == "my_inbox":
        import schedules
        rows = schedules.inbox(max(1, min(int(args.get("limit") or 10), 30)))["items"]
        return "\n".join(f"- {time.strftime('%b %-d %H:%M', time.localtime(r.get('t') or 0))} · {r.get('title')}"
                         + (f": {str(r.get('text') or '')[:300]}" if r.get("text") else "") for r in rows) or "The inbox is empty."
    if name == "my_cart":
        import shop
        return shop.cart_text()
    if name == "my_trips":
        import trips
        return "\n".join(f"- {t.get('title')} ({t.get('destination') or ''}): {t.get('start') or '?'} to "
                         f"{t.get('end') or '?'}, {t['state']}, {t['items']} items" for t in trips.listing()) or "No trips."
    if name == "recent_files":
        import files
        rows = files.listing()[: max(1, min(int(args.get("limit") or 10), 30))]
        return "\n".join(f"- {r.get('title')} ({r.get('kind')}, {time.strftime('%b %-d', time.localtime(r.get('t') or 0))})"
                         for r in rows) or "No files yet."
    raise ValueError(f"There is no tool {name}.")


# --------------------------------------------------------------------------
# MCP over HTTP (JSON-RPC in a POST, the answer as JSON)
# --------------------------------------------------------------------------

def handle(msg: Dict[str, Any]) -> Optional[Dict[str, Any]]:
    method, mid = msg.get("method"), msg.get("id")
    if mid is None:
        return None                                   # a notification (initialized, cancelled): nothing to say
    if method == "initialize":
        version = (msg.get("params") or {}).get("protocolVersion") or "2025-06-18"
        result = {"protocolVersion": version, "capabilities": {"tools": {}},
                  "serverInfo": {"name": "saathi", "title": "Saathi", "version": "1"},
                  "instructions": "Saathi is the person's own assistant on their Mac. Use ask_saathi for anything "
                                  "about their store, email, shopping, trips, bills or files."}
    elif method == "tools/list":
        on = config()["tools"]
        result = {"tools": [{**t, "annotations": {"readOnlyHint": t["name"] != "ask_saathi"}} for t in TOOLS
                            if t["name"] in on]}
    elif method == "tools/call":
        params = msg.get("params") or {}
        name = params.get("name") or ""
        if _limited():
            text, error = "Too many calls this hour; try again later.", True
        else:
            try:
                text, error = call(name, params.get("arguments") or {}), False
            except (ValueError, RuntimeError, KeyError) as exc:
                text, error = str(exc), True
            except Exception as exc:  # noqa: BLE001
                text, error = f"Saathi had a problem: {type(exc).__name__}", True
        _log(name, not error, text if error else "")
        result = {"content": [{"type": "text", "text": text}], "isError": error}
    elif method == "ping":
        result = {}
    else:
        return {"jsonrpc": "2.0", "id": mid, "error": {"code": -32601, "message": f"Unknown method {method}"}}
    return {"jsonrpc": "2.0", "id": mid, "result": result}
