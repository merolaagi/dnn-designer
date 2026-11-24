"""Telegram: talk to Saathi from Telegram, as well as from the app.

Make a bot with @BotFather in Telegram (it gives you a token), paste the token in Settings → Telegram,
and press Pair: Settings shows a link that opens your bot with a one-time code. From then on that one
Telegram chat is yours: messages (and photos) go to Muse, the answer comes back, and anything that
needs your approval arrives with Approve and Decline buttons. Any other chat that finds the bot is
ignored.

/new starts a fresh conversation, /stop stops the one that is running.

The server asks Telegram for new messages (long polling), so nothing has to reach your Mac from the
internet: no open port, no tunnel.
"""

from __future__ import annotations

import json
import re
import secrets
import threading
import time
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path
from typing import Any, Dict, List, Optional

HERE = Path(__file__).resolve().parent
API = "https://api.telegram.org"
MAX_TEXT = 3900
FOLLOW_FOR = 45 * 60                   # how long one message is followed for an answer
_LOCK = threading.Lock()
_STARTED = False
_STOP = threading.Event()


class TelegramError(RuntimeError):
    pass


def _path() -> Path:
    (HERE / "data").mkdir(exist_ok=True)
    return HERE / "data" / "telegram.json"


def config() -> Dict[str, Any]:
    try:
        return json.loads(_path().read_text())
    except (OSError, ValueError):
        return {}


def _save(c: Dict[str, Any]) -> None:
    _path().write_text(json.dumps(c, indent=1))
    try:
        _path().chmod(0o600)
    except OSError:
        pass


def view() -> Dict[str, Any]:
    c = config()
    return {"configured": bool(c.get("token")), "bot": c.get("bot"), "paired": bool(c.get("chat_id")),
            "chat": c.get("chat_name"), "pair_link": (f"https://t.me/{c['bot']}?start={c['pair_code']}"
                                                      if c.get("bot") and c.get("pair_code") and not c.get("chat_id") else None),
            "running": _STARTED}


def call(method: str, token: Optional[str] = None, wait: float = 40, **params) -> Any:
    token = token or config().get("token")
    if not token:
        raise TelegramError("No bot token is set.")
    data = json.dumps({k: v for k, v in params.items() if v is not None}).encode()
    req = urllib.request.Request(f"{API}/bot{token}/{method}", data=data, headers={"content-type": "application/json"})
    try:
        with urllib.request.urlopen(req, timeout=wait) as r:
            out = json.loads(r.read().decode())
    except urllib.error.HTTPError as exc:
        try:
            out = json.loads(exc.read().decode())
        except Exception:  # noqa: BLE001
            raise TelegramError(f"Telegram said {exc.code}.") from None
    if not out.get("ok"):
        raise TelegramError(out.get("description") or "Telegram refused it.")
    return out["result"]


def set_token(token: str, account: Optional[str] = None) -> Dict[str, Any]:
    token = str(token or "").strip()
    if not re.fullmatch(r"\d{5,15}:[\w-]{20,60}", token):
        raise ValueError("That doesn't look like a bot token. @BotFather gives one like 123456789:AAH…")
    me = call("getMe", token=token, wait=20)
    _save({"token": token, "bot": me.get("username"), "account": account, "pair_code": secrets.token_urlsafe(9)})
    start()
    return view()


def new_pair_code(account: Optional[str] = None) -> Dict[str, Any]:
    c = config()
    if not c.get("token"):
        raise ValueError("Paste the bot token first.")
    c.update(pair_code=secrets.token_urlsafe(9), chat_id=None, chat_name=None, conv=None, account=account)
    _save(c)
    return view()


def forget() -> Dict[str, Any]:
    _path().unlink(missing_ok=True)
    return view()


def send(chat_id: int, text: str, buttons: Optional[List[List[Dict[str, str]]]] = None) -> None:
    text = str(text or "").strip() or "(no answer)"
    chunks = [text[i:i + MAX_TEXT] for i in range(0, len(text), MAX_TEXT)]
    for n, chunk in enumerate(chunks):
        call("sendMessage", chat_id=chat_id, text=chunk, disable_web_page_preview=True,
             reply_markup={"inline_keyboard": buttons} if buttons and n == len(chunks) - 1 else None)


# --------------------------------------------------------------------------
# a message in, the answer out
# --------------------------------------------------------------------------

def _as_account(c: Dict[str, Any]) -> None:
    import auth
    auth.set_current(c.get("account"))


def _conversation(c: Dict[str, Any], fresh: bool = False) -> str:
    import agentlab as AL
    if c.get("conv") and not fresh:
        try:
            AL.conversation(c["conv"])
            return c["conv"]
        except Exception:  # noqa: BLE001 - deleted in the app: start a new one
            pass
    conv = AL.new_conversation({"kind": "muse", "key": "muse"}, "live")
    with _LOCK:
        cur = config()
        cur["conv"] = conv["id"]
        _save(cur)
    return conv["id"]


def _photo(msg: Dict[str, Any]) -> Optional[str]:
    """The largest size of a photo sent in Telegram, saved for Muse to look at."""
    sizes = msg.get("photo") or []
    if not sizes:
        return None
    import photos
    f = call("getFile", file_id=sizes[-1]["file_id"])
    with urllib.request.urlopen(f"{API}/file/bot{config()['token']}/{f['file_path']}", timeout=60) as r:
        data = r.read(photos.MAX_BYTES + 1)
    return photos.save(data, "image/jpeg")["id"]


def _follow(chat_id: int, conv_id: str, at: float) -> None:
    """Wait for the turn to finish; pass on approvals on the way, then the answer."""
    import agentlab as AL
    asked, deadline = set(), time.time() + FOLLOW_FOR
    while time.time() < deadline and not _STOP.is_set():
        time.sleep(2)
        try:
            conv = AL.conversation(conv_id)
        except Exception:  # noqa: BLE001
            return
        turn = next((t for t in reversed(conv["turns"]) if (t.get("at") or 0) >= at - 1), None)
        if not turn:
            continue
        run = turn.get("run")
        if run and run not in asked:
            try:
                rec = AL._record(run)
            except Exception:  # noqa: BLE001
                rec = {}
            p = rec.get("pending") if rec.get("status") == "waiting" else None
            if p:
                asked.add(run)
                args = p.get("args") or {}
                what = args.get("summary") or json.dumps(args)[:600]
                send(chat_id, f"Saathi wants to: {p.get('tool')}\n\n{what}",
                     [[{"text": "Approve", "callback_data": f"ap:{run}:1"},
                       {"text": "Decline", "callback_data": f"ap:{run}:0"}]])
        if turn.get("status") in ("done", "error", "stopped"):
            if turn.get("status") == "done":
                send(chat_id, turn.get("answer") or "Done.")
            elif turn.get("status") == "stopped":
                send(chat_id, "Stopped.")
            else:
                send(chat_id, "That didn't work: " + str(turn.get("error") or "an error")[:500])
            return
    send(chat_id, "It's still working. Open Saathi to see it.")


def handle(update: Dict[str, Any]) -> None:
    c = config()
    _as_account(c)
    cb = update.get("callback_query")
    if cb:
        chat = ((cb.get("message") or {}).get("chat") or {}).get("id")
        if not c.get("chat_id") or chat != c["chat_id"]:
            return
        m = re.fullmatch(r"ap:([\w-]+):([01])", cb.get("data") or "")
        if m:
            import agentlab as AL
            ok = m.group(2) == "1"
            try:
                AL.answer_run(m.group(1), ok)
                note = "Approved" if ok else "Declined"
            except ValueError:
                note = "That is no longer waiting"
            call("answerCallbackQuery", callback_query_id=cb["id"], text=note)
            call("editMessageReplyMarkup", chat_id=chat, message_id=cb["message"]["message_id"],
                 reply_markup={"inline_keyboard": [[{"text": note + ".", "callback_data": "noop"}]]})
        return
    msg = update.get("message") or {}
    chat = (msg.get("chat") or {}).get("id")
    if not chat:
        return
    text = (msg.get("text") or msg.get("caption") or "").strip()
    if not c.get("chat_id"):
        want = c.get("pair_code")
        if want and text == f"/start {want}":
            c.update(chat_id=chat, chat_name=(msg.get("from") or {}).get("first_name") or "", pair_code=None)
            _save(c)
            send(chat, "Paired. This chat now talks to Saathi on your Mac. Send a message or a photo; /new starts over, "
                       "/stop stops what's running.")
        return
    if chat != c["chat_id"]:
        return                                          # someone else found the bot: say nothing
    import agentlab as AL
    if text == "/new":
        _conversation(c, fresh=True)
        send(chat, "New conversation.")
        return
    if text == "/stop":
        try:
            AL.stop_turn(_conversation(c))
            send(chat, "Stopping.")
        except Exception as exc:  # noqa: BLE001
            send(chat, str(exc)[:300])
        return
    if text.startswith("/start"):
        return
    images = []
    try:
        pid = _photo(msg)
        if pid:
            images.append(pid)
    except Exception as exc:  # noqa: BLE001
        send(chat, f"I couldn't get the photo: {exc}"[:300])
        return
    if not text and not images:
        return
    conv_id = _conversation(c)
    at = time.time()
    try:
        call("sendChatAction", chat_id=chat, action="typing", wait=10)
        AL.say(conv_id, text, "live", None, images)
    except Exception as exc:  # noqa: BLE001
        send(chat, f"That didn't go through: {exc}"[:400])
        return
    import contextvars
    threading.Thread(target=contextvars.copy_context().run, args=(_follow, chat, conv_id, at), daemon=True).start()


def _loop() -> None:
    offset = None
    while not _STOP.is_set():
        if not config().get("token"):
            time.sleep(10)
            continue
        try:
            updates = call("getUpdates", wait=45, offset=offset, timeout=30, allowed_updates=["message", "callback_query"])
        except Exception:  # noqa: BLE001 - offline, or a bad token: try again shortly
            time.sleep(15)
            continue
        for u in updates or []:
            offset = u["update_id"] + 1
            try:
                handle(u)
            except Exception:  # noqa: BLE001 - one bad message must not stop the bot
                pass


def start() -> None:
    global _STARTED
    with _LOCK:
        if _STARTED:
            return
        _STARTED = True
    threading.Thread(target=_loop, daemon=True, name="telegram").start()
