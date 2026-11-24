"""The vault: sign-ins the browser can fill without any model seeing them.

You save a site's username and password here (on the Mac, in Settings → Vault). The password goes
into the macOS Keychain; only the site and the username are kept in the workspace. When an agent
reaches that site's sign-in page it calls sign_in: the browser process reads the password from the
Keychain and types it into the password box itself. The agent is told "signed in", never the password,
and the password never enters a prompt, a log or a run record.

Two locks:
  - a sign-in is only filled on the site it was saved for (and its subdomains), so a look-alike page
    cannot collect it;
  - card numbers and security codes are not kept here at all: those you still type yourself.

Off a Mac (tests, Linux) the password is kept in data/vault-secrets.json, readable only by you.
"""

from __future__ import annotations

import json
import os
import platform
import re
import shutil
import subprocess
import threading
import time
from pathlib import Path
from typing import Any, Dict, List, Optional

HERE = Path(__file__).resolve().parent
SERVICE = "Saathi vault"
_LOCK = threading.Lock()


def _index_path() -> Path:
    (HERE / "data").mkdir(exist_ok=True)
    return HERE / "data" / "vault.json"


def _file_path() -> Path:
    (HERE / "data").mkdir(exist_ok=True)
    return HERE / "data" / "vault-secrets.json"


def _keychain() -> bool:
    return platform.system() == "Darwin" and bool(shutil.which("security")) and not os.environ.get("SAATHI_VAULT_FILE")


def _index() -> Dict[str, Any]:
    try:
        return json.loads(_index_path().read_text())
    except (OSError, ValueError):
        return {"entries": {}}


def _write_index(data: Dict[str, Any]) -> None:
    _index_path().write_text(json.dumps(data, indent=1))


def domain_of(text: str) -> str:
    """'https://www.Comcast.com/billing' and 'comcast.com' both give 'comcast.com'."""
    import urllib.parse
    text = str(text or "").strip().lower()
    host = urllib.parse.urlparse(text if "://" in text else "https://" + text).hostname or ""
    host = re.sub(r"^(www\d?|m|mobile)\.", "", host)
    if not re.fullmatch(r"[a-z0-9-]+(\.[a-z0-9-]+)+", host):
        raise ValueError("Give the site's address, such as comcast.com.")
    return host


_domain = domain_of


def _put_secret(domain: str, password: str) -> None:
    if _keychain():
        r = subprocess.run(["security", "add-generic-password", "-U", "-s", SERVICE, "-a", domain, "-w", password],
                           capture_output=True, text=True, timeout=20)
        if r.returncode:
            raise RuntimeError("The Keychain did not take it: " + (r.stderr or "").strip()[:200])
        return
    p = _file_path()
    try:
        data = json.loads(p.read_text())
    except (OSError, ValueError):
        data = {}
    data[domain] = password
    p.write_text(json.dumps(data))
    p.chmod(0o600)


def _get_secret(domain: str) -> Optional[str]:
    if _keychain():
        r = subprocess.run(["security", "find-generic-password", "-s", SERVICE, "-a", domain, "-w"],
                           capture_output=True, text=True, timeout=20)
        return r.stdout.rstrip("\n") if r.returncode == 0 else None
    try:
        return json.loads(_file_path().read_text()).get(domain)
    except (OSError, ValueError):
        return None


def _drop_secret(domain: str) -> None:
    if _keychain():
        subprocess.run(["security", "delete-generic-password", "-s", SERVICE, "-a", domain],
                       capture_output=True, text=True, timeout=20)
        return
    try:
        data = json.loads(_file_path().read_text())
        data.pop(domain, None)
        _file_path().write_text(json.dumps(data))
    except (OSError, ValueError):
        pass


def save(site: str, username: str, password: str) -> Dict[str, Any]:
    domain = _domain(site)
    username = str(username or "").strip()
    if not password:
        raise ValueError("Type the password.")
    if len(password) > 512 or len(username) > 200:
        raise ValueError("That is too long to be a sign-in.")
    if re.fullmatch(r"[\d -]{13,23}", password):
        raise ValueError("That looks like a card number. The vault keeps sign-ins only: you type card details yourself.")
    with _LOCK:
        _put_secret(domain, password)
        data = _index()
        data["entries"][domain] = {"domain": domain, "username": username, "saved": time.time(),
                                   "used": data["entries"].get(domain, {}).get("used")}
        _write_index(data)
    return {"domain": domain, "username": username}


def listing() -> List[Dict[str, Any]]:
    """Sites and usernames only: never the passwords."""
    return sorted(_index()["entries"].values(), key=lambda e: e["domain"])


def remove(site: str) -> None:
    domain = _domain(site)
    with _LOCK:
        data = _index()
        if domain not in data["entries"]:
            raise KeyError(domain)
        data["entries"].pop(domain)
        _write_index(data)
        _drop_secret(domain)


def entry_for(url: str) -> Optional[Dict[str, Any]]:
    """The saved sign-in for this page's site (or a parent domain of it), or None."""
    try:
        host = _domain(url)
    except ValueError:
        return None
    entries = _index()["entries"]
    parts = host.split(".")
    for i in range(len(parts) - 1):
        d = ".".join(parts[i:])
        if d in entries:
            return entries[d]
    return None


def credentials_for(url: str) -> Dict[str, str]:
    """For the browser process only: the username and password for this page's site."""
    e = entry_for(url)
    if not e:
        raise ValueError("Nothing is saved in the vault for this site. Ask the person to sign in from Saathi → Hub → "
                         "Browser, or to save the sign-in under Settings → Vault on the Mac.")
    secret = _get_secret(e["domain"])
    if secret is None:
        raise ValueError(f"The vault lists {e['domain']} but the Keychain has no password for it: save it again.")
    with _LOCK:
        data = _index()
        if e["domain"] in data["entries"]:
            data["entries"][e["domain"]]["used"] = time.time()
            _write_index(data)
    return {"domain": e["domain"], "username": e.get("username") or "", "password": secret}
