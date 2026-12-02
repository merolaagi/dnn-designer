"""selfimprove.py — the super agent improves its own toolkit, and cannot fool itself while doing so.

Five pieces, after Raven's evolver (EverMind-AI/Raven), RSI-Exam, Formal-Verification-RSI and evolution-kernel:

    library     rules the agent read but could not build, written by the agent as a package: a spec (what
                breaking the rule means, as a number), a mock task the rule is true of, and a network that
                holds it. A package joins the library only through the gates below, and its code only ever
                runs in a separate process, after a whitelist check.
    gates       nothing is kept unless (f) every measurement is valid, with a fixed count, (b) the code that
                is meant to do the work actually ran and learned, and (2) it beats the conventional network
                in a paired test over every (size, seed), not just on average. A new rule also has frozen
                tests of its own: its spec must catch an ordinary network, its task must obey it, and its
                network must hold it with random weights and still fit.
    funnel      every candidate is screened cheaply (one seed, one size, half the steps); only the best go on
                to the full, expensive confirmation.
    sealed      each task has a split that no decision ever reads. It is opened once, after the winner is
                chosen, and says whether the win carries over to data the run never looked at.
    memory      every finished run is filed by what happened and why (won, helped only with little data,
                cost accuracy, not true of the task, slimming cost accuracy). The next run on the same task
                reads it: proven designs go first, designs that lost twice are skipped, and rules that train
                slowly get more training steps (the conventional network too, so the comparison stays fair).
"""
from __future__ import annotations

import ast
import hashlib
import json
import math
import os
import re
import subprocess
import sys
import time
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional

HERE = Path(__file__).resolve().parent
SEALED = 7_000_003                 # sealed data come from this seed stream; no decision step reads it

# ---------------------------------------------------------------------------
# gates on measurements
# ---------------------------------------------------------------------------

T95 = [6.314, 2.920, 2.353, 2.132, 2.015, 1.943, 1.895, 1.860, 1.833, 1.812, 1.796, 1.782, 1.771, 1.761, 1.753,
       1.746, 1.740, 1.734, 1.729, 1.725, 1.721, 1.717, 1.714, 1.711, 1.708, 1.706, 1.703, 1.701, 1.699, 1.697]


def paired(cand_rows: List[Dict[str, Any]], base_rows: List[Dict[str, Any]]) -> Dict[str, Any]:
    """Gate 2: a one-sided paired t-test on log(conventional error / candidate error) over every (size, seed),
    at the 5% level. Pairing removes what the two share (the same data, the same seed), so a run of small
    consistent wins passes and one lucky size does not."""
    d = []
    for c, b in zip(cand_rows, base_rows):
        for ce, be in zip(c.get("by_seed") or [], b.get("by_seed") or []):
            d.append(math.log(max(be, 1e-12) / max(ce, 1e-12)))
    n = len(d)
    if n < 2:
        return {"pass": False, "n": n, "t": None, "crit": None, "mean": None, "why": "fewer than two paired measurements"}
    mean = sum(d) / n
    sd = math.sqrt(sum((x - mean) ** 2 for x in d) / (n - 1))
    crit = T95[n - 2] if n - 1 <= len(T95) else 1.645
    t = float("inf") if sd == 0 and mean > 0 else (0.0 if sd == 0 else mean / (sd / math.sqrt(n)))
    ok = mean > 0 and t > crit
    return {"pass": ok, "n": n, "t": round(t, 2) if math.isfinite(t) else 99.0, "crit": crit, "mean": round(math.exp(mean), 3),
            "ahead": sum(1 for x in d if x > 0),
            "why": (f"ahead in {sum(1 for x in d if x > 0)} of {n} paired measurements; t = "
                    f"{(round(t, 2) if math.isfinite(t) else '∞')} against {crit} needed")}


def valid(rows: List[Dict[str, Any]], sizes: List[int], seeds: int) -> Dict[str, Any]:
    """Gate f: a fixed denominator. Every (size, seed) was measured, and none blew up."""
    got = sum(len(r.get("by_seed") or []) for r in rows)
    bad = sum(1 for r in rows for v in (r.get("by_seed") or []) if not math.isfinite(v) or v >= 1e6)
    need = len(sizes) * seeds
    return {"pass": got == need and bad == 0, "got": got, "need": need, "bad": bad,
            "why": f"{got - bad} of {need} measurements valid" + (f"; {bad} blew up" if bad else "")}


# ---------------------------------------------------------------------------
# memory across runs
# ---------------------------------------------------------------------------

WHY_TEXT = {
    "won": "won",
    "early_only": "helped only with little data",
    "costly": "cost accuracy although the rule is true",
    "untrue": "built on a rule that is not true of the task",
    "flat": "made no measurable difference",
    "slim_cost": "slimming cost a lot of accuracy",
    "not_confirmed": "won on the visible data but not on the sealed split",
}


def why_of(c: Dict[str, Any], T: Dict[str, Any]) -> str:
    """The failure (or success) class of one candidate on one task: what the next run should know."""
    if T.get("winner") is not None and T["candidates"][T["winner"]] is c:
        if (T.get("sealed") or {}).get("confirms") is False:
            return "not_confirmed"
        return "won"
    if c.get("untrue"):
        return "untrue"
    if c.get("wins") and c.get("losses") and max(c["wins"]) < min(c["losses"]):
        return "early_only"
    if c.get("gain", 1) < 0.95 or c.get("losses"):
        return "costly"
    return "flat"


def experience_path(home: Path) -> Path:
    return home / "experience.json"


def load_experience(home: Path) -> List[Dict[str, Any]]:
    try:
        return json.loads(experience_path(home).read_text())
    except (OSError, ValueError):
        return []


def record(home: Path, run_id: str, D: Dict[str, Any]) -> int:
    """File every measured candidate of a finished run. Returns how many entries were added."""
    past = [e for e in load_experience(home) if e.get("run") != run_id]
    added = []
    for T in D.get("tasks") or []:
        for c in T.get("candidates") or []:
            if not c.get("rows"):
                continue
            added.append({"run": run_id, "at": time.time(), "task": T["id"], "rules": c["rules"], "gain": c.get("gain"),
                          "why": why_of(c, T), "steps": T.get("steps")})
        if T.get("slim") and T["slim"].get("cost", 1) > 1.3:
            added.append({"run": run_id, "at": time.time(), "task": T["id"], "rules": T["candidates"][T["winner"]]["rules"],
                          "gain": None, "why": "slim_cost", "steps": T.get("steps")})
    home.mkdir(parents=True, exist_ok=True)
    experience_path(home).write_text(json.dumps((past + added)[-2000:], indent=0))
    return len(added)


def advice(home: Path, task_id: str, steps: int) -> Dict[str, Any]:
    """What earlier runs on this task say this run should do differently, with the reason for each change."""
    past = [e for e in load_experience(home) if e.get("task") == task_id]
    runs = sorted({e["run"] for e in past})
    out = {"runs": len(runs), "order": {}, "skip": [], "steps": steps, "slim_floor": False, "notes": []}
    if not past:
        return out
    by: Dict[str, List[Dict[str, Any]]] = {}
    for e in past:
        if e["why"] != "slim_cost":
            by.setdefault(" + ".join(e["rules"]), []).append(e)
    for key, es in by.items():
        gains = [e["gain"] for e in es if e.get("gain")]
        if gains:
            out["order"][key] = math.exp(sum(math.log(max(g, 1e-6)) for g in gains) / len(gains))
        lost = [e for e in es if e["why"] in ("costly", "untrue")]
        if len({e["run"] for e in lost}) >= 2 and not any(e["why"] == "won" for e in es):
            out["skip"].append(key)
            out["notes"].append({"what": f"skips {key}", "why": f"it lost in {len({e['run'] for e in lost})} earlier runs "
                                 f"({WHY_TEXT[lost[-1]['why']]}) and never won", "runs": len({e['run'] for e in lost})})
    if out["order"]:
        best = max(out["order"], key=out["order"].get)
        out["notes"].append({"what": f"tries {best} first", "why": f"it averaged {out['order'][best]:.2f}× in "
                             f"{len({e['run'] for e in by[best]})} earlier run(s)", "runs": len({e['run'] for e in by[best]})})
    slow = [e for e in past if e["why"] in ("early_only", "costly") and (e.get("steps") or 0) >= steps]
    if slow:
        out["steps"] = min(steps * 2, 6000)
        out["notes"].append({"what": f"trains every network for {out['steps']:,} steps instead of {steps:,}, the conventional "
                             "one included", "why": f"in {len({e['run'] for e in slow})} earlier run(s) a rule that is true "
                             "here {} — constrained networks often just train more slowly".format(
                                 "helped only with little data" if any(e['why'] == 'early_only' for e in slow) else "cost accuracy"),
                             "runs": len({e['run'] for e in slow})})
    if any(e["why"] == "slim_cost" for e in past):
        out["slim_floor"] = True
        out["notes"].append({"what": "stops slimming before the error grows past 1.3× the full-size winner's",
                             "why": "slimming cost a lot of accuracy here before", "runs": len({e['run'] for e in past if e['why'] == 'slim_cost'})})
    return out


# ---------------------------------------------------------------------------
# rules the agent writes: the package, the static gate, the sandbox
# ---------------------------------------------------------------------------

ALLOWED_BUILTINS = ["abs", "all", "any", "bool", "dict", "enumerate", "float", "int", "isinstance", "len", "list", "max",
                    "min", "object", "range", "reversed", "round", "sorted", "sum", "super", "tuple", "zip",
                    "ValueError", "RuntimeError", "True", "False", "None"]
DENY_NAMES = {"open", "exec", "eval", "compile", "__import__", "globals", "locals", "vars", "getattr", "setattr", "delattr",
              "input", "breakpoint", "help", "exit", "quit", "memoryview", "type", "classmethod", "staticmethod", "property",
              "os", "sys", "subprocess", "socket", "pathlib", "shutil", "builtins", "importlib", "pickle"}
DENY_ATTRS = {"save", "load", "hub", "ops", "classes", "utils", "jit", "distributed", "multiprocessing", "library",
              "from_file", "compile", "cpp_extension", "system", "popen", "backends", "cuda", "mps", "set_default_dtype",
              "set_default_device", "set_num_threads", "manual_seed", "seed", "register_forward_hook",
              "register_full_backward_hook", "register_parametrization", "storage", "untyped_storage", "data_ptr",
              "numpy", "tolist"}
MAX_CODE = 6000
PIECES = ("spec", "task", "net")
NEEDS = {"spec": ["violation"], "task": ["SHAPE", "OUT", "sample", "target"], "net": ["Net"]}


def static_check(code: str, piece: str) -> List[str]:
    """The whitelist every piece of agent-written code must pass before it runs anywhere."""
    problems = []
    if len(code) > MAX_CODE:
        problems.append(f"{piece}: longer than {MAX_CODE} characters")
    try:
        tree = ast.parse(code)
    except SyntaxError as exc:
        return [f"{piece}: does not parse ({exc.msg}, line {exc.lineno})"]
    for node in ast.walk(tree):
        if isinstance(node, (ast.Import, ast.ImportFrom)):
            problems.append(f"{piece}: imports something (torch, nn, F and math are already provided)")
        elif isinstance(node, ast.Name) and (node.id in DENY_NAMES or node.id.startswith("__")):
            problems.append(f"{piece}: uses {node.id}")
        elif isinstance(node, ast.Attribute):
            if node.attr in DENY_ATTRS or (node.attr.startswith("_") and node.attr != "__init__"):
                problems.append(f"{piece}: reaches for .{node.attr}")
        elif isinstance(node, (ast.Global, ast.Nonlocal, ast.AsyncFunctionDef, ast.Await, ast.Yield, ast.YieldFrom)):
            problems.append(f"{piece}: uses {type(node).__name__.lower()}")
        elif isinstance(node, ast.Constant) and isinstance(node.value, str) and "__" in node.value:
            problems.append(f"{piece}: a string names a hidden attribute")
    defined = {n.name for n in tree.body if isinstance(n, (ast.FunctionDef, ast.ClassDef))}
    defined |= {t.id for n in tree.body if isinstance(n, ast.Assign) for t in n.targets if isinstance(t, ast.Name)}
    for need in NEEDS[piece]:
        if need not in defined:
            problems.append(f"{piece}: does not define {need}")
    return list(dict.fromkeys(problems))


def library_dir(home: Path) -> Path:
    return home / "library"


def _slug(text: str) -> str:
    s = re.sub(r"[^a-z0-9]+", "_", (text or "").lower()).strip("_")[:40]
    return s or "rule"


def library(home: Path) -> List[Dict[str, Any]]:
    out = []
    for d in sorted(library_dir(home).glob("*/rule.json")):
        try:
            out.append(json.loads(d.read_text()))
        except (OSError, ValueError):
            continue
    return sorted(out, key=lambda r: -r.get("at", 0))


def save_package(home: Path, pkg: Dict[str, Any]) -> Path:
    """Write a package into its own folder of the library, and nowhere else."""
    root = library_dir(home).resolve()
    d = (root / _slug(pkg["id"])).resolve()
    if root not in d.parents:
        raise ValueError("A package may only be written inside the library.")
    d.mkdir(parents=True, exist_ok=True)
    for piece in PIECES:
        (d / f"{piece}.py").write_text(pkg[piece])
    meta = {k: pkg[k] for k in ("id", "name", "statement", "kind", "words", "source", "status", "gates", "at", "frozen",
                                "result", "why") if k in pkg}
    (d / "rule.json").write_text(json.dumps(meta, indent=1))
    return d


def load_package(home: Path, rule_id: str) -> Dict[str, Any]:
    d = library_dir(home) / _slug(rule_id)
    meta = json.loads((d / "rule.json").read_text())
    for piece in PIECES:
        meta[piece] = (d / f"{piece}.py").read_text()
    return meta


def fingerprint(text: str) -> str:
    return hashlib.sha256(text.encode()).hexdigest()[:16]


WRITE_SPEC = """You turn a rule read in a paper into a TESTABLE SPECIFICATION and a MOCK TASK the rule is true of. A later
step will write a network that holds the rule; it will not see this prompt and cannot change what you write.

Rule: {name}
Statement: {statement}
Read in: {title}
Words of the paper: "{quote}"

Write two pieces of Python. torch, nn (torch.nn), F (torch.nn.functional) and math are already provided: do NOT import
anything, do not touch files, and do not use names or attributes that begin with an underscore.

spec — define  violation(f, x, g) -> float.  f maps a batch of inputs to a batch of outputs; x is such a batch; g is a
torch.Generator for any randomness (pass generator=g). Return how far f is from obeying the rule, RELATIVE to the
spread of f's outputs, so 0 means it holds and an ordinary untrained network gives something clearly above 0.05.

task — define SHAPE (a list: [d] for a row of d numbers, or [N, k] for N rows of k numbers), OUT (outputs per example,
an int), sample(n, g) -> a tensor [n, *SHAPE] of inputs, and target(x) -> a tensor [n, OUT] that OBEYS the rule
exactly and is not trivial (it must vary, and must not be something a plain linear model gets right).

If the rule cannot be stated as a property of a function from inputs to outputs, answer {{"skip": "<why>"}}.
Otherwise answer with JSON only: {{"id": "<short_snake_case>", "name": "<short name>", "kind": "dynamics|sets|sequences|tables",
"words": ["<regex that finds this rule in a goal>", ...], "spec": "<python>", "task": "<python>"}}"""

WRITE_NET = """Write a neural network that holds a rule BY CONSTRUCTION: for any value of its weights, not by training.

Rule: {name}
Statement: {statement}

The rule's frozen test, which you cannot change (f is your network):
```python
{spec}
```
Inputs have shape [n, *{shape}] and outputs must have shape [n, {out}].

Define  class Net(nn.Module)  with  __init__(self, shape, out, hidden)  and  forward(self, x).  torch, nn, F and math
are provided: do not import anything, do not use names or attributes that begin with an underscore (except
super().__init__()), and do not touch files. The network must still be able to learn: it will be trained on data that
obey the rule and must beat a conventional network of at least its size. A network that holds the rule by outputting
a constant, or by ignoring its weights, will be rejected.

Answer with JSON only: {{"net": "<python>", "how": "<one sentence: why it holds the rule for any weights>"}}"""


def write_package(card: Dict[str, Any], ask: Callable) -> Dict[str, Any]:
    """Two calls, in order: the spec and its task first, frozen; then the network, written against the frozen spec."""
    got = ask(WRITE_SPEC.format(name=card.get("name") or "a rule", statement=card.get("statement") or "",
                                title=card.get("title") or "", quote=card.get("quote") or ""), "Write the spec and the task.", 2500)
    if not isinstance(got, dict):
        return {"status": "rejected", "why": "The model did not answer with a package.", "gates": []}
    if got.get("skip"):
        return {"status": "skipped", "why": str(got["skip"])[:300], "gates": []}
    if not got.get("spec") or not got.get("task"):
        return {"status": "rejected", "why": "The model did not write a spec and a task.", "gates": []}
    pkg = {"id": _slug(str(got.get("id") or card.get("name") or "rule")), "name": str(got.get("name") or card.get("name") or "A rule")[:80],
           "statement": str(card.get("statement") or "")[:400], "kind": str(got.get("kind") or "tables"),
           "words": [str(w)[:80] for w in (got.get("words") or [])][:6],
           "source": {"title": card.get("title"), "url": card.get("url"), "quote": card.get("quote")},
           "spec": str(got.get("spec") or ""), "task": str(got.get("task") or ""), "net": "", "at": time.time()}
    for w in pkg["words"]:
        try:
            re.compile(w)
        except re.error:
            pkg["words"].remove(w)
    pkg["frozen"] = {"spec": fingerprint(pkg["spec"]), "task": fingerprint(pkg["task"])}
    shape = re.search(r"^SHAPE\s*=\s*(\[[^\]]*\])", pkg["task"], re.M)
    out = re.search(r"^OUT\s*=\s*(\d+)", pkg["task"], re.M)
    net = ask(WRITE_NET.format(name=pkg["name"], statement=pkg["statement"], spec=pkg["spec"],
                               shape=shape.group(1) if shape else "SHAPE", out=out.group(1) if out else "OUT"),
              "Write the network.", 2500)
    pkg["net"] = str((net or {}).get("net") or "")
    pkg["how"] = str((net or {}).get("how") or "")[:300]
    return pkg


def gate_package(home: Path, pkg: Dict[str, Any], budget: Dict[str, Any], timeout: int = 900) -> Dict[str, Any]:
    """Run every gate on a package: the static check here, the rest in a separate process."""
    gates = []
    problems = [p for piece in PIECES for p in static_check(pkg.get(piece) or "", piece)]
    gates.append({"id": "static", "name": "Only allowed code", "pass": not problems,
                  "why": "; ".join(problems[:4]) if problems else "no imports, files, hidden attributes or escape hatches"})
    frozen = pkg.get("frozen") or {}
    tampered = [p for p in ("spec", "task") if frozen.get(p) and frozen[p] != fingerprint(pkg.get(p) or "")]
    gates.append({"id": "frozen", "name": "Spec unchanged", "pass": not tampered,
                  "why": ("the " + " and ".join(tampered) + " changed after it was frozen") if tampered
                  else "the spec and task are byte-identical to what was written before the network"})
    if problems or tampered:
        pkg.update(status="rejected", gates=gates, why=gates[0]["why"] if problems else gates[1]["why"])
        save_package(home, pkg)
        return pkg
    d = save_package(home, {**pkg, "status": "testing", "gates": gates})
    job = d / "job.json"
    job.write_text(json.dumps({"budget": budget}))
    try:
        proc = subprocess.run([sys.executable, "-I", str(HERE / "selfimprove.py"), "sandbox", str(d)], capture_output=True,
                              text=True, timeout=timeout, env={k: v for k, v in os.environ.items() if k in ("PATH", "HOME", "OMP_NUM_THREADS", "LANG")})
        res = json.loads((d / "result.json").read_text()) if (d / "result.json").exists() else None
        if res is None:
            raise RuntimeError((proc.stderr or proc.stdout or "no result")[-400:])
    except subprocess.TimeoutExpired:
        res = {"gates": [{"id": "time", "name": "Finished in time", "pass": False, "why": f"took longer than {timeout} s"}]}
    except Exception as exc:  # noqa: BLE001
        res = {"gates": [{"id": "ran", "name": "Ran at all", "pass": False, "why": str(exc)[-300:]}]}
    gates += res.get("gates") or []
    ok = all(g["pass"] for g in gates)
    pkg.update(gates=gates, result=res.get("task"), status="kept" if ok else "rejected",
               why="passed every gate" if ok else next(g["why"] for g in gates if not g["pass"]))
    save_package(home, pkg)
    return pkg


# ---------------------------------------------------------------------------
# the sandbox: the only place agent-written code runs
# ---------------------------------------------------------------------------

def _namespace():
    import builtins

    import torch
    safe = {k: getattr(builtins, k) for k in ALLOWED_BUILTINS if hasattr(builtins, k)}
    safe["__build_class__"] = builtins.__build_class__
    return {"torch": torch, "nn": torch.nn, "F": torch.nn.functional, "math": math, "__builtins__": safe, "__name__": "rule"}


def _exec(code: str) -> Dict[str, Any]:
    space = _namespace()
    exec(compile(code, "<rule>", "exec"), space)  # noqa: S102 - passed static_check, and runs only in this process
    return space


def sandbox(folder: str) -> None:
    """Run in a separate process: python -I selfimprove.py sandbox <package folder>. Writes result.json."""
    sys.path.insert(0, str(HERE))
    import torch

    import superagent as SA

    torch.set_num_threads(2)
    d = Path(folder)
    budget = json.loads((d / "job.json").read_text())["budget"]
    gates: List[Dict[str, Any]] = []

    def gate(gid, name, ok, why):
        gates.append({"id": gid, "name": name, "pass": bool(ok), "why": why})
        return ok

    def done(task=None):
        (d / "result.json").write_text(json.dumps({"gates": gates, "task": task}, default=float))
        raise SystemExit(0)

    try:
        spec, tk, net = (_exec((d / f"{p}.py").read_text()) for p in PIECES)
        shape, out = [int(v) for v in tk["SHAPE"]], int(tk["OUT"])
        if not (1 <= len(shape) <= 2 and all(1 <= v <= 64 for v in shape) and 1 <= out <= 16):
            gate("shape", "A shape it can test", False, f"SHAPE {shape} and OUT {out} are outside what is tested here")
            done()
        g = torch.Generator().manual_seed(1)
        x = tk["sample"](512, g)
        y = tk["target"](x)
        if tuple(x.shape) != (512, *shape) or tuple(y.shape) != (512, out):
            gate("shape", "A shape it can test", False, f"sample gave {list(x.shape)} and target {list(y.shape)}")
            done()
    except SystemExit:
        raise
    except Exception as exc:  # noqa: BLE001
        gate("loads", "Loads and runs", False, f"{type(exc).__name__}: {str(exc)[:200]}")
        done()
    gate("loads", "Loads and runs", True, f"inputs {shape}, {out} output(s)")

    viol = spec["violation"]

    def measure_v(f, seed=3):
        try:
            v = float(viol(f, x, torch.Generator().manual_seed(seed)))
            return v if math.isfinite(v) else 1e6
        except Exception:  # noqa: BLE001
            return 1e6

    # 1. the spec catches an ordinary network: a spec that nothing breaks tests nothing
    torch.manual_seed(5)
    plains = [measure_v(SA.make_plain({"shape": shape, "out": out, "field": False}, act=a)) for a in ("relu", "tanh")]
    if not gate("spec", "The spec catches an ordinary network", min(plains) > 0.05,
                f"untrained conventional networks break it by {min(plains):.3g} (0.05 needed)"):
        done()
    # 2. the task obeys the spec, and is not trivial
    vt = measure_v(lambda z: tk["target"](z))
    lin = torch.linalg.lstsq(torch.cat([x.flatten(1), torch.ones(len(x), 1)], 1), y).solution
    resid = float((torch.cat([x.flatten(1), torch.ones(len(x), 1)], 1) @ lin - y).std() / (y.std() + 1e-12))
    gate("task", "The task obeys its rule and is not trivial", vt < 1e-3 and float(y.std()) > 1e-3 and resid > 0.05,
         f"its own violation {vt:.2g} (under 0.001 needed); a straight line leaves {resid:.0%} of it unexplained (over 5% needed)")
    if not gates[-1]["pass"]:
        done()

    # the task, in the shape the super agent measures
    def data(n, seed):
        gg = torch.Generator().manual_seed(seed)
        xs = tk["sample"](n, gg)
        xt = tk["sample"](2000, gg)
        return xs, tk["target"](xs).detach(), (xt, tk["target"](xt).detach())

    def sealed(model, seed):
        gg = torch.Generator().manual_seed(SEALED + seed)
        xt = tk["sample"](2000, gg)
        with torch.no_grad():
            return float(((model(xt) - tk["target"](xt)) ** 2).mean().sqrt())

    task = {"id": "lib", "form": "vector" if len(shape) == 1 else "rows", "shape": shape, "out": out, "k": shape[-1],
            "momenta": False, "field": False, "loss": "mse", "data": data, "sample": tk["sample"], "sealed": sealed,
            "errors": SA._regression_errors(), "primary": "rmse"}
    Net = net["Net"]

    # 3. the network holds the rule with random weights, on three draws
    try:
        holds = []
        for s in range(3):
            torch.manual_seed(100 + s)
            m = Net(shape, out, 32)
            holds.append(measure_v(m, seed=10 + s))
        worst = max(holds)
    except Exception as exc:  # noqa: BLE001
        gate("holds", "Holds the rule with random weights", False, f"{type(exc).__name__}: {str(exc)[:200]}")
        done()
    if not gate("holds", "Holds the rule with random weights", worst < 1e-4, f"worst of three random draws: {worst:.2g} (under 0.0001 needed)"):
        done()

    # 4. beacon: its own code ran, and its weights learn
    calls = [0]

    def counting():
        m = Net(shape, out, 32)
        m.register_forward_hook(lambda *a: calls.__setitem__(0, calls[0] + 1))
        return m
    m = counting()
    m(x[:32]).pow(2).mean().backward()
    params = [p for p in m.parameters()]
    learn = sum(1 for p in params if p.grad is not None and float(p.grad.abs().sum()) > 0)
    if not gate("beacon", "Its code runs and its weights learn", calls[0] > 0 and params and learn >= max(1, len(params) // 2),
                f"forward ran {calls[0]} time(s); {learn} of {len(params)} weight tensors receive a gradient"):
        done()

    # 5. it can fit: better than predicting the average
    torch.manual_seed(0)
    xs, ys, test = data(budget["sizes"][-1], 0)
    m = Net(shape, out, 32)
    import laws
    laws._fit(m, xs, ys, SA._loss(task), budget["steps"], 3e-3)
    with torch.no_grad():
        fit = float(((m(test[0]) - test[1]) ** 2).mean().sqrt())
    spread = float(test[1].std())
    if not gate("fits", "It can learn the task", fit < 0.5 * spread, f"error {fit:.3g} against the targets' spread {spread:.3g} (under half needed)"):
        done()

    # 6. measured like any candidate: against the conventional network, with the three gates and the sealed split
    sizes, seeds, steps = budget["sizes"], budget["seeds"], budget["steps"]
    params_n = SA.count(Net(shape, out, 32))
    base, kb = None, {}
    for act in ("relu", "tanh"):
        k1: Dict[str, Any] = {}
        got = SA.measure(task, lambda: SA.make_plain(task, at_least=params_n, act=act), sizes, seeds, steps, keep=k1)
        if base is None or got["rows"][-1]["error"] < base["rows"][-1]["error"]:
            base, kb = got, k1
    kc: Dict[str, Any] = {}
    cand = SA.measure(task, lambda: Net(shape, out, 32), sizes, seeds, steps, keep=kc)
    cmp_ = SA.compare(cand["rows"], base["rows"])
    pv, fv, fb = paired(cand["rows"], base["rows"]), valid(cand["rows"], sizes, seeds), valid(base["rows"], sizes, seeds)
    gate("valid", "Every measurement valid", fv["pass"] and fb["pass"], fv["why"])
    gate("paired", "Beats the conventional network, paired", pv["pass"], pv["why"])
    un = SA.unseal(sealed, kb, {0: kc}, sizes)
    c0 = un["candidates"].get("0")
    sealed_res = ({"baseline": un["baseline"], "candidate": c0["error"], "confirms": c0["confirms"], "ratio": c0["ratio"],
                   "ratios": c0["ratios"]} if c0 else None)
    gate("sealed", "Wins on the sealed split", bool(sealed_res and sealed_res["confirms"]),
         (f"{sealed_res['ratio']}x the conventional network's accuracy on data no decision looked at, averaged over the sizes"
          if sealed_res else "no sealed measurement"))
    done({"shape": shape, "out": out, "params": params_n, "baseline": {"params": SA.count(kb["model"]), "rows": base["rows"]},
          "rows": cand["rows"], **cmp_, "paired": pv, "sealed": sealed_res, "sizes": sizes, "seeds": seeds, "steps": steps})


if __name__ == "__main__":
    if len(sys.argv) == 3 and sys.argv[1] == "sandbox":
        sandbox(sys.argv[2])
