"""The super agent: rules that hold by construction, a comparison that cannot flatter, and a run from a goal
to a model on the canvas.

Run with `python tests/test_superagent.py`. Everything here needs torch; without it the checks skip.
"""

import json
import math
import os
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
os.environ["AGENTLAB_NO_PUSH"] = "1"

import blockloader  # noqa: E402
import codegen  # noqa: E402
import graph as G  # noqa: E402

try:
    import torch
    HAVE_TORCH = True
except ImportError:
    HAVE_TORCH = False

PASSED, FAILED = [], []
KEEP = {}


def check(name):
    def wrap(fn):
        if os.environ.get("ONLY") and os.environ["ONLY"] not in name:
            return fn
        try:
            fn()
            PASSED.append(name)
            print(f"  pass  {name}")
        except AssertionError as exc:
            FAILED.append((name, str(exc)))
            print(f"  FAIL  {name}: {exc}")
        except Exception as exc:  # noqa: BLE001
            FAILED.append((name, f"{type(exc).__name__}: {exc}"))
            print(f"  FAIL  {name}: {type(exc).__name__}: {exc}")
        return fn
    return wrap


if HAVE_TORCH:
    import rulesource
    import superagent as SA

    blockloader.load_all()
    torch.set_num_threads(2)
    SA._load_words()
    SA.ARXIV_PAUSE = 0.0

    @check("every rule holds exactly with random weights, in every combination the super agent would build")
    def _():
        built = 0
        for tid, make in SA.TASKS.items():
            task = make()
            for rules in SA.candidates_for(task, {r: 1 for r in task["holds"]}, 8):
                try:
                    model = SA.make_model(task, rules, 16)
                except ValueError:
                    continue
                built += 1
                for r in rules:
                    v = SA.violation(r, model, task)
                    assert v is None or v < SA.EXACT, f"{tid}: {'+'.join(rules)} breaks {r} by {v:.3g}"
            # and the conventional network does break them, so the check can tell the difference
            plain = SA.make_plain(task)
            broke = [SA.violation(r, plain, task) for r in SA.allowed_rules(task)]
            assert any(v is not None and v > 0.01 for v in broke), f"{tid}: the plain network broke nothing: {broke}"
        assert built >= 40, built

    @check("a motion is always read off an energy, and symmetric energies conserve what Noether says they do")
    def _():
        task = SA.TASKS["two_body"]()
        for rules in SA.candidates_for(task, {}, 8):
            assert rules[0] == "energy", rules
        # translation-invariant energy: the forces sum to zero, so total momentum cannot change
        model = SA.make_model(task, ["energy", "permutation", "translation"], 16)
        z = task["sample"](64, torch.Generator().manual_seed(1))
        dp = SA._run(model, z)[..., 2:].sum(dim=1)
        assert float(dp.abs().max()) < 1e-4, float(dp.abs().max())
        # rotation-invariant energy: the torques sum to zero, so angular momentum cannot change
        model = SA.make_model(task, ["energy", "rotation"], 16)
        f = SA._run(model, z)
        q, p, dq, dpp = z[..., :2], z[..., 2:], f[..., :2], f[..., 2:]
        dL = (dq[..., 0] * p[..., 1] - dq[..., 1] * p[..., 0] + q[..., 0] * dpp[..., 1] - q[..., 1] * dpp[..., 0]).sum(dim=1)
        assert float(dL.abs().max()) < 1e-4, float(dL.abs().max())

    @check("combinations that cannot be true are refused by name, and a rule with nothing to compare is not offered")
    def _():
        Net = rulesource.build("RuleNet")
        for kw, word in [(dict(shape=[3], rules=["monotone", "reflection"]), "even"),
                         (dict(shape=[3], rules=["energy"]), "rows"),
                         (dict(shape=[2, 2], rules=["convex"]), "one row"),
                         (dict(shape=[2, 1], rules=["rotation"], k=1), "k >= 2"),
                         (dict(shape=[2, 3], rules=["energy"], k=1), "numbers"),
                         (dict(shape=[3], rules=["telepathy"]), "no rule")]:
            try:
                Net(**kw)
                raise AssertionError(f"{kw} was built")
            except ValueError as exc:
                assert word in str(exc), (kw, str(exc))
        assert "reflection" not in SA.allowed_rules(SA.TASKS["demand"]())       # prices are never negative: no mirror image
        assert "reflection" in SA.allowed_rules(SA.TASKS["cost"]())
        assert "monotone" not in SA.allowed_rules(SA.TASKS["cost"]())           # nobody said which way each input pushes
        assert SA.allowed_rules(SA.TASKS["pendulum"]()) == ["energy", "reflection"]

    @check("a candidate wins a size only beyond both spreads, and the conventional network is never the smaller one")
    def _():
        base = [{"n": 16, "error": 1.0, "spread": 0.1}, {"n": 64, "error": 0.5, "spread": 0.05}]
        ahead = [{"n": 16, "error": 0.5, "spread": 0.1}, {"n": 64, "error": 0.2, "spread": 0.05}]
        close = [{"n": 16, "error": 0.85, "spread": 0.1}, {"n": 64, "error": 0.62, "spread": 0.05}]
        a, c = SA.compare(ahead, base), SA.compare(close, base)
        assert a["wins"] == [16, 64] and not a["losses"] and a["gain"] > 2 and a["reaches_at"] == 16 and a["data_saving"] == 4.0
        assert c["wins"] == [] and c["losses"] == [64] and c["reaches_at"] is None, c
        task = SA.TASKS["pair_energy"]()
        big = SA.count(SA.make_model(task, ["permutation"], 64))
        assert SA.count(SA.make_plain(task, at_least=big)) >= big
        assert SA.count(SA.make_plain(task, at_least=big, act="tanh")) >= big

    @check("the brief reads the kind of problem from the goal, and Radar can supply the goal")
    def _():
        for goal, kind, first in [("a fast model of how a planet orbits a star", "dynamics", "orbit"),
                                  ("predict fuel demand from price", "tables", "demand"),
                                  ("a property of a point cloud whatever the order", "sets", None),
                                  ("which item was hidden in a long list", "sequences", "hidden_item")]:
            b = SA.brief(goal, 2, live=False)
            assert b["kind"] == kind and (first is None or b["tasks"][0] == first), (goal, b)
        import radar
        real = radar.view
        radar.view = lambda: {"items": [{"headline": "A new cooking app", "what": "recipes", "url": "u1"},
                                        {"headline": "Hamiltonian networks conserve energy in orbit prediction",
                                         "what": "a symplectic model of planetary motion", "url": "u2"}]}
        try:
            got = SA.from_radar()
            assert got["source"]["url"] == "u2" and "Hamiltonian" in got["goal"], got
            radar.view = lambda: {"items": []}
            try:
                SA.from_radar()
                raise AssertionError("an empty radar gave a goal")
            except ValueError as exc:
                assert "Radar" in str(exc)
        finally:
            radar.view = real

    class _Hit:
        def __init__(self, i, title, abstract):
            self.id, self.title, self.abstract, self.year, self.authors, self.source, self.pdf_url = f"2501.{i:05d}", title, abstract, "2025", "A. Author", "arxiv", ""

    PAPERS = [_Hit(1, "Symmetric energies for interacting bodies",
                   "We learn a Hamiltonian so that energy is conserved. The energy is rotation invariant, hence angular "
                   "momentum is conserved, and identical particles make it permutation invariant."),
              _Hit(2, "Friction matters", "Real systems dissipate. We model friction with a port-Hamiltonian damping matrix.")]

    @check("a run goes from a goal to a measured model on the canvas: swarm, cards, verify, train, slim, hand over")
    def _():
        home = Path(tempfile.mkdtemp())
        real = (SA.home, SA._search, SA._ask, SA._live)
        asked = []

        def ask(system, prompt, max_tokens=0):
            asked.append(system[:40])
            if "mock tasks" in system:
                return {"tasks": ["two_body", "nonsense"], "why": "Two bound bodies is the goal itself.", "queries": ["rotation invariant Hamiltonian"]}
            return {"cards": [{"paper": 1, "rule": "energy", "statement": "Energy is conserved.", "quote": "We learn a Hamiltonian so that energy is conserved."},
                              {"paper": 1, "rule": "rotation", "statement": "The energy does not change under rotation.", "quote": "The energy is rotation invariant"},
                              {"paper": 2, "rule": "other", "name": "Dissipation", "statement": "Energy only falls.", "quote": "Real systems dissipate.",
                               "build": "Add a positive semi-definite damping matrix."},
                              {"paper": 9, "rule": "energy", "quote": "no such paper"}, {"paper": 1, "rule": "energy", "quote": ""}]}
        SA.home, SA._search, SA._ask, SA._live = (lambda: home), (lambda q, n: PAPERS), ask, (lambda: True)
        try:
            run = SA.start("a small fast model of how two bound bodies move", "quick", background=False)
            d = SA.read(run["id"])
            assert d["status"] == "done" and d["mode"] == "live" and d["reachable"], (d["status"], d["error"])
            assert d["brief"]["tasks"] == ["two_body"] and d["brief"]["by"] == "model"
            assert len(d["swarm"]) >= 4 and all(a["status"] == "done" and a["papers"] for a in d["swarm"])
            rules = {r["id"]: r for r in d["rules"]}
            assert rules["energy"]["from"] == "reading" and rules["rotation"]["evidence"] >= 1 and rules["translation"]["from"] == "library"
            assert all(c["quote"] and c["url"].startswith("https://arxiv.org/abs/") for c in d["cards"])      # cards without a quote or a paper are dropped
            assert [c["name"] for c in d["unbuilt"]] == ["Dissipation"]                                       # read, and said not to be buildable yet
            T = d["tasks"][0]
            assert T["checks"] and all(c["ok"] for c in T["checks"])
            assert T["checks"][0]["rules"] == ["energy", "rotation"], T["checks"][0]["rules"]                 # what was read about together comes first
            assert T["baseline"]["params"] >= max(c["params"] for c in T["candidates"])
            win = T["candidates"][T["winner"]]
            assert T["winner"] is not None and "energy" in win["rules"] and win["gain"] > 1.5 and not win["losses"], win
            assert T["slim"]["params"] <= win["params"] and T["slim"]["smaller"] > 1
            assert d["won"] == 1 and "won on 1 of 1" in d["verdict"] and "papers were looked at" in d["reading"]
            # the hand-over: a design that analyses and runs, a file that builds, and weights that fit it
            g = SA.to_canvas(d["id"])
            parsed = G.parse(g)
            rep = G.analyze(parsed)
            assert rep["ok"], rep["errors"]
            space = {}
            exec(codegen.to_pytorch(parsed, rep), space)
            z = SA.TASKS["two_body"]()["sample"](3, torch.Generator().manual_seed(0))
            assert tuple(space[g["name"]]()(z).shape) == (3, 2, 4)
            file_space = {"__name__": "generated"}
            exec(SA.model_file(d["id"]), file_space)
            model = file_space["build"]()
            model.load_state_dict(torch.load(home / f"{d['id']}-two_body.pt")["state"])
            assert SA.count(model) == T["slim"]["params"]
            assert SA.listing()[0]["id"] == d["id"] and SA.listing()[0]["won"] == 1
            json.dumps(d)
            KEEP["won"], KEEP["home"] = d, home
        finally:
            SA.home, SA._search, SA._ask, SA._live = real

    @check("with no model and no search it still runs, and says no paper was read; with papers and no model it matches by vocabulary")
    def _():
        home = Path(tempfile.mkdtemp())
        real = (SA.home, SA._search, SA._live)

        def down(q, n):
            raise OSError("no route")
        SA.home, SA._search, SA._live = (lambda: home), down, (lambda: False)
        try:
            d = SA.read(SA.start("which item is hidden in a long list", "quick", background=False)["id"])
            assert d["status"] == "done" and d["reachable"] is False and d["mode"] == "rehearsal"
            assert all(a["status"] == "unreachable" for a in d["swarm"]) and not d["cards"]
            assert all(r["from"] == "library" for r in d["rules"]) and "No paper was read" in d["reading"]
            assert d["tasks"][0]["id"] == "hidden_item" and d["tasks"][0]["baseline"]["kind"] == "GRU"
            got = SA.read_angle("goal", "symmetry", "q", SA.BUDGETS["quick"], live=False)
            assert got["reachable"] is False
            SA._search = lambda q, n: PAPERS
            got = SA.read_angle("goal", "symmetry", "q", SA.BUDGETS["quick"], live=False)
            found = {c["rule"] for c in got["cards"]}
            assert {"energy", "rotation", "permutation"} <= found and all(c["by"] == "vocabulary" for c in got["cards"]), found
            # one run at a time, and a goal is required unless it is asked to pick
            for kw, word in [(dict(goal=""), "Type a goal"), (dict(goal="x", budget="lavish"), "budget")]:
                try:
                    SA.start(**kw)
                    raise AssertionError(f"{kw} started")
                except ValueError as exc:
                    assert word in str(exc), str(exc)
        finally:
            SA.home, SA._search, SA._live = real

    def _lost_run():
        """A run in which the rule was true and still did not pay: ahead with little data, behind with more."""
        rows = lambda errs: [{"n": n, "error": e, "spread": 0.002, "rmse": e, "rmse_spread": 0.002, "outside": o, "outside_spread": 0.01}   # noqa: E731
                             for n, (e, o) in zip([16, 64, 256], errs)]
        base, cand = rows([(0.20, 0.9), (0.05, 0.6), (0.010, 0.5)]), rows([(0.10, 0.4), (0.06, 0.3), (0.030, 0.2)])
        return {"goal": "forecast fuel demand from price", "status": "done", "mode": "rehearsal", "reachable": False, "swarm": [],
                "cards": [], "unbuilt": [], "papers_read": 0,
                "brief": {"kind_name": "Tables and forecasts", "tasks": ["demand"], "task_names": ["demand against price"], "why": "x"},
                "rules": [{"id": "monotone", "name": "Monotonicity", "evidence": 0}],
                "tasks": [{"id": "demand", "name": "Demand against price", "holds": ["monotone"], "shape": [3], "sizes": [16, 64, 256],
                           "seeds": 2, "steps": 2700, "primary": "rmse", "winner": None,
                           "errors": [{"key": "rmse", "label": "error", "short": "rmse"},
                                      {"key": "outside", "label": "error outside the range it was trained on", "short": "Outside range"}],
                           "baseline": {"params": 4545, "kind": "MLP on the flattened input (tanh)", "rows": base, "ms": 0.2,
                                        "breaks": {"monotone": 0.21}},
                           "candidates": [{"rules": ["monotone"], "hidden": 32, "params": 1217, "rows": cand, "true": ["monotone"],
                                           "untrue": [], "ms": 0.3, "holds": {"monotone": 0.0}, **SA.compare(cand, base)}]}]}

    @check("every finding is explained: what it means and how far it reaches, for a win, a loss and a run that read nothing")
    def _():
        import superexplain as SX
        d = KEEP["won"]
        ex = d["explain"]                                            # the run explained itself before it reported
        assert [s["id"] for s in d["stages"]][-2:] == ["explain", "report"]
        ids = [f["id"] for f in ex["findings"]]
        for want in ("fit", "reading", "two_body.result", "two_body.rules", "two_body.size", "two_body.breaks", "two_body.sealed",
                     "two_body.screen", "built.Dissipation"):
            assert want in ids, (want, ids)
        assert all(len(f[k]) > 30 for f in ex["findings"] for k in ("finding", "means", "scope")), "an empty explanation"
        by = {f["id"]: f for f in ex["findings"]}
        assert "Nothing was trained on data from the goal itself" in by["fit"]["scope"] and "two bound bodies" in by["fit"]["finding"]
        assert "does not show that the rule is true of your problem" in by["reading"]["scope"]
        assert "this one mock task" in by["two_body.result"]["scope"] and "not one tuned" in by["two_body.result"]["scope"]
        assert "derivative" in by["two_body.size"]["means"]                                  # why an energy network runs slower
        assert "by construction" in by["two_body.breaks"]["scope"] or "how it is wired" in by["two_body.breaks"]["scope"]
        assert "does not support" in ex["bottom"] and "never trained on" in ex["bottom"]
        # a loss: the rule is true of the task and still did not pay; the explanation must not call the rule false
        lost = SX.explain(_lost_run())
        by = {f["id"]: f for f in lost["findings"]}
        r = by["demand.result"]
        assert r["tone"] == "caution" and "ahead at 16" in r["finding"] and "behind at 64 and 256" in r["finding"], r["finding"]
        assert "stopped helping once there were enough" in r["means"] and "does not show the rule is false" in r["scope"]
        assert "guarantee" in r["scope"] and "demand.size" not in by and "demand.data" not in by     # nothing to slim, no saving claimed
        assert by["demand.outside"]["tone"] == "good" and "where there were no examples" in by["demand.outside"]["means"]
        assert "No paper was read" in by["reading"]["finding"] and "would be the same numbers" in by["reading"]["scope"]
        assert "did not beat a conventional network" in lost["bottom"]
        # a run that ended before measuring says so, rather than explaining numbers it does not have
        cut = _lost_run()
        cut["tasks"][0]["candidates"] = []
        assert "not measured" in {f["id"]: f for f in SX.explain(cut)["findings"]}["demand.result"]["finding"]
        assert "nothing to conclude" in SX.explain({**cut, "tasks": []})["bottom"]

    @check("a model may reword what a finding means, but not add a number, and old runs are explained when opened")
    def _():
        import superexplain as SX
        d = json.loads(json.dumps(KEEP["won"]))
        draft = {f["id"]: f for f in SX.findings(d)}

        def ask(system, prompt, max_tokens=0):
            assert "never invent" in system.lower() and d["goal"] in prompt and "two_body.result" in prompt
            return {"findings": [{"id": "two_body.result", "means": "For bodies joined by a spring, wiring in the conservation laws made the model clearly more accurate.",
                                  "scope": "This was 99.7% accurate on real spacecraft data."},
                                 {"id": "fit", "means": "short", "scope": "Only the mock task was trained on; your own system was not, so this is a pointer and not a result."},
                                 {"id": "made-up", "means": "x" * 50, "scope": "y" * 50}],
                    "fit": "near", "fit_why": "The goal is this task.", "bottom": "You can take the direction from this run, and you cannot take a finished model; train on your own data next."}
        ex = SX.explain(d, ask=ask)
        by = {f["id"]: f for f in ex["findings"]}
        assert ex["by"] == "model" and ex["fit"] == "near" and ex["bottom"].startswith("You can take")
        assert by["two_body.result"]["means"].startswith("For bodies joined")                 # reworded
        assert by["two_body.result"]["scope"] == draft["two_body.result"]["scope"]            # 99.7 is in no finding: refused
        assert by["two_body.result"]["finding"] == draft["two_body.result"]["finding"]        # the numbers are never the model's
        assert by["fit"]["means"] == draft["fit"]["means"] and by["fit"]["scope"].startswith("Only the mock task")
        assert "made-up" not in by
        assert SX.explain(d, ask=lambda *a: None)["by"] == "numbers" and SX.explain(d, ask=lambda *a: "nonsense")["by"] == "numbers"
        # a run saved before it could explain itself gets an explanation on reading, and Explain again keeps one
        home = KEEP["home"]
        real = (SA.home, SA._live, SA._ask)
        SA.home, SA._live, SA._ask = (lambda: home), (lambda: True), ask
        try:
            old = {k: v for k, v in d.items() if k != "explain"}
            old["id"] = "old-run"
            (home / "old-run.json").write_text(json.dumps(old))
            assert SA.read("old-run")["explain"]["by"] == "numbers"
            assert "explain" not in json.loads((home / "old-run.json").read_text())           # reading does not rewrite the file
            again = SA.reexplain("old-run")
            assert again["explain"]["by"] == "model" and json.loads((home / "old-run.json").read_text())["explain"]["fit"] == "near"
            import main
            from fastapi.testclient import TestClient
            c = TestClient(main.app)
            assert c.post("/api/superagent/old-run/explain").json()["explain"]["by"] == "model"
            assert c.post("/api/superagent/nope/explain").status_code == 404
        finally:
            SA.home, SA._live, SA._ask = real
        page = (ROOT / "frontend" / "index.html").read_text()
        assert "function saExplain" in page and "How far it reaches" in page and 'id="saExplain"' in page

    import selfimprove as SI

    ODD_SPEC = ("def violation(f, x, g):\n    y = f(x)\n    ym = f(-x)\n"
                "    return float((ym + y).abs().mean() / (y.std() + 1e-9))\n")
    ODD_TASK = ("SHAPE = [3]\nOUT = 1\ndef sample(n, g):\n    return torch.rand(n, 3, generator=g) * 4 - 2\n"
                "def target(x):\n    return torch.sin(1.5 * x[:, 0:1]) * torch.cos(x[:, 1:2]) + 0.3 * x[:, 2:3] ** 3"
                " + x[:, 0:1] * x[:, 1:2] * x[:, 2:3]\n")
    ODD_NET = ("class Net(nn.Module):\n    def __init__(self, shape, out, hidden):\n        super().__init__()\n"
               "        self.body = nn.Sequential(nn.Linear(shape[0], hidden), nn.Tanh(), nn.Linear(hidden, hidden), nn.Tanh(),"
               " nn.Linear(hidden, out))\n    def forward(self, x):\n        return 0.5 * (self.body(x) - self.body(-x))\n")
    LAZY_NET = ("class Net(nn.Module):\n    def __init__(self, shape, out, hidden):\n        super().__init__()\n"
                "        self.w = nn.Linear(shape[0], out)\n    def forward(self, x):\n        return 0 * self.w(x)\n")
    QUICK = {"sizes": [16, 128], "seeds": 2, "steps": 500}

    def _pkg(i, net=ODD_NET, spec=ODD_SPEC, task=ODD_TASK, frozen=None):
        return {"id": f"odd_{i}", "name": "Odd symmetry", "statement": "Flipping the sign of every input flips the sign of the answer.",
                "kind": "tables", "words": [r"\bodd\b", r"sign flip"], "spec": spec, "task": task, "net": net, "at": 0,
                "frozen": frozen or {"spec": SI.fingerprint(spec), "task": SI.fingerprint(task)}}

    @check("the static gate stops imports, hidden attributes, files and missing pieces, and lets plain torch through")
    def _():
        assert SI.static_check(ODD_NET, "net") == [] and SI.static_check(ODD_SPEC, "spec") == [] and SI.static_check(ODD_TASK, "task") == []
        for code, word in [("import os\nclass Net: pass", "imports"), ("class Net:\n    x = ().__class__", ".__class__"),
                           ("class Net:\n    y = open('f')", "uses open"), ("class Net:\n    y = torch.save", ".save"),
                           ("class Net:\n    y = getattr(torch, 'save')", "uses getattr"), ("x = 1", "does not define Net"),
                           ("class Net:\n    y = torch.hub", ".hub"), ("class Net:\n    s = '__globals__'", "hidden attribute"),
                           ("class Net(:", "does not parse")]:
            got = SI.static_check(code, "net")
            assert any(word in p for p in got), (code, got)

    @check("gate 2 is a paired test: consistent small wins pass, one lucky size does not; gate f counts every measurement")
    def _():
        row = lambda n, errs: {"n": n, "by_seed": errs, "error": sum(errs) / len(errs), "spread": 0}      # noqa: E731
        base = [row(16, [1.0, 1.1]), row(64, [0.8, 0.82]), row(256, [0.5, 0.52])]
        steady = [row(16, [0.9, 1.0]), row(64, [0.72, 0.74]), row(256, [0.45, 0.47])]
        lucky = [row(16, [0.1, 1.5]), row(64, [0.85, 0.83]), row(256, [0.55, 0.5])]
        assert SI.paired(steady, base)["pass"] and SI.paired(steady, base)["ahead"] == 6
        assert not SI.paired(lucky, base)["pass"]
        assert not SI.paired(base, base)["pass"] and not SI.paired([row(16, [0.5])], [row(16, [1.0])])["pass"]
        assert SI.valid(base, [16, 64, 256], 2)["pass"]
        assert not SI.valid(base[:2], [16, 64, 256], 2)["pass"]                                         # a missing size
        assert not SI.valid([row(16, [1e6, 1.0])] + base[1:], [16, 64, 256], 2)["pass"]                # a blow-up

    @check("a rule the agent writes is kept only through every gate; cheats, lazy networks and edited specs are not")
    def _():
        home = Path(tempfile.mkdtemp())
        good = SI.gate_package(home, _pkg(0), QUICK)
        assert good["status"] == "kept", [g for g in good["gates"] if not g["pass"]]
        ids = [g["id"] for g in good["gates"]]
        assert ids == ["static", "frozen", "loads", "spec", "task", "holds", "beacon", "fits", "valid", "paired", "sealed"], ids
        assert good["result"]["sealed"]["confirms"] and good["result"]["gain"] > 1
        cases = [(_pkg(1, net=LAZY_NET), "beacon"),                                                  # holds the rule by doing nothing
                 (_pkg(2, spec="def violation(f, x, g):\n    return 0.0\n"), "spec"),                # a spec nothing breaks
                 (_pkg(3, task=ODD_TASK.replace("** 3", "** 2")), "task"),                            # a task that breaks its own rule
                 (_pkg(4, net="import os\n" + ODD_NET), "static"),
                 (_pkg(5, spec=ODD_SPEC.replace("(ym + y).abs()", "(0 * (ym + y)).abs()"), frozen={"spec": SI.fingerprint(ODD_SPEC),
                                                                            "task": SI.fingerprint(ODD_TASK)}), "frozen"),
                 (_pkg(6, net=ODD_NET.replace("self.body(x) - self.body(-x)", "self.body(x)")), "holds")]
        for pkg, gate in cases:
            got = SI.gate_package(home, pkg, QUICK)
            failed = [g["id"] for g in got["gates"] if not g["pass"]]
            assert got["status"] == "rejected" and failed[:1] == [gate], (pkg["id"], failed, got["why"])
        lib = {r["id"]: r["status"] for r in SI.library(home)}
        assert lib["odd_0"] == "kept" and sum(1 for v in lib.values() if v == "rejected") == 6, lib
        assert all(p.parent.parent == home / "library" for p in home.rglob("*.py")), "a package wrote outside its folder"
        try:
            SI.save_package(home, {**_pkg(7), "id": "../../escape"})
            assert not (home.parent / "escape").exists()
        except ValueError:
            pass

    @check("memory: proven designs go first, designs that lost twice are skipped, slow rules get more steps for everyone")
    def _():
        home = Path(tempfile.mkdtemp())

        def T(cands, winner=None, slim=None, sealed=None):
            return {"id": "demand", "steps": 2700, "candidates": cands, "winner": winner, "slim": slim, "sealed": sealed or {}}
        c = lambda rules, gain, wins=(), losses=(), untrue=(): {"rules": rules, "gain": gain, "wins": list(wins),   # noqa: E731
                                                               "losses": list(losses), "untrue": list(untrue), "rows": [1]}
        mono, conv, add = c(["monotone"], 0.82, [16], [64, 256]), c(["convex"], 0.7, [], [64], ["convex"]), c(["additive"], 1.4, [16, 64])
        assert SI.why_of(mono, T([mono])) == "early_only" and SI.why_of(conv, T([conv])) == "untrue"
        win = T([add], 0, sealed={"confirms": False})
        assert SI.why_of(add, win) == "not_confirmed"
        assert SI.advice(home, "demand", 2700)["notes"] == []
        SI.record(home, "r1", {"tasks": [T([mono, conv, add])]})
        SI.record(home, "r2", {"tasks": [T([c(["monotone"], 0.9, [16], [256]), c(["convex"], 0.6, [], [16], ["convex"]),
                                           c(["additive"], 1.6, [16, 64])], 2, slim={"cost": 2.0})]})
        SI.record(home, "r2", {"tasks": [T([c(["monotone"], 0.9, [16], [256]), c(["convex"], 0.6, [], [16], ["convex"]),
                                           c(["additive"], 1.6, [16, 64])], 2, slim={"cost": 2.0})]})       # filing a run twice does not count it twice
        adv = SI.advice(home, "demand", 2700)
        assert adv["runs"] == 2 and adv["skip"] == ["convex"] and max(adv["order"], key=adv["order"].get) == "additive"
        assert adv["steps"] == 5400 and adv["slim_floor"], adv
        assert any("first" in n["what"] for n in adv["notes"]) and all(n["why"] for n in adv["notes"])
        assert SI.advice(home, "cost", 900)["runs"] == 0                                                     # memory is per task

    @check("every mock task has a sealed split, drawn from a seed stream no decision reads")
    def _():
        for tid, make in SA.TASKS.items():
            task = make()
            assert callable(task.get("sealed")), tid
            torch.manual_seed(0)
            m = SA.make_plain(task)
            v = task["sealed"](m, 0)
            assert math.isfinite(v) and v > 0, (tid, v)
        page = (ROOT / "superagent.py").read_text()
        body = page[page.index("def _carry_out"):page.index('        run.stage = "unseal"')]
        assert "sealed" not in body.replace('"sealed"', "").replace("T[\"sealed\"]", "") or "seal(" not in body, \
            "a decision step reads the sealed split"

    @check("two runs: the first writes a rule into the library and files what happened, the second learns from both")
    def _():
        home = Path(tempfile.mkdtemp())
        real = (SA.home, SA._search, SA._ask, SA._live)
        papers = [_Hit(3, "Odd functions in learning", "The response is odd: flipping the sign of every input flips the sign "
                       "of the output. A network that is additive in its inputs predicts a total made of separate parts.")]
        asked = []

        def ask(system, prompt, max_tokens=0):
            asked.append(system)
            if "mock tasks" in system:
                return {"tasks": ["bill"], "why": "A total of separate parts.", "queries": []}
            if "TESTABLE SPECIFICATION" in system:
                return {"id": "odd", "name": "Odd symmetry", "kind": "tables", "words": [r"\bodd\b"], "spec": ODD_SPEC, "task": ODD_TASK}
            if "BY CONSTRUCTION" in system:
                assert ODD_SPEC.strip() in system                        # the network is written against the frozen spec
                return {"net": ODD_NET, "how": "It averages the network with its negated mirror image."}
            if "explain the results" in system:
                return None
            return {"cards": [{"paper": 1, "rule": "additive", "statement": "x", "quote": "A network that is additive in its inputs"},
                              {"paper": 1, "rule": "other", "name": "Odd symmetry", "statement": "Flipping every input's sign flips the output's.",
                               "quote": "flipping the sign of every input flips the sign of the output"}]}
        SA.home, SA._search, SA._ask, SA._live = (lambda: home), (lambda q, n: papers), ask, (lambda: True)
        try:
            d1 = SA.read(SA.start("forecast a total made of separate parts, maybe with odd symmetry", "quick", background=False)["id"])
            assert d1["status"] == "done", d1["error"]
            assert [b["status"] for b in d1["built"]] == ["kept"] and d1["built"][0]["id"] == "odd"
            lib = [T for T in d1["tasks"] if T.get("library")]
            assert len(lib) == 1 and lib[0]["winner"] == 0 and lib[0]["sealed"]["confirms"], lib
            assert [r["id"] for r in SA.overview()["library"]] == ["odd"] and SA.overview()["memory"] > 0
            bill = next(T for T in d1["tasks"] if T["id"] == "bill")
            assert bill["sealed"].get("baseline") is not None and bill["past_runs"] == 0
            ex = {f["id"]: f for f in d1["explain"]["findings"]}
            assert ex["built.odd"]["tone"] == "good" and "frozen" in ex["built.odd"]["scope"]
            assert "joined the library" in d1["reading"]
            d2 = SA.read(SA.start("forecast a total made of separate parts", "quick", background=False)["id"])
            assert d2["status"] == "done", d2["error"]
            bill2 = next(T for T in d2["tasks"] if T["id"] == "bill")
            assert bill2["past_runs"] == 1 and bill2["learned"], bill2.get("learned")
            assert any(T.get("library") == "odd" and T["origin"] == "from the library" for T in d2["tasks"])     # tested again, not rewritten
            assert d2["learned"] and "learned" in {f["id"] for f in d2["explain"]["findings"]}, (d2["learned"], [f["id"] for f in d2["explain"]["findings"]])
            assert len(list((home / "library").glob("*/rule.json"))) == 1                            # one rule, written once
            assert sum(1 for a in asked if "TESTABLE SPECIFICATION" in a) == 1
        finally:
            SA.home, SA._search, SA._ask, SA._live = real

    @check("the page, the rail and the server know the super agent")
    def _():
        page = (ROOT / "frontend" / "index.html").read_text()
        assert 'data-page="pageSuper"' in page and 'id="superMain"' in page and "pageSuper: renderSuperPage" in page
        assert 'pageSuper:"super"' in page and "async function renderSuperPage" in page
        import main
        from fastapi.testclient import TestClient
        home = Path(tempfile.mkdtemp())
        real = SA.home
        SA.home = lambda: home
        try:
            c = TestClient(main.app)
            o = c.get("/api/superagent").json()
            assert len(o["rules"]) == len(SA.RULES) and [k["id"] for k in o["kinds"]] == list(SA.KINDS) and o["runs"] == []
            assert c.post("/api/superagent", json={"goal": ""}).status_code == 400
            assert c.get("/api/superagent/nope").status_code == 404
            assert c.get("/api/superagent/nope/canvas").status_code == 404
        finally:
            SA.home = real
        specs = {s["name"] for s in __import__("layers").catalog()}
        assert {"RuleNet", "SeqNet"} <= specs


print(f"\n{len(PASSED)} passed, {len(FAILED)} failed")
if FAILED:
    for name, why in FAILED:
        print(f"  {name}: {why}")
    sys.exit(1)
