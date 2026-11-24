"""Deep Network Designer — server.

Run it:  uvicorn main:app --reload --port 8770
Then open http://127.0.0.1:8770
"""

from __future__ import annotations

import json
import os
import re
import sys
import tempfile
import uuid
import time
from pathlib import Path
from typing import Any, Dict, List, Optional

from fastapi import (Depends, FastAPI, File, Form, HTTPException, Request,
                     Response, UploadFile)
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse, Response, FileResponse, HTMLResponse, StreamingResponse
from pydantic import BaseModel

import agents
import agentlab
import packager
import roster
import evolve
import benchmark
import muse
import schedules
import station
import push
import muse_profile
import documents
import report
import mail
import travel
import browser
import trips
import security
import explain
import ideas
import goals
import feed
import radar
import files
import providers
import advisor
import assistant
import auth
import blockloader
import codebase
import codegen
import importer
import mathbook
import lessons as lessonbook
import mathmatch
import needs
import projectloader
import recipeloader
import recipes_sdk
import graph as G
import layers
import workbook
import quantize as quant
import scouts
import hopfield
import physics
import watcher
import dossier
import method
import workbench
import tracer
import train as T
import walkthrough as walk
from layers import REGISTRY, catalog
from version import __version__

blockloader.load_all()
recipeloader.load_all()
projectloader.load_all()

HERE = Path(__file__).resolve().parent


def _find_frontend() -> Path:
    """Locate index.html without caring how the project was laid out.

    Works whether main.py sits in backend/ next to a sibling frontend/, or
    directly beside the frontend folder, or in the same directory as the page.
    """
    candidates = [
        HERE.parent / "frontend" / "index.html",
        HERE / "frontend" / "index.html",
        HERE / "index.html",
        HERE.parent / "index.html",
    ]
    for path in candidates:
        if path.exists():
            return path
    return candidates[0]


FRONTEND_FILE = _find_frontend()
def saved_dir() -> Path:
    """Designs live in the signed-in account's workspace.

    A function rather than a constant because which directory that is depends
    on who is asking, and that is only known per request.
    """
    return auth.sub("saved")

async def bind_user(request: Request) -> None:
    """Put the signed-in account where the storage helpers can find it.

    An async dependency, and both of those words are load-bearing. Middleware
    will not do: Starlette runs its call_next in a separate task, so a context
    variable set there is invisible to the endpoint. A *synchronous* dependency
    will not do either: FastAPI runs those in a worker thread, which is a
    different context again. An async dependency runs in the request's own
    context, and the endpoint inherits it.

    Both wrong versions failed the same silent way — every account resolved to
    the same workspace — which is exactly the bug worth not having.
    """
    auth.set_current(auth.request_user(request.cookies, request.headers))



app = FastAPI(title="Deep Network Designer", version=__version__, dependencies=[Depends(bind_user)])
app.add_middleware(
    CORSMiddleware, allow_origins=["*"], allow_methods=["*"], allow_headers=["*"]
)


class GraphPayload(BaseModel):
    graph: Dict[str, Any]


class BlockPayload(BaseModel):
    source: str


class TrainPayload(BaseModel):
    graph: Dict[str, Any]
    config: Dict[str, Any] = {}
    book: Optional[Dict[str, Any]] = None    # the whole workbook, if there is one


def _analyze(payload: Dict[str, Any]):
    g = G.parse(payload)
    report = G.analyze(g)
    return g, report


def _codegen(g: G.Graph, report: Dict[str, Any], node_code=None) -> Dict[str, str]:
    out: Dict[str, str] = {}
    stub = ("# Code cannot be generated yet.\n"
            "# {kind}: {msg}\n"
            "# Fix the layers flagged on the canvas and this will fill in.")
    try:
        out["pytorch"] = codegen.to_pytorch(g, report, node_code)
    except Exception as exc:  # noqa: BLE001
        out["pytorch"] = stub.format(kind=type(exc).__name__, msg=exc)
    try:
        out["keras"] = codegen.to_keras(g, report)
    except Exception as exc:  # noqa: BLE001
        out["keras"] = stub.format(kind=type(exc).__name__, msg=exc)
    return out


@app.get("/api/catalog")
def get_catalog():
    return {
        "layers": catalog(),
        "datasets": [
            {"id": k, **v} for k, v in T.BUILTIN_DATASETS.items()
        ] + [{"id": "csv", "label": "Uploaded table (CSV)", "shape": None, "classes": None}],
        "optimizers": ["adamw", "adam", "sgd", "rmsprop"],
        "augmentations": T.AUGMENTATIONS,
        "recipes": recipes_sdk.catalog(),
        "version": __version__,
    }


class BookPayload(BaseModel):
    book: Dict[str, Any]
    sheet: str = ""


@app.post("/api/analyze-book")
def analyze_book(body: BookPayload):
    """The whole workbook at once: every sheet's report, cross-sheet shapes
    resolved, code for the combined model, and per-node code for one sheet."""
    book = workbook.wrap(body.book)
    analysis = workbook.analyze(book)
    source = workbook.to_pytorch(book, analysis)

    active = body.sheet or analysis.get("main") or "main"
    node_code: Dict[str, Any] = {}
    active_report = analysis["sheets"].get(active)
    if active_report and active_report.get("order"):
        try:
            # generated only to collect the per-node constructor lines the
            # canvas shows; the combined source above is what the user sees
            g = G.parse(workbook.sheet_graph(book, active))
            codegen.to_pytorch(g, active_report, node_code)
        except Exception:  # noqa: BLE001
            node_code = {}

    return {
        "sheets": {name: report for name, report in analysis["sheets"].items()},
        "order": workbook.order_sheets(book)[0],
        "cycle": analysis.get("cycle"),
        "main": analysis.get("main"),
        "ok": analysis["ok"],
        "total_learnables": analysis["total_learnables"],
        "approximate": analysis.get("approximate", False),
        "code": {"pytorch": source, "keras": ""},
        "node_code": node_code,
        "signatures": analysis.get("signatures", {}),
    }


@app.post("/api/analyze")
def post_analyze(body: GraphPayload):
    g, report = _analyze(body.graph)
    node_code: Dict[str, Any] = {}
    code = (_codegen(g, report, node_code) if report["order"]
            else {"pytorch": "", "keras": ""})
    try:
        requires = needs.requirements(g, report)
    except Exception as exc:  # noqa: BLE001 - never let this break analysis
        requires = {"error": f"{type(exc).__name__}: {exc}"}
    return {"report": report, "code": code, "node_code": node_code,
            "requires": requires}


class AgentPayload(BaseModel):
    graph: Dict[str, Any]
    agent: str
    config: Dict[str, Any] = {}


@app.get("/api/agents")
def list_agents():
    return {"catalog": agents.CATALOG, "studies": agents.listing()}


@app.post("/api/agents")
def start_agent(body: AgentPayload):
    g, report = _analyze(body.graph)
    if not report["ok"]:
        raise HTTPException(400, detail={
            "message": "Fix the highlighted layers before running a study."})
    try:
        agent = agents.start(body.agent, body.graph, body.config)
    except ValueError as exc:
        raise HTTPException(400, detail={"message": str(exc)})
    return agent.snapshot()


@app.get("/api/agents/{agent_id}")
def get_agent(agent_id: str):
    try:
        return agents.read(agent_id)
    except KeyError:
        raise HTTPException(404, detail={"message": "No such study."})


@app.post("/api/agents/{agent_id}/stop")
def stop_agent(agent_id: str):
    agent = agents.AGENTS.get(agent_id)
    if not agent:
        raise HTTPException(404, detail={"message": "No such study."})
    agent.stop.set()
    return {"ok": True}


@app.get("/api/agents/{agent_id}/graph/{index}")
def agent_trial_graph(agent_id: str, index: int):
    """The exact variant a trial used, so a winner can be opened on the canvas."""
    try:
        study = agents.read(agent_id)
    except KeyError:
        raise HTTPException(404, detail={"message": "No such study."})
    trials = study.get("trials") or []
    if not 0 <= index < len(trials):
        raise HTTPException(404, detail={"message": "No such trial."})
    return trials[index]["graph"]


# ---------------------------- agent lab ----------------------------
# Language-model agents built from parts. Separate from the studies above,
# whose "agents" train networks rather than call a model.

class AgentLabGraph(BaseModel):
    graph: Dict[str, Any]


class AgentLabRun(BaseModel):
    graph: Dict[str, Any]
    task: str
    mode: str = "rehearsal"
    approvals: str = "approve"
    thread: Optional[str] = None       # continue this conversation; None runs on its own


@app.get("/api/agentlab/catalog")
def agentlab_catalog():
    return agentlab.catalog()


@app.post("/api/agentlab/check")
def agentlab_check(body: AgentLabGraph):
    return {"problems": agentlab.validate(body.graph), "safety": agentlab.safety(body.graph)}


class AgentLabCode(BaseModel):
    graph: Dict[str, Any]
    target: str = "python"


@app.post("/api/agentlab/codegen")
def agentlab_codegen(body: AgentLabCode):
    try:
        built = agentlab.codegen(body.graph, body.target)
    except ValueError as exc:
        raise HTTPException(400, detail={"message": str(exc)})
    return {**built, "problems": agentlab.validate(body.graph)}


class AgentLabNode(BaseModel):
    graph: Dict[str, Any]
    node: Optional[str] = None
    target: str = "python"


@app.post("/api/agentlab/node")
def agentlab_node(body: AgentLabNode):
    """A block's own lines of the generated file, and its mathematics."""
    try:
        return agentlab.node_view(body.graph, body.node, body.target)
    except ValueError as exc:
        raise HTTPException(400, detail={"message": str(exc)})


@app.post("/api/agentlab/run")
def agentlab_run(body: AgentLabRun):
    if not body.task.strip():
        raise HTTPException(400, detail={"message": "Give the agent a task to work on."})
    try:
        return agentlab.run(body.graph, body.task, body.mode, body.approvals,
                            memory_dir=auth.sub("agentlab"), keep=True, thread=body.thread, source="page")
    except ValueError as exc:
        raise HTTPException(400, detail={"message": str(exc)})


@app.get("/api/agentlab/where")
def agentlab_where():
    return agentlab.where()


# --------------------------------------------------------------------------
# settings: model providers, keys, local models, defaults
# --------------------------------------------------------------------------

def _settings_call(fn, *args):
    try:
        return fn(*args)
    except ValueError as exc:
        raise HTTPException(400, detail={"message": str(exc)})


@app.get("/api/settings/models")
def settings_models():
    return providers.view()


@app.put("/api/settings/models")
def settings_models_save(body: Dict[str, Any]):
    return _settings_call(providers.save, body)


@app.post("/api/settings/models/{pid}/test")
def settings_models_test(pid: str):
    return _settings_call(providers.list_models, pid)


@app.post("/api/settings/models/{pid}/try")
def settings_models_try(pid: str, body: Dict[str, Any]):
    return _settings_call(providers.try_model, pid, str(body.get("model") or ""))


@app.get("/api/settings/ollama")
def settings_ollama():
    return providers.ollama_status()


@app.post("/api/settings/ollama/start")
def settings_ollama_start():
    return _settings_call(providers.ollama_start)


@app.post("/api/settings/ollama/pull")
def settings_ollama_pull(body: Dict[str, Any]):
    return _settings_call(providers.ollama_pull, str(body.get("name") or ""))


@app.post("/api/settings/ollama/delete")
def settings_ollama_delete(body: Dict[str, Any]):
    return _settings_call(providers.ollama_delete, str(body.get("name") or ""))


class AgentLabConversation(BaseModel):
    agent: Dict[str, Any]
    mode: str = "rehearsal"


class AgentLabSay(BaseModel):
    text: str = ""
    mode: Optional[str] = None
    images: Optional[List[str]] = None


def _conv_action(fn, *args):
    try:
        return fn(*args)
    except KeyError:
        raise HTTPException(404, detail={"message": "No such conversation."})
    except ValueError as exc:
        raise HTTPException(400, detail={"message": str(exc)})


@app.get("/api/agentlab/conversations")
def agentlab_conversations():
    return {"conversations": agentlab.conversations(), "agents": agentlab.conversation_agents()}


@app.post("/api/agentlab/conversations")
def agentlab_conversation_new(body: AgentLabConversation):
    return _conv_action(agentlab.new_conversation, body.agent, body.mode)


@app.get("/api/agentlab/conversations/{conv_id}")
def agentlab_conversation(conv_id: str):
    return _conv_action(agentlab.conversation, conv_id)


@app.post("/api/agentlab/conversations/{conv_id}/say")
def agentlab_conversation_say(conv_id: str, body: AgentLabSay):
    return _conv_action(agentlab.say, conv_id, body.text, body.mode, auth.sub("agentlab"), body.images)


@app.post("/api/photos")
async def photos_upload(file: UploadFile = File(...)):
    """A photo to send with the next chat message (Saathi's + → Attach a photo)."""
    import photos
    try:
        return photos.save(await file.read(), file.content_type or "")
    except ValueError as exc:
        raise HTTPException(400, detail={"message": str(exc)})


@app.get("/api/photos/{pid}")
def photos_get(pid: str):
    import photos
    try:
        return FileResponse(photos.path_of(pid), media_type="image/jpeg")
    except KeyError:
        raise HTTPException(404, detail={"message": "That photo is gone."})


@app.post("/api/agentlab/conversations/{conv_id}/stop")
def agentlab_conversation_stop(conv_id: str):
    """Stop the last message's work, whatever stage it is at."""
    return _conv_action(agentlab.stop_turn, conv_id)


@app.delete("/api/agentlab/conversations/{conv_id}")
def agentlab_conversation_delete(conv_id: str):
    return _conv_action(agentlab.delete_conversation, conv_id)


class RosterImport(BaseModel):
    repo: Optional[str] = None
    folder: Optional[str] = None


def _roster_action(fn, *args):
    try:
        return fn(*args)
    except KeyError:
        raise HTTPException(404, detail={"message": "That specialist is not in the imported roster."})
    except ValueError as exc:
        raise HTTPException(400, detail={"message": str(exc)})
    except Exception as exc:  # noqa: BLE001 - an import can fail many ways; say which
        raise HTTPException(500, detail={"message": f"The import failed: {type(exc).__name__}: {exc}"})


@app.get("/api/agentlab/roster")
def agentlab_roster(q: str = "", division: str = ""):
    """The imported specialists, filtered by words and division."""
    return {**roster.summary(), "roles": roster.roles(q, division)}


@app.post("/api/agentlab/roster/import")
def agentlab_roster_import(body: RosterImport):
    """Import a roster of role files from a folder on this computer or a GitHub repository."""
    if body.folder:
        return _roster_action(roster.import_folder, body.folder)
    return _roster_action(roster.import_github, body.repo or roster.DEFAULT_REPO)


@app.delete("/api/agentlab/roster")
def agentlab_roster_remove():
    return roster.remove()


@app.get("/api/agentlab/roster/role")
def agentlab_roster_role(id: str):
    """One specialist: what it is told, and the standards its critic holds it to."""
    def view(role_id):
        r = roster.role(role_id)
        return {**{k: r[k] for k in ("id", "name", "division", "description", "emoji", "vibe")},
                "prompt": roster.role_prompt(r), "standards": roster.role_standards(r)}
    return _roster_action(view, id)


@app.get("/api/agentlab/designs")
def agentlab_designs():
    return {"designs": agentlab.listing()}


class AgentLabSave(BaseModel):
    graph: Dict[str, Any]
    force: bool = False


@app.post("/api/agentlab/designs")
def agentlab_save(body: AgentLabSave):
    """Save a design. If it has a release gate, its cases run first, and a regression refuses the save."""
    gate = agentlab.gate_for(body.graph.get("name") or "")
    outcome = None
    if gate and not body.force:
        outcome = agentlab.check_gate(body.graph, gate, memory_dir=auth.sub("agentlab"))
        if not outcome["passed"]:
            raise HTTPException(409, detail={"message": "This version fails its release gate.", "gate": outcome})
    return {**agentlab.save(body.graph), "gate": outcome}


class AgentLabMCP(BaseModel):
    transport: str
    target: str


@app.post("/api/agentlab/mcp/discover")
def agentlab_mcp_discover(body: AgentLabMCP):
    try:
        return {"tools": agentlab.mcp_discover(body.transport, body.target)}
    except ValueError as exc:
        raise HTTPException(400, detail={"message": str(exc)})


@app.post("/api/agentlab/studies/{study_id}/gate")
def agentlab_study_gate(study_id: str):
    try:
        return agentlab.set_gate(study_id)
    except KeyError:
        raise HTTPException(404, detail={"message": "No such study."})
    except ValueError as exc:
        raise HTTPException(400, detail={"message": str(exc)})


@app.get("/api/agentlab/designs/{name}")
def agentlab_load(name: str):
    try:
        return agentlab.load(name)
    except KeyError:
        raise HTTPException(404, detail={"message": f"No saved agent called {name}."})


class AgentLabFork(BaseModel):
    checkpoint: int
    edits: Dict[str, Any] = {}
    graph: Optional[Dict[str, Any]] = None      # the design on the canvas, to continue with instead


class AgentLabPrices(BaseModel):
    prices: Dict[str, Dict[str, float]]


class AgentLabAlerts(BaseModel):
    alerts: List[Dict[str, Any]]


@app.get("/api/agentlab/monitor")
def agentlab_monitor(days: int = 7, design: Optional[str] = None, mode: Optional[str] = None,
                     sources: str = "page,api,fork"):
    return agentlab.monitor(days, design or None, mode or None, [x for x in sources.split(",") if x])


@app.put("/api/agentlab/prices")
def agentlab_prices(body: AgentLabPrices):
    try:
        return {"prices": agentlab.set_prices(body.prices)}
    except ValueError as exc:
        raise HTTPException(400, detail={"message": str(exc)})


@app.put("/api/agentlab/alerts")
def agentlab_alerts(body: AgentLabAlerts):
    try:
        return {"alerts": agentlab.set_alerts(body.alerts)}
    except ValueError as exc:
        raise HTTPException(400, detail={"message": str(exc)})


class AgentLabLangSmith(BaseModel):
    enabled: bool = False
    endpoint: Optional[str] = None
    project: Optional[str] = None
    workspace: Optional[str] = None
    which: Optional[str] = None
    api_key: Optional[str] = None              # None keeps the saved key; "" forgets it


@app.get("/api/agentlab/langsmith")
def agentlab_langsmith():
    return {"settings": agentlab.langsmith_settings(), "log": agentlab.export_log(),
            "endpoints": agentlab.LANGSMITH_ENDPOINTS}


@app.put("/api/agentlab/langsmith")
def agentlab_langsmith_set(body: AgentLabLangSmith):
    try:
        return {"settings": agentlab.set_langsmith(body.dict())}
    except ValueError as exc:
        raise HTTPException(400, detail={"message": str(exc)})


@app.post("/api/agentlab/langsmith/send/{run_id}")
def agentlab_langsmith_send(run_id: str):
    """Send one saved run now and say how it went: the way to check the connection."""
    try:
        return agentlab.send_to_langsmith(agentlab._record(run_id))
    except KeyError:
        raise HTTPException(404, detail={"message": "No such run."})
    except ValueError as exc:
        raise HTTPException(400, detail={"message": str(exc)})


class AgentLabPromptSave(BaseModel):
    text: str
    note: str = ""


class AgentLabOnline(BaseModel):
    evaluators: List[str]


@app.get("/api/agentlab/evaluators")
def agentlab_evaluators():
    return {"evaluators": agentlab.evaluator_catalog(), "online": agentlab.online_evaluators()}


@app.put("/api/agentlab/evaluators/online")
def agentlab_online(body: AgentLabOnline):
    try:
        return {"online": agentlab.set_online_evaluators(body.evaluators)}
    except ValueError as exc:
        raise HTTPException(400, detail={"message": str(exc)})


@app.get("/api/agentlab/prompts")
def agentlab_prompts():
    return {"prompts": agentlab.prompt_names()}


@app.get("/api/agentlab/prompts/{name}")
def agentlab_prompt_versions(name: str):
    try:
        return {"name": name, "versions": agentlab.prompt_versions(name)}
    except KeyError:
        raise HTTPException(404, detail={"message": f"No prompt called {name}."})


@app.post("/api/agentlab/prompts/{name}")
def agentlab_prompt_save(name: str, body: AgentLabPromptSave):
    try:
        return agentlab.prompt_save(name, body.text, body.note)
    except ValueError as exc:
        raise HTTPException(400, detail={"message": str(exc)})


@app.get("/api/agentlab/prompts/{name}/diff")
def agentlab_prompt_diff(name: str, a: int, b: int):
    try:
        return {"lines": agentlab.prompt_diff(name, a, b)}
    except KeyError:
        raise HTTPException(404, detail={"message": "No such prompt or version."})


class AgentLabStart(BaseModel):
    graph: Dict[str, Any]
    task: str
    mode: str = "rehearsal"
    approvals: str = "ask"                 # ask: wait for a person; approve or deny: decide for them
    thread: Optional[str] = None


class AgentLabAnswer(BaseModel):
    approved: bool


@app.post("/api/agentlab/runs")
def agentlab_run_start(body: AgentLabStart):
    """Start a durable run in the background; follow it with /live."""
    try:
        return agentlab.start_run(body.graph, body.task, body.mode, body.approvals,
                                  memory_dir=auth.sub("agentlab"), thread=body.thread)
    except ValueError as exc:
        raise HTTPException(400, detail={"message": str(exc)})


@app.get("/api/agentlab/runs")
def agentlab_runs_unfinished():
    return {"runs": agentlab.unfinished_runs()}


@app.get("/api/agentlab/runs/{run_id}/live")
def agentlab_run_live(run_id: str, since: int = 0):
    try:
        return agentlab.run_view(run_id, since)
    except KeyError:
        raise HTTPException(404, detail={"message": "No such run."})


def _run_action(fn, *args):
    try:
        return fn(*args)
    except KeyError:
        raise HTTPException(404, detail={"message": "No such run."})
    except ValueError as exc:
        raise HTTPException(400, detail={"message": str(exc)})


@app.post("/api/agentlab/runs/{run_id}/answer")
def agentlab_run_answer(run_id: str, body: AgentLabAnswer):
    return _run_action(agentlab.answer_run, run_id, body.approved)


@app.post("/api/agentlab/runs/{run_id}/stop")
def agentlab_run_stop(run_id: str):
    return _run_action(agentlab.stop_run, run_id)


@app.post("/api/agentlab/runs/{run_id}/resume")
def agentlab_run_resume(run_id: str):
    return _run_action(agentlab.resume_run, run_id, auth.sub("agentlab"))


@app.get("/api/agentlab/runs/{run_id}")
def agentlab_run_read(run_id: str):
    try:
        return agentlab._record(run_id)
    except KeyError:
        raise HTTPException(404, detail={"message": "No such run; only the newest 200 are kept."})


@app.post("/api/agentlab/runs/{run_id}/fork")
def agentlab_fork(run_id: str, body: AgentLabFork):
    try:
        return agentlab.fork(run_id, body.checkpoint, body.edits, body.graph,
                             memory_dir=auth.sub("agentlab"))
    except KeyError:
        raise HTTPException(404, detail={"message": "No such run; only the newest 200 are kept."})
    except ValueError as exc:
        raise HTTPException(400, detail={"message": str(exc)})


class AgentLabStudyPlan(BaseModel):
    graph: Dict[str, Any]
    cases: str = ""
    repeats: int = 1
    prompts: Optional[Dict[str, Any]] = None     # {"node": system prompt id, "texts": [alternatives]}
    removals: bool = True
    pairwise: bool = False


class AgentLabStudy(BaseModel):
    graph: Dict[str, Any]
    cases: str
    mode: str = "rehearsal"
    repeats: int = 1
    approvals: str = "approve"
    prompts: Optional[Dict[str, Any]] = None
    removals: bool = True
    pairwise: bool = False


class BenchmarkStart(BaseModel):
    models: List[Dict[str, str]]
    k: int = 1
    ids: Optional[List[str]] = None
    mode: str = "live"
    suite: str = "system"


class BenchmarkBaseline(BaseModel):
    label: str


def _bench_action(fn, *args):
    try:
        return fn(*args)
    except KeyError:
        raise HTTPException(404, detail={"message": "No such benchmark."})
    except (ValueError, RuntimeError) as exc:
        raise HTTPException(400, detail={"message": str(exc)})


class ScheduleIn(BaseModel):
    name: str = ""
    agent: Dict[str, Any]
    task: str
    every: str = "day"
    at: str = "06:00"
    weekday: int = 0
    mode: str = "live"
    conv: Optional[str] = None


class ScheduleChange(BaseModel):
    name: Optional[str] = None
    task: Optional[str] = None
    every: Optional[str] = None
    at: Optional[str] = None
    weekday: Optional[int] = None
    mode: Optional[str] = None
    enabled: Optional[bool] = None


class InboxRead(BaseModel):
    ids: Optional[List[str]] = None


def _sched_action(fn, *args):
    try:
        return fn(*args)
    except KeyError:
        raise HTTPException(404, detail={"message": "No such schedule."})
    except ValueError as exc:
        raise HTTPException(400, detail={"message": str(exc)})


@app.on_event("startup")
def _start_scheduler():
    schedules.start()
    import telegram
    if telegram.config().get("token"):
        telegram.start()


class VaultIn(BaseModel):
    site: str
    username: str = ""
    password: str


@app.get("/api/vault")
def vault_list():
    """The sites you saved sign-ins for, with usernames. Never the passwords."""
    import vault
    return {"entries": vault.listing(), "keychain": vault._keychain()}


@app.post("/api/vault")
def vault_save(body: VaultIn):
    import vault
    try:
        return vault.save(body.site, body.username, body.password)
    except (ValueError, RuntimeError) as exc:
        raise HTTPException(400, detail={"message": str(exc)})


@app.delete("/api/vault/{site}")
def vault_remove(site: str):
    import vault
    try:
        vault.remove(site)
    except KeyError:
        raise HTTPException(404, detail={"message": "Nothing is saved for that site."})
    except ValueError as exc:
        raise HTTPException(400, detail={"message": str(exc)})
    return {"ok": True}


@app.get("/api/sites")
def sites_list():
    """The steps the agents saved for each website they did an errand on."""
    import sites
    return {"steps": sites.listing()}


@app.delete("/api/sites/{site}/{key}")
def sites_forget(site: str, key: str):
    import sites
    try:
        sites.forget(site, key)
    except (KeyError, ValueError):
        raise HTTPException(404, detail={"message": "Those steps are gone already."})
    return {"ok": True}


@app.post("/mcp/{secret}")
async def connector_mcp(secret: str, request: Request):
    """Claude's custom connector (MCP over HTTP). The gate has already checked the secret."""
    import connector
    import starlette.concurrency as SC
    c = connector.config()
    auth.set_current(c.get("account"))
    try:
        msg = await request.json()
    except Exception:  # noqa: BLE001
        return JSONResponse({"jsonrpc": "2.0", "id": None, "error": {"code": -32700, "message": "Parse error"}}, 400)
    if isinstance(msg, list):
        out = [r for r in [await SC.run_in_threadpool(connector.handle, m) for m in msg] if r]
        return JSONResponse(out) if out else Response(status_code=202)
    reply = await SC.run_in_threadpool(connector.handle, msg)
    return JSONResponse(reply) if reply else Response(status_code=202)


class ConnectorIn(BaseModel):
    enabled: Optional[bool] = None
    tools: Optional[List[str]] = None
    base: Optional[str] = None
    new_address: Optional[bool] = None


@app.get("/api/connector")
def connector_view():
    import connector
    return connector.view()


@app.post("/api/connector")
def connector_update(body: ConnectorIn):
    import connector
    try:
        return connector.update({k: v for k, v in body.model_dump().items() if v is not None}, auth.current())
    except ValueError as exc:
        raise HTTPException(400, detail={"message": str(exc)})


class TelegramIn(BaseModel):
    token: str


@app.get("/api/telegram")
def telegram_view():
    import telegram
    return telegram.view()


@app.post("/api/telegram")
def telegram_token(body: TelegramIn):
    """Your bot's token from @BotFather: the server checks it with Telegram, then waits for you to pair."""
    import telegram
    try:
        return telegram.set_token(body.token, auth.current())
    except (ValueError, telegram.TelegramError) as exc:
        raise HTTPException(400, detail={"message": str(exc)})


@app.post("/api/telegram/pair")
def telegram_pair():
    import telegram
    try:
        return telegram.new_pair_code(auth.current())
    except ValueError as exc:
        raise HTTPException(400, detail={"message": str(exc)})


@app.delete("/api/telegram")
def telegram_forget():
    import telegram
    return telegram.forget()


@app.get("/api/schedules")
def schedules_list():
    return {"schedules": schedules.listing(), "inbox": schedules.inbox(10)}


@app.post("/api/schedules")
def schedules_create(body: ScheduleIn):
    """Run an agent on a task every hour, day, weekday or week; it reports to the inbox."""
    return _sched_action(schedules.create, body.name, body.agent, body.task, body.every, body.at, body.weekday,
                         body.mode, body.conv)


@app.patch("/api/schedules/{sid}")
def schedules_update(sid: str, body: ScheduleChange):
    change = body.model_dump(exclude_none=True) if hasattr(body, "model_dump") else body.dict(exclude_none=True)
    return _sched_action(schedules.update, sid, change)


@app.delete("/api/schedules/{sid}")
def schedules_delete(sid: str):
    return schedules.delete(sid)


@app.post("/api/schedules/{sid}/run")
def schedules_run_now(sid: str):
    return _sched_action(schedules.run_now, sid)


@app.get("/api/inbox")
def inbox_list():
    return schedules.inbox()


@app.post("/api/inbox/read")
def inbox_read(body: InboxRead):
    return schedules.mark_read(body.ids)


class StationConfig(BaseModel):
    host: Optional[str] = None
    port: Optional[int] = None
    database: Optional[str] = None
    user: Optional[str] = None
    password: Optional[str] = None
    stale_hours: Optional[int] = None


class StationPreset(BaseModel):
    which: str
    at: str = "06:00"


def _doc_action(fn, *args):
    try:
        return fn(*args)
    except KeyError:
        raise HTTPException(404, detail={"message": "No such document."})
    except ValueError as exc:
        raise HTTPException(400, detail={"message": str(exc)})


@app.get("/api/documents")
def documents_list():
    """Invoices and BOLs you photographed, newest first, with how reading them went."""
    return {"documents": documents.listing(), "settings": documents.settings()}


@app.post("/api/documents")
async def documents_submit(file: UploadFile = File(...)):
    data = await file.read()
    return _doc_action(documents.submit, data, file.filename or "", file.content_type or "")


@app.get("/api/documents/settings")
def documents_settings():
    return documents.settings()


@app.post("/api/documents/settings")
def documents_settings_save(body: Dict[str, Any]):
    return _doc_action(documents.save_config, body)


@app.get("/api/documents/{doc_id}")
def documents_get(doc_id: str):
    return _doc_action(documents.load, doc_id)


@app.get("/api/documents/{doc_id}/image")
def documents_image(doc_id: str):
    path = _doc_action(documents.image_path, doc_id)
    return FileResponse(path, media_type="image/jpeg")


@app.post("/api/documents/{doc_id}/read")
def documents_reread(doc_id: str):
    return _doc_action(documents.reread, doc_id)


@app.delete("/api/documents/{doc_id}")
def documents_delete(doc_id: str):
    return _doc_action(documents.delete, doc_id)


@app.post("/api/documents/{doc_id}/ask")
def documents_ask(doc_id: str):
    """Hand the document to the Station analyst, as a new conversation."""
    d = _doc_action(documents.load, doc_id)
    if d["status"] != "done":
        raise HTTPException(400, detail={"message": "Wait until it has been read."})
    mode = "live" if agentlab.live_available() else "rehearsal"
    conv = agentlab.new_conversation({"kind": "starting", "key": "station"}, mode)
    x = d.get("extracted") or {}
    conv["title"] = f"Check {x.get('vendor') or 'a document'} {x.get('number') or x.get('bol_number') or ''}".strip()
    agentlab._conv_save(conv)
    return _conv_action(agentlab.say, conv["id"], documents.analyst_task(d), mode, auth.sub("agentlab"))


def _report(brief: bool):
    try:
        snap = report.snapshot()
    except (ValueError, RuntimeError) as exc:
        raise HTTPException(400, detail={"message": str(exc)})
    return snap, (report.latest_brief() if brief else None)


@app.get("/api/report/store")
def report_store():
    """The latest business day's figures, straight from the store's database."""
    return _report(False)[0]


@app.get("/api/report/store.html", response_class=HTMLResponse)
def report_store_html(brief: bool = True, theme: str = ""):
    """theme=light or dark fixes the colours, for an app with a look of its own; otherwise it follows the device."""
    snap, b = _report(brief)
    page = report.html(snap, b)
    if theme in ("light", "dark"):
        page = page.replace('<html lang="en">', f'<html lang="en" data-theme="{theme}">', 1)
    return HTMLResponse(page)


@app.get("/api/report/store.pdf")
def report_store_pdf(brief: bool = True):
    snap, b = _report(brief)
    return Response(report.pdf(snap, b), media_type="application/pdf",
                    headers={"Content-Disposition": f'attachment; filename="store-{snap["day"]}.pdf"'})


@app.get("/api/agentlab/conversations/{conv_id}/turns/{n}/pdf")
def conversation_turn_pdf(conv_id: str, n: int):
    """One answer, saved as a PDF."""
    conv = _conv_action(agentlab.conversation, conv_id)
    if not 0 <= n < len(conv["turns"]) or not conv["turns"][n].get("answer"):
        raise HTTPException(404, detail={"message": "That message has no answer to save."})
    t = conv["turns"][n]
    when = time.strftime("%b %d, %Y %I:%M %p", time.localtime(t.get("at") or time.time()))
    data = report.answer_pdf(conv.get("title") or conv["agent"]["name"], t["task"], t["answer"],
                             f"{conv['agent']['name']} · {when}")
    try:
        files.record("answer", AL_title(t["task"]), url=f"/api/agentlab/conversations/{conv_id}/turns/{n}/pdf",
                     conv=conv_id, detail=conv.get("title") or "", key=f"answer-{conv_id}-{n}")
    except Exception:  # noqa: BLE001
        pass
    return Response(data, media_type="application/pdf",
                    headers={"Content-Disposition": f'attachment; filename="answer-{conv_id}-{n + 1}.pdf"'})


def AL_title(text: str) -> str:
    text = re.sub(r"\s+", " ", text or "").strip()
    return "Answer: " + (text[:70] + ("…" if len(text) > 70 else ""))


# ---- ideas, goals, feed, files (what the Saathi app's tabs show) ----

class GoalIn(BaseModel):
    title: Optional[str] = None
    detail: Optional[str] = None
    status: Optional[str] = None
    note: Optional[str] = None


class GoalFollow(BaseModel):
    at: str = "08:00"


class FeedTopics(BaseModel):
    topics: List[str]


def _goal_action(fn, *args):
    try:
        return fn(*args)
    except KeyError:
        raise HTTPException(404, detail={"message": "That goal is not on your list."})
    except ValueError as exc:
        raise HTTPException(400, detail={"message": str(exc)})


def _mode():
    return "live" if agentlab.live_available() else "rehearsal"


@app.get("/api/ideas")
def ideas_list(fresh: bool = False):
    """Things Saathi could do for you now, from rules over your own data."""
    return {"ideas": ideas.listing(fresh)}


@app.post("/api/ideas/{idea_id}/dismiss")
def ideas_dismiss(idea_id: str):
    return ideas.dismiss(idea_id)


@app.get("/api/goals")
def goals_list():
    return {"goals": goals.listing(), "statuses": list(goals.STATUSES)}


@app.post("/api/goals")
def goals_add(body: GoalIn):
    ideas.forget_cache()
    return _goal_action(goals.add, body.title or "", body.detail or "")


@app.patch("/api/goals/{gid}")
def goals_update(gid: str, body: GoalIn):
    return _goal_action(goals.update, gid, body.model_dump(exclude_none=True) if hasattr(body, "model_dump") else body.dict(exclude_none=True))


@app.delete("/api/goals/{gid}")
def goals_remove(gid: str):
    ideas.forget_cache()
    return _goal_action(goals.remove, gid)


@app.post("/api/goals/{gid}/check")
def goals_check(gid: str):
    """Have Muse look at where the goal stands now, in the goal's own conversation."""
    return _goal_action(goals.check, gid, _mode())


@app.post("/api/goals/{gid}/follow")
def goals_follow(gid: str, body: GoalFollow):
    """Check on the goal every day at a time you choose."""
    return _goal_action(goals.follow, gid, body.at, _mode())


@app.get("/api/feed")
def feed_view():
    f = feed.view()
    if not f["items"] and not f["building"] and not f.get("built"):
        f = feed.build_soon()                         # the first look builds it
    return f


@app.post("/api/feed/refresh")
def feed_refresh():
    return feed.build_soon()


@app.put("/api/feed/topics")
def feed_topics(body: FeedTopics):
    try:
        return feed.set_topics(body.topics)
    except ValueError as exc:
        raise HTTPException(400, detail={"message": str(exc)})


@app.post("/api/feed/daily")
def feed_daily(body: GoalFollow):
    """Build the feed every morning, as a check on the schedule."""
    for x in schedules.listing():
        if x["agent"] == {"kind": "check", "key": "feed"}:
            return x
    return _sched_action(schedules.create, "Morning feed", {"kind": "check", "key": "feed"},
                         "Search the web for the topics you follow.", "day", body.at or "05:30")


class RadarSettings(BaseModel):
    fields: Optional[List[str]] = None
    auto: Optional[int] = None


class LawsRun(BaseModel):
    sizes: Optional[List[int]] = None
    seeds: Optional[int] = None
    steps: Optional[int] = None


@app.get("/api/laws")
def laws_view():
    """The law-built layers' data-efficiency arms, each with its last run on this machine."""
    import laws
    return laws.overview()


@app.get("/api/laws/verdicts")
def laws_verdicts():
    """Each law layer's standing in the law table, for the canvas and the design agents."""
    import laws
    return {"blocks": laws.block_verdicts(), "boxes": laws.BOX_LINES}


@app.get("/api/laws/map")
def laws_map():
    """Every law in one table, this app's and Isomorph's: does training find it, does building it in help."""
    import isomorph_link
    import laws

    try:
        iso, err = isomorph_link.get_json("/api/laws/map"), None
    except ConnectionError as exc:
        iso, err = None, str(exc)
    return laws.lawmap(iso, err)


@app.post("/api/laws/{arm}/run")
def laws_run(arm: str, body: LawsRun):
    import laws
    try:
        return laws.start(arm, body.sizes, body.seeds, body.steps)
    except KeyError:
        raise HTTPException(404, detail={"message": f"There is no arm called {arm}."})
    except ValueError as exc:
        raise HTTPException(400, detail={"message": str(exc)})


@app.post("/api/laws/{arm}/stop")
def laws_stop(arm: str):
    import laws
    return laws.stop(arm)


class SuperAgentStart(BaseModel):
    goal: Optional[str] = ""
    budget: Optional[str] = "standard"
    pick: Optional[bool] = False


@app.get("/api/superagent")
def superagent_overview():
    """What the super agent can build for, the rules it holds, and its runs."""
    import superagent
    return superagent.overview()


@app.post("/api/superagent")
def superagent_start(body: SuperAgentStart):
    """Give it a goal (or let it pick one from Radar) and it runs from reading to a measured model."""
    import superagent
    try:
        return superagent.start(body.goal or "", body.budget or "standard", bool(body.pick))
    except ValueError as exc:
        raise HTTPException(400, detail={"message": str(exc)})


@app.get("/api/superagent/{run_id}")
def superagent_read(run_id: str):
    import superagent
    try:
        return superagent.read(run_id)
    except KeyError:
        raise HTTPException(404, detail={"message": "No such run."})


@app.post("/api/superagent/{run_id}/stop")
def superagent_stop(run_id: str):
    import superagent
    try:
        return superagent.stop(run_id)
    except KeyError:
        raise HTTPException(404, detail={"message": "No such run."})


@app.post("/api/superagent/{run_id}/explain")
def superagent_explain(run_id: str):
    """Explain a finished run again: what each finding means and how far it reaches."""
    import superagent
    try:
        return superagent.reexplain(run_id)
    except KeyError:
        raise HTTPException(404, detail={"message": "No such run."})
    except ValueError as exc:
        raise HTTPException(400, detail={"message": str(exc)})


@app.get("/api/superagent/{run_id}/canvas")
def superagent_canvas(run_id: str, task: str = ""):
    """The winning network as a design the canvas can open."""
    import superagent
    try:
        return superagent.to_canvas(run_id, task)
    except KeyError:
        raise HTTPException(404, detail={"message": "No such run."})
    except ValueError as exc:
        raise HTTPException(400, detail={"message": str(exc)})


@app.get("/api/superagent/{run_id}/model.py")
def superagent_file(run_id: str, task: str = ""):
    import superagent
    try:
        text = superagent.model_file(run_id, task)
    except KeyError:
        raise HTTPException(404, detail={"message": "No such run."})
    except ValueError as exc:
        raise HTTPException(400, detail={"message": str(exc)})
    return Response(text, media_type="text/x-python",
                    headers={"Content-Disposition": f'attachment; filename="rulenet-{task or "model"}.py"'})


@app.get("/api/radar")
def radar_view():
    r = radar.view()
    if not r["items"] and not r["building"] and not r.get("built"):
        r = radar.build_soon()                        # the first look builds it
    return r


@app.post("/api/radar/refresh")
def radar_refresh():
    return radar.build_soon()


@app.put("/api/radar/settings")
def radar_settings(body: RadarSettings):
    try:
        return radar.settings(body.fields, body.auto)
    except ValueError as exc:
        raise HTTPException(400, detail={"message": str(exc)})


@app.post("/api/radar/{item_id}/formulate")
def radar_formulate(item_id: str):
    """Hand a finding to Muse, which plans the work across your agents, in a conversation of its own."""
    try:
        return radar.formulate(item_id, _mode())
    except KeyError:
        raise HTTPException(404, detail={"message": "That finding is no longer on the radar."})
    except ValueError as exc:
        raise HTTPException(400, detail={"message": str(exc)})


@app.post("/api/radar/{item_id}/asked")
def radar_asked(item_id: str):
    try:
        return radar.mark(item_id)
    except KeyError:
        raise HTTPException(404, detail={"message": "That finding is no longer on the radar."})


@app.post("/api/radar/daily")
def radar_daily(body: GoalFollow):
    """Read the radar every morning, formulate the top picks, and write to the inbox."""
    for x in schedules.listing():
        if x["agent"] == {"kind": "check", "key": "radar"}:
            return x
    return _sched_action(schedules.create, "Morning radar", {"kind": "check", "key": "radar"},
                         "Read what is new in AI, maths, science, biology and neuroscience, and formulate the top picks.",
                         "day", body.at or "05:00")


@app.get("/api/files")
def files_list():
    return {"files": files.listing()}


@app.get("/api/files/{fid}")
def files_get(fid: str):
    try:
        path = files.path_of(fid)
    except KeyError:
        raise HTTPException(404, detail={"message": "That file is gone."})
    return FileResponse(path, media_type="application/pdf" if path.suffix == ".pdf" else None, filename=path.name)


@app.delete("/api/files/{fid}")
def files_remove(fid: str):
    try:
        return files.remove(fid)
    except KeyError:
        raise HTTPException(404, detail={"message": "That file is gone."})


class MailConfig(BaseModel):
    address: Optional[str] = None
    password: Optional[str] = None
    host: Optional[str] = None
    port: Optional[int] = None
    forget: Optional[bool] = None


@app.get("/api/mail")
def mail_view():
    return mail.view()


@app.post("/api/mail")
def mail_save(body: MailConfig):
    try:
        return mail.save(body.model_dump())
    except ValueError as exc:
        raise HTTPException(400, detail={"message": str(exc)})


@app.post("/api/mail/test")
def mail_test():
    return mail.test()


class TravelConfig(BaseModel):
    serpapi_key: Optional[str] = None
    home: Optional[str] = None
    currency: Optional[str] = None
    forget: Optional[bool] = None
    duffel_token: Optional[str] = None
    forget_duffel: Optional[bool] = None
    traveler: Optional[Dict[str, Any]] = None


class MedicalConfig(BaseModel):
    audience: Optional[str] = None


class MedicalDoc(BaseModel):
    title: str = ""
    text: str
    source: str = ""
    year: str = ""
    kind: str = ""
    url: str = ""


def _medical_action(fn, *args):
    import medical
    try:
        return fn(*args)
    except KeyError:
        raise HTTPException(404, detail={"message": "That document is not in the library."})
    except (ValueError, medical.MedicalError) as exc:
        raise HTTPException(400, detail={"message": str(exc)})


@app.get("/api/medical")
def medical_view():
    import medical
    return medical.view()


@app.post("/api/medical")
def medical_save(body: MedicalConfig):
    import medical
    return _medical_action(medical.save, body.model_dump())


@app.post("/api/medical/library")
def medical_add(body: MedicalDoc):
    """Add a guideline, protocol or paper to your medical library, from its text."""
    import medical
    return _medical_action(medical.add_document, body.title, body.text, body.source, body.year, body.kind, body.url)


@app.post("/api/medical/library/upload")
async def medical_upload(file: UploadFile = File(...), title: str = Form(""), source: str = Form(""), year: str = Form("")):
    """Add a PDF, text, Markdown or HTML document to your medical library."""
    import medical
    data = await file.read()
    if len(data) > 40 * 1024 * 1024:
        raise HTTPException(400, detail={"message": "That file is over 40 MB."})
    text = _medical_action(medical.text_of, data, file.filename or "")
    name = title or re.sub(r"[_-]+", " ", Path(file.filename or "Document").stem)
    return _medical_action(medical.add_document, name, text, source, year, "document", "")


@app.delete("/api/medical/library/{doc_id}")
def medical_remove(doc_id: str):
    import medical
    return _medical_action(medical.remove_document, doc_id)


@app.get("/api/travel")
def travel_view():
    return travel.view()


@app.post("/api/travel")
def travel_save(body: TravelConfig):
    try:
        return travel.save(body.model_dump())
    except ValueError as exc:
        raise HTTPException(400, detail={"message": str(exc)})


@app.post("/api/travel/test")
def travel_test():
    return travel.test()


@app.post("/api/travel/test-booking")
def travel_test_booking():
    """Check the Duffel token (it reads one airline; nothing is searched or bought)."""
    return travel.test_duffel()


@app.get("/api/video/{vid}", response_class=HTMLResponse)
def video_page(vid: str):
    """A watched video: what is on screen and everything said, with times (Files → Video)."""
    import video
    try:
        return HTMLResponse(video.render(video.load(vid)))
    except KeyError:
        raise HTTPException(404, detail={"message": "That video is not saved."})


@app.get("/api/video-status")
def video_status():
    import video
    return video.status()


class ShoppingIn(BaseModel):
    prefs: Dict[str, Any] = {}


@app.get("/api/shopping")
def shopping_view():
    """Your shopping preferences and price watches (Settings → Shopping)."""
    import shop
    return {"configured": shop.configured(), "fields": shop.PREFS, "prefs": shop.prefs(), "watches": shop.watches()}


@app.post("/api/shopping")
def shopping_save(body: ShoppingIn):
    import shop
    try:
        return {"prefs": shop.set_prefs(body.prefs)}
    except ValueError as exc:
        raise HTTPException(400, detail={"message": str(exc)})


@app.get("/api/shopping/cart")
def shopping_cart():
    """The cart by store, and what was ordered from it (Saathi → Hub → Cart)."""
    import shop
    items = shop.cart()
    return {"stores": shop.groups(items), "ordered": [c for c in items if c["status"] == "ordered"][::-1][:20]}


class CartChange(BaseModel):
    qty: Optional[int] = None
    options: Optional[str] = None


@app.patch("/api/shopping/cart/{cid}")
def shopping_cart_change(cid: str, body: CartChange):
    import shop
    try:
        return shop.cart_update(cid, body.model_dump())
    except KeyError:
        raise HTTPException(404, detail={"message": "That is not in the cart any more."})
    except ValueError as exc:
        raise HTTPException(400, detail={"message": str(exc)})


@app.delete("/api/shopping/cart/{cid}")
def shopping_cart_remove(cid: str):
    import shop
    try:
        shop.cart_remove(cid)
    except KeyError:
        raise HTTPException(404, detail={"message": "That is not in the cart any more."})
    return {"ok": True}


@app.delete("/api/shopping/watches/{wid}")
def shopping_unwatch(wid: str):
    import shop
    try:
        shop.remove_watch(wid)
    except KeyError:
        raise HTTPException(404, detail={"message": "There is no such price watch."})
    return {"ok": True}


class TripIn(BaseModel):
    title: Optional[str] = None
    destination: Optional[str] = None
    start: Optional[str] = None
    end: Optional[str] = None


class TripItemIn(BaseModel):
    kind: Optional[str] = None
    title: Optional[str] = None
    start: Optional[str] = None
    end: Optional[str] = None
    place: Optional[str] = None
    address: Optional[str] = None
    to_place: Optional[str] = None
    confirmation: Optional[str] = None
    details: Optional[str] = None


class DirectionsIn(BaseModel):
    start: str
    end: str
    mode: str = "transit"
    depart: str = ""


def _dump(body) -> Dict[str, Any]:
    return body.model_dump(exclude_none=True) if hasattr(body, "model_dump") else body.dict(exclude_none=True)


def _trip(fn, *args):
    try:
        return fn(*args)
    except KeyError:
        raise HTTPException(404, detail={"message": "That trip or item is not there."})
    except ValueError as exc:
        raise HTTPException(400, detail={"message": str(exc)})


@app.get("/api/explain/{eid}")
def explain_page(eid: str):
    """An explainer page (equations, plots with sliders, node graphs), drawn from its checked spec."""
    try:
        page = explain.load(eid)
    except KeyError:
        raise HTTPException(404, detail={"message": "That explainer is gone."})
    return HTMLResponse(explain.render(page), headers={"cache-control": "no-store"})


@app.get("/api/trips")
def trips_list():
    return {"trips": trips.listing()}


@app.post("/api/trips")
def trips_create(body: TripIn):
    return _trip(trips.create, body.title or "", body.destination or "", body.start or "", body.end or "")


@app.get("/api/trips/{tid}")
def trips_get(tid: str):
    """A trip day by day, each item with its map position and Apple Maps / Google Maps links."""
    return _trip(trips.get, tid)


@app.patch("/api/trips/{tid}")
def trips_update(tid: str, body: TripIn):
    return _trip(trips.update, tid, _dump(body))


@app.delete("/api/trips/{tid}")
def trips_remove(tid: str):
    return _trip(trips.remove, tid)


@app.post("/api/trips/{tid}/items")
def trips_add_item(tid: str, body: TripItemIn):
    return _trip(trips.add_item, tid, _dump(body))


@app.patch("/api/trips/{tid}/items/{iid}")
def trips_update_item(tid: str, iid: str, body: TripItemIn):
    return _trip(trips.update_item, tid, iid, _dump(body))


@app.delete("/api/trips/{tid}/items/{iid}")
def trips_remove_item(tid: str, iid: str):
    return _trip(trips.remove_item, tid, iid)


@app.post("/api/trips/directions")
def trips_directions(body: DirectionsIn):
    """Live Google Maps directions (transit lines, stops and times), through SerpApi."""
    return _trip(trips.directions, body.start, body.end, body.mode, body.depart)


class BrowserAct(BaseModel):
    op: str
    url: Optional[str] = None
    id: Optional[str] = None
    text: Optional[str] = None
    submit: Optional[bool] = None
    key: Optional[str] = None
    direction: Optional[str] = None
    x: Optional[float] = None
    y: Optional[float] = None


def _browser(fn, *args, **kw):
    try:
        return fn(*args, **kw)
    except ValueError as exc:
        raise HTTPException(400, detail={"message": str(exc)})
    except browser.BrowserError as exc:
        raise HTTPException(503, detail={"message": str(exc)})


@app.get("/api/browser")
def browser_status():
    """Saathi's browser on this Mac: installed, running, and the page it is on."""
    return browser.status()


@app.get("/api/browser/screen")
def browser_screen():
    return Response(_browser(browser.screen), media_type="image/jpeg", headers={"cache-control": "no-store"})


@app.post("/api/browser/act")
def browser_act(body: BrowserAct):
    """You, from the phone: open a page, tap, type (passwords too: only you may), press a key, scroll, go back."""
    if body.op not in ("open", "click", "type", "press", "scroll", "back", "look"):
        raise HTTPException(400, detail={"message": "Unknown action."})
    args = {k: v for k, v in body.model_dump().items() if v is not None and k != "op"} if hasattr(body, "model_dump") \
        else {k: v for k, v in body.dict().items() if v is not None and k != "op"}
    if body.op == "type":
        args["from_person"] = True
    return _browser(browser.call, body.op, **args)


class ProfileFact(BaseModel):
    text: str
    conv: Optional[str] = None
    at: Optional[float] = None


def _profile_action(fn, *args):
    try:
        return fn(*args)
    except KeyError:
        raise HTTPException(404, detail={"message": "That fact is not in the profile."})
    except ValueError as exc:
        raise HTTPException(400, detail={"message": str(exc)})


@app.get("/api/profile")
def profile_list():
    """What Muse knows about you: every request starts with these lines, each with where it came from."""
    return {"facts": muse_profile.listing(), "max": muse_profile.MAX_FACTS, "settings": muse_profile.settings(),
            "style": muse_profile.style()}


@app.post("/api/profile")
def profile_add(body: ProfileFact):
    if body.conv:                       # a Keep chip under a message: the fact links to that message
        return _profile_action(muse_profile.add_from, body.text, "you",
                               muse_profile.source_of(body.conv, body.at))
    return _profile_action(muse_profile.add, body.text, "you")


class ProfileSettingsIn(BaseModel):
    learn: Optional[bool] = None


@app.post("/api/profile/settings")
def profile_settings(body: ProfileSettingsIn):
    return muse_profile.save_settings({k: v for k, v in body.model_dump().items() if v is not None})


@app.post("/api/profile/style")
def profile_style_learn():
    """Learn how you write from your recent sent emails (names and numbers are taken out first)."""
    try:
        return muse_profile.learn_style()
    except Exception as exc:  # noqa: BLE001 - mail not connected, too few emails, no model
        raise HTTPException(400, detail={"message": str(exc)})


@app.delete("/api/profile/style")
def profile_style_clear():
    muse_profile.clear_style()
    return {"ok": True}


@app.put("/api/profile/{fact_id}")
def profile_update(fact_id: str, body: ProfileFact):
    return _profile_action(muse_profile.update, fact_id, body.text)


@app.delete("/api/profile/{fact_id}")
def profile_remove(fact_id: str):
    return _profile_action(muse_profile.remove, fact_id)


class PushIn(BaseModel):
    server: Optional[str] = None
    topic: Optional[str] = None
    kinds: Optional[List[str]] = None
    details: Optional[bool] = None
    public_url: Optional[str] = None
    token: Optional[str] = None
    clear_token: Optional[bool] = None


@app.get("/api/push")
def push_view():
    return {**push.view(), "subscribe": push.subscribe_url(), "suggested_topic": push.new_topic()}


@app.post("/api/push")
def push_save(body: PushIn):
    try:
        return {**push.save(body.model_dump()), "subscribe": push.subscribe_url()}
    except ValueError as exc:
        raise HTTPException(400, detail={"message": str(exc)})


@app.post("/api/push/test")
def push_test():
    try:
        return push.test()
    except ValueError as exc:
        raise HTTPException(400, detail={"message": str(exc)})


@app.get("/api/station")
def station_view():
    """How the agents reach your store's database (the password only as whether one is saved)."""
    return {**station.view(), "watch": [s for s in schedules.listing() if s["agent"]["kind"] == "check"]}


@app.post("/api/station")
def station_save(body: StationConfig):
    try:
        return station.save(body.model_dump(exclude_none=True) if hasattr(body, "model_dump") else body.dict(exclude_none=True))
    except ValueError as exc:
        raise HTTPException(400, detail={"message": str(exc)})


@app.post("/api/station/test")
def station_test():
    return station.test()


@app.post("/api/station/preset")
def station_preset(body: StationPreset):
    """Add one of the ready-made station schedules: the ingest watchdog, or the morning brief."""
    if body.which == "watchdog":
        made = _sched_action(schedules.create, "Ingest watchdog", {"kind": "check", "key": "ingest_watchdog"},
                             "Check that every site's POS data is still arriving.", "hour", "00:05")
        return _sched_action(schedules.run_now, made["id"])      # a first look now, so its state starts from today
    if body.which == "brief":
        return _sched_action(schedules.create, "Morning brief", {"kind": "starting", "key": "station"}, BRIEF_TASK,
                             "day", body.at or "06:00", 0, "live" if agentlab.live_available() else "rehearsal")
    raise HTTPException(400, detail={"message": "Choose watchdog or brief."})


BRIEF_TASK = station.BRIEF_TASK


class RouteCheck(BaseModel):
    mode: str = "live"


@app.post("/api/muse/route-check")
def muse_route_check(body: RouteCheck):
    """Send the routing requests through Muse's decoder alone: does this model reach the right agent?"""
    if body.mode == "live" and not agentlab.live_available():
        raise HTTPException(400, detail={"message": "Live needs a model: choose one in Settings."})
    return muse.start_route_check(body.mode)


@app.get("/api/muse/route-check/{check_id}")
def muse_route_check_view(check_id: str):
    try:
        return muse.route_check_view(check_id)
    except KeyError:
        raise HTTPException(404, detail={"message": "No such routing check."})


@app.post("/api/muse/decode")
def muse_decode(body: AgentLabSay):
    """Muse's plan for one request, without running it."""
    try:
        return muse.decode(body.text, body.mode or "live")
    except ValueError as exc:
        raise HTTPException(400, detail={"message": str(exc)})


@app.get("/api/benchmark")
def benchmark_overview():
    """The tasks, earlier runs, the baseline, and the models that are ready to run."""
    try:
        providers.ollama_status()          # a model pulled since Settings was last opened shows up at once
    except Exception:  # noqa: BLE001 - Ollama not running: its models are simply not offered
        pass
    view = providers.view()
    ready = [{"provider": p["id"], "name": p["name"], "models": (p.get("models") or []) + [
                 m for m in (p.get("suggested") or []) if m not in (p.get("models") or [])]}
             for p in view["providers"] if p.get("ready")]
    sv = station.view()
    return {"suite": [{k: t[k] for k in ("id", "agent", "skill", "task", "checks")} for t in benchmark.SUITE],
            "station": {"suite": benchmark.STATION_SUITE, "configured": sv["configured"] and sv["has_password"]},
            "errands": [{"id": t["id"], "agent": "errands", "skill": t["skill"], "task": t["task"],
                         "checks": t["checks"]} for t in benchmark.ERRAND_SUITE],
            "runs": benchmark.listing(), "baseline": benchmark.baseline(),
            "baselines": {s: benchmark.baseline(s) for s in benchmark.SUITES}, "ready": ready,
            "default": {"provider": view["defaults"]["provider"], "model": view["defaults"]["model"]}}


@app.post("/api/benchmark")
def benchmark_start(body: BenchmarkStart):
    return _bench_action(benchmark.start, body.models, body.k, body.ids, body.mode, True, body.suite)


@app.get("/api/benchmark/station/preview")
def benchmark_station_preview():
    """The station questions as they would be asked now, with the answers worked out from the database."""
    built = _bench_action(benchmark.station_cases)
    return {**built, "tasks": [{k: t[k] for k in ("id", "skill", "task", "checks", "expected")} for t in built["tasks"]]}


@app.get("/api/benchmark/{bench_id}")
def benchmark_get(bench_id: str):
    return _bench_action(benchmark.load, bench_id)


@app.post("/api/benchmark/{bench_id}/stop")
def benchmark_stop(bench_id: str):
    return _bench_action(benchmark.stop, bench_id)


@app.post("/api/benchmark/{bench_id}/baseline")
def benchmark_set_baseline(bench_id: str, body: BenchmarkBaseline):
    return _bench_action(benchmark.set_baseline, bench_id, body.label)


@app.delete("/api/benchmark/baseline")
def benchmark_clear_baseline(suite: str = "system"):
    return _bench_action(benchmark.clear_baseline, suite)


class AgentLabEvolve(BaseModel):
    graph: Dict[str, Any]
    cases: str = ""
    heldout: str = ""
    mode: str = "rehearsal"
    approvals: str = "approve"
    cfg: Optional[Dict[str, Any]] = None


@app.get("/api/agentlab/evolve")
def agentlab_evolve_list():
    """Earlier evolutions, and the method's default settings."""
    return {"evolutions": evolve.listing(), "defaults": evolve.DEFAULTS, "limits": evolve.LIMITS,
            "components": evolve.K}


@app.post("/api/agentlab/evolve/plan")
def agentlab_evolve_plan(body: AgentLabEvolve):
    return evolve.plan(body.graph, body.cases, body.heldout, body.cfg)


@app.post("/api/agentlab/evolve")
def agentlab_evolve_start(body: AgentLabEvolve):
    """Evolve the design: propose edits, screen them, run them on the cases, keep what earns its place."""
    try:
        return evolve.start(body.graph, body.cases, body.heldout, body.mode, body.approvals, body.cfg)
    except ValueError as exc:
        raise HTTPException(400, detail={"message": str(exc)})


@app.get("/api/agentlab/evolve/{evo_id}")
def agentlab_evolve_get(evo_id: str):
    try:
        return evolve.load(evo_id)
    except KeyError:
        raise HTTPException(404, detail={"message": "No such evolution."})


@app.post("/api/agentlab/evolve/{evo_id}/stop")
def agentlab_evolve_stop(evo_id: str):
    try:
        return evolve.stop(evo_id)
    except ValueError as exc:
        raise HTTPException(400, detail={"message": str(exc)})


class AgentLabDataset(BaseModel):
    name: str
    text: str


class AgentLabCaseFromRun(BaseModel):
    run_id: str
    verdict: str                 # "good" or "bad"
    note: str = ""


@app.get("/api/agentlab/datasets")
def agentlab_datasets():
    return {"datasets": agentlab.datasets_list()}


@app.get("/api/agentlab/datasets/{name}")
def agentlab_dataset_read(name: str):
    try:
        return {"name": name, "text": agentlab.dataset_read(name)}
    except KeyError:
        raise HTTPException(404, detail={"message": f"No dataset called {name}."})


@app.post("/api/agentlab/datasets")
def agentlab_dataset_save(body: AgentLabDataset):
    try:
        return agentlab.dataset_save(body.name, body.text)
    except ValueError as exc:
        raise HTTPException(400, detail={"message": str(exc)})


@app.post("/api/agentlab/datasets/{name}/cases")
def agentlab_dataset_add(name: str, body: AgentLabCaseFromRun):
    try:
        return agentlab.dataset_add_run(name, body.run_id, body.verdict, body.note)
    except KeyError:
        raise HTTPException(404, detail={"message": "No such run; only the newest 200 are kept."})
    except ValueError as exc:
        raise HTTPException(400, detail={"message": str(exc)})


@app.get("/api/agentlab/studies")
def agentlab_studies():
    return {"studies": agentlab.study_listing(), "default_cases": agentlab.DEFAULT_CASES}


@app.post("/api/agentlab/studies/plan")
def agentlab_study_plan(body: AgentLabStudyPlan):
    return agentlab.plan(body.graph, body.cases, body.repeats, body.prompts, body.removals, body.pairwise)


@app.post("/api/agentlab/studies")
def agentlab_study_start(body: AgentLabStudy):
    try:
        study = agentlab.start_study(body.graph, body.cases, body.mode, body.repeats, body.approvals,
                                     prompts=body.prompts, removals=body.removals, pairwise=body.pairwise)
    except ValueError as exc:
        raise HTTPException(400, detail={"message": str(exc)})
    return agentlab.study_snapshot(study.id)


@app.get("/api/agentlab/studies/{study_id}")
def agentlab_study_read(study_id: str):
    try:
        return agentlab.study_snapshot(study_id)
    except KeyError:
        raise HTTPException(404, detail={"message": "No such study."})


@app.post("/api/agentlab/studies/{study_id}/stop")
def agentlab_study_stop(study_id: str):
    study = agents.AGENTS.get(study_id)
    if not study or study.kind != "organs":
        raise HTTPException(404, detail={"message": "No such study is running."})
    study.stop.set()
    return {"ok": True}


class AssistantPayload(BaseModel):
    graph: Dict[str, Any]
    message: str = ""


@app.post("/api/assistant")
def ask_assistant(body: AssistantPayload):
    try:
        return assistant.handle(json.loads(json.dumps(body.graph)), body.message)
    except Exception as exc:  # noqa: BLE001 - never let a phrasing crash the panel
        return {"reply": f"That went wrong on my side: {type(exc).__name__}: {exc}"}


class AdvicePayload(BaseModel):
    graph: Dict[str, Any]
    selected: str = ""


@app.post("/api/assistant/advise")
def assistant_advise(body: AdvicePayload):
    """What is worth trying here, and what the selected layer is doing.

    Grounded in the graph: nothing is suggested that this design does not
    actually invite. Whether a change helps is what a study measures; this only
    says what is worth measuring.
    """
    try:
        g = G.parse(json.loads(json.dumps(body.graph)))
        report = G.analyze(g)
        return advisor.advise(g, report, body.selected or None)
    except Exception as exc:  # noqa: BLE001
        return {"ideas": [], "layer": None,
                "error": f"{type(exc).__name__}: {exc}"}


@app.get("/api/assistant/review")
def assistant_review(name: str = ""):
    return {"suggestions": assistant.SUGGESTIONS, "help": assistant.HELP,
            "model": bool(os.environ.get("ASSISTANT_API_KEY")) or bool(assistant._settings_model())}


class TestLayerPayload(BaseModel):
    graph: Dict[str, Any]
    node: str


class MathPayload(BaseModel):
    graph: Dict[str, Any]
    node: str


@app.post("/api/math")
def layer_math(body: MathPayload):
    """The mathematics of one layer, with its own numbers in it."""
    g, report = _analyze(body.graph)
    nodes = g.by_id()
    node = nodes.get(body.node)
    if node is None:
        raise HTTPException(404, detail={"message": "No such layer."})

    inc = G.incoming_map(g)
    in_shapes = [report["nodes"].get(e.source, {}).get("out_shape")
                 for e in inc[node.id]]
    out_shape = report["nodes"].get(node.id, {}).get("out_shape")
    problem = report["nodes"].get(node.id, {}).get("error")
    if problem:
        # The canvas has rejected this node, so there are no true numbers to
        # put in its mathematics. Explaining it anyway produced a confident
        # 9,432-parameter count for an ODEBlock the canvas counted as zero.
        return {"label": node.label or node.type, "missing":
                f"This layer does not resolve yet, so there are no numbers to "
                f"show: {problem}"}
    entry = mathbook.explain(node.type, G.resolved_params(node),
                             in_shapes, out_shape)
    entry["type"] = node.type
    entry["label"] = node.label or node.type
    entry["in_shapes"] = in_shapes
    entry["out_shape"] = out_shape
    entry["learnables"] = report["nodes"].get(node.id, {}).get("learnables", 0)
    return entry


class TracePayload(BaseModel):
    graph: Dict[str, Any]
    batch: int = 2


class WalkPayload(BaseModel):
    graph: Dict[str, Any]
    batch: int = 1


SPECS_DIR = HERE / "specs"


def _paper_json(paper) -> Dict[str, Any]:
    """The ranked passages, as data. Nothing here decides anything."""
    return {
        "title": getattr(paper, "title", ""),
        "source": getattr(paper, "source", ""),
        "brief": getattr(paper, "brief", ""),
        "sections": sorted(getattr(paper, "sections", {}) or {}),
        "equations": (getattr(paper, "equations", []) or [])[:12],
        "passages": [{"kind": getattr(x, "kind", ""),
                      "label": getattr(x, "label", ""),
                      "text": getattr(x, "text", "")[:1200]}
                     for x in (getattr(paper, "passages", []) or [])[:20]],
    }


def _spec_json(spec) -> Dict[str, Any]:
    import dataclasses

    if dataclasses.is_dataclass(spec):
        return json.loads(json.dumps(dataclasses.asdict(spec), default=str))
    if hasattr(spec, "__dict__"):
        return json.loads(json.dumps(vars(spec), default=str))
    return spec


class Question(BaseModel):
    question: str
    hubs: int = 6
    arxiv: bool = True


def _hit_json(hit) -> Dict[str, Any]:
    from dnn_bench import paper_to_spec as p2s

    return {
        "ref": hit.ref,
        "source": hit.source,
        "title": hit.title,
        "authors": hit.authors,
        "year": hit.year,
        "journal": hit.journal,
        "abstract": (hit.abstract or "")[:900],
        "doi": hit.doi,
        "cited_by": hit.cited_by,
        "is_review": hit.is_review,
        "fit": round(float(hit.fit), 2),
        "topic": hit.topic,
        "reasons": list(hit.reasons or []),
        "recurrence": hit.recurrence,
        # None when the text cannot actually be fetched. A button that can only
        # fail is worse than no button, so the page hides it in that case.
        "text_url": p2s.full_text(hit),
    }


class MathMatchPayload(BaseModel):
    text: str = ""
    graph: Dict[str, Any] = {}
    codebase: str = ""
    path: str = ""


class ProblemPayload(BaseModel):
    title: str = ""
    statement: str = ""
    scope: List[str] = []


class ClaimPayload(BaseModel):
    text: str
    depends: List[str] = []
    assumes: List[str] = []
    identity: str = ""


class StatusPayload(BaseModel):
    status: str
    note: str = ""


class PhysicsPayload(BaseModel):
    spec: Dict[str, Any]
    graph: Dict[str, Any] = {}


@app.get("/api/physics/presets")
def physics_presets():
    return {"presets": physics.PRESETS}


@app.post("/api/physics/run")
def physics_run(body: PhysicsPayload):
    """Start a physics-informed run. It is compared with a finite-difference
    solution when it finishes, and the verdict comes from that comparison."""
    try:
        return physics.start(body.spec, body.graph or None)
    except physics.PhysicsError as exc:
        raise HTTPException(400, detail={"message": str(exc)})


class ScalingPayload(BaseModel):
    omega: float = 15.0
    steps: int = 3000


@app.post("/api/physics/scaling")
def physics_scaling(body: ScalingPayload):
    """Moseley's motivating experiment: does the method scale with frequency?"""
    return physics.start_scaling(body.omega, body.steps)


class ConservationPayload(BaseModel):
    damping: float = 0.0
    train_steps: int = 2000
    horizon: float = 60.0


@app.post("/api/physics/conservation")
def physics_conservation(body: ConservationPayload):
    return physics.start_conservation(body.damping, body.train_steps,
                                      body.horizon)


@app.get("/api/physics/predictive")
def physics_predictive(seed: int = 0):
    """Predictive coding against backpropagation, on the same network."""
    import predictive

    return predictive.experiment(seed=seed)


@app.get("/api/physics/hopfield")
def physics_hopfield(d: int = 64, patterns: int = 32, seed: int = 0):
    """One Hopfield update against one attention step, measured."""
    return hopfield.experiment(max(4, min(512, d)), max(2, min(2048, patterns)),
                               seed)


@app.post("/api/physics/wetstock/real")
async def physics_wetstock_real(gauge: UploadFile = File(...),
                                sales: UploadFile = File(...),
                                deliveries: Optional[UploadFile] = File(None)):
    """Your own tank history: mapped, aligned hourly, analysed. The mapping is
    returned with the result so a wrongly recognised column is visible."""
    import wetstock_real as R

    try:
        loaded = R.load((await gauge.read()).decode("utf-8", "replace"),
                        (await sales.read()).decode("utf-8", "replace"),
                        (await deliveries.read()).decode("utf-8", "replace")
                        if deliveries else "")
        report = R.analyse(loaded)
    except R.RealDataError as exc:
        raise HTTPException(400, detail={"message": str(exc)})
    return {"mapping": loaded["mapping"], **report}


@app.post("/api/physics/wetstock")
def physics_wetstock(months: int = 40):
    return physics.start_wetstock(months)


@app.get("/api/physics/run/{run_id}")
def physics_status(run_id: str):
    run = physics.RUNS.get(run_id)
    if not run:
        raise HTTPException(404, detail={"message": "No such run."})
    return physics.snapshot(run)


@app.post("/api/physics/run/{run_id}/stop")
def physics_stop(run_id: str):
    run = physics.RUNS.get(run_id)
    if run:
        run["stop"].set()
    return {"ok": True}


@app.get("/api/dossiers")
def dossier_list():
    return {"dossiers": dossier.listing()}


@app.get("/api/dossiers/{dossier_id}")
def dossier_one(dossier_id: str):
    entry = dossier.get(dossier_id)
    if not entry:
        raise HTTPException(404, detail={"message": "No briefing for that."})
    return entry


@app.get("/api/problems")
def problem_list():
    return {"problems": workbench.listing()}


@app.post("/api/problems")
def problem_create(body: ProblemPayload):
    if not body.statement.strip():
        raise HTTPException(400, detail={
            "message": "State the problem. Everything else depends on it "
                       "being fixed before the work starts."})
    return workbench.create(body.title, body.statement, body.scope)


@app.get("/api/problems/{problem_id}")
def problem_open(problem_id: str):
    problem = workbench.load(problem_id)
    if not problem:
        raise HTTPException(404, detail={"message": "No such problem."})
    standing = workbench.standing(problem)
    # If what was stated is a problem there is a briefing for, say so: the
    # lineage and the failed attempts are the expensive part to find, and
    # somebody who has just typed "Poincaré conjecture" should not have to
    # go looking for them.
    known = dossier.suggest(problem.get("title", ""),
                            problem.get("statement", ""))
    return {**problem, "standing": standing,
            "method": method.where(problem, standing),
            "dossier": known}


@app.post("/api/problems/{problem_id}/claims")
def problem_add_claim(problem_id: str, body: ClaimPayload):
    problem = workbench.load(problem_id)
    if not problem:
        raise HTTPException(404, detail={"message": "No such problem."})
    if not body.text.strip():
        raise HTTPException(400, detail={"message": "A claim needs a statement."})
    claim = workbench.add_claim(problem, body.text, body.depends,
                               body.assumes, body.identity)
    workbench.save(problem)
    return {"claim": claim, "standing": workbench.standing(problem)}


@app.post("/api/problems/{problem_id}/claims/{claim_id}/check")
def problem_check_claim(problem_id: str, claim_id: str):
    """Run the claim's stated identity. The only evidence here that is not
    somebody's opinion."""
    problem = workbench.load(problem_id)
    if not problem:
        raise HTTPException(404, detail={"message": "No such problem."})
    claim = next((c for c in problem["claims"] if c["id"] == claim_id), None)
    if not claim:
        raise HTTPException(404, detail={"message": "No such claim."})
    if not claim["identity"]:
        raise HTTPException(400, detail={
            "message": "This claim states no identity, so there is nothing to "
                       "run. Write one as lhs = rhs, or record why it is "
                       "believed instead."})
    result = workbench.check_identity(claim["identity"],
                                      problem.get("scope", []))
    result["at"] = time.time()
    claim["evidence"] = [e for e in claim["evidence"]
                         if e.get("kind") != "symbolic"] + [result]
    # the check decides the status, not the person who wrote the claim
    claim["status"] = "verified" if result["ok"] else "rejected"
    workbench.save(problem)
    return {"result": result, "claim": claim,
            "standing": workbench.standing(problem)}


@app.post("/api/problems/{problem_id}/claims/{claim_id}/status")
def problem_set_status(problem_id: str, claim_id: str, body: StatusPayload):
    problem = workbench.load(problem_id)
    if not problem:
        raise HTTPException(404, detail={"message": "No such problem."})
    claim = next((c for c in problem["claims"] if c["id"] == claim_id), None)
    if not claim:
        raise HTTPException(404, detail={"message": "No such claim."})
    if body.status not in workbench.STATUSES:
        raise HTTPException(400, detail={"message": f"Unknown status {body.status}."})
    claim["status"] = body.status
    if body.note:
        claim["evidence"].append({"ok": body.status == "verified",
                                  "kind": "stated", "detail": body.note,
                                  "at": time.time()})
    workbench.save(problem)
    return {"claim": claim, "standing": workbench.standing(problem)}


@app.post("/api/problems/{problem_id}/claims/{claim_id}/probe")
def problem_probe_claim(problem_id: str, claim_id: str):
    """Hunt for a counterexample to the claim's identity."""
    problem = workbench.load(problem_id)
    if not problem:
        raise HTTPException(404, detail={"message": "No such problem."})
    claim = next((c for c in problem["claims"] if c["id"] == claim_id), None)
    if not claim or not claim["identity"]:
        raise HTTPException(400, detail={
            "message": "This claim states no identity to put numbers into."})
    result = workbench.probe(claim["identity"],
                             scope=problem.get("scope", []))
    result["at"] = time.time()
    claim["evidence"] = [e for e in claim["evidence"]
                         if e.get("kind") != "numeric"] + [result]
    # A counterexample decides it. Surviving the probe decides nothing, so the
    # status is only moved in the direction the evidence actually supports.
    if not result["ok"] and result.get("counterexample"):
        claim["status"] = "rejected"
    workbench.save(problem)
    return {"result": result, "claim": claim,
            "standing": workbench.standing(problem)}


@app.get("/api/problems/{problem_id}/literature")
def problem_literature(problem_id: str):
    """What has been written about this, including attempts that failed.

    Two searches, because they find different things: the problem as stated,
    and the problem alongside the words people use when something did not work.
    A paper reporting a failed approach is worth more to somebody starting than
    a survey, and it is the one nobody thinks to look for.
    """
    problem = workbench.load(problem_id)
    if not problem:
        raise HTTPException(404, detail={"message": "No such problem."})
    from dnn_bench import paper_to_spec as p2s

    question = (problem.get("title") or "") + " " + (problem.get("statement") or "")
    question = " ".join(question.split()[:24])
    out = {"question": question, "groups": []}

    for label, query, why in (
        ("on the problem", question,
         "What the search understands the problem to be about."),
        ("attempts and counterexamples",
         question + " counterexample obstruction no-go failure",
         "Papers using the language of things not working. A failed approach "
         "written down is worth more to somebody starting than another survey, "
         "and nobody thinks to search for it."),
    ):
        chatter = []
        try:
            found = p2s.discover(query, n_hubs=4, use_arxiv=True,
                                 log=lambda *a: chatter.append(" ".join(map(str, a))))
        except Exception as exc:  # noqa: BLE001
            out["groups"].append({"label": label, "why": why, "error": str(exc)[:200],
                                  "papers": []})
            continue
        unreachable = [c for c in chatter if "unavailable" in c]
        papers = []
        for key in ("foundational", "direct", "preprints", "hubs"):
            for hit in (found.get(key) or [])[:5]:
                papers.append({
                    "title": hit.title, "authors": hit.authors, "year": hit.year,
                    "journal": hit.journal, "cited_by": hit.cited_by,
                    "doi": hit.doi, "text_url": p2s.full_text(hit),
                    "reasons": list(hit.reasons or []),
                })
        out["groups"].append({
            "label": label, "why": why, "papers": papers[:10],
            "error": (unreachable[0][:160] if unreachable and not papers else ""),
        })
    problem["searched"] = True
    workbench.save(problem)
    return out


@app.post("/api/problems/{problem_id}/failures")
def problem_add_failure(problem_id: str, body: ProblemPayload):
    """What was tried and did not work, kept so it is not tried twice."""
    problem = workbench.load(problem_id)
    if not problem:
        raise HTTPException(404, detail={"message": "No such problem."})
    if not body.statement.strip():
        raise HTTPException(400, detail={"message": "Say what failed."})
    problem["failures"].append({"text": body.statement.strip(),
                                "at": time.time()})
    workbench.save(problem)
    return {"failures": problem["failures"]}


@app.get("/api/lessons")
def lesson_catalog():
    return lessonbook.catalog()


@app.get("/api/lessons/{lesson_id}")
def lesson_one(lesson_id: str):
    entry = lessonbook.lesson(lesson_id)
    if not entry:
        raise HTTPException(404, detail={"message": "No such lesson."})
    return {**entry, "read_first": lessonbook.path_to(lesson_id)}


@app.get("/api/lessons/for-layer/{layer}")
def lessons_for_layer(layer: str):
    """What explains this layer, with the layer's own equation beside it.

    Two statements about the same object, written independently — the lesson's
    and the one this application computes. Showing them together is the point;
    if they ever disagree, that is worth knowing.
    """
    found = lessonbook.for_layer(layer)
    spec = REGISTRY.get(layer)
    ours = {}
    if spec:
        try:
            ours = mathbook.explain(
                layer, {p["name"]: p.get("default") for p in (spec.params or [])},
                None, None)
        except Exception:  # noqa: BLE001
            ours = {}
    return {"layer": layer, "lessons": found,
            "ours": {"title": ours.get("title", ""),
                     "equation": ours.get("equation", "")},
            "source": lessonbook.SOURCE}


@app.post("/api/mathmatch")
def maths_in_document(body: MathMatchPayload):
    """Which mathematics in this document is implemented by a layer here."""
    text = body.text or ""
    if body.codebase and body.path:
        try:
            root = _codebase_root(body.codebase)
            text = codebase.read_file(root, body.path)["text"]
        except Exception as exc:  # noqa: BLE001
            raise HTTPException(400, detail={"message": str(exc)})
    if not text.strip():
        raise HTTPException(400, detail={
            "message": "Give it something to read — paste the text or upload a PDF."})

    found = mathmatch.find(text, body.graph, REGISTRY)

    # attach each layer's own equation, so the two can be read side by side.
    # This is the whole point: both statements are written down here, and the
    # correspondence can be checked rather than asserted.
    for concept in found["concepts"]:
        shown = []
        for name in concept["layers"]:
            spec = REGISTRY.get(name)
            if not spec:
                continue
            try:
                entry = mathbook.explain(name, _defaults_for(spec), None, None)
            except Exception:  # noqa: BLE001
                entry = {}
            shown.append({
                "layer": name,
                "title": entry.get("title") or name,
                "equation": entry.get("equation", ""),
                "doc": (spec.doc or "")[:220],
                "freedom": (entry.get("freedom") or [])[:2],
            })
        concept["implemented_by"] = shown
    return found


def _defaults_for(spec) -> Dict[str, Any]:
    return {p["name"]: p.get("default") for p in (spec.params or [])}


@app.post("/api/paper/pdf-text")
async def paper_plain_text(file: UploadFile = File(...)):
    """Pull the text out of a PDF so it can be read for mathematics."""
    from dnn_bench import paper_to_spec as p2s

    name = Path(file.filename or "document.pdf").name
    target = T.UPLOADS / name
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_bytes(await file.read())
    try:
        paper = p2s.ingest(str(target), title=name)
    except Exception as exc:  # noqa: BLE001
        raise HTTPException(400, detail={
            "message": f"Could not read it: {type(exc).__name__}: {exc}"})
    parts = [p.text for p in paper.passages] + list(paper.equations or [])
    return {"name": name, "text": "\n\n".join(parts)[:400000],
            "passages": len(paper.passages),
            "equations": len(paper.equations or [])}


@app.post("/api/paper/discover")
def paper_discover(body: Question):
    """A research question, and what the literature offers in reply.

    Three passes: what matches the question, what the well-cited reviews on it
    point back at, and what is on arXiv. The middle one is the useful one — a
    result worth modelling is usually cited by the reviews rather than being the
    top hit itself.

    This reaches the internet. It is the only part of the app that does.
    """
    if not (body.question or "").strip():
        raise HTTPException(400, detail={"message": "Ask it something."})
    from dnn_bench import paper_to_spec as p2s

    log: List[str] = []
    try:
        found = p2s.discover(body.question.strip(), n_hubs=max(1, min(12, body.hubs)),
                             use_arxiv=bool(body.arxiv), log=lambda *a: log.append(" ".join(map(str, a))))
    except Exception as exc:  # noqa: BLE001
        raise HTTPException(400, detail={
            "message": f"The search did not complete: {type(exc).__name__}: {exc}. "
                       f"This is the one part of the app that needs the internet."})
    groups = []
    for key, title, why in (
        ("direct", "Directly on the question",
         "Matched the question itself."),
        ("foundational", "What the reviews point back at",
         "Turned up repeatedly in the reference lists of the reviews. This is "
         "usually where a modellable result is."),
        ("hubs", "Reviews and surveys",
         "Well cited and broad. Good for orientation, rarely the result itself."),
        ("preprints", "Preprints",
         "From arXiv. The source is available, so the equations come through exactly."),
    ):
        items = found.get(key) or []
        if items:
            groups.append({"key": key, "title": title, "why": why,
                           "papers": [_hit_json(h) for h in items]})
    # discover swallows a network failure and returns nothing, which reads as
    # "no papers matched" when the truth is "nothing was asked". Those are
    # different answers and the second one is not the searcher's fault.
    unreachable = [line.strip() for line in log if "unavailable" in line]
    return {"question": found.get("question", ""),
            "terms": found.get("terms", []),
            "groups": groups,
            "reachable": not (unreachable and not groups),
            "trouble": unreachable[:3],
            "log": log[-40:]}


class FetchPaper(BaseModel):
    url: str
    title: str = ""


@app.post("/api/paper/fetch")
def paper_fetch(body: FetchPaper):
    """Pull one paper's text and rank its passages."""
    if not body.url:
        raise HTTPException(400, detail={
            "message": "That paper's full text is not fetchable — only the open "
                       "access subset has one. Try another, or paste the theorem."})
    from dnn_bench import paper_to_spec as p2s

    try:
        paper = p2s.ingest(body.url, title=body.title)
    except Exception as exc:  # noqa: BLE001
        raise HTTPException(400, detail={
            "message": f"Could not read it: {type(exc).__name__}: {exc}"})
    return _paper_json(paper)


class PaperText(BaseModel):
    text: str = ""
    title: str = ""
    url: str = ""
    only: List[int] = []          # passage indices the reader chose


@app.post("/api/paper/ingest")
async def paper_ingest(file: Optional[UploadFile] = File(None),
                       text: str = Form(""), title: str = Form("")):
    """Rank the passages that plausibly carry a structural result.

    Mechanical: it decides nothing. It means reading fifteen ranked passages
    instead of forty pages, and a result that never says "unique" will rank low
    and still be the right one.
    """
    from dnn_bench import ingest

    source = text
    if file is not None:
        blob = await file.read()
        target = Path(tempfile.gettempdir()) / f"paper-{uuid.uuid4().hex[:8]}.pdf"
        target.write_bytes(blob)
        source = str(target)
        title = title or file.filename or ""
    if not source.strip():
        raise HTTPException(400, detail={"message": "Give it a PDF or some text."})
    try:
        paper = ingest.ingest(source, title=title)
    except RuntimeError as exc:
        raise HTTPException(400, detail={
            "message": _missing_package(exc) or str(exc)})
    except Exception as exc:  # noqa: BLE001
        raise HTTPException(400, detail={"message": f"{type(exc).__name__}: {exc}"})
    return _paper_json(paper)


@app.post("/api/paper/propose")
def paper_propose(body: PaperText):
    """Ask for a candidate spec. The step to trust least, and it can refuse.

    `only` is the passages the reader ticked. It matters more than it looks:
    the top-ranked passage is not always the load-bearing one, and a proposer
    fed the wrong theorem will confidently model the wrong thing. Choosing the
    passages is the reader's judgment, and it is the judgment that carries.
    """
    from dnn_bench import ingest, propose

    source = body.url or body.text or ""
    if not source.strip():
        raise HTTPException(400, detail={"message": "Read a paper first."})
    try:
        paper = ingest.ingest(source, title=body.title)
    except Exception as exc:  # noqa: BLE001
        raise HTTPException(400, detail={
            "message": f"Could not re-read it: {type(exc).__name__}: {exc}"})
    chosen = [i for i in body.only if 0 <= i < len(paper.passages)] or None
    if not propose.available():
        # Without a proposer, hand back a skeleton carrying what is actually
        # known: the title, the source, and the chosen passages as the claim to
        # be turned into a residual. Everything invented is left as a blank to
        # fill rather than a plausible guess to correct.
        blank = _spec_json(propose.blank_spec(paper))
        if chosen:
            picked = [paper.passages[i] for i in chosen]
            blank["claim"] = (getattr(picked[0], "text", "") or "")[:300]
            blank["_passages"] = [getattr(p, "text", "")[:600] for p in picked]
        if paper.equations:
            blank["_equations"] = paper.equations[:12]
        return {"proposed": False,
                "reason": "No ANTHROPIC_API_KEY in the server's environment, so "
                          "there is no proposer. Below is the skeleton with what "
                          "is known filled in — the title, the source, your "
                          "chosen passages and any displayed expressions. The "
                          "residual is the part that needs a person.",
                "spec": blank}
    try:
        result = propose.propose(paper, only=chosen)
    except Exception as exc:  # noqa: BLE001
        return {"proposed": False, "reason": f"{type(exc).__name__}: {exc}",
                "spec": _spec_json(propose.blank_spec(paper))}
    if isinstance(result, dict) and result.get("usable") is False:
        return {"proposed": False,
                "reason": result.get("why")
                          or "The proposer judged this paper to offer a narrative "
                             "mechanism rather than a constraint. Refusing is the "
                             "right answer more often than not.",
                "spec": _spec_json(propose.blank_spec(paper))}
    return {"proposed": True, "spec": _spec_json(result)}


class SpecBody(BaseModel):
    spec: Dict[str, Any]


@app.get("/api/paper/examples")
def spec_examples():
    """The specs that already work, to start from.

    Writing a residual from a blank template is the hardest step in the whole
    pipeline, and nothing in the app was helping with it. A working spec of the
    same shape is far more use than a description of the fields: a paper about a
    compartmental system wants the Bergman one, and editing three lines of it is
    a different task from inventing the file.
    """
    out = []
    for path in sorted(SPECS_DIR.glob("*.json")):
        try:
            blob = json.loads(path.read_text())
        except Exception:  # noqa: BLE001
            continue
        out.append({
            "key": blob.get("key", path.stem),
            "title": blob.get("title", path.stem),
            "claim": blob.get("claim", ""),
            "shape": ("a compartmental system of ordinary differential equations"
                      if "cat(" in str(blob.get("residual", ""))
                      else "a potential whose gradient vanishes at the answer"),
            "spec": blob,
        })
    return {"examples": out}


@app.post("/api/paper/check")
def paper_check(body: SpecBody):
    """Load the spec as a domain and run the bench's checks on it.

    A spec supplies only the residual; the Jacobian is differentiated from it,
    so the two cannot disagree. What is left to get wrong is the physics, which
    is what this is for.
    """
    from dnn_bench import spec as specmod, validate

    key = str(body.spec.get("key") or "").strip()
    if not key:
        raise HTTPException(400, detail={"message": "The spec needs a key."})
    from dnn_bench import core

    # Loading a spec registers it, and a spec that fails its checks must not be
    # left in the registry offering itself as a layer. Anything that was not
    # already there when we started is withdrawn unless it passes.
    known = set(core.REGISTRY)
    scratch = Path(tempfile.gettempdir()) / f"spec-{uuid.uuid4().hex[:8]}.json"
    scratch.write_text(json.dumps(body.spec))

    def withdraw():
        for added in set(core.REGISTRY) - known:
            core.REGISTRY.pop(added, None)

    try:
        specmod.load_spec_file(str(scratch))
    except Exception as exc:  # noqa: BLE001
        withdraw()
        return {"ok": False, "stage": "load",
                "message": f"{type(exc).__name__}: {exc}"}
    finally:
        scratch.unlink(missing_ok=True)
    try:
        result = validate.validate_domain(key, quick=True)
    except Exception as exc:  # noqa: BLE001
        withdraw()
        return {"ok": False, "stage": "validate",
                "message": f"{type(exc).__name__}: {exc}"}
    if not result.get("ok"):
        withdraw()
    return {"ok": bool(result.get("ok")), "stage": "validate", **result}


@app.post("/api/paper/save")
def paper_save(body: SpecBody):
    """Write the spec to specs/ and register it, so the layer offers it at once."""
    key = re.sub(r"[^a-z0-9_]+", "_", str(body.spec.get("key") or "").lower()).strip("_")
    if not key:
        raise HTTPException(400, detail={"message": "The spec needs a key."})
    SPECS_DIR.mkdir(parents=True, exist_ok=True)
    path = SPECS_DIR / f"{key}.json"
    saved = dict(body.spec, key=key)
    path.write_text(json.dumps(saved, indent=1))
    try:
        from dnn_bench import spec as specmod

        specmod.load_spec_file(str(path))
        blockloader.load_all()          # the domain list is read when a block installs
    except Exception as exc:  # noqa: BLE001
        path.unlink(missing_ok=True)
        raise HTTPException(400, detail={
            "message": f"Saved nothing: {type(exc).__name__}: {exc}"})
    from dnn_bench import core

    return {"saved": str(path.name), "key": key,
            "domains": [e["key"] for e in core.all_domains()]}


@app.get("/api/domains")
def list_domains(seed: int = 0):
    """Every implicit domain, its arms, and what each arm actually is.

    The facts come from the layer describing itself after it is built, not from
    the spec that asked for it — so what is shown is what exists.
    """
    try:
        from dnn_bench import core, domains  # noqa: F401
    except ImportError:
        return {"domains": [], "reason": "dnn_bench is not installed beside the app."}

    out = []
    for entry in core.all_domains():
        spec = core.get(entry["key"])
        arms = []
        try:
            built = spec.variants(spec.defaults(), seed=int(seed))
        except Exception as exc:  # noqa: BLE001
            out.append({**entry, "arms": [], "error": f"{type(exc).__name__}: {exc}"})
            continue
        for variant in built:
            try:
                layer = variant.build()
                described = layer.describe() or {}
                cert = layer.certificate() or {}
            except Exception as exc:  # noqa: BLE001
                arms.append({"key": variant.key, "label": variant.label,
                             "structured": variant.structured,
                             "error": f"{type(exc).__name__}: {exc}"})
                continue
            arms.append({
                "key": variant.key,
                "label": variant.label,
                "structured": bool(variant.structured),
                "summary": described.get("summary", ""),
                "facts": described.get("facts", []),
                "expression": described.get("expression", ""),
                "holds": bool(cert.get("holds")),
                "claim": cert.get("claim", ""),
                "parameters": sum(q.numel() for q in layer.parameters()),
            })
        out.append({**entry, "arms": arms})
    return {"domains": out, "seed": int(seed)}


class DomainCheck(BaseModel):
    domain: str
    seed: int = 0
    quick: bool = True


@app.post("/api/check-domain")
def check_domain(body: DomainCheck):
    """Run the bench's own checks on an implicit domain.

    This is the layer checking its mathematics rather than the canvas checking
    its arithmetic: the Jacobian against the residual it claims to differentiate,
    the implicit gradients against finite differences, the equilibrium against
    several starting points. A Jacobian with a sign error still converges, so
    without this the only symptom is silently wrong gradients.
    """
    try:
        from dnn_bench import domains, validate  # noqa: F401
    except ImportError:
        raise HTTPException(400, detail={
            "message": "dnn_bench is not installed beside the app."})
    try:
        return validate.validate_domain(body.domain, seed=int(body.seed),
                                        quick=bool(body.quick))
    except KeyError:
        raise HTTPException(400, detail={
            "message": f"No domain called {body.domain!r}."})
    except Exception as exc:  # noqa: BLE001
        raise HTTPException(400, detail={"message": f"{type(exc).__name__}: {exc}"})


@app.post("/api/walkthrough")
def explain_pass(body: WalkPayload):
    """Step through the network with real values at every layer."""
    try:
        return walk.walkthrough(body.graph, batch=max(1, min(8, body.batch)))
    except ValueError as exc:
        raise HTTPException(400, detail={"message": str(exc)})
    except Exception as exc:  # noqa: BLE001
        raise HTTPException(400, detail={
            "message": _missing_package(exc) or f"{type(exc).__name__}: {exc}"})


class QuantPayload(BaseModel):
    graph: Dict[str, Any]
    batch: int = 32
    weights: str = ""        # a saved checkpoint, so the drift means something


@app.post("/api/quantize")
def quantize_design(body: QuantPayload):
    """What the design costs at lower precision, and which layer objects."""
    # Drift measured on random weights is a property of the shapes, not of the
    # model — a trained network and an untrained one of the same shape are not
    # equally sensitive to losing precision. Measuring a checkpoint is the
    # question anyone actually has.
    path = ""
    if body.weights:
        target = T.CHECKPOINTS / Path(body.weights).name
        if not target.exists():
            raise HTTPException(400, detail={
                "message": f"No saved weights called {body.weights}."})
        path = str(target)
    try:
        return quant.quantize_report(body.graph, batch=max(1, min(128, body.batch)),
                                     weights=path or None)
    except ValueError as exc:
        raise HTTPException(400, detail={"message": str(exc)})
    except Exception as exc:  # noqa: BLE001
        raise HTTPException(400, detail={
            "message": _missing_package(exc) or f"{type(exc).__name__}: {exc}"})


class ScoutPayload(BaseModel):
    kind: str
    goal: str = ""
    config: Dict[str, Any] = {}
    graph: Dict[str, Any] = {}


@app.get("/api/scouts")
def scout_catalog():
    return {"catalog": scouts.CATALOG,
            "running": [s.snapshot() for s in scouts.SCOUTS.values()
                        if s.status == "running"]}


@app.post("/api/scouts")
def scout_start(body: ScoutPayload):
    """Send a scout out. It reports as it goes and verifies what it finds."""
    if body.kind != "maths" and not (body.goal or "").strip():
        raise HTTPException(400, detail={"message": "Give it something to look for."})
    try:
        scout = scouts.start(body.kind, (body.goal or "").strip(),
                             body.config or {}, body.graph or {})
    except ValueError as exc:
        raise HTTPException(400, detail={"message": str(exc)})
    return scout.snapshot()


@app.get("/api/scouts/history")
def scout_history():
    return {"history": scouts.history()}


@app.get("/api/scouts/{scout_id}")
def scout_state(scout_id: str):
    # Live first, then what was kept: a scout that finished before the server
    # last reloaded is still worth reading, and losing it was the complaint.
    blob = scouts.recall(scout_id)
    if not blob:
        raise HTTPException(404, detail="No such scout.")
    return blob


@app.delete("/api/scouts/{scout_id}")
def scout_forget(scout_id: str):
    return {"forgotten": scouts.forget(scout_id)}


@app.post("/api/scouts/{scout_id}/stop")
def scout_stop(scout_id: str):
    scout = scouts.SCOUTS.get(scout_id)
    if not scout:
        raise HTTPException(404, detail="No such scout.")
    scout.stop.set()
    return {"stopping": True}


CODEBASES = Path(__file__).resolve().parent / "codebases"


@app.post("/api/codebase")
async def codebase_upload(file: UploadFile = File(...)):
    """Unpack an archive of source and describe what is in it."""
    name = Path(file.filename or "project").name
    stem = "".join(c for c in Path(name).stem if c.isalnum() or c in "-_")[:40]
    slot = CODEBASES / (stem or "project")
    codebase.forget(slot)
    slot.mkdir(parents=True, exist_ok=True)
    holding = slot / name
    holding.write_bytes(await file.read())
    try:
        root = codebase.unpack(holding, slot / "src")
    except codebase.ArchiveError as exc:
        codebase.forget(slot)
        raise HTTPException(400, detail={"message": str(exc)})
    except Exception as exc:  # noqa: BLE001
        codebase.forget(slot)
        raise HTTPException(400, detail={
            "message": f"Could not open it: {type(exc).__name__}: {exc}"})
    finally:
        if holding.exists():
            holding.unlink()

    (slot / "root.txt").write_text(str(root))
    return {"id": stem or "project", "name": name,
            "tree": codebase.tree_of(root), "survey": codebase.survey(root)}


def _codebase_root(project: str) -> Path:
    marker = CODEBASES / project / "root.txt"
    if not marker.exists():
        raise HTTPException(404, detail={"message": "That project is not open."})
    return Path(marker.read_text().strip())


@app.get("/api/codebase")
def codebase_list():
    out = []
    if CODEBASES.exists():
        for slot in sorted(CODEBASES.iterdir()):
            if (slot / "root.txt").exists():
                out.append({"id": slot.name})
    return {"projects": out}


@app.get("/api/codebase/{project}")
def codebase_open(project: str):
    root = _codebase_root(project)
    return {"id": project, "tree": codebase.tree_of(root),
            "survey": codebase.survey(root)}


@app.get("/api/codebase/{project}/file")
def codebase_file(project: str, path: str):
    root = _codebase_root(project)
    try:
        return codebase.read_file(root, path)
    except codebase.ArchiveError as exc:
        raise HTTPException(400, detail={"message": str(exc)})


@app.get("/api/codebase/{project}/map")
def codebase_map(project: str):
    return codebase.module_map(_codebase_root(project))


@app.get("/api/codebase/{project}/diagram")
def codebase_diagram(project: str, path: str):
    root = _codebase_root(project)
    own = {codebase._module_name(root / m["path"], root)
           for m in codebase.survey(root)["modules"]}
    try:
        return codebase.diagram(root, path, own)
    except codebase.ArchiveError as exc:
        raise HTTPException(400, detail={"message": str(exc)})


class WatchPayload(BaseModel):
    entry: str
    seconds: int = 20


@app.get("/api/codebase/{project}/measures")
def codebase_measures(project: str, path: str):
    try:
        return codebase.measures(_codebase_root(project), path)
    except codebase.ArchiveError as exc:
        raise HTTPException(400, detail={"message": str(exc)})


@app.get("/api/codebase/{project}/notes")
def codebase_notes(project: str, path: str):
    """What is worth saying about this module, from what was counted."""
    root = _codebase_root(project)
    facts = codebase.survey(root)
    try:
        counted = codebase.measures(root, path)
    except codebase.ArchiveError as exc:
        raise HTTPException(400, detail={"message": str(exc)})

    module = next((m for m in facts["modules"] if m["path"] == path), None)
    name = codebase._module_name(root / path, root)
    fan_in = sum(1 for e in facts["edges"] if e["to"] == name)
    fan_out = len({e["to"] for e in facts["edges"] if e["from"] == name})

    notes = []

    def say(title, why, weight=0):
        notes.append({"title": title, "why": why, "weight": weight})

    hardest = counted["functions"][0] if counted["functions"] else None
    if hardest and hardest["paths"] >= 12:
        say(f"{hardest['name']} has {hardest['paths']} paths through it",
            f"That is {hardest['lines']} lines nested {hardest['depth']} deep. "
            f"Every path is a case somebody has to hold in their head at once, "
            f"and it is the place a change is most likely to break something "
            f"the change was not about.", 5)

    if fan_in >= 8:
        say(f"{fan_in} modules import this one",
            "A change here reaches all of them. That is not a fault — shared "
            "types belong somewhere — but it is where the cost of a change is "
            "highest.", 4)

    if fan_out >= 8:
        say(f"This module reaches into {fan_out} others",
            "It knows about a lot of the system. Whether that is orchestration "
            "or entanglement depends on whether the others know about it back.",
            3)

    if counted["totals"]["undocumented"] and counted["totals"]["functions"]:
        share = (counted["totals"]["undocumented"]
                 / counted["totals"]["functions"])
        if share > 0.7:
            say(f"{counted['totals']['undocumented']} of "
                f"{counted['totals']['functions']} functions have no docstring",
                "Not a defect. Worth knowing before reading it, because the "
                "code is the only description of itself there is.", 1)

    deep = [f for f in counted["functions"] if f["depth"] >= 5]
    if deep:
        say(f"{len(deep)} function{'s' if len(deep) > 1 else ''} nested five "
            f"deep or more",
            "Depth costs more than length. " + ", ".join(
                f["name"] for f in deep[:4]) + ".", 3)

    if module and module.get("error"):
        say("This file does not parse", module["error"], 9)

    notes.sort(key=lambda n: -n["weight"])
    return {"path": path, "notes": notes,
            "fan_in": fan_in, "fan_out": fan_out,
            "totals": counted["totals"]}


@app.get("/api/codebase/{project}/entries")
def codebase_entries(project: str):
    return {"entries": watcher.entry_points(_codebase_root(project))}


@app.post("/api/codebase/{project}/run")
def codebase_run(project: str, body: WatchPayload):
    """Run the project and record what called what.

    This executes the uploaded code. It is never automatic and never in this
    process, but a subprocess with a timeout stops an accident rather than an
    attacker — the endpoint exists because the alternative, guessing at the
    calls that go through variables, is worse than saying plainly what this
    does.
    """
    root = _codebase_root(project)
    entry = (body.entry or "").strip()
    if not entry:
        raise HTTPException(400, detail={"message": "Name something to run."})
    if ".." in entry or entry.startswith("/"):
        raise HTTPException(400, detail={"message": "That is not inside the project."})
    return watcher.watch(root, entry, seconds=body.seconds)


@app.delete("/api/codebase/{project}")
def codebase_forget(project: str):
    codebase.forget(CODEBASES / project)
    return {"forgotten": True}


@app.post("/api/trace")
def trace_forward(body: TracePayload):
    """Run one batch through the design and report what each layer did."""
    try:
        return tracer.run_trace(body.graph, batch=max(1, min(64, body.batch)))
    except ValueError as exc:
        raise HTTPException(400, detail={"message": str(exc)})
    except Exception as exc:  # noqa: BLE001
        raise HTTPException(400, detail={
            "message": _missing_package(exc) or f"{type(exc).__name__}: {exc}"})


@app.post("/api/test-layer")
def test_layer(body: TestLayerPayload):
    """Build one layer on its own and push a tensor through it.

    The canvas predicts shapes arithmetically. This checks that prediction
    against what PyTorch actually does for this layer, with these settings, on
    this input — which is a different claim, and the one that matters.
    """
    import time as _time

    import torch

    g, report = _analyze(body.graph)
    nodes = g.by_id()
    node = nodes.get(body.node)
    if node is None:
        raise HTTPException(404, detail={"message": "No such layer."})

    spec = REGISTRY.get(node.type)
    if spec is None or spec.kind == "runtime" or node.type in ("Input", "Output"):
        raise HTTPException(400, detail={
            "message": f"{node.type} is not something that can be run on its own."})

    inc = G.incoming_map(g)
    in_shapes = []
    for e in inc[node.id]:
        shape = report["nodes"].get(e.source, {}).get("out_shape")
        if not shape:
            raise HTTPException(400, detail={
                "message": "The layer feeding this one has not resolved yet."})
        in_shapes.append(shape)
    if not in_shapes:
        raise HTTPException(400, detail={"message": "Nothing is connected to this layer."})

    params = G.resolved_params(node)
    predicted = report["nodes"].get(node.id, {}).get("out_shape")

    try:
        ctor = spec.torch_init(params, in_shapes)
    except Exception as exc:  # noqa: BLE001
        raise HTTPException(400, detail={"message": f"Cannot build it: {exc}"})

    namespace: Dict[str, Any] = {"torch": torch, "nn": torch.nn,
                                 "F": torch.nn.functional, "math": __import__("math")}
    if spec.torch_prelude:
        exec(compile(spec.torch_prelude, "<layer>", "exec"), namespace)  # noqa: S102

    batch = 2
    tensors = []
    for shape in in_shapes:
        if node.type == "Embedding":
            vocab = int(params.get("vocab", 1000))
            tensors.append(torch.randint(0, vocab, (batch, *[int(d) for d in shape])))
        else:
            tensors.append(torch.randn(batch, *[int(d) for d in shape]))

    try:
        module = eval(ctor, namespace) if ctor else None  # noqa: S307
        names = [f"x{i}" for i in range(len(tensors))]
        call = spec.torch_call(params, names, "m", in_shapes)
        scope = dict(namespace)
        scope["m"] = module
        for name, tensor in zip(names, tensors):
            scope[name] = tensor
        started = _time.perf_counter()
        with torch.no_grad():
            out = eval(call, scope)  # noqa: S307
        elapsed = (_time.perf_counter() - started) * 1000
    except Exception as exc:  # noqa: BLE001
        return {"ok": False, "error": f"{type(exc).__name__}: {exc}",
                "constructor": ctor, "inputs": in_shapes}

    actual = list(out.shape)[1:]
    learnables = (sum(p.numel() for p in module.parameters())
                  if hasattr(module, "parameters") else 0)
    return {
        "ok": True,
        "constructor": ctor,
        "inputs": in_shapes,
        "predicted": predicted,
        "actual": actual,
        "matches": list(predicted or []) == actual,
        "learnables": learnables,
        "ms": round(elapsed, 2),
        "dtype": str(out.dtype).replace("torch.", ""),
    }


@app.post("/api/train")
def post_train(body: TrainPayload):
    g, report = _analyze(body.graph)
    if not report["ok"]:
        raise HTTPException(
            400,
            detail={
                "message": "Fix the highlighted layers before training.",
                "errors": report["errors"] or [
                    v["error"] for v in report["nodes"].values() if v["error"]
                ],
            },
        )

    # forward() takes its arguments in topological order, so the loader has to
    # hand tensors over in that same order or the towers get swapped.
    nodes = g.by_id()
    inputs = [nodes[i] for i in report["order"] if nodes[i].type == "Input"]
    outputs = [nodes[i] for i in report["order"] if nodes[i].type == "Output"]
    in_shapes = [report["nodes"][n.id]["out_shape"] for n in inputs]
    in_ids = [n.id for n in inputs]
    out_shape = report["nodes"][outputs[0].id]["out_shape"]
    tasks = [G.resolved_params(n).get("task", "classification") for n in outputs] \
        or ["classification"]

    cfg = dict(body.config)
    cfg["graph"] = body.graph          # stored inside the checkpoint

    # Fail on the obvious mismatches here, where the message can reach the form,
    # rather than a few seconds later inside the training thread.
    try:
        # before the loaders, because an image loader asked for a token
        # sequence does not fail politely — it takes the process with it
        T.check_dataset_fits(cfg, in_shapes)
        T._make_loaders  # noqa: B018 - presence check only
        if cfg.get("dataset") == "csv":
            if not cfg.get("csv_file"):
                raise T.DataError("Choose an uploaded table first.")
            if not cfg.get("target_column"):
                raise T.DataError("Choose which column is the target.")
        if cfg.get("dataset") == "folder":
            T.inspect_folder(cfg.get("folder") or "")
        if cfg.get("dataset") == "text":
            if not cfg.get("text_file"):
                raise T.DataError("Choose an uploaded .txt corpus first.")
            T.inspect_text(cfg["text_file"])
    except T.DataError as exc:
        raise HTTPException(400, detail={"message": str(exc)})

    try:
        # A sheet of a workbook cannot be generated on its own: the model sheet
        # refers to classes defined by the others, and the file that comes out
        # names a class that is not in it. GPT2 fails with
        # "NameError: name 'Block' is not defined", which is true and unhelpful.
        if body.book and len(body.book.get("sheets") or []) > 1:
            analysis = workbook.analyze(body.book)
            if not analysis["ok"]:
                bad = [f"{name}: {rep['errors'][0]}"
                       for name, rep in analysis["sheets"].items()
                       if rep.get("errors")]
                raise HTTPException(400, detail={
                    "message": "Fix the sheets before training.", "errors": bad})
            source = workbook.to_pytorch(body.book, analysis)
            class_name = codegen.model_class_name(
                G.parse(workbook.sheet_graph(body.book, body.book.get("main"))))
        else:
            source = codegen.to_pytorch(g, report)
            class_name = codegen.model_class_name(g)
    except HTTPException:
        raise
    except Exception as exc:  # noqa: BLE001
        raise HTTPException(400, detail={"message": f"Code generation failed: {exc}"})

    job = T.start(source, cfg, in_shapes, in_ids, out_shape, tasks, class_name)
    return {"job": job.snapshot(), "source": source,
            "inputs": [{"id": i, "shape": s} for i, s in zip(in_ids, in_shapes)]}


# --------------------------------------------------------------------------
# training on an agent's behalf
# --------------------------------------------------------------------------

def _target_stats(csv_text: str, target: str) -> Optional[Dict[str, Any]]:
    """For a numeric target, the loss of always guessing its mean: what a regression has to beat."""
    try:
        import io
        import pandas as pd
        column = pd.to_numeric(pd.read_csv(io.StringIO(csv_text))[target], errors="coerce").dropna()
        if len(column) < 10 or column.nunique() <= 10:
            return None
        sig = lambda v: float(f"{v:.4g}")  # noqa: E731
        return {"column": target, "mean": sig(column.mean()), "sd": sig(column.std(ddof=0)),
                "guess_the_mean_loss": sig(column.var(ddof=0))}
    except Exception:  # noqa: BLE001 - a missing hint is not worth failing the call
        return None


def _agent_data(graph: Dict[str, Any], request: Dict[str, Any]) -> Dict[str, Any]:
    """The training config's data part for an agent's request, or {"error": ...}.

    A table arrives as CSV text: it is written to uploads under a name made from its
    content, and a design with one Input has that Input resized to the feature columns.
    """
    import hashlib

    dataset = str(request.get("dataset") or "synthetic").strip().lower()
    csv_text = str(request.get("csv") or "")
    if csv_text:
        if len(csv_text) > 2_000_000:
            return {"error": "The table is over 2 MB of text. Send fewer rows."}
        rows = [line for line in csv_text.strip().splitlines() if line.strip()]
        header = [h.strip() for h in rows[0].split(",")] if rows else []
        if len(rows) < 10 or len(header) < 2:
            return {"error": "Send a header row and at least ten rows, with at least one feature column and a target."}
        target = str(request.get("target_column") or "").strip() or header[-1]
        if target not in header:
            return {"error": f"The table has no column {target}. Its columns: {', '.join(header)}."}
        file = f"agent_{hashlib.sha1(csv_text.encode()).hexdigest()[:12]}.csv"
        (T.UPLOADS / file).write_text(csv_text)
        inputs = [n for n in graph.get("nodes", []) if n.get("type") == "Input"]
        if len(inputs) == 1:
            inputs[0].setdefault("params", {})["shape"] = [len(header) - 1]
        return {"dataset": "csv", "csv_file": file, "target_column": target, "_target": _target_stats(csv_text, target)}
    if dataset == "csv":
        return {"error": "Pass the table itself as CSV text in csv."}
    if dataset not in T.BUILTIN_DATASETS or dataset in ("folder", "text"):
        usable = [k for k in T.BUILTIN_DATASETS if k not in ("folder", "text")]
        return {"error": f"Unknown dataset {dataset}. Use csv with a table, or one of: {', '.join(usable)}."}
    return {"dataset": dataset}


def agent_train(request: Dict[str, Any]) -> Dict[str, Any]:
    """Train a saved network design for the Agent lab's Train network block, and wait.

    The agent names the data; the design is whatever was saved on the canvas, with its
    Input resized to a table's feature columns. Problems come back as an error to show the
    model, never as an exception, so a bad request costs the agent one tool call.
    """
    name = str(request.get("design") or "").strip()
    versions = _versions(name) if name else []
    if not versions:
        have = ", ".join(p.stem for p in sorted(saved_dir().glob("*.json"))[:12])
        return {"error": f"No network design called {name or '(none)'} is saved. Saved ones: {have or 'none'}."}
    graph = json.loads(versions[-1]["path"].read_text())
    graph.pop("_version", None)
    version = versions[-1]["version"]
    epochs = max(1, min(int(request.get("epochs") or 5), 200))
    wait = max(5, min(float(request.get("wait") or 600), 3600))
    data = _agent_data(graph, request)
    if "error" in data:
        return data
    dataset = data["dataset"]
    target = data.pop("_target", None)
    cfg: Dict[str, Any] = {**data, "epochs": epochs, "design_name": name, "design_version": version}
    try:
        started = post_train(TrainPayload(graph=graph, config=cfg))
    except HTTPException as exc:
        detail = exc.detail if isinstance(exc.detail, dict) else {"message": str(exc.detail)}
        more = "; ".join(str(e) for e in (detail.get("errors") or [])[:3])
        return {"error": detail.get("message", "Training was refused.") + (f" ({more})" if more else "")}
    job = T.JOBS[started["job"]["id"]]
    deadline = time.time() + wait
    while job.status in ("starting", "running") and time.time() < deadline:
        time.sleep(0.5)
    snap = job.snapshot()
    history = snap.get("history") or []
    losses = [row.get("val_loss") for row in history if isinstance(row.get("val_loss"), (int, float))]
    out = {"design": name, "version": version, "dataset": dataset, "status": snap["status"],
           "epoch": snap["epoch"], "epochs": snap["epochs"], "learnables": snap.get("learnables"),
           "id": snap["id"], "history": history[-3:], "best": min(losses) if losses else None,
           "notes": [str(n) for n in (snap.get("notes") or [])][-3:], "problem": snap.get("error"),
           "target": target}
    if snap["status"] in ("starting", "running"):
        out["notes"].append(f"Still training after {int(wait)} seconds; it carries on in Run history.")
    return out


agentlab.TRAINER = agent_train


# ---- the designer, as tools an agent can call ----

def _latest(name: str):
    """(graph, version) of a saved design, or (None, why)."""
    try:
        versions = _versions(name) if name else []
    except HTTPException:
        versions = []
    if not versions:
        have = ", ".join(sorted({p.stem for p in saved_dir().glob("*.json")} |
                                {p.name for p in saved_dir().iterdir() if p.is_dir()})[:15])
        return None, f"No network design called {name or '(none)'} is saved. Saved ones: {have or 'none'}."
    graph = json.loads(versions[-1]["path"].read_text())
    graph.pop("_version", None)
    return graph, versions[-1]["version"]


def _summary(graph: Dict[str, Any]) -> Dict[str, Any]:
    """What the shape checker says about a design, compactly enough for a model to read."""
    try:
        g = G.parse(graph)
        report = G.analyze(g)
    except Exception as exc:  # noqa: BLE001 - a malformed design is an answer, not a crash
        return {"ok": False, "errors": [f"{type(exc).__name__}: {exc}"]}
    nodes = g.by_id()
    layers_ = []
    for nid in report.get("order") or []:
        info = report["nodes"].get(nid, {})
        n = nodes[nid]
        layers_.append({"id": nid, "type": n.type, "params": dict(n.params or {}),
                        "out_shape": info.get("out_shape"), "learnables": info.get("learnables", 0),
                        **({"error": info["error"]} if info.get("error") else {})})
    errors = list(report.get("errors") or []) + [f"{l['id']} ({l['type']}): {l['error']}" for l in layers_ if l.get("error")]
    return {"ok": bool(report.get("ok")), "errors": errors[:8], "learnables": report.get("total_learnables", 0),
            "layers": layers_}


def _save_version(name: str, graph: Dict[str, Any]) -> int:
    graph = dict(graph, name=_safe(name))
    return save_graph(name, GraphPayload(graph=graph))["version"]


# What a model writing a network from memory tends to call things, mostly from Keras and torch.nn.
_TYPE_ALIASES = {
    "conv2d": "Conv2d", "conv2D": "Conv2d", "convolution2d": "Conv2d", "conv": "Conv2d", "convolution": "Conv2d",
    "conv1d": "Conv1d", "convolution1d": "Conv1d",
    "maxpool2d": "MaxPool2d", "maxpooling2d": "MaxPool2d", "maxpool": "MaxPool2d", "maxpooling": "MaxPool2d",
    "avgpool2d": "AvgPool2d", "averagepooling2d": "AvgPool2d", "avgpool": "AvgPool2d",
    "maxpool1d": "MaxPool1d", "maxpooling1d": "MaxPool1d",
    "globalaveragepooling2d": "GlobalAvgPool", "globalavgpool2d": "GlobalAvgPool", "globalavgpool": "GlobalAvgPool",
    "adaptiveavgpool2d": "AdaptiveAvgPool2d",
    "dense": "Linear", "linear": "Linear", "fullyconnected": "Linear", "fc": "Linear",
    "dropout": "Dropout", "dropout2d": "Dropout2d", "flatten": "Flatten",
    "batchnorm": "BatchNorm", "batchnormalization": "BatchNorm", "batchnorm2d": "BatchNorm2d",
    "batchnorm1d": "BatchNorm1d", "layernorm": "LayerNorm", "layernormalization": "LayerNorm",
}
_ACTIVATIONS = {"relu", "leaky_relu", "leakyrelu", "gelu", "silu", "swish", "tanh", "sigmoid", "elu", "softmax"}
_PARAM_ALIASES = {"kernel_size": "kernel", "pool_size": "kernel", "strides": "stride", "out_channels": "filters",
                  "channels": "filters", "num_filters": "filters", "out_features": "units", "neurons": "units",
                  "size": "units", "p": "rate", "dropout": "rate", "activation_function": "activation"}


def _normalize_layers(layers_in: List[Any]) -> Dict[str, Any]:
    """Read a layer list the way it was meant: the designer's own names for Keras and torch.nn ones.

    Returns {"layers": [...], "notes": [...]} where notes say what was read differently, so the
    model learns the names, or {"error": ...} naming a layer it could not place, with near matches.
    """
    import difflib
    known = {n.lower(): n for n in layers.REGISTRY}
    out: List[Dict[str, Any]] = []
    notes: List[str] = []
    flat = False                          # past a Flatten: normalisation is 1-d from here
    for i, raw in enumerate(layers_in):
        if not isinstance(raw, dict):
            return {"error": f"Layer {i + 1} is not an object like {{\"type\": \"Linear\", \"units\": 64}}."}
        layer = dict(raw)
        written = str(layer.pop("type", "") or layer.pop("layer", "") or "")
        key = written.replace("_", "").replace(" ", "").lower()
        if written in layers.REGISTRY:
            kind = written
        elif key in _ACTIVATIONS:
            kind, layer = "Activation", {"kind": {"leakyrelu": "leaky_relu", "swish": "silu"}.get(key, key)}
        elif key in _TYPE_ALIASES:
            kind = _TYPE_ALIASES[key]
        elif key in known:
            kind = known[key]
        else:
            names = {**known, **{a: r for a, r in _TYPE_ALIASES.items() if r in layers.REGISTRY}}
            close = list(dict.fromkeys(names[k] for k in difflib.get_close_matches(key, list(names), n=4, cutoff=0.6)))
            return {"error": f"Layer {i + 1}: there is no layer type {written!r}."
                             + (f" Did you mean {', '.join(close)}?" if close else "")
                             + " layer_catalog lists them all."}
        if kind == "BatchNorm":
            kind = "BatchNorm1d" if flat else "BatchNorm2d"
        if kind != written:
            notes.append(f"layer {i + 1}: read {written} as {kind}")
        for alias, real in _PARAM_ALIASES.items():
            if alias in layer and real not in layer:
                layer[real] = layer.pop(alias)
                notes.append(f"layer {i + 1}: read {alias} as {real}")
        if isinstance(layer.get("kernel"), (list, tuple)):
            layer["kernel"] = layer["kernel"][0]
        if isinstance(layer.get("stride"), (list, tuple)):
            layer["stride"] = layer["stride"][0]
        activation = str(layer.pop("activation", "") or "").lower()
        spec = layers.REGISTRY[kind]
        allowed = {p["name"] for p in spec.params}
        dropped = sorted(k for k in layer if k not in allowed)
        for k in dropped:
            layer.pop(k)
        if dropped:
            notes.append(f"layer {i + 1} ({kind}): ignored {', '.join(dropped)}, which it does not have")
        out.append({"type": kind, **layer})
        if kind == "Flatten":
            flat = True
        last = i == len(layers_in) - 1
        if activation and activation not in ("linear", "none", "identity"):
            if last and activation in ("softmax", "sigmoid"):
                notes.append(f"layer {i + 1}: left out the final {activation}; the loss applies it during training, "
                             "and predict.py applies it to answers")
            else:
                out.append({"type": "Activation", "kind": {"leakyrelu": "leaky_relu", "swish": "silu"}.get(activation, activation)})
                notes.append(f"layer {i + 1}: its activation {activation} became an Activation layer after it")
    return {"layers": out, "notes": notes}


def _chain(spec: Dict[str, Any]) -> Dict[str, Any]:
    """A straight stack of layers, the way a model most easily describes a network."""
    shape = spec.get("input_shape") or [8]
    shape = [int(x) for x in (shape if isinstance(shape, list) else str(shape).split(","))]
    nodes = [{"id": "in", "type": "Input", "label": "input", "params": {"shape": shape}, "x": 0, "y": 0}]
    for i, layer in enumerate(spec.get("layers") or []):
        layer = dict(layer)
        kind = str(layer.pop("type", "") or "")
        nodes.append({"id": f"l{i + 1}", "type": kind, "params": layer, "x": 0, "y": 110 * (i + 1)})
    nodes.append({"id": "out", "type": "Output", "label": "output",
                  "params": {"task": spec.get("task") or "classification"}, "x": 0, "y": 110 * (len(nodes))})
    edges = [{"id": f"e{i + 1}", "source": a["id"], "target": b["id"]} for i, (a, b) in enumerate(zip(nodes, nodes[1:]))]
    return {"name": spec.get("name") or "AgentNet", "nodes": nodes, "edges": edges}


def designer_op(op: str, args: Dict[str, Any]) -> Dict[str, Any]:
    """One operation of the network designer, for an agent. Never raises."""
    try:
        return _designer_op(op, args or {})
    except HTTPException as exc:
        detail = exc.detail if isinstance(exc.detail, dict) else {"message": str(exc.detail)}
        return {"error": detail.get("message", "Refused.")}
    except Exception as exc:  # noqa: BLE001 - the model is told, the run carries on
        return {"error": f"{type(exc).__name__}: {exc}"}


def _designer_op(op: str, args: Dict[str, Any]) -> Dict[str, Any]:
    auth.seed(auth.workspace())
    if op == "list_networks":
        out = []
        for item in list_graphs()["graphs"][:40]:
            graph, _ = _latest(item["name"])
            summary = _summary(graph) if graph else {"ok": False, "learnables": 0, "layers": []}
            ins = [l["out_shape"] for l in summary.get("layers", []) if l["type"] == "Input"]
            tasks = [l["params"].get("task") for l in summary.get("layers", []) if l["type"] == "Output"]
            out.append({"name": item["name"], "version": item["latest"], "layers": len(summary.get("layers", [])),
                        "learnables": summary.get("learnables"), "inputs": ins, "task": tasks[:1],
                        "builds": summary.get("ok")})
        return {"networks": out}
    if op == "layer_catalog":
        want = str(args.get("category") or "").strip().lower()
        out = []
        for name, spec in layers.REGISTRY.items():
            if want and spec.category.lower() != want:
                continue
            out.append({"type": name, "category": spec.category,
                        "params": {p["name"]: p.get("options") or p["default"] for p in spec.params},
                        "doc": (spec.doc or "").split(". ")[0][:140]})
        try:
            import laws
            verdicts = laws.block_verdicts()
        except Exception:  # noqa: BLE001
            verdicts = {}
        for item in out:
            v = verdicts.get(item["type"])
            if v:
                item["law_table"] = {"box": v["box"], "meaning": v["line"], "training_finds_it": v["emerges"],
                                     "building_it_in_helps": v["helps"]}
        note = "Use the type and param names exactly. Shapes exclude the batch."
        if verdicts:
            note += (" Law layers carry law_table, measured on this machine: prefer a 'keep' or 'head start' law when the "
                     "task has that structure (it adds what training does not find, or needs less data); a 'redundant' law "
                     "adds little because training finds it anyway; 'drop or rethink' did not help here; 'not measured' "
                     "has no run yet. Say which you chose and why.")
        return {"layers": out, "note": note}
    name = str(args.get("name") or "").strip()
    if op == "design_network":
        if not name:
            return {"error": "Give the network a name."}
        notes: List[str] = []
        if isinstance(args.get("graph"), dict):
            graph = args["graph"]
        else:
            read = _normalize_layers(list(args.get("layers") or []))
            if "error" in read:
                return {"saved": False, "ok": False, "errors": [read["error"]],
                        "hint": "Nothing was saved. Use the designer's layer names and design it again."}
            notes = read["notes"]
            graph = _chain({**args, "layers": read["layers"]})
        graph["name"] = name
        summary = _summary(graph)
        extra = {"read_as": notes} if notes else {}
        if not summary["ok"]:
            return {"saved": False, **summary, **extra, "hint": "Nothing was saved. Fix the errors and design it again."}
        version = _save_version(name, graph)
        return {"saved": True, "name": _safe(name), "version": version, **extra, **summary}
    graph, version = _latest(name)
    if graph is None:
        return {"error": version}
    if op == "check_network":
        return {"name": name, "version": version, **_summary(graph)}
    if op == "review_network":
        g = G.parse(graph)
        notes = assistant.review(g, G.analyze(g))
        return {"name": name, "version": version, "findings": [n.get("text") for n in notes] or ["Nothing found."]}
    if op == "package_network":
        built = _package(name, str(args.get("checkpoint") or ""))
        folder = auth.sub("exports")
        (folder / built["filename"]).write_bytes(built["bytes"])
        info = built["info"]
        try:
            acc = (info.get("metrics") or {}).get("val_accuracy") or (info.get("metrics") or {}).get("accuracy")
            files.record("model", f"Model: {info['name']}", url=f"/api/package/file/{built['filename']}", ext="zip",
                         detail=(f"{info.get('learnables'):,} parameters" if info.get("learnables") else "")
                         + (f" · accuracy {acc:.1%}" if isinstance(acc, (int, float)) else ""),
                         key=f"model-{built['filename']}")
        except Exception:  # noqa: BLE001 - the package is made either way
            pass
        return {"packaged": True, "file": built["filename"], "download": f"/api/package/file/{built['filename']}",
                "trained": info["trained"], "epochs": info["epochs"], "metrics": info["metrics"],
                "learnables": info["learnables"], "self_test": info["self_test"],
                "install": f"unzip {built['filename']} && sh {packager._slug(info['name'])}-model/install.sh"}
    if op == "edit_network":
        command = str(args.get("command") or "").strip()
        reply = assistant.handle(json.loads(json.dumps(graph)), command)
        if not reply.get("graph") or not reply.get("changed", True):
            return {"changed": False, "reply": reply.get("reply"),
                    "hint": "Commands look like: add dropout after linear, set units to 64 on l1, remove l3."}
        summary = _summary(reply["graph"])
        if not summary["ok"]:
            return {"changed": False, "reply": reply.get("reply"), **summary,
                    "hint": "The edit broke the network, so it was not saved."}
        new = _save_version(name, reply["graph"])
        return {"changed": True, "reply": reply.get("reply"), "version": new, **summary}
    return {"error": f"Unknown operation {op}."}


def agent_experiment(request: Dict[str, Any]) -> Dict[str, Any]:
    """Run a sweep, an architecture search or the review's repairs on a saved design, and wait."""
    try:
        name = str(request.get("design") or "").strip()
        graph, version = _latest(name)
        if graph is None:
            return {"error": version}
        kind = str(request.get("kind") or "sweep").strip().lower()
        if kind not in ("sweep", "search", "repair"):
            return {"error": "kind is sweep (training settings), search (wider, narrower, regularized) or repair (the review's fixes)."}
        data = _agent_data(graph, request)
        if "error" in data:
            return data
        target = data.pop("_target", None)
        if not _summary(graph)["ok"]:
            return {"error": "The design does not build with this data; check_network says why."}
        cfg = {**data, "trials": max(2, min(int(request.get("trials") or 4), 12)),
               "epochs": max(1, min(int(request.get("epochs") or 4), 50))}
        if kind == "sweep":
            cfg["vary"] = [v for v in (request.get("vary") or ["lr"]) if v in agents.SWEEP_SPACE] or ["lr"]
        study = agents.start(kind, graph, cfg)
        wait = max(5, min(float(request.get("wait") or 1200), 3600))
        deadline = time.time() + wait
        while study.status in ("planning", "running") and time.time() < deadline:
            time.sleep(0.5)
        snap = study.snapshot()
        trials = [{"label": t.get("label"), "status": t.get("status"), "score": t.get("score"),
                   "learnables": t.get("learnables"), **({"note": t["note"]} if t.get("note") else {})}
                  for t in snap["trials"]]
        out = {"design": name, "version": version, "kind": kind, "status": snap["status"], "id": snap["id"],
               "objective": snap["objective"], "trials": trials,
               "leader": (snap.get("leader") or {}).get("label"), "error": snap.get("error"), "target": target}
        leader = snap.get("leader")
        if leader and kind in ("search", "repair") and request.get("keep_winner", True) and leader.get("graph"):
            out["saved_winner_as_version"] = _save_version(name, leader["graph"])
        if snap["status"] in ("planning", "running"):
            out["note"] = f"Still running after {int(wait)} seconds; it carries on in the Agents page."
        return out
    except Exception as exc:  # noqa: BLE001
        return {"error": f"{type(exc).__name__}: {exc}"}


def _package(design: str, checkpoint: str = "") -> Dict[str, Any]:
    """Build a package for a saved design: its newest trained weights unless others are named."""
    from version import __version__
    graph = None
    if not checkpoint:
        found = packager.checkpoints_for(design)
        checkpoint = found[0]["file"] if found else ""
    if not checkpoint:
        graph, version = _latest(design)
        if graph is None:
            raise ValueError(version)
    return packager.build(design, checkpoint, graph=graph, designer_version=__version__)


agentlab.DESIGNER = designer_op
agentlab.EXPERIMENTER = agent_experiment


@app.get("/api/package/options")
def package_options(design: str):
    return {"checkpoints": packager.checkpoints_for(design)}


@app.get("/api/package")
def package_download(design: str, checkpoint: str = ""):
    try:
        built = _package(design, checkpoint)
    except ValueError as exc:
        raise HTTPException(400, detail={"message": str(exc)})
    from fastapi.responses import Response
    return Response(built["bytes"], media_type="application/zip",
                    headers={"content-disposition": f'attachment; filename="{built["filename"]}"'})


@app.get("/api/package/file/{name}")
def package_file(name: str):
    path = auth.sub("exports") / Path(name).name
    if not path.exists():
        raise HTTPException(404, detail={"message": "No package by that name."})
    return FileResponse(path, media_type="application/zip", filename=path.name)


@app.post("/api/agentlab/designer/{op}")
def agentlab_designer(op: str, body: Dict[str, Any]):
    return designer_op(op, body)


@app.post("/api/agentlab/experiment")
def agentlab_experiment(body: Dict[str, Any]):
    return agent_experiment(body)


@app.post("/api/agentlab/train-network")
def agentlab_train_network(body: Dict[str, Any]):
    return agent_train(body)


# --------------------------------------------------------------------------
# uploaded tables
# --------------------------------------------------------------------------

# --------------------------------------------------------------------------
# importing an existing model
# --------------------------------------------------------------------------

TORCHVISION_MODELS = [
    "resnet18", "resnet34", "resnet50", "resnet101", "vgg16", "vgg19",
    "alexnet", "squeezenet1_1", "densenet121", "mobilenet_v2",
    "mobilenet_v3_large", "efficientnet_b0", "regnet_y_400mf",
    "convnext_tiny", "shufflenet_v2_x1_0", "googlenet", "inception_v3",
]


class ImportPayload(BaseModel):
    arch: str = ""
    weights: str = "none"
    input_shape: List[int] = [3, 224, 224]


class CodePayload(BaseModel):
    source: str
    input_shape: List[int] = [3, 224, 224]
    entry: str = ""


class ScanPayload(BaseModel):
    root: str
    shape: str = "3,224,224"


class FolderImportPayload(BaseModel):
    root: str
    picks: List[Dict[str, Any]]        # [{file, cls, arguments, input_shape}]
    as_sheets: bool = True
    setup: str = ""


def _finish_import(graph: Dict[str, Any]) -> Dict[str, Any]:
    """Analyze what came in so the response can say what needs attention."""
    expected = graph.pop("_expected_parameters", None)
    routing = graph.pop("_routing", None)
    notes = graph.pop("_notes", [])
    g = G.parse(graph)
    report = G.analyze(g)
    problems = [v["error"] for v in report["nodes"].values() if v["error"]]

    warnings = []
    if routing:
        warnings.append(
            f"This model decides at run time which path data takes "
            f"({', '.join(routing)}). A diagram is a fixed structure, so every "
            f"branch is drawn as though it always runs — for a mixture of "
            f"experts that means all the experts appear, when the design is "
            f"that only a few of them run per token.")
    if expected is not None and report["ok"] and expected != report["total_learnables"]:
        gap = expected - report["total_learnables"]
        warnings.append(
            f"The model holds {expected:,} parameters but the diagram accounts "
            f"for {report['total_learnables']:,}, a difference of {abs(gap):,}. "
            f"That usually means a learned tensor is used in plain arithmetic "
            f"rather than through a layer — a hand-written norm's scale, for "
            f"instance — so it belongs to no node here.")

    return {
        "graph": graph,
        "notes": notes,
        "ok": report["ok"],
        "nodes": len(graph["nodes"]),
        "problems": (report["errors"] + problems)[:6],
        "problem_count": len(report["errors"]) + len(problems),
        "learnables": report["total_learnables"],
        "expected_parameters": expected,
        "warnings": warnings,
    }


def _missing_package(exc: Exception) -> Optional[str]:
    text = str(exc)
    if "torchvision" in text:
        return ("Importing an architecture by name needs torchvision, which is "
                "not installed for the interpreter running this server. "
                f"Install it with: {sys.executable} -m pip install torchvision")
    if "No module named" in text:
        return f"{text}. Install it for {sys.executable}."
    return None


@app.get("/api/import/models")
def import_models():
    return {"torchvision": TORCHVISION_MODELS}


@app.post("/api/import/torchvision")
def import_torchvision(body: ImportPayload):
    if body.arch not in TORCHVISION_MODELS:
        raise HTTPException(400, detail={"message": f"Unknown model {body.arch}."})
    try:
        graph = importer.from_torchvision(body.arch, body.weights, body.input_shape)
    except importer.ImportError_ as exc:
        raise HTTPException(400, detail={"message": str(exc)})
    except Exception as exc:  # noqa: BLE001
        raise HTTPException(400, detail={
            "message": _missing_package(exc) or f"{type(exc).__name__}: {exc}"})
    return _finish_import(graph)


@app.post("/api/scan-folder")
def scan_folder(body: ScanPayload):
    """List every nn.Module in a folder. Reads syntax trees only — nothing runs
    until a class is actually picked for import."""
    try:
        found = importer.scan_folder(body.root)
    except importer.ImportError_ as exc:
        raise HTTPException(400, detail={"message": str(exc)})
    return _with_suggestions(found, body.shape)


def _with_suggestions(found: Dict[str, Any], shape: str) -> Dict[str, Any]:
    """Fill in what to pass, where it can be worked out from the names.

    "what to pass" is a fair question to be stuck on, and the scout already
    answers it for its own imports. Leaving the person to guess while the same
    program can work it out is not a boundary worth keeping.
    """
    try:
        dims = [int(x) for x in str(shape).replace("x", ",").split(",") if x.strip()]
    except ValueError:
        dims = [3, 224, 224]
    for model in found.get("models", []):
        if model.get("foreign"):
            # No constructor argument will help: torch.fx follows PyTorch
            # tensors, and this is a different framework's module object.
            model["blocked"] = (
                f"Written in {model['foreign']}, not PyTorch. This traces "
                f"PyTorch modules, so no argument will make it import — the "
                f"source is still readable under Read a codebase.")
            continue
        wants = model.get("wants") or []
        if not wants:
            continue
        model["signature"] = ", ".join(wants)
        guess = importer.guess_arguments(wants, dims)
        model["suggested"] = (", ".join(repr(v) for v in guess)
                              if guess is not None else "")
    return found


class PlanPayload(BaseModel):
    root: str
    file: str
    cls: str
    shape: str = "3,224,224"


@app.post("/api/scan-folder/plan")
def plan_arguments(body: PlanPayload):
    """Work out what to pass, then prove it by importing with it.

    Reading a config class's fields is easy; being right about them is not. So
    the plan is tried before it is offered, and a plan that does not import is
    returned as a failure with the reason rather than as advice.
    """
    try:
        dims = [int(x) for x in body.shape.replace("x", ",").split(",") if x.strip()]
    except ValueError:
        dims = [3, 224, 224]
    try:
        plan = importer.plan_arguments(body.root, body.file, body.cls, dims)
    except importer.ImportError_ as exc:
        raise HTTPException(400, detail={"message": str(exc)})

    if not plan["args"] and not plan["setup"]:
        return {**plan, "works": False}

    try:
        built = importer.from_folder(body.root, body.file, body.cls, dims,
                                     plan["args"], plan["setup"])
    except Exception as exc:  # noqa: BLE001
        return {**plan, "works": False,
                "why": f"The plan did not import: {str(exc)[:220]} — the "
                       f"values are a guess from the field names and this one "
                       f"was wrong."}

    built.pop("_notes", None)
    expected = built.pop("_expected_parameters", 0)
    built.pop("_entry", None)
    built.pop("_routing", None)
    report = G.analyze(G.parse(built))
    counted = report.get("total_learnables", 0)
    return {**plan, "works": True,
            "layers": len(built.get("nodes", [])),
            "parameters": counted,
            "exact": bool(expected) and counted == expected,
            "torch": expected}


class RepoPayload(BaseModel):
    url: str
    refresh: bool = False


@app.post("/api/github")
def fetch_github(body: RepoPayload):
    """Download a public repository and scan it.

    Downloading and reading are safe. Nothing in it runs until a class is picked
    for import, which is the same rule as for a folder already on disk.
    """
    try:
        info = importer.fetch_repo(body.url, refresh=body.refresh)
        found = importer.scan_folder(info["root"])
    except importer.ImportError_ as exc:
        raise HTTPException(400, detail={"message": str(exc)})
    return {**found, **info}


@app.post("/api/scan-folder/tree")
def scan_tree(body: ScanPayload):
    """The scanned folder as a tree, so it can be browsed rather than re-scanned.

    Python files carry the classes found in them, so the sidebar can show which
    files actually hold models.
    """
    base = Path(body.root).expanduser()
    if not base.is_dir():
        raise HTTPException(400, detail={"message": f"{base} is not a folder."})
    try:
        found = importer.scan_folder(body.root)
    except importer.ImportError_ as exc:
        raise HTTPException(400, detail={"message": str(exc)})

    by_file: Dict[str, List[Dict[str, Any]]] = {}
    for model in found["models"]:
        by_file.setdefault(model["file"], []).append(model)
    broken = {item["file"]: item["why"] for item in found["skipped"]}

    entries = []
    for path in sorted(base.rglob("*")):
        if set(path.relative_to(base).parts) & importer.SKIP_BELOW:
            continue
        rel = str(path.relative_to(base))
        if path.is_dir():
            entries.append({"path": rel, "dir": True})
        elif path.suffix in (".py", ".json", ".yaml", ".yml", ".toml", ".txt",
                             ".md", ".cfg", ".ini"):
            entries.append({"path": rel, "dir": False,
                            "size": path.stat().st_size,
                            "models": by_file.get(rel, []),
                            "broken": broken.get(rel)})
        if len(entries) > 1200:
            break
    return {"root": str(base), "entries": entries,
            "models": len(found["models"])}


@app.post("/api/scan-folder/file")
def scan_file(body: Dict[str, Any]):
    """One file's text, for reading in the panel. Never executes anything."""
    base = Path(str(body.get("root", ""))).expanduser().resolve()
    target = (base / str(body.get("path", ""))).resolve()
    # a path that climbs out of the scanned folder is not a file of this project
    if not str(target).startswith(str(base)):
        raise HTTPException(400, detail={"message": "That is outside the folder."})
    if not target.is_file():
        raise HTTPException(404, detail={"message": "No such file."})
    if target.stat().st_size > 400_000:
        raise HTTPException(400, detail={"message": "That file is too large to show."})
    return {"path": str(target.relative_to(base)),
            "text": target.read_text(encoding="utf-8", errors="replace")}


def _failure_kind(reason: str) -> str:
    """Which sort of failure this was.

    Saying "will not trace" for every failure sends people to look at the wrong
    thing. Not being given a config is a different problem from a forward() that
    cannot be traced, and only one of them is the user's to fix.
    """
    text = reason.lower()
    if "could not be built with" in text or "missing" in text and "argument" in text:
        return "arguments"
    if "did not import" in text or "no module named" in text:
        return "module"
    if "cannot be traced" in text or "variadic" in text:
        return "trace"
    if "has no class called" in text:
        return "missing"
    return "error"


class ClassProbe(BaseModel):
    root: str
    file: str
    cls: str
    arguments: str = ""
    setup: str = ""
    input_shape: List[int] = [3, 224, 224]


def _class_source(root: str, file: str, cls: str) -> Dict[str, Any]:
    """The source of one class, found by its syntax tree rather than by guessing
    where it ends."""
    import ast

    base = Path(root).expanduser().resolve()
    target = (base / file).resolve()
    if not str(target).startswith(str(base)) or not target.is_file():
        raise HTTPException(404, detail={"message": "No such file."})
    text = target.read_text(encoding="utf-8", errors="replace")
    tree = ast.parse(text)
    for node in ast.walk(tree):
        if isinstance(node, ast.ClassDef) and node.name == cls:
            lines = text.splitlines()
            start = (node.decorator_list[0].lineno - 1
                     if node.decorator_list else node.lineno - 1)
            end = node.end_lineno or (start + 40)
            body = "\n".join(lines[start:end])
            doc = ast.get_docstring(node) or ""
            methods = [f.name for f in node.body
                       if isinstance(f, (ast.FunctionDef, ast.AsyncFunctionDef))]
            init = next((f for f in node.body if isinstance(f, ast.FunctionDef)
                         and f.name == "__init__"), None)
            signature = ""
            if init:
                args = [a.arg for a in init.args.args][1:]
                defaults = [ast.unparse(d) for d in init.args.defaults]
                pad = [""] * (len(args) - len(defaults)) + defaults
                signature = ", ".join(
                    a + (f"={d}" if d else "") for a, d in zip(args, pad))
            return {"source": body, "doc": doc, "methods": methods,
                    "signature": signature, "line": node.lineno,
                    "lines": end - start}
    raise HTTPException(404, detail={"message": f"{cls} is not in {file}."})


@app.post("/api/scan-folder/source")
def scan_source(body: ClassProbe):
    return _class_source(body.root, body.file, body.cls)


@app.post("/api/scan-folder/try")
def scan_try(body: ClassProbe):
    """Attempt one class and report how it went, without touching the canvas.

    With hundreds of classes in a library, most of which cannot be traced,
    trying one should not mean committing to it.
    """
    try:
        graph = importer.from_folder(body.root, body.file, body.cls,
                                     body.input_shape, body.arguments,
                                     body.setup)
    except importer.ImportError_ as exc:
        return {"ok": False, "reason": str(exc), "kind": _failure_kind(str(exc))}
    except Exception as exc:  # noqa: BLE001
        return {"ok": False, "reason": f"{type(exc).__name__}: {exc}",
                "kind": _failure_kind(str(exc))}

    graph.pop("_entry", None)
    notes = graph.pop("_notes", [])
    expected = graph.pop("_expected_parameters", None)
    routing = graph.pop("_routing", None)
    g, report = _analyze(graph)
    opaque = sum(1 for n in graph["nodes"] if n["type"] == "Custom")
    return {
        "ok": report["ok"],
        "kind": "" if report["ok"] else "shapes",
        "nodes": len(graph["nodes"]),
        "opaque": opaque,
        "learnables": report["total_learnables"],
        "expected": expected,
        "routing": routing,
        "reason": (report["errors"][:1] or [""])[0] if not report["ok"] else "",
        "notes": notes[:3],
    }


@app.post("/api/import/folder")
def import_folder(body: FolderImportPayload):
    """Import chosen classes from a scanned folder.

    With as_sheets, each class becomes its own sheet in a workbook — a project
    that spans several files arrives as several sheets, not one tangle.
    """
    if not body.picks:
        raise HTTPException(400, detail={"message": "Nothing was picked."})
    sheets, notes, failures = [], [], []
    for pick in body.picks:
        try:
            graph = importer.from_folder(
                body.root, pick.get("file", ""), pick.get("cls", ""),
                pick.get("input_shape") or [3, 224, 224],
                str(pick.get("arguments") or ""), body.setup)
        except importer.ImportError_ as exc:
            failures.append({"cls": pick.get("cls"), "why": str(exc)})
            continue
        graph.pop("_entry", None)
        notes.extend(f"{pick.get('cls')}: {n}" for n in graph.pop("_notes", []))
        sheets.append({"name": pick.get("cls") or f"sheet{len(sheets)+1}",
                       "nodes": graph["nodes"], "edges": graph["edges"]})
    if not sheets:
        raise HTTPException(400, detail={
            "message": "None of the picks imported. "
                       + "; ".join(f["why"] for f in failures[:2])})

    if not body.as_sheets and len(sheets) == 1:
        payload = {"name": sheets[0]["name"], "nodes": sheets[0]["nodes"],
                   "edges": sheets[0]["edges"]}
        result = _finish_import(payload)
        result["failures"] = failures
        return result

    book = {"name": Path(body.root).name or "Imported",
            "main": sheets[-1]["name"],
            "sheets": sheets}
    analysis = workbook.analyze(book)
    return {"book": book, "analysis": _book_summary(analysis),
            "notes": notes[:12], "failures": failures,
            "ok": analysis["ok"], "learnables": analysis["total_learnables"]}


def _book_summary(analysis: Dict[str, Any]) -> Dict[str, Any]:
    return {name: {"ok": r.get("ok"), "errors": r.get("errors", [])[:2],
                   "learnables": r.get("total_learnables", 0)}
            for name, r in analysis.get("sheets", {}).items()}


@app.post("/api/import/code")
def import_code(body: CodePayload):
    """Trace a module from pasted source.

    This executes the code, which is the only way to obtain a module to trace:
    no static reader can tell you what forward() does. Same trust assumption as
    the blocks and recipes folders — fine locally, not something to expose.
    """
    try:
        graph = importer.from_source(body.source, body.input_shape, body.entry)
    except importer.ImportError_ as exc:
        raise HTTPException(400, detail={"message": str(exc)})
    except Exception as exc:  # noqa: BLE001
        raise HTTPException(400, detail={"message": f"{type(exc).__name__}: {exc}"})
    entry = graph.pop("_entry", "")
    result = _finish_import(graph)
    result["entry"] = entry
    return result


@app.post("/api/import/upload")
async def import_upload(file: UploadFile = File(...), shape: str = "3,224,224"):
    name = Path(file.filename or "model").name
    target = T.UPLOADS / name
    target.write_bytes(await file.read())
    dims = [int(x) for x in re.split(r"[^0-9]+", shape) if x] or [3, 224, 224]
    try:
        if name.lower().endswith(".onnx"):
            graph = importer.from_onnx(str(target))
        elif name.lower().endswith((".pt", ".pth")):
            graph = importer.from_torch_file(str(target), dims)
        else:
            raise importer.ImportError_(
                "Upload a .onnx file, or a .pt holding the module itself.")
    except importer.ImportError_ as exc:
        raise HTTPException(400, detail={"message": str(exc)})
    except Exception as exc:  # noqa: BLE001
        raise HTTPException(400, detail={"message": f"{type(exc).__name__}: {exc}"})
    return _finish_import(graph)


# --------------------------------------------------------------------------
# talking to a trained model
# --------------------------------------------------------------------------

_LOADED: Dict[str, Any] = {}


class ChatPayload(BaseModel):
    checkpoint: str
    prompt: str = ""
    max_new_tokens: int = 200
    temperature: float = 0.8
    top_k: int = 40
    stop: str = ""


def _load_for_chat(file: str):
    """Rebuild the network a checkpoint came from and load its weights.

    Cached, because rebuilding and reloading on every message would make the
    panel feel broken even though the sampling itself is fast.
    """
    import torch

    if file in _LOADED:
        return _LOADED[file]

    path = T.CHECKPOINTS / Path(file).name
    if not path.exists():
        raise HTTPException(404, detail={"message": f"No checkpoint named {path.name}."})
    blob = torch.load(path, map_location="cpu", weights_only=False)

    vocab = blob.get("vocab")
    graph_blob = blob.get("graph") or {}
    if not graph_blob.get("nodes"):
        raise HTTPException(400, detail={
            "message": f"{path.name} was saved without its design, so the network "
                       f"cannot be rebuilt to talk to."})

    g = G.parse(graph_blob)
    report = G.analyze(g)
    if not report["ok"]:
        raise HTTPException(400, detail={
            "message": "The design stored in that checkpoint no longer analyzes cleanly."})

    model = T.build_model(codegen.to_pytorch(g, report), codegen.model_class_name(g))
    T.load_into(model, path.name)
    model.eval()

    if not vocab:
        # older checkpoints predate vocab storage; fall back to the corpus the
        # TextGenerator node points at
        nodes = g.by_id()
        gen = next((n for n in nodes.values() if n.type == "TextGenerator"), None)
        vpath = Path(G.resolved_params(gen).get("vocab_path", "")) if gen else None
        if vpath and vpath.name:
            candidate = vpath if vpath.exists() else T.UPLOADS / vpath.name
            if candidate.exists():
                vocab = json.loads(candidate.read_text())
    if not vocab:
        raise HTTPException(400, detail={
            "message": f"{path.name} carries no vocabulary, so its output cannot be "
                       f"turned back into text. Retrain on a text corpus, or point a "
                       f"TextGenerator node at the .vocab.json file."})

    inputs = [nid for nid in report["order"] if g.by_id()[nid].type == "Input"]
    block = blob.get("block") or report["nodes"][inputs[0]]["out_shape"][0]
    _LOADED.clear()                      # one model resident at a time
    _LOADED[file] = (model, vocab, int(block))
    return _LOADED[file]


@app.get("/api/chat/models")
def chat_models():
    """Checkpoints that carry a vocabulary and can therefore be talked to."""
    return {"checkpoints": [c for c in T.list_checkpoints() if c.get("chat")]}


@app.post("/api/chat")
def chat(body: ChatPayload):
    model, vocab, block = _load_for_chat(body.checkpoint)
    result = T.generate_text(
        model, vocab, block, body.prompt,
        max_new_tokens=max(1, min(int(body.max_new_tokens), 2000)),
        temperature=float(body.temperature), top_k=int(body.top_k),
        stop=body.stop)
    result["block_size"] = block
    result["vocab_size"] = len(vocab)
    return result


@app.get("/api/folder")
def describe_folder(path: str):
    try:
        return T.inspect_folder(path)
    except T.DataError as exc:
        raise HTTPException(400, detail={"message": str(exc)})


# --------------------------------------------------------------------------
# checkpoints
# --------------------------------------------------------------------------

@app.get("/api/checkpoints")
def get_checkpoints():
    return {"checkpoints": T.list_checkpoints()}


@app.get("/api/checkpoints/{file}/download")
def download_checkpoint(file: str):
    path = T.CHECKPOINTS / Path(file).name
    if not path.exists():
        raise HTTPException(404, detail={"message": "No checkpoint by that name."})
    return FileResponse(path, media_type="application/octet-stream",
                        filename=path.name)


@app.get("/api/checkpoints/{file}/graph")
def checkpoint_graph(file: str):
    """The design a checkpoint was trained from, so it can be reopened on the canvas."""
    import torch

    path = T.CHECKPOINTS / Path(file).name
    if not path.exists():
        raise HTTPException(404, detail={"message": "No checkpoint by that name."})
    blob = torch.load(path, map_location="cpu", weights_only=False)
    graph = blob.get("graph") or {}
    if not graph.get("nodes"):
        raise HTTPException(404, detail={
            "message": "That checkpoint was saved without its design."})
    return graph


@app.post("/api/checkpoints/{file}/isomorph")
def checkpoint_to_isomorph(file: str):
    """Send these weights to Isomorph's Weight space tab, where Claude can read what each part does."""
    import isomorph_link

    path = T.CHECKPOINTS / Path(file).name
    if not path.exists():
        raise HTTPException(404, detail={"message": "No checkpoint by that name."})
    try:
        return isomorph_link.send(path)
    except ConnectionError as exc:
        raise HTTPException(503, detail={"message": str(exc)})
    except ValueError as exc:
        raise HTTPException(400, detail={"message": str(exc)})


@app.delete("/api/checkpoints/{file}")
def delete_checkpoint(file: str):
    (T.CHECKPOINTS / Path(file).name).unlink(missing_ok=True)
    return {"ok": True}


@app.get("/api/datasets")
def list_datasets():
    files = sorted(p.name for p in T.UPLOADS.glob("*.csv"))
    return {"files": files}


@app.post("/api/datasets/upload")
async def upload_dataset(file: UploadFile = File(...)):
    name = Path(file.filename or "table.csv").name
    lower = name.lower()
    if not lower.endswith((".csv", ".txt")):
        raise HTTPException(400, detail={"message": "Upload a .csv table or a .txt corpus."})
    target = T.UPLOADS / name
    target.write_bytes(await file.read())
    try:
        info = T.inspect_text(name) if lower.endswith(".txt") else T.inspect_csv(name)
    except Exception as exc:  # noqa: BLE001
        target.unlink(missing_ok=True)
        raise HTTPException(400, detail={"message": f"That file would not parse: {exc}"})
    info["kind"] = "text" if lower.endswith(".txt") else "csv"
    return info


@app.get("/api/corpora")
def list_corpora():
    return {"files": sorted(p.name for p in T.UPLOADS.glob("*.txt"))}


@app.get("/api/corpora/{name}")
def describe_corpus(name: str):
    try:
        return T.inspect_text(name)
    except T.DataError as exc:
        raise HTTPException(404, detail={"message": str(exc)})


@app.get("/api/datasets/{name}")
def describe_dataset(name: str):
    try:
        return T.inspect_csv(name)
    except T.DataError as exc:
        raise HTTPException(404, detail={"message": str(exc)})


@app.delete("/api/datasets/{name}")
def delete_dataset(name: str):
    (T.UPLOADS / Path(name).name).unlink(missing_ok=True)
    return {"ok": True}


# --------------------------------------------------------------------------
# executions: every run recorded, browsable, tied to the design that made it
# --------------------------------------------------------------------------

@app.get("/api/runs")
def get_runs(design: Optional[str] = None):
    return {"runs": T.list_runs(design)}


@app.get("/api/runs/{run_id}")
def get_run(run_id: str):
    try:
        blob = T.read_run(run_id)
    except T.DataError as exc:
        raise HTTPException(404, detail={"message": str(exc)})
    # a live run's in-memory state is fresher than the last file write
    live = T.JOBS.get(run_id)
    if live:
        blob.update(live.snapshot())
    return blob


@app.get("/api/runs/{run_id}/graph")
def run_graph(run_id: str):
    """The exact design a run used, so a result can be reproduced."""
    try:
        blob = T.read_run(run_id)
    except T.DataError as exc:
        raise HTTPException(404, detail={"message": str(exc)})
    graph = blob.get("graph") or {}
    if not graph.get("nodes"):
        raise HTTPException(404, detail={
            "message": "That run was recorded without its design."})
    return graph


@app.delete("/api/runs/{run_id}")
def remove_run(run_id: str):
    T.delete_run(run_id)
    return {"ok": True}


@app.get("/api/train/{job_id}")
def get_job(job_id: str):
    job = T.JOBS.get(job_id)
    if not job:
        raise HTTPException(404, "No such training run.")
    return job.snapshot()


@app.post("/api/train/{job_id}/stop")
def stop_job(job_id: str):
    job = T.JOBS.get(job_id)
    if not job:
        raise HTTPException(404, "No such training run.")
    job.stop.set()
    return {"ok": True}


@app.get("/api/train/{job_id}/stream")
def stream_job(job_id: str):
    job = T.JOBS.get(job_id)
    if not job:
        raise HTTPException(404, "No such training run.")

    def events():
        yield f"data: {json.dumps({'kind': 'hello', **job.snapshot()})}\n\n"
        idle = 0.0
        while True:
            try:
                event = job.events.get(timeout=1.0)
            except Exception:  # noqa: BLE001 - queue.Empty
                idle += 1.0
                yield ": keep-alive\n\n"
                if job.status in ("done", "error", "stopped") and idle > 2:
                    break
                continue
            idle = 0.0
            yield f"data: {json.dumps(event)}\n\n"
            if event.get("kind") in ("finished", "error"):
                break

    return StreamingResponse(
        events(),
        media_type="text/event-stream",
        headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
    )


# --------------------------------------------------------------------------
# saved graphs
# --------------------------------------------------------------------------

def _safe(name: str) -> str:
    slug = re.sub(r"[^0-9A-Za-z._-]+", "-", name).strip("-")
    if not slug:
        raise HTTPException(400, "Give the design a name.")
    return slug[:64]


# Designs are versioned: every save writes a new file rather than overwriting,
# so a design you liked three edits ago is still there. A flat <name>.json from
# before versioning is treated as version 1 and left where it is.

def _folder(name: str) -> Path:
    return saved_dir() / _safe(name)


def _versions(name: str) -> List[Dict[str, Any]]:
    out: List[Dict[str, Any]] = []
    legacy = saved_dir() / f"{_safe(name)}.json"
    if legacy.exists():
        out.append({"version": 1, "path": legacy,
                    "saved_at": legacy.stat().st_mtime, "legacy": True})
    folder = _folder(name)
    if folder.is_dir():
        for path in folder.glob("v*.json"):
            try:
                number = int(path.stem[1:])
            except ValueError:
                continue
            out.append({"version": number, "path": path,
                        "saved_at": path.stat().st_mtime, "legacy": False})
    out.sort(key=lambda v: v["version"])
    return out


def _describe(entry: Dict[str, Any]) -> Dict[str, Any]:
    return {
        "version": entry["version"],
        "saved_at": time.strftime("%Y-%m-%d %H:%M", time.localtime(entry["saved_at"])),
    }


@app.post("/api/examples/restore")
def restore_examples():
    """Copy the shipped designs into this workspace.

    Skips any name already there, so it can never overwrite your own work.
    """
    copied = auth.restore_examples(auth.workspace())
    return {"copied": copied,
            "message": (f"Added {copied} example design{'' if copied == 1 else 's'}."
                        if copied else
                        "They are all here already, under their original names.")}


@app.get("/api/graphs")
def list_graphs():
    # deliver anything newly shipped before listing, so an example added in a
    # later version reaches workspaces that already existed
    auth.seed(auth.workspace())
    names = {p.stem for p in saved_dir().glob("*.json")}
    names |= {p.name for p in saved_dir().iterdir() if p.is_dir()}
    items = []
    for name in sorted(names):
        versions = _versions(name)
        if not versions:
            continue
        newest = versions[-1]
        items.append({
            "name": name,
            "latest": newest["version"],
            "versions": len(versions),
            "saved_at": time.strftime("%Y-%m-%d %H:%M",
                                      time.localtime(newest["saved_at"])),
        })
    return {"graphs": items}


@app.get("/api/graphs/{name}/versions")
def graph_versions(name: str):
    versions = _versions(name)
    if not versions:
        raise HTTPException(404, detail={"message": "No design saved under that name."})
    return {"name": _safe(name), "versions": [_describe(v) for v in versions],
            "latest": versions[-1]["version"]}


@app.get("/api/graphs/{name}")
def load_graph(name: str, version: Optional[int] = None):
    versions = _versions(name)
    if not versions:
        raise HTTPException(404, detail={"message": "No design saved under that name."})
    chosen = versions[-1]
    if version is not None:
        match = [v for v in versions if v["version"] == version]
        if not match:
            raise HTTPException(404, detail={
                "message": f"{_safe(name)} has no version {version}."})
        chosen = match[0]
    graph = json.loads(chosen["path"].read_text())
    graph["_version"] = chosen["version"]
    graph["_latest"] = versions[-1]["version"]
    return graph


@app.put("/api/graphs/{name}")
def save_graph(name: str, body: GraphPayload):
    """Saving always creates the next version. Nothing is overwritten."""
    folder = _folder(name)
    folder.mkdir(parents=True, exist_ok=True)
    versions = _versions(name)
    number = (versions[-1]["version"] + 1) if versions else 1
    (folder / f"v{number}.json").write_text(json.dumps(body.graph, indent=2))
    return {"ok": True, "name": _safe(name), "version": number,
            "versions": len(versions) + 1}


@app.delete("/api/graphs/{name}")
def delete_graph(name: str, version: Optional[int] = None):
    """Without a version this removes the whole design and its history."""
    if version is None:
        (saved_dir() / f"{_safe(name)}.json").unlink(missing_ok=True)
        folder = _folder(name)
        if folder.is_dir():
            for path in folder.glob("*.json"):
                path.unlink()
            folder.rmdir()
        return {"ok": True, "removed": "all"}
    for entry in _versions(name):
        if entry["version"] == version:
            entry["path"].unlink(missing_ok=True)
            return {"ok": True, "removed": version}
    raise HTTPException(404, detail={"message": f"No version {version}."})


# --------------------------------------------------------------------------
# frontend
# --------------------------------------------------------------------------

# --------------------------------------------------------------------------
# plug-in blocks
# --------------------------------------------------------------------------

# --------------------------------------------------------------------------
# guided projects
# --------------------------------------------------------------------------

@app.get("/api/projects")
def get_projects():
    return {"projects": projectloader.catalog(),
            "categories": projectloader.categories(),
            "errors": projectloader.LAST_ERRORS}


@app.get("/api/projects/suggest")
def suggest_project(q: str = ""):
    return projectloader.suggest(q)


@app.get("/api/projects/{project_id}")
def get_project(project_id: str):
    try:
        return projectloader.get(project_id)
    except KeyError:
        raise HTTPException(404, detail={"message": f"No project named {project_id}."})


@app.get("/api/recipes")
def get_recipes():
    return {"files": recipeloader.listing(), "errors": recipeloader.LAST_ERRORS,
            "recipes": recipes_sdk.catalog()}


@app.get("/api/recipes/new/{name}")
def new_recipe(name: str):
    return {"file": f"{name.lower()}.py", "source": recipeloader.scaffold(name)}


@app.get("/api/recipes/{file}")
def get_recipe(file: str):
    try:
        return {"file": file, "source": recipeloader.read(file)}
    except FileNotFoundError as exc:
        raise HTTPException(404, detail={"message": str(exc)})


@app.put("/api/recipes/{file}")
def put_recipe(file: str, body: BlockPayload):
    errors = recipeloader.write(file, body.source)
    mine = [e for e in errors if e["file"] == Path(file).name]
    return {"ok": not mine, "errors": errors, "mine": mine,
            "files": recipeloader.listing(), "recipes": recipes_sdk.catalog()}


@app.delete("/api/recipes/{file}")
def remove_recipe(file: str):
    errors = recipeloader.delete(file)
    return {"ok": True, "errors": errors, "files": recipeloader.listing(),
            "recipes": recipes_sdk.catalog()}


@app.post("/api/recipes/reload")
def reload_recipes():
    errors = recipeloader.load_all()
    return {"ok": not errors, "errors": errors, "files": recipeloader.listing(),
            "recipes": recipes_sdk.catalog()}


@app.get("/api/blocks")
def get_blocks():
    return {"files": blockloader.listing(), "errors": blockloader.LAST_ERRORS}


@app.get("/api/blocks/{file}")
def get_block(file: str):
    try:
        return {"file": file, "source": blockloader.read(file)}
    except FileNotFoundError as exc:
        raise HTTPException(404, detail={"message": str(exc)})


@app.put("/api/blocks/{file}")
def put_block(file: str, body: BlockPayload):
    errors = blockloader.write(file, body.source)
    mine = [e for e in errors if e["file"] == Path(file).name]
    return {"ok": not mine, "errors": errors, "mine": mine,
            "files": blockloader.listing(), "layers": catalog()}


@app.delete("/api/blocks/{file}")
def remove_block(file: str):
    errors = blockloader.delete(file)
    return {"ok": True, "errors": errors, "files": blockloader.listing(),
            "layers": catalog()}


@app.post("/api/blocks/reload")
def reload_blocks():
    errors = blockloader.load_all()
    return {"ok": not errors, "errors": errors, "files": blockloader.listing(),
            "layers": catalog()}


@app.get("/api/blocks/new/{name}")
def new_block(name: str):
    return {"file": f"{name.lower()}.py", "source": blockloader.scaffold(name)}


# --------------------------------------------------------------------------
# workspace preferences: where the panels sit and how big they are
# --------------------------------------------------------------------------

def prefs_file() -> Path:
    return auth.workspace() / "prefs.json"


@app.get("/api/prefs")
def get_prefs():
    if not prefs_file().exists():
        return {}
    try:
        return json.loads(prefs_file().read_text())
    except Exception:  # noqa: BLE001 - a corrupt file should not block the app
        return {}


@app.put("/api/prefs")
def put_prefs(body: Dict[str, Any]):
    """Stored on the server rather than in the browser, so the arrangement
    follows the project rather than the machine that opened it."""
    prefs_file().write_text(json.dumps(body, indent=1))
    return {"ok": True}


MOBILE_FILE = FRONTEND_FILE.parent / "mobile.html"


@app.get("/m", response_class=HTMLResponse)
def mobile():
    """Muse on a phone: ask, approve, read the inbox. Sign-in is the same as the full app's."""
    return FileResponse(MOBILE_FILE, headers={"Cache-Control": "no-cache"})


@app.get("/m/manifest.json")
def mobile_manifest():
    return JSONResponse({"name": "Muse", "short_name": "Muse", "start_url": "/m", "display": "standalone",
                         "background_color": "#f6f5f1", "theme_color": "#1f3a5f",
                         "icons": [{"src": "/m/icon.svg", "sizes": "any", "type": "image/svg+xml"}]})


@app.get("/m/icon.svg")
def mobile_icon():
    svg = ('<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 64 64"><rect width="64" height="64" rx="14" '
           'fill="#1f3a5f"/><path d="M16 46V18l16 16 16-16v28" fill="none" stroke="#f6f5f1" stroke-width="6" '
           'stroke-linecap="round" stroke-linejoin="round"/></svg>')
    return Response(svg, media_type="image/svg+xml")


@app.get("/", response_class=HTMLResponse)
def index():
    if FRONTEND_FILE.exists():
        return FileResponse(FRONTEND_FILE)
    looked = "\n".join(
        f"  {p}" for p in [
            HERE.parent / "frontend" / "index.html",
            HERE / "frontend" / "index.html",
            HERE / "index.html",
            HERE.parent / "index.html",
        ]
    )
    return HTMLResponse(
        "<pre style='font:13px ui-monospace;padding:28px;line-height:1.6'>"
        "index.html was not found.\n\n"
        f"main.py is running from:\n  {HERE}\n\n"
        f"Looked for the page at:\n{looked}\n\n"
        "Put index.html in one of those places and reload. The API is already "
        "up — /health and /api/catalog work.</pre>",
        status_code=503,
    )


# --------------------------------------------------------------------------
# accounts
# --------------------------------------------------------------------------

OPEN_PATHS = ("/api/auth/", "/health", "/favicon", "/api/app/hello", "/api/app/claim")


@app.middleware("http")
async def gate(request: Request, call_next):
    """Refuse API calls without a session, once accounts exist.

    With no accounts registered this does nothing, so an install that never
    wanted accounts is unaffected.
    """
    path = request.url.path
    ip, way = security.origin(request)
    if path.startswith("/mcp/"):
        # the Claude connector: its own secret address is its key; nothing else is let through this way
        import connector
        if request.method != "POST" or not connector.allowed(path[len("/mcp/"):].strip("/")):
            return JSONResponse({"detail": {"message": "Not found."}}, status_code=404)
        return await call_next(request)
    if way == "cloudflare" and not security.public_on():
        # the public address is turned off: nothing that came through the Cloudflare tunnel gets in
        return JSONResponse({"detail": {"message": "This address is turned off. Use Tailscale."}}, status_code=403)
    if (auth.enabled() and path.startswith("/api/") and request.method != "OPTIONS"   # a CORS preflight carries no sign-in
            and not path.startswith(OPEN_PATHS)
            and not auth.request_user(request.cookies, request.headers)):
        return JSONResponse({"detail": {"message": "Sign in first.",
                                        "auth": True}}, status_code=401)
    response = await call_next(request)
    # no other site may frame these pages, guess their types, or be told where they were
    response.headers.setdefault("X-Frame-Options", "DENY")
    response.headers.setdefault("X-Content-Type-Options", "nosniff")
    response.headers.setdefault("Referrer-Policy", "same-origin")
    if way == "cloudflare":
        response.headers.setdefault("Strict-Transport-Security", "max-age=31536000")
    return response


class Credentials(BaseModel):
    name: str
    password: str
    code: Optional[str] = None


def _cookie(response: Response, request: Request, token: str) -> None:
    https = request.url.scheme == "https" or request.headers.get("x-forwarded-proto") == "https" \
        or security.origin(request)[1] in ("cloudflare", "tailscale")
    response.set_cookie(auth.SESSION_COOKIE, token, httponly=True, samesite="lax", secure=https,
                        max_age=auth.SESSION_DAYS * 86400)


class PasswordChange(BaseModel):
    old: str
    new: str


@app.get("/api/auth/me")
def auth_me():
    return {**auth.whoami(), "signups_open": auth.signups_open()}


class SignupSwitch(BaseModel):
    open: bool


@app.post("/api/auth/signups")
def auth_signups(body: SignupSwitch):
    if auth.enabled() and not auth.current():
        raise HTTPException(401, detail={"message": "Sign in first."})
    return auth.set_signups(body.open)


# --------------------------------------------------------------------------
# the Saathi app: a phone signs in once with a pairing code, then with its own token
# --------------------------------------------------------------------------

class AppClaim(BaseModel):
    code: str
    device: str = "Phone"


class AppPushToken(BaseModel):
    token: str


@app.get("/api/app/hello")
def app_hello():
    """What the app checks first: is this a Deep Network Designer, and does it need pairing."""
    return {"app": "dnn-designer", "version": __version__, "accounts": auth.enabled()}


@app.post("/api/app/pair")
def app_pair(request: Request):
    name = auth.current()
    if auth.enabled() and not name:
        raise HTTPException(401, detail={"message": "Sign in first."})
    if not auth.enabled():
        raise HTTPException(400, detail={"message": "Create an account first (Settings → Accounts): a phone signs in "
                                                    "to an account."})
    code = auth.pair_code(name)
    return {**code, "server": push.config()["public_url"] or str(request.base_url).rstrip("/"), "user": name}


@app.post("/api/app/claim")
def app_claim(body: AppClaim, request: Request):
    ip, way = security.origin(request)
    key = [f"claim:{ip}"]
    if security.locked(key, security.CLAIM_WINDOW, security.CLAIM_LIMIT):
        raise HTTPException(429, detail={"message": "Too many wrong pairing codes. Wait 15 minutes."})
    try:
        out = auth.claim(body.code, body.device)
    except ValueError as exc:
        security.fail(key)
        if security.locked(key, security.CLAIM_WINDOW, security.CLAIM_LIMIT):
            security.log("", False, ip, way, "locked out after wrong pairing codes")
        raise HTTPException(400, detail={"message": str(exc)})
    security.log(out.get("user", ""), True, ip, way, f"paired a phone: {body.device[:30]}")
    return out


@app.post("/api/app/push-token")
def app_push_token(body: AppPushToken, request: Request):
    bearer = (request.headers.get("authorization") or "")[7:].strip()
    if not re.fullmatch(r"(Exponent|Expo)PushToken\[[\w\-]+\]", body.token.strip()):
        raise HTTPException(400, detail={"message": "That is not an Expo push token."})
    if not auth.touch_device(bearer, push=body.token.strip()):
        raise HTTPException(401, detail={"message": "Only a paired phone can register for notifications."})
    return {"ok": True}


@app.get("/api/app/devices")
def app_devices():
    return {"devices": auth.devices_of(auth.current())}


@app.delete("/api/app/devices/{device_id}")
def app_device_forget(device_id: str):
    try:
        return auth.forget_device(auth.current(), device_id)
    except KeyError:
        raise HTTPException(404, detail={"message": "No such phone."})


@app.post("/api/auth/register")
def auth_register(body: Credentials, response: Response):
    first = not auth.enabled()
    if not auth.signups_open():
        raise HTTPException(403, detail={"message": "New accounts are closed on this computer. Someone signed in can "
                                                    "open them in Settings → Accounts."})
    try:
        auth.register(body.name, body.password)
    except ValueError as exc:
        raise HTTPException(400, detail={"message": str(exc)})
    token = auth.open_session(body.name.strip().lower())
    response.set_cookie(auth.SESSION_COOKIE, token, httponly=True,
                        samesite="lax", max_age=auth.SESSION_DAYS * 86400)
    auth.set_current(body.name.strip().lower())
    return {"ok": True, "user": body.name.strip().lower(), "first": first,
            "workspace": str(auth.workspace())}


@app.post("/api/auth/login")
def auth_login(body: Credentials, request: Request, response: Response):
    name = (body.name or "").strip().lower()
    ip, way = security.origin(request)
    keys = [f"ip:{ip}", f"name:{name}"]
    wait = security.locked(keys)
    if wait:
        security.log(name, False, ip, way, "refused: locked out")
        raise HTTPException(429, detail={"message": f"Too many wrong tries. Try again in {wait} minute"
                                                    f"{'' if wait == 1 else 's'}."})
    if not auth.check(name, body.password):
        security.fail(keys)
        now_locked = security.locked(keys)
        security.log(name, False, ip, way, "locked out after wrong passwords" if now_locked else "wrong password")
        raise HTTPException(401, detail={"message": "That name and password do "
                                                    "not match an account."})
    if security.status(name)["on"]:
        if not body.code:
            raise HTTPException(401, detail={"message": "Enter the 6-digit code from your authenticator app.",
                                             "need_code": True})
        if not security.verify(name, body.code):
            security.fail(keys)
            now_locked = security.locked(keys)
            security.log(name, False, ip, way, "locked out after wrong codes" if now_locked else "wrong code")
            raise HTTPException(401, detail={"message": "That code does not match. Use the newest one.",
                                             "need_code": True})
    security.clear(keys)
    security.log(name, True, ip, way, "signed in")
    _cookie(response, request, auth.open_session(name))
    return {"ok": True, "user": name}


class TwoFactorCode(BaseModel):
    code: str
    password: Optional[str] = None


class PublicSwitch(BaseModel):
    on: bool


def _me() -> str:
    name = auth.current()
    if not name:
        raise HTTPException(401, detail={"message": "Sign in first."})
    return name


@app.get("/api/auth/security")
def auth_security():
    """Two-factor, the public address, and the latest sign-ins."""
    name = _me()
    return {"two_factor": security.status(name), "public": security.public_on(), "signins": security.recent(30)}


@app.post("/api/auth/2fa/setup")
def auth_2fa_setup():
    return security.setup(_me())


@app.post("/api/auth/2fa/confirm")
def auth_2fa_confirm(body: TwoFactorCode):
    try:
        return security.confirm(_me(), body.code)
    except ValueError as exc:
        raise HTTPException(400, detail={"message": str(exc)})


@app.post("/api/auth/2fa/disable")
def auth_2fa_disable(body: TwoFactorCode):
    try:
        return security.disable(_me(), body.password or "", body.code)
    except ValueError as exc:
        raise HTTPException(400, detail={"message": str(exc)})


@app.post("/api/auth/public")
def auth_public(body: PublicSwitch, request: Request):
    _me()
    if not body.on and security.origin(request)[1] == "cloudflare":
        raise HTTPException(400, detail={"message": "You are using the public address right now: turn it off from "
                                                    "this Mac or over Tailscale, or you would lock yourself out."})
    return security.set_public(body.on)


@app.post("/api/auth/logout")
def auth_logout(request: Request, response: Response):
    auth.close_session(request.cookies.get(auth.SESSION_COOKIE) or "")
    response.delete_cookie(auth.SESSION_COOKIE)
    return {"ok": True}


@app.post("/api/auth/password")
def auth_password(body: PasswordChange):
    name = auth.current()
    if not name:
        raise HTTPException(401, detail={"message": "Sign in first."})
    try:
        auth.change_password(name, body.old, body.new)
    except ValueError as exc:
        raise HTTPException(400, detail={"message": str(exc)})
    return {"ok": True, "message": "Password changed. Other sessions were signed out."}


@app.get("/health")
def health():
    return {"ok": True, "version": __version__}
