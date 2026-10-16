"""Read-only view over what the daily pipeline left behind.

Everything here parses files the pipeline already writes -- no new schema, no
database, and no changes to the pipeline itself. That is deliberate: an ops
view that needs the thing it monitors to cooperate stops working exactly when
you need it. Nothing here imports a pipeline runtime module either, so a run
that dies at import time is still fully inspectable.

Sources:
    logs/errors.log                  structured records; run boundaries, calls
    logs/scheduled.log               exit codes from the Task Scheduler wrapper
    outputs/{articles,scripts}       artifacts, for the retroactive audit
    vector_index/recent_topics.json  dedup memory
    nim_client.py                    MODEL_POOL, read via ast (never imported)
"""
from __future__ import annotations

import ast
import json
import re
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from statistics import median

ROOT = Path(__file__).resolve().parent
LOG_ERRORS = ROOT / "logs" / "errors.log"
LOG_SCHEDULED = ROOT / "logs" / "scheduled.log"
ARTICLES = ROOT / "outputs" / "articles"
SCRIPTS = ROOT / "outputs" / "scripts"
RECENT_TOPICS = ROOT / "vector_index" / "recent_topics.json"
NIM_SOURCE = ROOT / "nim_client.py"


# --------------------------- structured log ---------------------------------

# Tracebacks and wrapped messages continue onto unprefixed lines, so a line
# only starts a new record if it opens with a timestamp.
_RECORD = re.compile(
    r"^(?P<ts>\d{4}-\d{2}-\d{2}T\d{2}:\d{2}:\d{2}) \| (?P<level>\w+) \| "
    r"(?P<where>[\w.]+) \| (?P<msg>.*)$"
)


@dataclass
class LogRecord:
    ts: datetime
    level: str
    where: str
    msg: str


def read_records() -> list[LogRecord]:
    """Parse errors.log into records, folding continuation lines into the last.

    Read with errors='replace': runs from before PYTHONIOENCODING was set wrote
    mojibake em-dashes, and an ops tool that crashes on its own history is
    worse than one that shows a replacement character.
    """
    if not LOG_ERRORS.exists():
        return []
    out: list[LogRecord] = []
    with LOG_ERRORS.open(encoding="utf-8", errors="replace") as fh:
        for line in fh:
            line = line.rstrip("\n")
            m = _RECORD.match(line)
            if m:
                out.append(LogRecord(
                    ts=datetime.strptime(m["ts"], "%Y-%m-%dT%H:%M:%S"),
                    level=m["level"], where=m["where"], msg=m["msg"],
                ))
            elif out and line.strip():
                out[-1].msg += "\n" + line
    return out


# ----------------------------- model calls ----------------------------------

_CALL = re.compile(
    r"NIM call: (?P<model>\S+) \(task=(?P<task>\w+), timeout=(?P<budget>[\d.]+)s\)"
)
_OK = re.compile(
    r"NIM success: (?P<model>\S+) \(task=(?P<task>\w+), (?P<chars>\d+) chars\)"
)
_FAIL = re.compile(
    r"NIM failed on (?P<model>\S+) \(task=(?P<task>\w+)\) after (?P<elapsed>[\d.]+)s "
    r"of a (?P<budget>[\d.]+)s budget: (?P<detail>.*)", re.S
)
# The gate added 2026-08-31. Zero occurrences so far -- showing that is the point.
_UNUSABLE = re.compile(r"NIM unusable output from (?P<model>\S+): (?P<detail>.*)", re.S)


@dataclass
class ModelCall:
    ts: datetime
    model: str
    task: str
    budget: float | None = None
    outcome: str = "pending"          # pending | success | failed | unusable
    elapsed: float | None = None
    chars: int | None = None
    detail: str = ""

    @property
    def over_budget(self) -> bool:
        return bool(self.budget and self.elapsed and self.elapsed > self.budget)

    @property
    def wasted(self) -> float:
        """Seconds spent on a call that produced nothing publishable."""
        if self.outcome in ("failed", "unusable"):
            return self.elapsed or 0.0
        return 0.0

    @property
    def short_model(self) -> str:
        return self.model.split("/")[-1]

    @property
    def short_detail(self) -> str:
        return self.detail.split("\n")[0][:120]


# -------------------------------- runs --------------------------------------

_STARTED = "=== WorldPulse pipeline started ==="
_COMPLETED = re.compile(
    r"pipeline completed successfully(?:.*?(\d+)/(\d+) topics generated)?"
)
_NO_CONTENT = re.compile(r"Pipeline generated no content")
_TOPIC = re.compile(r"Generating article \+ script for '(?P<topic>.*)'\.\.\.")


@dataclass
class Run:
    started: datetime
    ended: datetime | None = None
    topics_done: int | None = None
    topics_tried: int | None = None
    exit_code: int | None = None
    calls: list[ModelCall] = field(default_factory=list)
    problems: list[LogRecord] = field(default_factory=list)
    topics: list[str] = field(default_factory=list)

    @property
    def duration(self) -> float | None:
        return (self.ended - self.started).total_seconds() if self.ended else None

    @property
    def wasted(self) -> float:
        return sum(c.wasted for c in self.calls)

    @property
    def status(self) -> str:
        """What actually happened, in one word.

        'ok' is deliberately narrow. A run that exits 0 having generated
        nothing is 'empty', not ok -- that case published no content and still
        reported success, which is the hole this dashboard exists to close.
        'degraded' means it worked but burned a minute or more on dead calls.
        """
        if self.exit_code == 1:
            return "failed"
        if self.ended is None:
            return "incomplete"
        if not self.topics_done:
            return "empty"
        if any(c.outcome == "unusable" for c in self.calls):
            return "gated"
        if self.wasted >= 60:
            return "degraded"
        return "ok"

    @property
    def key(self) -> str:
        return self.started.strftime("%Y%m%dT%H%M%S")


def _attach_exit_codes(runs: list[Run]) -> None:
    """Fold the wrapper's exit codes onto the runs they belong to.

    scheduled.log only records runs launched by Task Scheduler, and stamps its
    header *before* python starts -- model loading puts 10-20s between that
    stamp and the pipeline's own start line. Runs launched by hand appear in
    errors.log only and keep exit_code None rather than borrowing a neighbour's.
    """
    if not LOG_SCHEDULED.exists():
        return
    header = re.compile(
        r"^={20} \w{3} (\d{2}/\d{2}/\d{4})\s+(\d{1,2}:\d{2}:\d{2})\.\d+ ={20}$"
    )
    exit_re = re.compile(r"^---- exit code: (\d+) ----$")
    blocks: list[tuple[datetime, int | None]] = []
    pending: datetime | None = None
    with LOG_SCHEDULED.open(encoding="utf-8", errors="replace") as fh:
        for line in fh:
            line = line.rstrip("\n")
            m = header.match(line)
            if m:
                if pending is not None:
                    blocks.append((pending, None))   # launched, never finished
                pending = datetime.strptime(
                    f"{m[1]} {m[2]}", "%m/%d/%Y %H:%M:%S"
                )
                continue
            m = exit_re.match(line)
            if m and pending is not None:
                blocks.append((pending, int(m[1])))
                pending = None
    if pending is not None:
        blocks.append((pending, None))

    for stamp, code in blocks:
        for run in runs:
            if 0 <= (run.started - stamp).total_seconds() < 300:
                run.exit_code = code
                break


def _close_call(run, open_calls, model, task, ts):
    """Find the in-flight call for this model, or synthesise one."""
    call = open_calls.pop((model, task), None)
    if call is None:
        for key in list(open_calls):
            if key[0] == model:
                call = open_calls.pop(key)
                break
    if call is None:
        call = ModelCall(ts=ts, model=model, task=task)
        run.calls.append(call)
    return call


def build_runs(records: list[LogRecord] | None = None) -> list[Run]:
    """Group log records into runs, newest first."""
    records = read_records() if records is None else records
    runs: list[Run] = []
    open_calls: dict[tuple[str, str], ModelCall] = {}

    for rec in records:
        if rec.msg.startswith(_STARTED):
            runs.append(Run(started=rec.ts))
            open_calls.clear()
            continue
        if not runs:
            continue                     # activity before the first start marker
        run = runs[-1]

        m = _CALL.search(rec.msg)
        if m:
            call = ModelCall(ts=rec.ts, model=m["model"], task=m["task"],
                             budget=float(m["budget"]))
            run.calls.append(call)
            open_calls[(m["model"], m["task"])] = call
        elif (m := _OK.search(rec.msg)):
            call = _close_call(run, open_calls, m["model"], m["task"], rec.ts)
            call.outcome, call.chars = "success", int(m["chars"])
            call.elapsed = (rec.ts - call.ts).total_seconds()
        elif (m := _FAIL.search(rec.msg)):
            call = _close_call(run, open_calls, m["model"], m["task"], rec.ts)
            call.outcome, call.detail = "failed", m["detail"]
            call.elapsed, call.budget = float(m["elapsed"]), float(m["budget"])
        elif (m := _UNUSABLE.search(rec.msg)):
            call = _close_call(run, open_calls, m["model"], "?", rec.ts)
            call.outcome, call.detail = "unusable", m["detail"]
            if call.elapsed is None:
                call.elapsed = (rec.ts - call.ts).total_seconds()
        elif (m := _TOPIC.search(rec.msg)):
            run.topics.append(m["topic"])
        elif "pipeline completed successfully" in rec.msg:
            run.ended = rec.ts
            m = _COMPLETED.search(rec.msg)
            if m and m[1]:
                run.topics_done, run.topics_tried = int(m[1]), int(m[2])
            else:
                run.topics_done = run.topics_done or len(run.topics)
        elif _NO_CONTENT.search(rec.msg):
            run.ended, run.topics_done = rec.ts, 0

        if rec.level in ("ERROR", "CRITICAL"):
            run.problems.append(rec)

    _attach_exit_codes(runs)
    return list(reversed(runs))


# --------------------------- model scorecard --------------------------------

@dataclass
class ModelStat:
    model: str
    calls: int = 0
    ok: int = 0
    failed: int = 0
    unusable: int = 0
    timeouts: int = 0
    over_budget: int = 0
    wasted: float = 0.0
    latencies: list[float] = field(default_factory=list)
    tasks: set = field(default_factory=set)

    @property
    def success_rate(self) -> float:
        return self.ok / self.calls if self.calls else 0.0

    @property
    def median_ok(self) -> float | None:
        return median(self.latencies) if self.latencies else None

    @property
    def short_model(self) -> str:
        return self.model.split("/")[-1]


def model_stats(runs: list[Run], limit: int | None = None) -> list[ModelStat]:
    """Aggregate per model. `limit` restricts to the N most recent runs.

    Synthetic models are dropped. Verifying the output gate on 2026-08-31 drove
    a stubbed client under the name 'test/model', and those calls landed in the
    same log as production traffic -- counting them would put fabricated
    failures in a scorecard whose whole job is to be trusted.
    """
    stats: dict[str, ModelStat] = {}
    for run in (runs[:limit] if limit else runs):
        for c in run.calls:
            if c.model.startswith("test/"):
                continue
            s = stats.setdefault(c.model, ModelStat(model=c.model))
            s.calls += 1
            s.tasks.add(c.task)
            s.wasted += c.wasted
            if c.outcome == "success":
                s.ok += 1
                if c.elapsed is not None:
                    s.latencies.append(c.elapsed)
            elif c.outcome == "unusable":
                s.unusable += 1
            elif c.outcome == "failed":
                s.failed += 1
                if "Timeout" in c.detail or "timed out" in c.detail:
                    s.timeouts += 1
            if c.over_budget:
                s.over_budget += 1
    return sorted(stats.values(), key=lambda s: (-s.wasted, -s.calls))


# ----------------------------- output audit ---------------------------------

# The same tells the generator verification uses. A published file matching one
# of these in its opening is a reasoning trace, not an article.
TELLS = (
    "we need to", "we must", "let's draft", "here's a thinking process",
    "the user wants", "paragraph 1:", "check word count", "1.  **analyze",
    "first, i should", "okay, so the user", "let me start by",
)
SPEC = {"article": (400, 600), "script": (0, 200)}


@dataclass
class Output:
    path: Path
    date: str
    slug: str
    kind: str
    is_original: bool
    words: int
    chars: int
    tells: list[str]

    @property
    def in_spec(self) -> bool:
        lo, hi = SPEC[self.kind]
        return lo <= self.words <= hi

    @property
    def verdict(self) -> str:
        if self.tells:
            return "leaked"
        return "ok" if self.in_spec else "out-of-spec"

    @property
    def key(self) -> str:
        return self.path.name


def _read_output(path: Path, kind: str) -> Output:
    text = path.read_text(encoding="utf-8", errors="replace")
    stem = path.stem
    if stem.endswith("_script"):
        stem = stem[: -len("_script")]
    is_original = stem.endswith("_original")
    if is_original:
        stem = stem[: -len("_original")]
    date, _, slug = stem.partition("_")
    head = text[:1500].lower()
    return Output(
        path=path, date=date, slug=slug, kind=kind, is_original=is_original,
        words=len(text.split()), chars=len(text),
        tells=[t for t in TELLS if t in head],
    )


def read_outputs(include_originals: bool = False) -> list[Output]:
    """Every generated artifact, newest first.

    `_original` files are the pre-humanizer copies of the same generation, so
    they double every row without adding a distinct outcome. Off by default.
    """
    out: list[Output] = []
    for folder, kind in ((ARTICLES, "article"), (SCRIPTS, "script")):
        if folder.exists():
            out.extend(_read_output(p, kind) for p in folder.glob("*.md"))
    if not include_originals:
        out = [o for o in out if not o.is_original]
    return sorted(out, key=lambda o: (o.date, o.kind, o.slug), reverse=True)


def find_output(name: str) -> Output | None:
    for o in read_outputs(include_originals=True):
        if o.key == name:
            return o
    return None


# -------------------------- config + dedup state ----------------------------

def _literal_from_source(name: str) -> dict:
    """Pull a literal assignment out of nim_client.py without importing it.

    Importing would pull in openai and the whole config chain, so a dashboard
    built to diagnose a broken environment would fail to start in one.
    """
    if not NIM_SOURCE.exists():
        return {}
    tree = ast.parse(NIM_SOURCE.read_text(encoding="utf-8", errors="replace"))
    for node in tree.body:
        targets: list = []
        if isinstance(node, ast.AnnAssign):
            targets = [node.target]
        elif isinstance(node, ast.Assign):
            targets = node.targets
        for t in targets:
            if isinstance(t, ast.Name) and t.id == name and node.value is not None:
                try:
                    return ast.literal_eval(node.value)
                except ValueError:
                    return {}
    return {}


def model_pool() -> dict:
    return _literal_from_source("MODEL_POOL")


def reasoning_toggles() -> dict:
    return _literal_from_source("_MODEL_EXTRA_BODY")


def recent_topics() -> list:
    if not RECENT_TOPICS.exists():
        return []
    try:
        return json.loads(RECENT_TOPICS.read_text(encoding="utf-8"))
    except (json.JSONDecodeError, OSError):
        return []
