"""WorldPulse ops dashboard -- did the run work, and was the output real?

Run it:
    .venv\\Scripts\\python.exe ops_dashboard.py          # http://127.0.0.1:8787

Read-only by design. Every page renders from files the pipeline already writes
(see ops_data), so this cannot corrupt a run, and it keeps working when the
pipeline itself is too broken to import.

Four views, in the order you actually need them:
    /          runs      did it run, and did it produce anything
    /models    models    which model is costing you, and how much
    /outputs   audit     is what shipped an article or a reasoning trace
    /config    config    the pool and toggles currently on disk
"""
from __future__ import annotations

import html
from datetime import datetime

import uvicorn
from fastapi import FastAPI
from fastapi.responses import HTMLResponse, RedirectResponse

import ops_data as data

app = FastAPI(title="WorldPulse Ops", docs_url=None, redoc_url=None)

# Status -> (label colour, meaning shown on hover). 'ok' is narrow on purpose;
# see Run.status for why 'empty' and 'degraded' are not folded into it.
STATUS = {
    "ok":         ("#3fb950", "generated content, no significant dead time"),
    "degraded":   ("#d29922", "worked, but burned 60s+ on calls that returned nothing"),
    "gated":      ("#58a6ff", "the output gate rejected a reasoning trace and recovered"),
    "empty":      ("#d29922", "exited clean having generated nothing"),
    "failed":     ("#f85149", "non-zero exit"),
    "incomplete": ("#8b949e", "started and never logged an ending"),
}

CSS = """
*{box-sizing:border-box}
body{margin:0;background:#0d1117;color:#c9d1d9;
     font:14px/1.55 ui-sans-serif,-apple-system,Segoe UI,system-ui,sans-serif}
a{color:#58a6ff;text-decoration:none}
a:hover{text-decoration:underline}
header{border-bottom:1px solid #21262d;padding:18px 28px;display:flex;
       align-items:baseline;gap:26px;flex-wrap:wrap;background:#010409}
header h1{margin:0;font-size:15px;letter-spacing:.14em;text-transform:uppercase;
          color:#e6edf3;font-weight:600}
nav{display:flex;gap:20px}
nav a{color:#8b949e;font-size:13px}
nav a.on{color:#e6edf3;border-bottom:2px solid #58a6ff;padding-bottom:3px}
main{padding:26px 28px;max-width:1180px}
h2{font-size:13px;letter-spacing:.1em;text-transform:uppercase;color:#8b949e;
   margin:34px 0 12px;font-weight:600}
h2:first-child{margin-top:0}
.cards{display:grid;grid-template-columns:repeat(auto-fit,minmax(168px,1fr));gap:12px}
.card{background:#161b22;border:1px solid #21262d;border-radius:8px;padding:14px 16px}
.card .n{font-size:26px;font-weight:600;color:#e6edf3;
         font-variant-numeric:tabular-nums;line-height:1.2}
.card .l{font-size:11px;letter-spacing:.07em;text-transform:uppercase;
         color:#8b949e;margin-top:3px}
.card .s{font-size:12px;color:#6e7681;margin-top:5px}
.wrap{overflow-x:auto;border:1px solid #21262d;border-radius:8px;background:#161b22}
table{border-collapse:collapse;width:100%;font-size:13px}
th{text-align:left;font-size:11px;letter-spacing:.07em;text-transform:uppercase;
   color:#8b949e;padding:10px 14px;border-bottom:1px solid #21262d;
   background:#0d1117;font-weight:600;white-space:nowrap}
td{padding:9px 14px;border-bottom:1px solid #1c2128;vertical-align:top}
tr:last-child td{border-bottom:0}
tr:hover td{background:#1c2128}
.num{text-align:right;font-variant-numeric:tabular-nums;
     font-family:ui-monospace,SFMono-Regular,Consolas,monospace}
.mono{font-family:ui-monospace,SFMono-Regular,Consolas,monospace;font-size:12px}
.pill{display:inline-block;padding:1px 9px;border-radius:999px;font-size:11px;
      font-weight:600;letter-spacing:.03em}
.muted{color:#6e7681}
.bad{color:#f85149}
.warn{color:#d29922}
.good{color:#3fb950}
.note{background:#161b22;border:1px solid #21262d;border-left:3px solid #d29922;
      border-radius:6px;padding:13px 16px;margin:16px 0;font-size:13px;color:#8b949e}
.note b{color:#e6edf3}
pre{white-space:pre-wrap;word-wrap:break-word;background:#161b22;
    border:1px solid #21262d;border-radius:8px;padding:16px;font-size:12.5px;
    line-height:1.65;color:#c9d1d9;overflow-x:auto}
.bar{height:4px;background:#21262d;border-radius:2px;overflow:hidden;
     margin-top:5px;min-width:70px}
.bar i{display:block;height:100%}
"""


def esc(s) -> str:
    return html.escape(str(s))


def page(title: str, active: str, body: str) -> HTMLResponse:
    nav = "".join(
        f'<a href="{href}" class="{"on" if key == active else ""}">{label}</a>'
        for key, href, label in (
            ("runs", "/", "Runs"), ("models", "/models", "Models"),
            ("outputs", "/outputs", "Outputs"), ("config", "/config", "Config"),
        )
    )
    return HTMLResponse(
        f"<!doctype html><html><head><meta charset='utf-8'>"
        f"<meta name='viewport' content='width=device-width,initial-scale=1'>"
        f"<title>{esc(title)} · WorldPulse Ops</title><style>{CSS}</style>"
        f"</head><body><header><h1>WorldPulse Ops</h1><nav>{nav}</nav>"
        f"<span class='muted' style='margin-left:auto;font-size:12px'>"
        f"{datetime.now():%d %b %Y %H:%M}</span></header><main>{body}</main>"
        f"</body></html>"
    )


def pill(status: str) -> str:
    colour, meaning = STATUS.get(status, ("#8b949e", ""))
    return (f"<span class='pill' title='{esc(meaning)}' "
            f"style='background:{colour}22;color:{colour}'>{esc(status)}</span>")


def card(n, label, sub="") -> str:
    return (f"<div class='card'><div class='n'>{n}</div><div class='l'>{esc(label)}</div>"
            f"{f'<div class=s>{sub}</div>' if sub else ''}</div>")


def secs(v) -> str:
    if v is None:
        return "<span class='muted'>-</span>"
    return f"{v/60:.1f}m" if v >= 120 else f"{v:.0f}s"


# ---------------------------------- runs ------------------------------------

@app.get("/", response_class=HTMLResponse)
def runs_view():
    runs = data.build_runs()
    recent = runs[:14]
    real = [r for r in runs if r.status != "incomplete"]
    healthy = [r for r in real if r.status == "ok"]
    waste = sum(r.wasted for r in recent)

    top = "".join([
        card(len(runs), "runs logged", f"since {runs[-1].started:%d %b}" if runs else ""),
        card(f"{len(healthy)}/{len(real)}", "clean runs",
             "excludes runs with no recorded ending"),
        card(f"<span class='warn'>{secs(waste)}</span>", "dead time",
             f"across the last {len(recent)} runs"),
        card(sum(1 for r in runs if r.status == "gated"), "gate saves",
             "reasoning traces caught before publishing"),
    ])

    rows = ""
    for r in recent:
        problems = f"<span class='bad'>{len(r.problems)}</span>" if r.problems else "<span class='muted'>0</span>"
        waste_cell = (f"<span class='warn'>{secs(r.wasted)}</span>"
                      if r.wasted >= 60 else secs(r.wasted))
        rows += (
            f"<tr><td class='mono'><a href='/run/{r.key}'>{r.started:%a %d %b %H:%M}</a></td>"
            f"<td>{pill(r.status)}</td>"
            f"<td class='num'>{r.exit_code if r.exit_code is not None else '<span class=muted>-</span>'}</td>"
            f"<td class='num'>{r.topics_done if r.topics_done is not None else '<span class=muted>-</span>'}</td>"
            f"<td class='num'>{secs(r.duration)}</td>"
            f"<td class='num'>{waste_cell}</td>"
            f"<td class='num'>{len(r.calls)}</td>"
            f"<td class='num'>{problems}</td></tr>"
        )

    return page("Runs", "runs", f"""
      <div class='cards'>{top}</div>
      <h2>Recent runs</h2>
      <div class='wrap'><table>
        <tr><th>Started</th><th>Status</th><th>Exit</th><th>Topics</th>
            <th>Duration</th><th>Dead time</th><th>Calls</th><th>Errors</th></tr>
        {rows}
      </table></div>
      <div class='note'><b>Dead time</b> is wall-clock spent on model calls that
      returned nothing usable. A run can exit 0 and still be mostly dead time,
      which is why it gets its own column rather than hiding inside duration.</div>
    """)


@app.get("/run/{key}", response_class=HTMLResponse)
def run_view(key: str):
    run = next((r for r in data.build_runs() if r.key == key), None)
    if run is None:
        return page("Not found", "runs", "<h2>No such run</h2>")

    calls = ""
    for c in run.calls:
        tone = {"success": "good", "failed": "bad", "unusable": "warn"}.get(c.outcome, "muted")
        over = " <span class='bad' title='exceeded its timeout budget'>over</span>" if c.over_budget else ""
        calls += (
            f"<tr><td class='mono muted'>{c.ts:%H:%M:%S}</td>"
            f"<td class='mono'>{esc(c.short_model)}</td>"
            f"<td>{esc(c.task)}</td>"
            f"<td class='{tone}'>{esc(c.outcome)}{over}</td>"
            f"<td class='num'>{secs(c.elapsed)}</td>"
            f"<td class='num muted'>{secs(c.budget)}</td>"
            f"<td class='num'>{c.chars or ''}</td>"
            f"<td class='muted'>{esc(c.short_detail)}</td></tr>"
        )

    topics = "".join(f"<li>{esc(t)}</li>" for t in run.topics) or "<li class='muted'>none recorded</li>"
    problems = "".join(
        f"<tr><td class='mono muted'>{p.ts:%H:%M:%S}</td><td class='mono'>{esc(p.where)}</td>"
        f"<td class='mono'>{esc(p.msg.splitlines()[0][:160])}</td></tr>"
        for p in run.problems
    ) or "<tr><td colspan=3 class='muted'>no errors logged</td></tr>"

    return page(f"Run {run.started:%d %b}", "runs", f"""
      <h2>{run.started:%A %d %B %Y, %H:%M} &nbsp; {pill(run.status)}</h2>
      <div class='cards'>{
        card(run.topics_done if run.topics_done is not None else '-', 'topics generated')
        + card(secs(run.duration), 'duration')
        + card(f"<span class='warn'>{secs(run.wasted)}</span>", 'dead time')
        + card(len(run.calls), 'model calls')
      }</div>
      <h2>Topics</h2><ul>{topics}</ul>
      <h2>Model calls</h2>
      <div class='wrap'><table>
        <tr><th>Time</th><th>Model</th><th>Task</th><th>Outcome</th><th>Elapsed</th>
            <th>Budget</th><th>Chars</th><th>Detail</th></tr>{calls}
      </table></div>
      <h2>Errors</h2>
      <div class='wrap'><table>
        <tr><th>Time</th><th>Where</th><th>Message</th></tr>{problems}
      </table></div>
      <p><a href='/'>&larr; all runs</a></p>
    """)


# --------------------------------- models -----------------------------------

@app.get("/models", response_class=HTMLResponse)
def models_view():
    runs = data.build_runs()
    stats = data.model_stats(runs, limit=10)
    pool = data.model_pool()
    pooled = {m for v in pool.values() for m in v}

    rows = ""
    for s in stats:
        pct = s.success_rate * 100
        colour = "#3fb950" if pct >= 80 else "#d29922" if pct >= 50 else "#f85149"
        tag = "" if s.model in pooled else " <span class='muted' title='no longer in MODEL_POOL'>retired</span>"
        rows += (
            f"<tr><td class='mono'>{esc(s.short_model)}{tag}<div class='bar'>"
            f"<i style='width:{pct:.0f}%;background:{colour}'></i></div></td>"
            f"<td class='muted'>{esc(', '.join(sorted(s.tasks)))}</td>"
            f"<td class='num'>{s.calls}</td>"
            f"<td class='num' style='color:{colour}'>{pct:.0f}%</td>"
            f"<td class='num'>{s.timeouts or ''}</td>"
            f"<td class='num'>{s.unusable or ''}</td>"
            f"<td class='num'>{secs(s.median_ok)}</td>"
            f"<td class='num warn'>{secs(s.wasted)}</td></tr>"
        )

    worst = stats[0] if stats else None
    note = ""
    if worst and worst.wasted > 300:
        note = (f"<div class='note'><b>{esc(worst.short_model)}</b> has burned "
                f"<b>{secs(worst.wasted)}</b> across the last 10 runs on calls that "
                f"returned nothing, while succeeding in a median {secs(worst.median_ok)} "
                f"when it does answer. That gap is a reliability problem, not a speed "
                f"one — and its position in <span class='mono'>MODEL_POOL</span> "
                f"decides how much of it every run pays for.</div>")

    return page("Models", "models", f"""
      <h2>Scorecard — last 10 runs</h2>
      <div class='wrap'><table>
        <tr><th>Model</th><th>Tasks</th><th>Calls</th><th>Success</th><th>Timeouts</th>
            <th>Gated</th><th>Median ok</th><th>Dead time</th></tr>{rows}
      </table></div>
      {note}
      <div class='note'><b>Gated</b> counts answers the output gate rejected as
      reasoning traces. Those are not transport failures — the call succeeded
      and returned something unpublishable.</div>
      <p><a href='/config'>See the pool ordering these numbers should drive &rarr;</a></p>
    """)


# --------------------------------- outputs ----------------------------------

@app.get("/outputs", response_class=HTMLResponse)
def outputs_view():
    outs = data.read_outputs()
    leaked = [o for o in outs if o.verdict == "leaked"]
    off = [o for o in outs if o.verdict == "out-of-spec"]

    rows = ""
    for o in outs[:120]:
        tone = {"leaked": "bad", "out-of-spec": "warn"}.get(o.verdict, "good")
        lo, hi = data.SPEC[o.kind]
        rows += (
            f"<tr><td class='mono'>{esc(o.date)}</td>"
            f"<td>{esc(o.kind)}</td>"
            f"<td><a href='/output/{esc(o.key)}'>{esc(o.slug.replace('_', ' ')[:58])}</a></td>"
            f"<td class='num'>{o.words}</td>"
            f"<td class='num muted'>{lo}-{hi}</td>"
            f"<td class='{tone}'>{esc(o.verdict)}</td>"
            f"<td class='muted'>{esc(', '.join(o.tells)[:60])}</td></tr>"
        )

    return page("Outputs", "outputs", f"""
      <div class='cards'>{
        card(len(outs), 'artifacts audited', 'humanised copies only')
        + card(f"<span class='{'bad' if leaked else 'good'}'>{len(leaked)}</span>",
               'reasoning traces', 'opened with a planning tell')
        + card(f"<span class='warn'>{len(off)}</span>", 'out of spec',
               'outside the prompt word range')
      }</div>
      <h2>Every artifact, newest first</h2>
      <div class='wrap'><table>
        <tr><th>Date</th><th>Kind</th><th>Topic</th><th>Words</th><th>Spec</th>
            <th>Verdict</th><th>Tells</th></tr>{rows}
      </table></div>
      <div class='note'>This applies the same leak test the generator gate uses,
      retroactively, to everything ever written to <span class='mono'>outputs/</span>.
      It is how you find the days that shipped a trace before the gate existed.</div>
    """)


@app.get("/output/{name}", response_class=HTMLResponse)
def output_view(name: str):
    o = data.find_output(name)
    if o is None:
        return page("Not found", "outputs", "<h2>No such file</h2>")
    lo, hi = data.SPEC[o.kind]
    tone = {"leaked": "bad", "out-of-spec": "warn"}.get(o.verdict, "good")
    text = o.path.read_text(encoding="utf-8", errors="replace")
    return page(o.slug, "outputs", f"""
      <h2>{esc(o.date)} · {esc(o.kind)} · <span class='{tone}'>{esc(o.verdict)}</span></h2>
      <div class='cards'>{
        card(o.words, 'words', f'{lo}-{hi} expected')
        + card(o.chars, 'characters')
        + card(len(o.tells), 'reasoning tells')
      }</div>
      <h2>Content</h2><pre>{esc(text)}</pre>
      <p><a href='/outputs'>&larr; all outputs</a></p>
    """)


# --------------------------------- config -----------------------------------

@app.get("/config", response_class=HTMLResponse)
def config_view():
    pool, toggles = data.model_pool(), data.reasoning_toggles()
    stats = {s.model: s for s in data.model_stats(data.build_runs(), limit=10)}

    blocks = ""
    for task, models in pool.items():
        rows = ""
        for i, m in enumerate(models, 1):
            s = stats.get(m)
            perf = (f"{s.success_rate*100:.0f}% ok, {secs(s.wasted)} dead"
                    if s else "<span class='muted'>no recent calls</span>")
            rows += (
                f"<tr><td class='num muted'>{i}</td><td class='mono'>{esc(m)}</td>"
                f"<td>{'✓' if m in toggles else '<span class=muted>—</span>'}</td>"
                f"<td>{perf}</td></tr>"
            )
        blocks += (f"<h2>{esc(task)}</h2><div class='wrap'><table>"
                   f"<tr><th>#</th><th>Model</th><th>Reasoning off</th>"
                   f"<th>Measured, last 10 runs</th></tr>{rows}</table></div>")

    topics = data.recent_topics()
    return page("Config", "config", f"""
      <div class='cards'>{
        card(sum(len(v) for v in pool.values()), 'pool entries')
        + card(len(toggles), 'reasoning toggles')
        + card(len(topics), 'topics in dedup memory')
      }</div>
      {blocks}
      <div class='note'>Order is priority: entry 1 is tried first, and every run
      pays its failure before reaching entry 2. Read this page next to the
      measured column — if a first pick has high dead time, that cost is
      multiplied by every run.</div>
    """)


@app.get("/favicon.ico")
def favicon():
    return RedirectResponse("/", status_code=302)


if __name__ == "__main__":
    print("WorldPulse Ops  ->  http://127.0.0.1:8787   (ctrl-c to stop)")
    uvicorn.run(app, host="127.0.0.1", port=8787, log_level="warning")
