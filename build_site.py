"""Build a static project page and shareable figure from aggregate results."""

import json
from html import escape
from pathlib import Path
from statistics import mean

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parent
SITE = ROOT / "docs"
CONFIG = json.loads((ROOT / "project.json").read_text())
REPORT = json.loads((ROOT / "reports/metrics.json").read_text())


def series():
    if "fold_metrics" not in REPORT:
        return REPORT["test_metrics"]
    folds = REPORT["fold_metrics"]
    rows = []
    for model in dict.fromkeys(row["model"] for row in folds):
        group = [row for row in folds if row["model"] == model]
        row = {"model": model}
        for key in ("roc_auc", "average_precision"):
            values = [record[key] for record in group]
            row[key] = mean(values)
            row[key + "_range"] = [min(values), max(values)]
        rows.append(row)
    return rows


def figure(rows):
    key, label = CONFIG["metrics"][0]
    fig, ax = plt.subplots(figsize=(7.4, 2.8), layout="constrained")
    fig.patch.set_facecolor("#f4f6f3")
    ax.set_facecolor("#f4f6f3")
    for i, row in enumerate(rows):
        value = row[key]
        if key + "_range" in row:
            ax.hlines(i, *row[key + "_range"], color=CONFIG["accent"], alpha=0.55, lw=2)
        ax.scatter(value, i, color=CONFIG["accent"], s=62, zorder=3)
        ax.annotate(
            f"{value:.3f}",
            (value, i),
            xytext=(8, 0),
            textcoords="offset points",
            va="center",
            color="#16312f",
        )
    ax.set(
        yticks=range(len(rows)),
        yticklabels=[row["model"] for row in rows],
        xlim=(0, 1.08),
        xlabel=label,
    )
    ax.invert_yaxis()
    ax.grid(axis="x", alpha=0.17)
    ax.tick_params(axis="y", length=0)
    ax.spines[:].set_visible(False)
    fig.savefig(SITE / "results.png", dpi=180)
    plt.close(fig)


def main():
    c = CONFIG
    rows = series()
    SITE.mkdir(exist_ok=True)
    figure(rows)
    (SITE / ".nojekyll").touch()
    data = {"rows": rows, "metrics": c["metrics"]}
    (SITE / "results.js").write_text(
        "window.PROJECT_RESULTS = " + json.dumps(data) + ";\n"
    )
    cards = "".join(
        f"<article><h3>{escape(title)}</h3><p>{escape(body)}</p></article>"
        for title, body in c["methods"]
    )
    facts = "".join(
        f"<div><strong>{escape(value)}</strong><span>{escape(label)}</span></div>"
        for value, label in c["facts"]
    )
    tag = escape(c["tag"])
    title = escape(c["title"])
    html = TEMPLATE.replace("%%accent%%", c["accent"])
    values = {
        "tag": tag,
        "title": title,
        "description": escape(c["description"]),
        "context_heading": escape(c["context_heading"]),
        "context": "".join(f"<p>{escape(paragraph)}</p>" for paragraph in c["context"]),
        "related_intro": escape(c["related_intro"]),
        "related": "".join(
            f'<li><a href="{escape(url)}">{escape(title)}</a></li>'
            for title, url in c["related"]
        ),
        "finding": escape(c["finding"]),
        "limits": escape(c["limits"]),
        "cards": cards,
        "facts": facts,
        "source": escape(c["source"]),
        "repo": escape(c["repo"]),
        "site": escape(c["site"]),
        "chartnote": escape(c["chartnote"]),
    }
    for name, value in values.items():
        html = html.replace("%%" + name + "%%", value)
    (SITE / "index.html").write_text(html)


TEMPLATE = """<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<meta name="description" content="%%description%%">
<meta property="og:title" content="%%title%%">
<meta property="og:description" content="%%description%%">
<meta property="og:image" content="%%site%%results.png">
<link rel="canonical" href="%%site%%">
<title>%%title%%</title>
<style>
:root{--paper:#f4f6f3;--ink:#16312f;--muted:#405753;--line:#c5d1cb;--accent:%%accent%%;--panel:#e2ece6}
*{box-sizing:border-box}body{margin:0;font:16px/1.6 system-ui,sans-serif;background:var(--paper);color:var(--ink)}
main{max-width:1060px;margin:auto;padding:0 clamp(1.15rem,5vw,4rem) 3rem}a{color:var(--accent);text-underline-offset:.24em}
header,footer{display:flex;gap:1rem;align-items:center;justify-content:space-between;flex-wrap:wrap;padding:1.2rem 0}
header{border-bottom:1px solid var(--line)}footer{border-top:1px solid var(--line);font-size:.9rem}
small{font-size:.72rem;font-weight:750;letter-spacing:.14em;text-transform:uppercase;color:var(--accent)}
.hero{display:grid;grid-template-columns:1.8fr 1fr;align-items:center;gap:2rem;padding:clamp(2rem,8vw,5.6rem) 0}
h1,h2{font-family:Georgia,serif;letter-spacing:-.035em;font-weight:400;line-height:1.05;margin:0}
h1{font-size:clamp(2.6rem,6.4vw,5.2rem);max-width:16ch;margin-top:.6rem}h2{font-size:clamp(1.9rem,4.3vw,3rem)}
.hero p{max-width:52ch;color:var(--muted)}aside{border-top:2px solid var(--accent);background:var(--panel);padding:1rem 1.4rem}
aside div+div{border-top:1px solid var(--line);padding-top:.9rem;margin-top:.9rem}aside strong{display:block;font:2rem Georgia,serif}
aside span,.muted{font-size:.9rem;color:var(--muted)}section{border-top:1px solid var(--line);padding:2rem 0}
.controls{display:flex;flex-wrap:wrap;gap:.45rem;margin:1rem 0}button{border:1px solid var(--line);border-radius:24px;background:transparent;padding:.35rem .8rem;color:var(--ink);font:inherit;font-size:.84rem;cursor:pointer}
button[aria-pressed=true]{background:var(--accent);border-color:var(--accent);color:white}a:focus-visible,button:focus-visible{outline:3px solid var(--accent);outline-offset:4px}
.chart{margin-top:1rem}.row{display:grid;grid-template-columns:minmax(7rem,12rem) minmax(0,1fr) 3rem;gap:.7rem;align-items:center;margin:.6rem 0;font-size:.86rem}
.track{position:relative;height:.64rem;background:var(--panel);border-radius:99px}.bar{height:100%;background:var(--accent);border-radius:99px}
.range{position:absolute;border-top:2px solid var(--ink);top:-5px;opacity:.7}.row strong{text-align:right;font-variant-numeric:tabular-nums}
.cards{display:grid;grid-template-columns:repeat(3,1fr);gap:1rem;margin:1.2rem 0}.cards article{padding:1rem;background:var(--panel);border-top:2px solid var(--accent)}h3{margin:0;font-size:1rem}
.cards p{font-size:.9rem;margin:.4rem 0 0;color:var(--muted)}
@media(max-width:650px){.hero,.cards{grid-template-columns:1fr}.hero{gap:.8rem}.row{gap:.45rem;grid-template-columns:7rem minmax(0,1fr) 3rem}}
.study-context p{max-width:70ch;color:var(--muted)}
</style>
</head>
<body>
<main>
<header><small>Biomedical machine learning</small><a href="%%repo%%">View on GitHub ↗</a></header>
<div class="hero"><div><small>%%tag%%</small><h1>%%title%%</h1><p>%%description%%</p></div>
<aside aria-label="Study facts">%%facts%%</aside></div>
<section class="study-context"><h2>%%context_heading%%</h2>%%context%%</section>
<section><h2>What the models found</h2><p>%%finding%%</p>
<div class="controls" id="controls" aria-label="Performance measure"></div>
<div id="chart" class="chart" aria-live="polite"></div>
<p class="muted">%%chartnote%%</p>
<noscript><img src="results.png" alt="Model performance comparison" style="max-width:100%"></noscript></section>
<section><h2>How the study was run</h2><div class="cards">%%cards%%</div><p class="muted">%%limits%%</p></section>
<section class="study-context"><h2>Related studies</h2><p>%%related_intro%%</p><ul>%%related%%</ul></section>
<footer><a href="%%repo%%">Code, results, and reproduction steps ↗</a><a href="%%source%%">Data source ↗</a></footer>
</main>
<script src="results.js"></script>
<script>
const {rows, metrics} = window.PROJECT_RESULTS;
const controls = document.querySelector("#controls");
const chart = document.querySelector("#chart");
const buttons = metrics.map(([key, label]) => {
  const button = document.createElement("button");
  button.type = "button";
  button.textContent = label;
  button.addEventListener("click", () => render(key, label));
  controls.append(button);
  return button;
});
function render(key, label) {
  buttons.forEach((button, i) => button.setAttribute("aria-pressed", metrics[i][0] === key));
  chart.replaceChildren(...rows.map(row => {
    const entry = document.createElement("div");
    entry.className = "row";
    const name = document.createElement("span");
    name.textContent = row.model;
    const track = document.createElement("div");
    track.className = "track";
    const bar = document.createElement("div");
    bar.className = "bar";
    bar.style.width = (row[key] * 100) + "%";
    const value = document.createElement("strong");
    value.textContent = row[key].toFixed(3);
    value.setAttribute("aria-label", label + " " + value.textContent);
    track.append(bar);
    const bounds = row[key + "_range"];
    if (bounds) {
      const range = document.createElement("span");
      range.className = "range";
      range.style.left = (bounds[0] * 100) + "%";
      range.style.width = ((bounds[1] - bounds[0]) * 100) + "%";
      track.append(range);
      track.title = "Fold range " + bounds.map(x => x.toFixed(3)).join(" to ");
    }
    entry.append(name, track, value);
    return entry;
  }));
}
render(...metrics[0]);
</script></body></html>
"""

if __name__ == "__main__":
    main()
