"""Render the measured POC as a portable panel handout and a numeric CSV."""
from __future__ import annotations

import csv
from html import escape

METRICS = {
    "sbm_50": [
        ("Degree MMD", "degree_mmd", "lower"),
        ("Clustering MMD", "clustering_mmd", "lower"),
        ("Orbit MMD", "orbit_mmd", "lower"),
    ],
    "qm9": [
        ("NSPDK MMD²", "nspdk_mmd2", "lower"),
        ("FCD", "fcd", "lower"),
        ("Validity", "validity", "higher"),
        ("Uniqueness", "uniqueness", "higher"),
        ("Novelty", "novelty", "higher"),
    ],
}


def metric_rows(result):
    for label, key, goal in METRICS[result["dataset"]]:
        source, model = (result[name][key] for name in ("source_only", "generated"))
        change = None if model is None or source is None else model - source
        yield label, key, goal, source, model, change


def _value(number, goal, change=False):
    if number is None:
        return "N/A"
    if goal == "higher":
        return f"{number * 100:+.2f} pp" if change else f"{number:.2%}"
    return f"{number:+.6f}" if change else f"{number:.6f}"


def _curve(losses):
    top = max(max(losses), 1e-9)
    coordinates = " ".join(
        f"{i * 480 / max(1, len(losses)-1):.1f},{54 * (1 - loss / top):.1f}"
        for i, loss in enumerate(losses)
    )
    return f"""
    <div class="caption">Training loss &nbsp;·&nbsp; epochs 1-{len(losses)}
      <b>{losses[0]:.3f} → {losses[-1]:.3f}</b></div>
    <svg viewBox="0 -3 480 61" role="img" aria-label="Training loss from zero to {top:.3f}">
      <path d="M0 0H480 M0 27H480 M0 54H480" stroke="#d9e3e3" fill="none"/>
      <polyline points="{coordinates}" fill="none" stroke="#006d77" stroke-width="1.6"/>
    </svg>"""


def _section(result):
    model, source = result["generated"], result["source_only"]
    n = model["generated_count"]
    synthetic = result["dataset"] == "sbm_50"
    title = "SBM-50" if synthetic else "QM9"
    subtitle = "Attributed graphs · 50 nodes" if synthetic else "Molecular graphs · heavy atoms"
    rows = []
    for label, _, goal, s, m, delta in metric_rows(result):
        arrow = "↓" if goal == "lower" else "↑"
        rows.append(
            f"<tr><th>{label} {arrow}</th><td>{_value(s, goal)}</td>"
            f"<td><b>{_value(m, goal)}</b></td><td>{_value(delta, goal, True)}</td></tr>"
        )
    if synthetic:
        max_change = max(abs(row[-1]) for row in metric_rows(result))
        diagnostic = (
            f"The flow changed <b>{n - result['exact_source_copies']:,} of {n:,}</b> starting graphs. "
            f"The largest absolute change across the three MMDs was <b>{max_change:.6f}</b>."
            f"<br><br>{model['degree_condition_exact_fraction']:.1%} of draws retained the requested "
            f"degree at every node. {model['connected_fraction']:.1%} of outputs were connected."
        )
        note = "Degree and clustering use normalized histograms. Orbit MMD uses the mean counts of 15 node orbits across graphlets of size 2-4."
    else:
        diagnostic = (
            f"Validity went from {source['valid_count']:,} to {model['valid_count']:,} of {n:,} draws. "
            f"Of the valid flow outputs, {model['valid_radical_count']:,} contained radicals. "
            f"<b>{model['valid_without_radicals_count']:,} outputs "
            f"({model['valid_without_radicals_count'] / n:.1%} of all draws) were valid without radicals</b>, "
            f"compared with {source['valid_without_radicals_count']:,} sources."
        )
        note = (
            "Valid means connected and RDKit-sanitized with readable canonical SMILES. "
            "Uniqueness uses valid draws. Novelty compares distinct valid outputs with the training subset. "
            "NSPDK and FCD include repeated valid molecules. Different valid counts affect both distances."
        )
        if model["valid_count"] < 2 or source["valid_count"] < 2:
            note += " N/A indicates an empty denominator or fewer than two valid molecules for FCD."
    return f"""
    <section>
      <div class="kicker">{subtitle}</div><h2>{title}</h2>
      <div class="sizes">{model['train_count']:,} train &nbsp; / &nbsp;
      {model['reference_count']:,} validation &nbsp; / &nbsp; {n:,} draws</div>
      <table>
        <thead><tr><th>Metric</th><th>Source</th><th>Flow</th><th>Change</th></tr></thead>
        <tbody>{''.join(rows)}</tbody>
      </table>
      <div class="copy"><strong>{result['exact_source_copies'] / n:.1%}</strong>
        <div>Exact labeled copies &nbsp; <b>{result['exact_source_copies']:,} / {n:,}</b><br>
        Unchanged topology &nbsp; <b>{result['topology_source_copies']:,} / {n:,}</b></div></div>
      <p>{diagnostic}</p>
      <div class="bottom">{_curve(result['train_flow_loss'])}
        <p class="note">{note}</p></div>
    </section>"""


_STYLE = """
*{box-sizing:border-box}body{margin:0;background:#eef3f3;color:#112f3d;font:15px/1.45 system-ui,sans-serif;
font-variant-numeric:tabular-nums}main{max-width:1220px;margin:auto;padding:32px}
header{border-top:5px solid #006d77;padding:18px 0}h1,h2,p{margin:0}
h1{font-size:clamp(25px,3vw,38px);letter-spacing:-.04em;margin:3px 0}
h2{font-size:29px;letter-spacing:-.04em}.kicker{font-weight:700;letter-spacing:.12em;text-transform:uppercase;
font-size:12px;color:#006d77}.grid{display:grid;grid-template-columns:repeat(2,minmax(0,1fr));gap:18px}
section{background:white;border:1px solid #d4e0e0;border-radius:12px;padding:24px;
display:flex;flex-direction:column}.sizes,.note,.caption,footer{color:#415c66;font-size:13px}
table{border-collapse:collapse;width:100%;font-size:14px;margin:16px 0}
th,td{text-align:right;border-bottom:1px solid #e3ebeb;padding:8px 4px}
th:first-child{text-align:left}thead{color:#415c66;font-size:12px}
td:nth-child(3){color:#005f65;background:#eff8f7}.copy{background:#f9f4e7;border-radius:8px;
display:flex;align-items:center;gap:16px;padding:10px 14px;font-size:13px;margin-bottom:12px}
strong{font-size:25px;color:#74491b}section p{font-size:14px}.bottom{margin-top:auto}
.caption{display:flex;justify-content:space-between;margin:20px 0 6px}svg{display:block;width:100%;margin-bottom:10px}
footer{padding-top:15px}footer p+p{margin-top:6px}
@media screen and (max-width:960px){.grid{grid-template-columns:1fr}main{padding:14px}section{padding:14px}
table{font-size:clamp(10px,2.8vw,14px)}th,td{padding:7px 2px}}
@page{size:A4 landscape;margin:9mm}
@media print{body{background:white;font-size:12px;print-color-adjust:exact}main{padding:0}
header{padding:6px 0 10px}h1{font-size:24px}h2{font-size:22px}section{padding:12px}table{margin:8px 0}
th,td{padding:4px}section p,.note,footer{font-size:11px}.copy{padding:5px 10px;margin-bottom:6px}
.caption{margin-top:10px}svg{height:48px}footer{padding-top:10px}}
"""


def write_report(root, results):
    if [r["dataset"] for r in results] != list(METRICS):
        raise ValueError("Report requires both SBM-50 and QM9 in protocol order")
    shared = ("seed", "epochs", "flow", "variant", "steps", "profile_epochs", "reference_split")
    if (
        any(results[0][k] != results[1][k] for k in shared)
        or results[0]["reference_split"] != "val"
    ):
        raise ValueError("Report requires matched validation protocols")
    with (root / "metrics.csv").open("w", encoding="utf8", newline="") as file:
        writer = csv.writer(file)
        writer.writerow(
            [
                "dataset",
                "split",
                "seed",
                "epochs",
                "metric",
                "goal",
                "source_only",
                "generated",
                "generated_minus_source",
            ]
        )
        for result in results:
            for _, key, goal, source, model, delta in metric_rows(result):
                writer.writerow(
                    [
                        result["dataset"],
                        "val",
                        result["seed"],
                        result["epochs"],
                        key,
                        goal,
                        source,
                        model,
                        delta,
                    ]
                )
    first = results[0]
    matched = [results[1][key]["matched_valid"] for key in ("source_only", "generated")]
    m, g = matched
    check = ""
    if m["count"] >= 2:
        check = (
            f"<p><b>QM9 sensitivity check</b> &nbsp; Using the first {m['count']} valid molecules "
            f"from each group, NSPDK MMD² went from {m['nspdk_mmd2']:.5f} to {g['nspdk_mmd2']:.5f} "
            f"and FCD from {m['fcd']:.3f} to {g['fcd']:.3f}.</p>"
        )
    html = f"""<!DOCTYPE html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width">
<title>AF4 graph generation | Validation results</title><style>{_STYLE}</style></head><body><main>
<header><div class="kicker">AF4 graph generation &nbsp; / &nbsp; Single-seed proof of concept</div>
<h1>How much does the flow change its source graphs?</h1>
<p>Seed {first['seed']} &nbsp; · &nbsp; {first['epochs']} flow epochs per model &nbsp; · &nbsp;
{first['profile_epochs']} AF4 pretraining epochs &nbsp; · &nbsp; {escape(first['variant'])}
{escape(first['flow'])} flow &nbsp; · &nbsp; {first['steps']} sampling steps</p></header>
<div class="grid">{''.join(_section(result) for result in results)}</div>
<footer><p><b>Reading the comparison</b> &nbsp; Each source is the actual starting graph for the paired draw.
Arrows indicate the preferred direction. Change is flow minus source. Rate changes use percentage points (pp).</p>{check}
<p><b>Scope</b> &nbsp; Final checkpoints on held-out validation sets. Small training subsets and one seed limit
generalization. The paired comparison measures the flow's contribution. It cannot isolate the effect of AF4.</p></footer>
</main></body></html>"""
    (root / "panel.html").write_text(html, encoding="utf8")
