"""Collect several ``run_cases.py`` output directories into one HTML gallery and a markdown timing table.

    python examples/make_gallery.py outputs/cases/{ar_hf,ar_vllm,scanar_hf,scanar_vllm} --out outputs/cases
"""
from __future__ import annotations

import argparse
import html
import json
import os
from pathlib import Path

HERE = Path(__file__).parent
TASK_ORDER = ("t2i", "x2i", "scene_gen", "scene_edit")


def read_jsonl(p: Path) -> list[dict]:
    return [json.loads(line) for line in p.read_text().splitlines() if line.strip()] if p.exists() else []


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("runs", nargs="+")
    ap.add_argument("--cases", default=str(HERE / "cases.json"))
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    cases = json.loads(Path(a.cases).read_text())
    runs = []
    for r in map(Path, a.runs):
        meta = json.loads((r / "meta.json").read_text())
        runs.append((r, f"{meta['decoding']} / {meta['engine']}", {x["id"]: x for x in read_jsonl(r / "results.jsonl")},
                     {x["task"]: x for x in read_jsonl(r / "batch.jsonl")}))

    # ---------------------------------------------------------------- markdown table
    md = ["| task | case | " + " | ".join(n for _, n, _, _ in runs) + " |", "|---|---|" + "---:|" * len(runs)]
    for t in TASK_ORDER:
        for c in cases[t]:
            cells = [f"{res[c['id']]['seconds']:.1f}" if c["id"] in res else "–" for _, _, res, _ in runs]
            md.append(f"| {t} | {c['id']} | " + " | ".join(cells) + " |")
        means = []
        for _, _, res, _ in runs:
            v = [res[c["id"]]["seconds"] for c in cases[t] if c["id"] in res]
            means.append(f"**{sum(v) / len(v):.1f}**" if v else "–")
        md.append(f"| {t} | mean (s) | " + " | ".join(means) + " |")
    if any(b for *_, b in runs):
        md += ["", "Batched (5 requests of one task submitted together, vLLM):", "",
               "| task | " + " | ".join(n for _, n, _, b in runs if b) + " |", "|---|" + "---:|" * sum(bool(b) for *_, b in runs)]
        for t in TASK_ORDER:
            md.append(f"| {t} | " + " | ".join(
                f"{b[t]['batch_seconds']:.1f} s total" if t in b else "–" for *_, b in runs if b) + " |")
    (out / "timings.md").write_text("\n".join(md) + "\n")

    # ---------------------------------------------------------------- html gallery
    def img(path: Path, w=220):
        rel = os.path.relpath(path, out)
        return f'<a href="{html.escape(rel)}"><img src="{html.escape(rel)}" style="max-width:{w}px;max-height:{w}px"></a>'

    h = ["<html><head><meta charset='utf-8'><title>U1 cases</title><style>"
         "body{font-family:sans-serif;margin:16px} td{vertical-align:top;padding:4px;border-top:1px solid #ddd}"
         ".p{max-width:260px;font-size:12px;white-space:pre-wrap} .t{color:#555;font-size:12px}</style></head><body>",
         "<h1>Xiaomi-Robotics-U1 example cases</h1>"]
    for t in TASK_ORDER:
        h.append(f"<h2>{t}</h2><table><tr><th>case</th><th>input</th>" + "".join(f"<th>{html.escape(n)}</th>" for _, n, _, _ in runs) + "</tr>")
        for c in cases[t]:
            text = c.get("prompt") or c.get("instruction") or c.get("scene", "")
            extra = {k: c[k] for k in ("aspect_ratio", "image_area", "arm", "pose_id", "type") if k in c}
            inputs = []
            if t == "x2i":
                inputs = [HERE / "assets" / f for f in c["images"]]
            elif t == "scene_edit":
                inputs = [HERE / "assets" / f"{c['scene']}_{v}.jpg" for v in ("head", "left", "right")]
            h.append(f"<tr><td><b>{c['id']}</b><div class='p'>{html.escape(text)}</div><div class='t'>{html.escape(json.dumps(extra))}</div></td>")
            h.append("<td>" + "<br>".join(img(p, 160) for p in inputs) + "</td>")
            for r, _, res, _ in runs:
                row = res.get(c["id"])
                if not row:
                    h.append("<td>–</td>")
                    continue
                pics = "<br>".join(img(r / c["id"] / f, 160 if len(row["files"]) > 1 else 260) for f in row["files"])
                h.append(f"<td>{pics}<div class='t'>{row['seconds']:.1f} s · grids {row['grids']}</div></td>")
            h.append("</tr>")
        h.append("</table>")
    h.append("<h2>Timings (seconds per case, one request at a time)</h2><pre>" + html.escape("\n".join(md)) + "</pre></body></html>")
    (out / "gallery.html").write_text("\n".join(h))
    print(f"wrote {out / 'gallery.html'} and {out / 'timings.md'}")


if __name__ == "__main__":
    main()
