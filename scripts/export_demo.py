"""Build a read-only demo website in docs/ from saved MEVA results.

Run: python -m scripts.export_demo
Only original MEVA videos (file names starting 2018-) are exported.
"""
import json
import shutil
from pathlib import Path

import numpy as np

from reid.db import connect

OUT = Path("docs")

PAGE = """<!doctype html>
<html lang="en"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>Re-ID Workbench demo</title>
<style>
:root{color-scheme:dark}
body{margin:0;background:#0b0f17;color:#e8edf6;font:15px/1.5 "Segoe UI",system-ui,sans-serif}
main{max-width:1180px;margin:auto;padding:20px}
h1{margin:0;font-size:24px}h2{font-size:17px}p,small,footer{color:#93a0b8}a{color:#f5b740}
.note{border-left:3px solid #f5b740;padding:8px 14px;background:#131a26}
button{font:inherit;color:inherit;background:#1a2333;border:1px solid #27334a;border-radius:9px;padding:6px 12px;cursor:pointer}
button[aria-pressed=true]{background:#f5b740;color:#0b0f17}
.people{display:grid;grid-template-columns:repeat(auto-fill,minmax(100px,1fr));gap:8px;max-height:340px;overflow:auto;margin-top:12px}
.people button{padding:4px}
img{display:block;width:100%;height:130px;object-fit:contain;background:#05070b;border-radius:6px}
.matches{display:grid;grid-template-columns:repeat(auto-fill,minmax(165px,1fr));gap:12px}
figure{margin:0;background:#131a26;border:2px solid transparent;border-radius:12px;padding:6px}
figure img{height:250px}figure.query{border-color:#f5b740}
header{display:flex;gap:14px;align-items:center;flex-wrap:wrap}header svg{width:52px;height:52px}header div{margin-right:auto}
.cta{display:inline-block;background:#f5b740;color:#0b0f17;border-radius:9px;padding:8px 16px;font-weight:700;text-decoration:none}
section{background:#131a26;border:1px solid #27334a;border-radius:16px;padding:20px;margin:20px 0}
iframe{width:100%;aspect-ratio:16/9;border:0;border-radius:10px}
.steps{display:grid;grid-template-columns:repeat(auto-fit,minmax(200px,1fr));gap:12px}
.steps div{background:#1a2333;border-radius:10px;padding:14px}.steps b{display:block;color:#f5b740}
.scroll{overflow-x:auto}table{border-collapse:collapse;width:100%}th,td{text-align:left;padding:8px;border-bottom:1px solid #27334a}
</style></head><body><main>
<header>
<svg viewBox="0 0 64 64" aria-hidden="true"><rect width="64" height="64" rx="14" fill="#f5b740"/><g fill="none" stroke="#0b0f17" stroke-width="4.5" stroke-linecap="round"><path d="M12 22v-10h10M42 12h10v10M52 42v10H42M22 52H12V42"/><circle cx="32" cy="25" r="6"/><path d="M21 45c1-8 6-11 11-11s10 3 11 11"/></g></svg>
<div><h1>Re-ID Workbench</h1><small>Cross-camera person search with human review</small></div>
<a class="cta" href="https://github.com/adybora111-art/reid-workbench">Code on GitHub</a></header>
<section><h2>Watch the full app: upload, processing and search</h2>
<iframe src="https://www.youtube-nocookie.com/embed/vus5p6KeFd8" title="Full app demo video" allowfullscreen></iframe></section>
<section><h2>How it works</h2><div class="steps">
<div><b>1. Detect</b>RF-DETR finds people in each sampled video frame.</div>
<div><b>2. Track</b>ByteTrack follows each person across frames.</div>
<div><b>3. Embed</b>OSNet turns each track into 512 numbers.</div>
<div><b>4. Review</b>Cosine similarity ranks candidates. A human decides.</div></div>
<p>Full app: Python, PyTorch, FastAPI, SQLite and React. It runs on a laptop CPU.</p></section>
<section><h2>Measured results</h2><div class="scroll"><table>
<tr><th>OSNet model (Market-1501)</th><th>Rank-1</th><th>mAP</th></tr>
<tr><td>Pretrained, used by the app</td><td>69.8%</td><td>43.3%</td></tr>
<tr><td>Fine-tuned experiment</td><td>93.7%</td><td>82.9%</td></tr></table></div>
<p>On a one-person test with real footage from other cameras, the fine-tuned model did worse, so the app keeps the pretrained one.</p></section>
<p class="note"><b>Interactive demo with precomputed results.</b> Explore real matches below.
This web page does not upload or process video; the video above shows that in the full app.</p>
<h2>1. Pick a person</h2>
<button id="example">Show an example</button> <span id="tabs"></span>
<div class="people" id="people"></div>
<h2 id="title">2. Closest appearances on other cameras</h2>
<p>Similar appearance is not proof of identity. The person may not be on another camera.</p>
<div class="matches" id="matches"></div>
<footer><p>Images are cropped from the <a href="https://mevadata.org/">MEVA dataset</a>,
<a href="https://creativecommons.org/licenses/by/4.0/">CC BY 4.0</a>.</p></footer>
</main><script>
const el = (tag, text, cls) => Object.assign(document.createElement(tag),
  {textContent: text || "", className: cls || ""});
const picture = t => Object.assign(document.createElement("img"),
  {src: "img/" + t.id + ".jpg", alt: t.camera + " person " + t.no, loading: "lazy"});
fetch("data.json").then(r => r.json()).then(tracks => {
  const byId = Object.fromEntries(tracks.map(t => [t.id, t]));
  const cameras = [...new Set(tracks.map(t => t.camera))];
  const grid = document.getElementById("people");
  function show(camera) {
    grid.replaceChildren(...tracks.filter(t => t.camera === camera).map(t => {
      const b = el("button");
      b.append(picture(t), el("small", "#" + t.no));
      b.onclick = () => pick(t);
      return b;
    }));
    document.querySelectorAll("#tabs button").forEach(b =>
      b.setAttribute("aria-pressed", b.textContent === camera));
  }
  function card(t, label, cls) {
    const f = el("figure", "", cls);
    f.append(picture(t), el("div", label), el("small", t.camera + " #" + t.no + " at " + t.time));
    return f;
  }
  function pick(t) {
    document.getElementById("matches").replaceChildren(card(t, "Selected", "query"),
      ...t.matches.map(([id, score], i) =>
        card(byId[id], (i + 1) + ". Similarity " + score.toFixed(3))));
    document.getElementById("title").scrollIntoView({behavior: "smooth"});
  }
  document.getElementById("tabs").append(...cameras.map(c => {
    const b = el("button", c);
    b.onclick = () => show(c);
    return b;
  }));
  show(cameras.includes("G420") ? "G420" : cameras[0]);
  const example = tracks.find(t => t.camera === "G420" && t.no === 11) || tracks[0];
  document.getElementById("example").onclick = () => pick(example);
});
</script></body></html>
"""


def main():
    conn = connect()
    rows = conn.execute(
        "SELECT t.id, v.camera, t.track_no, t.first_s, t.embedding,"
        " t.model_version FROM tracks t JOIN videos v ON v.id = t.video_id"
        " WHERE v.filename LIKE '2018-%' ORDER BY v.camera, t.track_no").fetchall()
    conn.close()
    if not rows:
        raise SystemExit("No MEVA tracks found in the database")

    shutil.rmtree(OUT / "img", ignore_errors=True)
    (OUT / "img").mkdir(parents=True)
    vectors = {r[0]: np.frombuffer(r[4], np.float32) for r in rows}
    data = []
    for track_id, camera, number, first, _, model in rows:
        crops = list((Path("data/tracks") / camera / f"{number:03d}").glob("*.jpg"))
        shutil.copy(max(crops, key=lambda p: p.stat().st_size),
                    OUT / "img" / f"{track_id}.jpg")
        scores = sorted(
            ((float(vectors[track_id] @ vectors[r[0]]), r[0])
             for r in rows if r[1] != camera and r[5] == model), reverse=True)
        data.append({"id": track_id, "camera": camera, "no": number,
                     "time": f"{int(first // 60):02d}:{int(first % 60):02d}",
                     "matches": [[i, round(s, 3)] for s, i in scores[:8]]})
    (OUT / "data.json").write_text(json.dumps(data))
    (OUT / "index.html").write_text(PAGE, encoding="utf-8")
    (OUT / ".nojekyll").write_text("")
    print(f"Demo written to docs/: {len(data)} person tracks,"
          f" cameras {sorted({d['camera'] for d in data})}")


if __name__ == "__main__":
    main()
