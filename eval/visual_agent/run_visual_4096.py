#!/usr/bin/env python3
import argparse, json, os, re, sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent))
import run_8gpu_benchmarks as rb

OUT = rb.WORK / "results_visual_4096"
OUT.mkdir(parents=True, exist_ok=True)

chunks = rb.load_haystack_chunks()
bg_30k = "".join(chunks[:48])[:100000]

TASKS = {
    "pelican": (
        "pelican_svg_30k",
        "Ignore the reference repository dump above and create a single self-contained, crisp, visually charming HTML page containing a high-detail inline SVG of a **pelican riding a bicycle** (with proper wheels, spokes, frame, handlebars, pedals, pelican beak/pouch, wings, tail, sky/road background, and subtle CSS animation). Output ONLY the complete HTML starting with `<!DOCTYPE html>` and ending with `</html>`.",
    ),
    "hexagon": (
        "hexagon_physics_30k",
        "Ignore the reference repository dump above and create a single self-contained interactive HTML5 Canvas web app showing **5 colorful glowing balls bouncing inside a smoothly rotating regular hexagon** with realistic 2D gravity, wall restitution, friction, motion trails, and live controls (rotation speed, gravity, reset). Output ONLY the complete HTML starting with `<!DOCTYPE html>` and ending with `</html>`.",
    ),
    "solar": (
        "solar_system_30k",
        "Ignore the reference repository dump above and create a single self-contained interactive HTML5 Canvas **Solar System Orrery Simulator** featuring the Sun, all 8 planets with realistic relative orbital speeds, Saturn's rings, starfield background, zoom/pan, speed slider, play/pause, and clickable planet info panel. Output ONLY the complete HTML starting with `<!DOCTYPE html>` and ending with `</html>`.",
    ),
}

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--task", required=True, choices=["pelican", "hexagon", "solar"])
    ap.add_argument("--topk", type=int, default=4096)
    args = ap.parse_args()
    name, inst = TASKS[args.task]
    prompt = rb.glimmer_prompt(f"Reference background archive:\n{bg_30k}\n\nTask:\n{inst}", reasoning_strength=8, direct=True)
    row = {"task": name, "topk": args.topk}
    for mode, tag in [("dense", "dense"), ("qsa", f"qsa{args.topk}")]:
        res = rb.run_eval(mode, "q4_0", 65536, 32768, OUT / f"{name}_{tag}.json", prompt_text=prompt, topk=args.topk)
        txt = res.get("text", "")
        m = re.search(r"<!DOCTYPE html>.*?</html>", txt, re.S | re.I)
        html = m.group(0) if m else txt
        (OUT / f"{name}_{tag}.html").write_text(html)
        row[tag] = {
            "prompt_tokens": res.get("prompt_tokens"),
            "gen_tokens": res.get("gen_tokens"),
            "prefill_tps": res.get("prefill_tps"),
            "decode_tps": res.get("decode_tps"),
            "total_sec": res.get("total_sec"),
            "html_bytes": len(html),
            "closed_html": "</html>" in html.lower(),
        }
        print(f"[{name} {tag}] gen={res.get('gen_tokens')} bytes={len(html)} closed={row[tag]['closed_html']} decode={res.get('decode_tps'):.2f} sec={res.get('total_sec'):.1f}", flush=True)
    (OUT / f"{name}_summary.json").write_text(json.dumps(row, indent=2))

if __name__ == "__main__":
    main()
