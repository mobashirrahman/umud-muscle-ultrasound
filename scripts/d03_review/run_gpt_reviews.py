"""Run GPT-6.1-sol and GPT-6.1-terra reviews for all 28 Telemed clips."""
import os
import json
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

ROOT = Path(os.environ.get("UMUD_ROOT", "."))  # root of the original workspace
OUT = ROOT / "results/experiments/D03/gpt61_review"
SCHEMA = OUT / "schema.json"
MODELS = ["gpt-6.1-sol", "gpt-6.1-terra"]
REQUIRED = ["clip", "image_id", "aponeurosis_overlay_ok", "pa_deg", "fl_mm", "mt_mm",
            "confidence_1_to_5", "flags", "notes"]


def valid(path):
    try:
        d = json.loads(path.read_text())
        return all(k in d for k in REQUIRED) and 5 <= d["pa_deg"] <= 45 and 30 <= d["fl_mm"] <= 200 and 10 <= d["mt_mm"] <= 50
    except Exception:
        return False


def run(clip, model):
    tag = model.split("-")[-1]
    out = OUT / f"clip_{clip:02d}_{tag}.json"
    if valid(out):
        return clip, model, "cached"
    prompt = (OUT / f"clip_{clip:02d}_prompt.txt").read_text()
    cmd = ["codex", "exec", "-m", model, "-s", "read-only", "-C", str(ROOT),
           "--skip-git-repo-check", "--ephemeral",
           "-i", str(OUT / f"clip_{clip:02d}_overlay.png"),
           "-i", str(OUT / f"clip_{clip:02d}_frame.png"),
           "--output-schema", str(SCHEMA), "-o", str(out), "-"]
    log = OUT / f"clip_{clip:02d}_{tag}.log"
    for attempt in range(2):
        try:
            r = subprocess.run(cmd, input=prompt, text=True, capture_output=True, timeout=600)
            log.write_text((r.stdout or "") + "\n" + (r.stderr or ""))
            if valid(out):
                return clip, model, "ok"
        except Exception as e:
            log.write_text(f"ERROR {type(e).__name__}: {e}\n")
    return clip, model, "failed"


def main():
    clips = [int(x) for x in __import__("pandas").read_csv(OUT / "clips_meta.csv")["clip"]]
    jobs = [(c, m) for c in clips for m in MODELS if not (OUT / f"clip_{c:02d}_{m.split('-')[-1]}.json").exists()]
    print("jobs", len(jobs), flush=True)
    with ThreadPoolExecutor(max_workers=3) as pool:
        futs = [pool.submit(run, c, m) for c, m in jobs]
        for f in as_completed(futs):
            c, m, status = f.result()
            print(f"clip {c:02d} {m} {status}", flush=True)
    bad = [(c, m) for c in clips for m in MODELS if not valid(OUT / f"clip_{c:02d}_{m.split('-')[-1]}.json")]
    print("invalid", bad, flush=True)


if __name__ == "__main__":
    main()
