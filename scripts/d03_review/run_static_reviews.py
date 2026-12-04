"""Run GPT-6.1-sol/terra reviews on the 6 static benchmark images."""
import os
import json
import subprocess
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

ROOT = Path(os.environ.get("UMUD_ROOT", "."))  # root of the original workspace
OUT = ROOT / "results/experiments/D03/gpt61_review/static"
SCHEMA = ROOT / "results/experiments/D03/gpt61_review/schema.json"
MODELS = ["gpt-6.1-sol", "gpt-6.1-terra"]
IDS = ["im_01_arch", "im_04_arch", "im_08_arch", "im_13_arch", "im_19_arch", "im_32_arch"]
REQUIRED = ["clip", "image_id", "aponeurosis_overlay_ok", "pa_deg", "fl_mm", "mt_mm",
            "confidence_1_to_5", "flags", "notes"]


def valid(path):
    try:
        d = json.loads(path.read_text())
        return all(k in d for k in REQUIRED) and 5 <= d["pa_deg"] <= 45 and 30 <= d["fl_mm"] <= 200 and 10 <= d["mt_mm"] <= 50
    except Exception:
        return False


def run(iid, model):
    tag = model.split("-")[-1]
    out = OUT / f"{iid}_{tag}.json"
    if valid(out):
        return iid, model, "cached"
    prompt = (OUT / f"{iid}_prompt.txt").read_text()
    cmd = ["codex", "exec", "-m", model, "-s", "read-only", "-C", str(ROOT),
           "--skip-git-repo-check", "--ephemeral",
           "-i", str(OUT / f"{iid}_overlay.png"), "-i", str(OUT / f"{iid}_frame.png"),
           "--output-schema", str(SCHEMA), "-o", str(out), "-"]
    log = OUT / f"{iid}_{tag}.log"
    for _ in range(2):
        try:
            r = subprocess.run(cmd, input=prompt, text=True, capture_output=True, timeout=600)
            log.write_text((r.stdout or "") + "\n" + (r.stderr or ""))
            if valid(out):
                return iid, model, "ok"
        except Exception as e:
            log.write_text(f"ERROR {type(e).__name__}: {e}\n")
    return iid, model, "failed"


def main():
    jobs = [(i, m) for i in IDS for m in MODELS if not (OUT / f"{i}_{m.split('-')[-1]}.json").exists()]
    print("jobs", len(jobs), flush=True)
    with ThreadPoolExecutor(max_workers=3) as pool:
        for f in as_completed([pool.submit(run, i, m) for i, m in jobs]):
            print(*f.result(), flush=True)
    print("invalid", [(i, m) for i in IDS for m in MODELS if not valid(OUT / f"{i}_{m.split('-')[-1]}.json")], flush=True)


if __name__ == "__main__":
    main()
