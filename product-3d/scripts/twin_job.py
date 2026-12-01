"""The one way a product model is made. Reads JOB.json {src, out, link?, shape?, height_cm?, front?, back?}, fetches the link if
there is one, builds the twin, and records the model's fingerprint so a later swap is noticed. Usage: twin_job.py JOB.json"""
import json, subprocess, sys
from pathlib import Path
import ingest, twin

job = json.loads(Path(sys.argv[1]).read_text()); out = Path(job["out"]); out.mkdir(parents=True, exist_ok=True)
say = lambda **k: (out / "status.json").write_text(json.dumps(k))
try:
    if job.get("link"):
        say(stage="fetching the link")
        ingest.ingest(job["link"], job["src"])
except subprocess.CalledProcessError as e: say(stage="failed", error="video download failed: " + ((e.stderr or "").strip().splitlines() or ["no reason given"])[-1][:200]); sys.exit(1)
except Exception as e: say(stage="failed", error=str(e)[:300]); sys.exit(1)
sys.argv = ["twin.py", job["src"], str(out), "--shape", job.get("shape") or "auto"]
for k in ("height_cm", "front", "back", "depth_ratio", "depth_how", "size_how", "rim", "label_text", "lid"):
    if job.get(k): sys.argv += [f"--{k.replace('_', '-')}", str(job[k])]
if job.get("no_level"): sys.argv.append("--no-level")
twin.main()
