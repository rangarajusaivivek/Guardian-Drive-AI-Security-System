"""v4 benchmark: emulated SRAM PUF + fuzzy extractor metrics -> benchmarks/results/puf.json."""
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from guardian_drive.security.puf import evaluate  # noqa: E402

if __name__ == "__main__":
    res = evaluate()
    (ROOT / "benchmarks" / "results" / "puf.json").write_text(json.dumps(res, indent=2))
    print(json.dumps(res, indent=2))
