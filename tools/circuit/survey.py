"""Morphometrics of the Park 2025 Dendritome ACB MSNs (NeuroMorpho Yang_XW, CC BY 4.0): the targets
the planted neuron's growth rules are fitted to (src/seed.ts).

Needs refs/dendritome/selected_records.json, the NeuroMorpho.Org records of the archive's cells.
uv run --no-project --with numpy python -I tools/circuit/survey.py [--refs DIR]
Writes build/circuit-survey.json.
"""
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
import morph  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
REFS = Path(sys.argv[sys.argv.index("--refs") + 1]) if "--refs" in sys.argv else ROOT / "refs"
DENDRITOME = REFS / "dendritome"
OUT = ROOT / "build"


def main():
    recs = json.loads((DENDRITOME / "selected_records.json").read_text())
    rows = []
    for r in recs:
        if "ACB1" not in r["brain_region"]:
            continue
        f = DENDRITOME / "swc" / (r["neuron_name"] + ".swc")
        if not f.exists():
            continue
        swc = morph.load(f)
        raw = morph.metrics(morph.tree(swc, step=2.0, smooth=0))
        sm = morph.metrics(morph.tree(swc, step=2.0, smooth=1))
        d1 = r["cell_type"][-1].startswith("D1")
        rows.append(dict(name=r["neuron_name"], nmo=r["neuron_id"], d1=d1, age=r["age_classification"],
                         soma_r=swc.soma_radius, raw=raw, smooth=sm))
    print(len(rows), "ACB cells")
    for key in ["length", "stems", "tips", "forks", "r95", "rmax", "zxy", "fork_r_med", "forks_in50",
                "term_med", "tort", "lp", "lpi", "angle"]:
        a = np.array([x["raw"][key] for x in rows]); b = np.array([x["smooth"][key] for x in rows])
        print(f"{key:11s} raw {np.nanmedian(a):8.2f} [{np.nanpercentile(a,10):7.1f}-{np.nanpercentile(a,90):7.1f}]"
              f"   smooth1 {np.nanmedian(b):8.2f} [{np.nanpercentile(b,10):7.1f}-{np.nanpercentile(b,90):7.1f}]")
    OUT.mkdir(exist_ok=True)
    (OUT / "circuit-survey.json").write_text(json.dumps(rows, indent=1))


if __name__ == "__main__":
    main()
