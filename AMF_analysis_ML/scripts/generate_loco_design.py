#!/usr/bin/env python3
from __future__ import annotations
import argparse
import json
import sys
from pathlib import Path
import matplotlib.pyplot as plt
import pandas as pd
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.data import load_dataset
from src.loco import write_loco_design
parser = argparse.ArgumentParser()
parser.add_argument('--design-root', type=Path, required=True)
args = parser.parse_args()
write_loco_design(load_dataset(), args.design_root)
manifest = json.loads((args.design_root / "manifest.json").read_text())
counts = pd.DataFrame(
    [{"response": response, "continent": continent, "n_eligible_observations": count} for response, details in manifest["responses"].items() for continent, count in details["continents"].items()]
)
counts.to_csv(args.design_root / "continent_counts_by_response.csv", index=False)
sites = pd.concat([pd.read_csv(path) for path in args.design_root.glob("eligible_sites_*.csv")]).drop_duplicates("sample_id")
fig, ax = plt.subplots(figsize=(9, 5))
for continent, frame in sites.groupby("continent"):
    ax.scatter(frame["lon"], frame["lat"], label=continent, s=25)
ax.set(xlabel="Longitude", ylabel="Latitude", title="LOCO eligible-site continent assignment")
ax.legend(fontsize=8, ncol=3)
fig.tight_layout(); fig.savefig(args.design_root / "eligible_sites_continent_map.png", dpi=220); plt.close(fig)
print(f'Wrote LOCO design to {args.design_root}')
