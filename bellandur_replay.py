"""Route September development rainfall with measured time ordering."""
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from simulation.storage_v2 import route

ROOT = Path(__file__).resolve().parent
OUT = ROOT/"results/bellandur_v1"


def main():
    src = ROOT/"data/real_world/phase2_v1/sep2022_era5.json"
    hourly = json.loads(src.read_text())["hourly"]
    start = hourly["time"].index("2022-09-04T04:00")
    rain = hourly["precipitation"][start:start+24]
    results = []
    for size in (15,30):
        with np.load(OUT/f"grid_{size}.npz") as grid:
            for dt in (120,60,30):
                depth, budget = route(grid["elevation_m"],float(grid["cell_m"]),rain,step_s=dt)
                results.append(dict(size=size,step_s=dt,peak_final_m=depth.max(),**budget))
    (OUT/"replay.json").write_text(json.dumps(results,indent=2))
    plt.imshow(depth*1000)
    plt.colorbar(label="Final stored water (mm)")
    plt.title("Bellandur experiment | closed edges, zero losses")
    plt.savefig(OUT/"storage.png",dpi=150)
    print(results[-1])


if __name__=="__main__":
    main()
