"""Compare both independent surface products at the same projected cell centres."""
import json
import numpy as np
import rasterio

from bellandur_pilot import RAW, OUT, inverse, west, north
from simulation.storage_v2 import route


def main():
    with rasterio.open(RAW/"copernicus_native.tif") as dem, rasterio.open(RAW/"worldcover_native.tif") as cover:
        size = 30
        coords=[inverse.transform(west+(c+.5)*25,north-(r+.5)*25) for r,c in np.ndindex(size,size)]
        elevation=np.array([v[0] for v in dem.sample(coords)]).reshape(size,size)
        landuse=np.array([v[0] for v in cover.sample(coords)]).reshape(size,size)
    with np.load(OUT/"grid_30.npz") as grid:
        difference=elevation-grid["elevation_m"]
    np.savez_compressed(OUT/"supplement_30.npz",copernicus_surface_m=elevation,
                        land_cover_class=landuse,cover_unknown=landuse==0,cell_m=25,west=west,north=north,epsg=32643)
    from bellandur_pilot import ROOT
    event=json.loads((ROOT/"data/real_world/phase2_v1/sep2022_era5.json").read_text())["hourly"]
    i=event["time"].index("2022-09-04T04:00")
    rainfall=event["precipitation"][i:i+24]
    runs=[]
    for infil,drain,start in [(0,0,0),(1,0,0),(0,1,0),(0,0,.02)]:
        d,ledger=route(elevation,25,rainfall,step_s=30,infiltration_mm_h=infil,drain_mm_h=drain,initial_m=start)
        runs.append(dict(infiltration_mm_h=infil,drain_mm_h=drain,initial_m=start,max_final_depth_m=d.max(),**ledger))
    report=dict(median_surface_difference_m=float(np.median(difference)),max_absolute_difference_m=float(abs(difference).max()),
                built_class_centres=int((landuse==50).sum()),experimental_sensitivity=runs)
    (OUT/"terrain_comparison.json").write_text(json.dumps(report,indent=2))
    print(report)


if __name__=="__main__":
    main()
