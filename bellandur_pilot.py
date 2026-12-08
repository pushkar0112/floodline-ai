"""Build terrain and OSM layers for a 750 m square near Bellandur Lake."""
import hashlib
import io
import json
import math
import subprocess
from datetime import datetime, timezone
from pathlib import Path
import xml.etree.ElementTree as ET

import numpy as np
from PIL import Image
from pyproj import Transformer
from shapely.geometry import LineString, Polygon, box
from shapely.ops import unary_union
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parent
RAW = ROOT / "data/real_world/bellandur_v1"
OUT = ROOT / "results/bellandur_v1"
project = Transformer.from_crs(4326, 32643, always_xy=True)
inverse = Transformer.from_crs(32643, 4326, always_xy=True)
cx, cy = project.transform(77.665, 12.927)
west, north = cx-375, cy+375


def fetch(name, url, metadata):
    path = RAW / name
    manifest = path.with_suffix(".manifest.json")
    if path.exists():
        data = path.read_bytes()
        record = json.loads(manifest.read_text())
        if record["sha256"] != hashlib.sha256(data).hexdigest() or record["url"] != url:
            raise ValueError("Source cache mismatch")
        return data
    data = subprocess.check_output(["curl.exe","-fLsS","--max-time","45","--max-filesize","5000000",url])
    record = dict(metadata, url=url, acquired=datetime.now(timezone.utc).isoformat(),
                  sha256=hashlib.sha256(data).hexdigest())
    path.write_bytes(data)
    manifest.write_text(json.dumps(record, indent=2))
    return data


def build():
    RAW.mkdir(parents=True, exist_ok=True)
    OUT.mkdir(parents=True, exist_ok=True)
    xy = [inverse.transform(x,y) for x in (west,west+750) for y in (north,north-750)]
    lon, lat = zip(*xy)
    bbox = ",".join(f"{v:.6f}" for v in (min(lon)-.001,min(lat)-.001,max(lon)+.001,max(lat)+.001))
    layers = {k:[] for k in ("road","building","water","landuse","waterway")}
    osm = fetch("map.osm","https://api.openstreetmap.org/api/0.6/map?bbox="+bbox,
                dict(provider="OpenStreetMap contributors",license="ODbL 1.0",crs="EPSG:4326",
                     extent=bbox,cadence="snapshot at retrieval",units="degrees",resolution="vector, variable completeness"))
    root = ET.fromstring(osm)
    nodes = {n.get("id"):project.transform(float(n.get("lon")),float(n.get("lat"))) for n in root.findall("node")}
    for way in root.findall("way"):
        coords = [nodes[n.get("ref")] for n in way.findall("nd")]
        tags = {t.get("k"):t.get("v") for t in way.findall("tag")}
        if len(coords)<2:
            continue
        for layer,key in (("road","highway"),("waterway","waterway")):
            if key in tags:
                layers[layer].append(LineString(coords))
        if coords[0]==coords[-1] and len(coords)>=4:
            poly = Polygon(coords)
            if not poly.is_valid:
                continue
            for layer,ok in (("water",tags.get("natural")=="water"),("building","building" in tags),("landuse","landuse" in tags)):
                if ok:
                    layers[layer].append(poly)
    shapes = {k:unary_union(v) for k,v in layers.items()}
    tiles = {}
    for size in (15,30):
        cell = 750/size
        arrays = {k:np.zeros((size,size)) for k in ["elevation_m",*layers]}
        for r,c in np.ndindex(size,size):
            x,y = west+c*cell,north-r*cell
            lon,lat = inverse.transform(x+cell/2,y-cell/2)
            u,v = (lon+180)/360*8192,(1-math.asinh(math.tan(math.radians(lat)))/math.pi)/2*8192
            i,j = int(u),int(v)
            if (i,j) not in tiles:
                png = fetch(f"terrain_13_{i}_{j}.png",f"https://s3.amazonaws.com/elevation-tiles-prod/terrarium/13/{i}/{j}.png",
                            dict(provider="Mapzen AWS Terrain Tiles",license="https://github.com/tilezen/joerd/blob/master/docs/attribution.md",
                                 crs="EPSG:3857",extent=f"XYZ 13/{i}/{j}",units="metres",resolution="256 px per tile, about 19 m sampling",time="static mosaic, survey date unknown"))
                tiles[i,j] = np.asarray(Image.open(io.BytesIO(png)).convert("RGB"),dtype=float)
            red,green,blue = tiles[i,j][int(v*256)%256,int(u*256)%256]
            arrays["elevation_m"][r,c] = red*256+green+blue/256-32768
            geom = box(x,y-cell,x+cell,y)
            for k,g in shapes.items():
                clipped = g.intersection(geom)
                arrays[k][r,c] = clipped.length if k in ("road","waterway") else clipped.area/cell**2
        arrays["elevation_missing"] = arrays["elevation_m"] == -32768
        arrays["elevation_m"][arrays["elevation_missing"]] = np.nan
        np.savez_compressed(OUT/f"grid_{size}.npz",**arrays,west=west,north=north,cell_m=cell,epsg=32643)
    fig,axes=plt.subplots(1,3,figsize=(10,3.4))
    for ax,k,title in zip(axes,["elevation_m","building","road"],["Elevation (m)","Mapped building fraction","Highway length (m/cell)"]):
        fig.colorbar(ax.imshow(arrays[k]),ax=ax,shrink=.7)
        ax.set_title(title)
    fig.tight_layout()
    fig.savefig(OUT/"geography.png")
    print({k:len(v) for k,v in layers.items()},np.nanmin(arrays["elevation_m"]),np.nanmax(arrays["elevation_m"]))


if __name__ == "__main__":
    build()
