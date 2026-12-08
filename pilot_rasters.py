"""Read native pixel windows covering the Bellandur pilot using HTTP ranges."""
import hashlib
import json
from datetime import datetime, timezone

import numpy as np
import rasterio
from rasterio.windows import Window, from_bounds

from bellandur_pilot import RAW, inverse, west, north

DEM="Copernicus_DSM_COG_10_N12_00_E077_00_DEM"
SOURCES={
    "copernicus":(f"https://copernicus-dem-30m.s3.amazonaws.com/{DEM}/{DEM}.tif",
        "Copernicus DEM GLO-30, ESA/Airbus","metres EGM2008, surface elevation",
        "https://registry.opendata.aws/copernicus-dem/","multi-year TanDEM-X acquisition"),
    "worldcover":("https://esa-worldcover.s3.eu-central-1.amazonaws.com/v200/2021/map/ESA_WorldCover_10m_2021_v200_N12E075_Map.tif",
        "ESA WorldCover 2021 v200","categorical land cover, class 50 built-up",
        "https://esa-worldcover.org/en/data-access","2021"),
    "worldpop":("https://data.worldpop.org/GIS/Population/Global_2000_2020_Constrained/2020/BSGM/IND/ind_ppp_2020_UNadj_constrained.tif",
        "WorldPop, University of Southampton","estimated people per native cell",
        "https://hub.worldpop.org/Global1_2000-2020","2020 epoch")}


def main():
    xy=[inverse.transform(x,y) for x in (west,west+750) for y in (north,north-750)]
    lon,lat=zip(*xy)
    for name,(url,provider,units,terms,epoch) in SOURCES.items():
        file=RAW/f"{name}_native.tif"
        manifest=file.with_suffix(".manifest.json")
        if file.exists():
            if hashlib.sha256(file.read_bytes()).hexdigest()!=json.loads(manifest.read_text())["sha256"]:
                raise ValueError("Raster cache mismatch")
            continue
        try:
            with rasterio.Env(GDAL_DISABLE_READDIR_ON_OPEN="EMPTY_DIR",GDAL_HTTP_TIMEOUT="15"):
                with rasterio.open("/vsicurl/"+url) as src:
                    if src.crs.to_epsg()!=4326:
                        raise ValueError("Expected geographic WGS84")
                    bounds=from_bounds(min(lon),min(lat),max(lon),max(lat),src.transform)
                    r,c=int(bounds.row_off),int(bounds.col_off)
                    win=Window(c,r,int(np.ceil(bounds.col_off+bounds.width))-c,int(np.ceil(bounds.row_off+bounds.height))-r)
                    data=src.read(1,window=win)
                    transform=src.window_transform(win)
                    profile=dict(driver="GTiff",dtype=data.dtype,crs=src.crs,transform=transform,
                                 height=data.shape[0],width=data.shape[1],count=1,nodata=src.nodata)
            with rasterio.open(file,"w",**profile) as dst:
                dst.write(data,1)
            meta=dict(url=url,provider=provider,units=units,terms=terms,epoch=epoch,
                      acquired=datetime.now(timezone.utc).isoformat(),crs="EPSG:4326",
                      bounds=list(rasterio.transform.array_bounds(*data.shape,transform)),
                      resolution_degrees=transform.a,time_resolution="static",
                      missing_value=profile["nodata"],width=data.shape[1],height=data.shape[0],
                      caveat="Native pixel subset, rectangular envelope extends past study boundary",
                      sha256=hashlib.sha256(file.read_bytes()).hexdigest())
            manifest.write_text(json.dumps(meta,indent=2))
            print(name,data.shape)
        except rasterio.errors.RasterioIOError as exc:
            print(name,"unavailable",exc)


if __name__=="__main__":
    main()
