"""Archive NOAA ISD reports and extract development event accumulations verbatim."""
import csv
import hashlib
import json
import subprocess
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parent
DIR = ROOT/"data/real_world/noaa_isd_v1"
DATES = {2022:("2022-09-03","2022-09-06"),2024:("2024-10-20","2024-10-23")}


def main():
    DIR.mkdir(parents=True, exist_ok=True)
    rows = []
    for year,(start,end) in DATES.items():
        url=f"https://noaa-global-hourly-pds.s3.amazonaws.com/{year}/43295099999.csv"
        path=DIR/f"bengaluru_{year}.csv"
        if not path.exists():
            data=subprocess.check_output(["curl.exe","-fsS","--max-filesize","2500000",url])
            path.write_bytes(data)
        digest=hashlib.sha256(path.read_bytes()).hexdigest()
        manifest=path.with_suffix(".manifest.json")
        if manifest.exists():
            if json.loads(manifest.read_text())["sha256"]!=digest:
                raise ValueError("Station cache checksum changed")
        else:
            meta=dict(provider="NOAA NCEI Global Hourly (ISD)",url=url,sha256=digest,
                      acquired_utc=datetime.fromtimestamp(path.stat().st_mtime,timezone.utc).isoformat(),
                      coverage_year=year,station="43295099999 BANGALORE",point=[12.9666666,77.5833333],
                      units="AA1-AA4 tenths of mm and explicit accumulation hours",
                      temporal_resolution="irregular station reports, UTC end times",spatial_resolution="station point",
                      crs="geographic latitude/longitude, source datum unspecified",
                      terms="https://www.ncei.noaa.gov/access/disclaimer",
                      limitations="Retain condition and QC flags. Duplicate and missing reports possible.")
            manifest.write_text(json.dumps(meta,indent=2))
        with path.open(newline="") as f:
            for report in csv.DictReader(f):
                if not start<=report["DATE"][:10]<=end:
                    continue
                for group in ("AA1","AA2","AA3","AA4"):
                    value=report.get(group)
                    if value:
                        hours,depth,condition,qc=value.split(",")
                        if hours!="99" and depth!="9999":
                            rows.append(dict(end_utc=report["DATE"]+"Z",field=group,hours=int(hours),
                                             mm=int(depth)/10,condition=condition,quality=qc))
    with (DIR/"event_reports.csv").open("w",newline="") as f:
        writer=csv.DictWriter(f,fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    print(len(rows),"reported accumulations;",sum(r["hours"]==3 for r in rows),"direct 3h entries")


if __name__=="__main__":
    main()
