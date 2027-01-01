"""Download the SURGE weather and map data again.

Sources: India Meteorological Department, Pune (rainfall, max/min temperature)
and GADM 4.1 (district boundaries). Needs only Python 3, no packages.

    python3 SURGE_download_weather.py                      # everything, 1966-2025
    python3 SURGE_download_weather.py --only max min       # just temperature
    python3 SURGE_download_weather.py --start 2020 --end 2025 --out SURGE

Files go into the same folders and names the project uses. Files that already
exist are skipped, so an interrupted run can simply be started again.
"""
import argparse
import calendar
import http.client
import sys
import time
import urllib.parse
import urllib.request
import zipfile
from pathlib import Path

IMD = "https://www.imdpune.gov.in/cmpg/Griddata/"
GADM = "https://geodata.ucdavis.edu/gadm/gadm4.1/shp/gadm41_IND_shp.zip"

# name: (page, form field, folder, file name)
SOURCES = {
    "rain": ("RF25.php", "RF25", "Rainfall_data", "RF25_ind{year}_rfp25.nc"),
    "max": ("maxtemp.php", "maxtemp", "Max_temp_data", "Maxtemp_MaxT_{year}.GRD"),
    "min": ("mintemp.php", "mintemp", "Min_temp_data", "Mintemp_MinT_{year}.GRD"),
}


def open_year(kind, year):
    page, field, _, _ = SOURCES[kind]
    body = urllib.parse.urlencode({field: year}).encode()
    request = urllib.request.Request(IMD + page, data=body, headers={"User-Agent": "Mozilla/5.0"})
    return urllib.request.urlopen(request, timeout=120)


def save(response, path):
    """Write to a .part file first, so a broken download never looks complete."""
    path.parent.mkdir(parents=True, exist_ok=True)
    part = path.with_name(path.name + ".part")
    expected = response.headers.get("Content-Length")
    with response, open(part, "wb") as f:
        while chunk := response.read(1 << 20):
            f.write(chunk)
    if expected and part.stat().st_size != int(expected):
        raise ValueError("download was cut short")
    return part


def check(kind, year, part):
    days = 366 if calendar.isleap(year) else 365
    if kind == "rain":
        with open(part, "rb") as f:
            magic = f.read(4)
        if not (magic.startswith(b"CDF") or magic == b"\x89HDF"):
            raise ValueError("server did not return a NetCDF file")
        if part.stat().st_size < days * 129 * 135 * 4:  # 129 x 135 grid per day
            raise ValueError("incomplete file; the year may not be fully available")
    else:  # 31 x 31 grid of 4-byte numbers for each day
        if part.stat().st_size != days * 31 * 31 * 4:
            raise ValueError("unexpected file size; the year may be unavailable or incomplete")


def fetch(label, path, opener, checker, tries=3):
    if path.exists():
        print(f"skip  {label} (already there)")
        return True
    for attempt in range(1, tries + 1):
        try:
            part = save(opener(), path)
            checker(part)
            part.replace(path)
            print(f"ok    {label}  {path.stat().st_size / 1e6:.1f} MB")
            return True
        except (OSError, ValueError, http.client.HTTPException, zipfile.BadZipFile) as error:
            path.with_name(path.name + ".part").unlink(missing_ok=True)
            print(f"retry {label} ({attempt}/{tries}): {error}")
            time.sleep(5 * attempt)
    return False


def check_zip(part):
    with zipfile.ZipFile(part) as z:
        if z.testzip():
            raise ValueError("damaged zip file")


def main():
    p = argparse.ArgumentParser(description="Download SURGE weather and map data")
    p.add_argument("--only", nargs="+", choices=[*SOURCES, "map"], default=[*SOURCES, "map"])
    p.add_argument("--start", type=int, default=1966)
    p.add_argument("--end", type=int, default=2025)
    p.add_argument("--out", type=Path, default=Path("SURGE"))
    a = p.parse_args()

    failed = []
    for kind in a.only:
        if kind == "map":
            folder = a.out / "gadm41_IND_shp"
            archive = folder / "gadm41_IND_shp.zip"
            if fetch("map", archive, lambda: urllib.request.urlopen(GADM, timeout=120), check_zip):
                with zipfile.ZipFile(archive) as z:
                    z.extractall(folder)
            else:
                failed.append("map")
            continue
        _, _, folder, name = SOURCES[kind]
        for year in range(a.start, a.end + 1):
            path = a.out / folder / name.format(year=year)
            fresh = not path.exists()
            if not fetch(f"{kind} {year}", path, lambda: open_year(kind, year),
                         lambda part: check(kind, year, part)):
                failed.append(f"{kind} {year}")
            if fresh:
                time.sleep(2)  # be polite to the server

    if failed:
        sys.exit("Failed: " + ", ".join(failed))
    print("All done.")


if __name__ == "__main__":
    main()
