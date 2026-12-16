# narr_winds.py - 850 and 925 hPa winds from NOAA's North American Regional Reanalysis (NARR)
#
# Source: NOAA PSL THREDDS OPeNDAP, Datasets/NARR/pressure/{uwnd,vwnd}.YYYYMM.nc (no account).
# 32 km Lambert-conformal grid, every 3 hours, 1979 to present. Only the nearest grid cell to
# each point is requested, for Oct-Dec of each fall plus the first day of January (to close the
# night of Dec 31). ERA5 was tried first: Google's ARCO-ERA5 bucket and the NSF NCAR mirror on AWS
# both store one global field per hour (~100 MB per hour per variable), which would mean
# terabytes for 30 falls, so NARR is used instead.
#
# The PSL copies of NARR u/v turn out to be earth-relative already: against JMA (wind_compare.py)
# the stored winds agree far better (median direction difference ~5 deg) than the same winds rotated
# from the Lambert grid (~21 deg). So no rotation is applied (rotate=False by default).
# Saved once to data/narr_points.csv (raw grid-relative u, v at 3-hourly UTC times).
import os, re, time, urllib.request
from concurrent.futures import ThreadPoolExecutor
import numpy as np
import pandas as pd

BASE = "https://psl.noaa.gov/thredds/dodsC/Datasets/NARR/pressure/"
NARR_CSV = os.path.join("data", "narr_points.csv")
LEVEL_SLICE = "[3:3:6]"            # level index 3 = 925 hPa, 6 = 850 hPa
LEVELS = {0: "925hPa", 1: "850hPa"}
CONE = np.sin(np.deg2rad(50.0))
LOV = -107.0

POINTS = {
    "KAPX": (44.90635, -84.719533), "KBUF": (42.948789, -78.736781), "KCLE": (41.413217, -81.859867),
    "KDTX": (42.7, -83.471667), "KTYX": (43.755694, -75.679861), "Sudbury": (46.5, -81.0),
}


def _get(url, tries=5):
    for k in range(tries):
        try:
            with urllib.request.urlopen(url, timeout=300) as r:
                return r.read().decode()
        except Exception as e:
            if k == tries - 1:
                raise
            time.sleep(5 * (k + 1))


def _values(txt, name):
    """Parse an OPeNDAP ASCII response: rows like '[i][j], v, v, ...' after the 'name.name[...]' header."""
    part = txt.split(f"{name}.{name}", 1)[1] if f"{name}.{name}" in txt else txt.split(f"\n{name}[", 1)[1]
    part = part.split(f"\n{name}.time", 1)[0]
    vals = []
    for line in part.splitlines()[1:]:
        line = line.strip()
        if not line:
            continue
        m = re.match(r"^((\[\d+\])+),\s*(.*)$", line)
        body = m.group(3) if m else line
        try:
            vals.extend(float(v) for v in body.split(","))
        except ValueError:
            break                                   # next section (e.g. a map variable) starts
    return np.array(vals)


def grid_cells():
    txt = _get(BASE + "uwnd.199510.nc.ascii?lat[0:1:276][0:1:348],lon[0:1:276][0:1:348]")
    lat = _values(txt.split("lon.lon")[0], "lat").reshape(277, 349)
    lon = _values("lon.lon" + txt.split("lon.lon", 1)[1], "lon").reshape(277, 349)
    cells = {}
    for p, (la, lo) in POINTS.items():
        d = (lat - la) ** 2 + ((lon - lo) * np.cos(np.deg2rad(la))) ** 2
        y, x = np.unravel_index(np.argmin(d), d.shape)
        cells[p] = (int(y), int(x), float(lat[y, x]), float(lon[y, x]))
    return cells


def _month(var, year, month, cells, first_day_only=False):
    fname = f"{var}.{year}{month:02d}.nc"
    dds = _get(BASE + fname + ".dds")
    nt = int(re.search(r"time\[time = (\d+)\]", dds).group(1))
    t1 = 7 if first_day_only else nt - 1
    times = _values(_get(BASE + fname + f".ascii?time[0:1:{t1}]"), "time")
    out = []
    for p, (y, x, _, _) in cells.items():
        txt = _get(BASE + fname + f".ascii?{var}[0:1:{t1}]{LEVEL_SLICE}[{y}][{x}]")
        v = _values(txt, var).reshape(len(times), 2)
        for li, lev in LEVELS.items():
            out.append(pd.DataFrame({"point": p, "time_h": times, "level": lev, var: v[:, li]}))
    return pd.concat(out)


def download(seasons, workers=4):
    cells = grid_cells()
    jobs = []
    for s in seasons:
        for var in ("uwnd", "vwnd"):
            jobs += [(var, s, m, False) for m in (10, 11, 12)] + [(var, s + 1, 1, True)]
    print(f"NARR: {len(jobs)} month files x {len(cells)} points")
    done = []
    with ThreadPoolExecutor(workers) as ex:
        for k, df in enumerate(ex.map(lambda j: _month(j[0], j[1], j[2], cells, j[3]), jobs)):
            done.append(df)
            if (k + 1) % 24 == 0:
                print(f"  {k + 1} of {len(jobs)} month files")
    d = pd.concat(done)
    d = (d.groupby(["point", "time_h", "level"]).first().reset_index())
    d["time"] = pd.Timestamp("1800-01-01") + pd.to_timedelta(d.time_h, unit="h")
    d = d.drop(columns="time_h")
    for p, (y, x, la, lo) in cells.items():
        d.loc[d.point == p, ["cell_lat", "cell_lon"]] = la, lo
    d.to_csv(NARR_CSV, index=False)
    return d


def load(seasons=range(1995, 2026)):
    if os.path.exists(NARR_CSV):
        return pd.read_csv(NARR_CSV, parse_dates=["time"])
    return download(seasons)


def earth_relative(d, rotate=False):
    """Grid-relative (uwnd, vwnd) -> east/north (u, v) toward which the wind blows."""
    d = d.copy()
    if rotate:
        a = np.deg2rad(CONE * (d.cell_lon - LOV))
        d["u"] = np.cos(a) * d.uwnd + np.sin(a) * d.vwnd
        d["v"] = -np.sin(a) * d.uwnd + np.cos(a) * d.vwnd
    else:
        d["u"], d["v"] = d.uwnd, d.vwnd
    return d


def hourly(d, rotate=False):
    """3-hourly NARR -> hourly UTC table per point, u/v interpolated linearly, with speed and the
    direction the wind blows FROM per level (the format of data/winds_hourly.csv)."""
    e = earth_relative(d, rotate)
    w = e.pivot_table(index=["point", "time"], columns="level", values=["u", "v"])
    w.columns = [f"{a}_{b}" for a, b in w.columns]
    out = []
    for p, g in w.groupby(level=0):
        g = g.droplevel(0)
        full = pd.date_range(g.index.min(), g.index.max(), freq="h")
        g = g.reindex(full).interpolate(limit=2, limit_area="inside")
        g = g[g.index.month.isin([10, 11, 12, 1])]
        r = pd.DataFrame({"station": p, "time": g.index})
        for lev in ("850hPa", "925hPa"):
            u, v = g[f"u_{lev}"].values, g[f"v_{lev}"].values
            r[f"wind_speed_{lev}"] = np.hypot(u, v)
            r[f"wind_direction_{lev}"] = np.degrees(np.arctan2(-u, -v)) % 360
        out.append(r)
    return pd.concat(out, ignore_index=True)


if __name__ == "__main__":
    t = time.time()
    d = load()
    print(f"{len(d)} rows, {d.time.min()} to {d.time.max()}, {time.time() - t:.0f} s")
    print(d.groupby("point")[["cell_lat", "cell_lon"]].first())
