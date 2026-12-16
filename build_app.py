# build_app.py - run the forecast and write a single-page browser app:
# output/waterfowl_forecast.html
#
# It first refreshes output/forecast.csv (forecast_today.write_forecast(): the live forecast, the
# only forecast output file) and then builds the page from that file. The page embeds the outlook
# and the season's daily levels so far: Push chance (Low / Watch / Likely) and Flying conditions (Poor / Fair / Good,
# from the 925 hPa tailwind and rain or snow over the shaded area on the night BEFORE each hunt day,
# plus Barrie's 6-10 am hunt-morning wind and temperature; see forecast_today.py). The
# movement-level model barely beat always guessing Steady, so it is not shown.
# The map is shaded by push chance only (Low grey, Watch yellow, Likely red). Flying conditions sit
# in a corner badge on the map with a wind arrow, and as a thin strip under the day buttons;
# the waterfowl hint duck sits in the opposite corner. Leaflet (map library) and Esri World Street Map tiles load from the internet;
# everything else works offline. The hunt log is stored in the browser (localStorage) on the
# computer that opens the file, and can be exported as CSV.
import json, os
import numpy as np
import pandas as pd
from forecast_today import write_forecast, OUT_DIR, FORECAST_CSV
from models_file import read_models
from forecast_today import level_settings, LATE_SEASON_START, LATE_SEASON_LABEL
import forecast_today as FT

HTML_PATH = os.path.join(OUT_DIR, "waterfowl_forecast.html")
# Hunt log activity guide: what None / Low / Medium / High mean (birds seen in the morning).
# Change the ranges here only; the page's guide line and hover tips are built from this.
COUNT_GUIDE = {
    "ducks": {"None": "0", "Low": "1–19", "Medium": "20–50", "High": "50–150", "Extremely high": "150+", "Other": "type the count"},
    "geese": {"None": "0", "Low": "under 50", "Medium": "50–150", "High": "150–500", "Extremely high": "500+", "Other": "type the count"},
}
# Legal shooting hours for migratory game birds (federal rule): this many minutes before sunrise to after sunset.
SHOOT_MINUTES = 30
# Forecast days this many days ahead or more are faded on the strip, day cards and Home ("less certain").
FAR_DAYS = 5
# "What to expect" species note (rule of thumb). The first rule that matches a day wins. Conditions (all optional):
#   from / to: "MM-DD" date window (inclusive); front_min: Front strength at least this, or the cold front flag
#   is on when or_flag is true; temp_max / temp_min: hunt-morning temperature (6-10 am) at most / at least, in C.
SPECIES_RULES = [
    {"to": "10-15", "text": "Early season: blue-winged and green-winged teal and wood ducks, plus local mallards and geese."},
    {"from": "10-16", "to": "10-31", "front_min": 7, "or_flag": True,
     "text": "Front up north: first fresh mallards, black ducks and Canada geese; the last teal and wood ducks pull out."},
    {"from": "10-16", "to": "10-31", "text": "Last of the teal and wood ducks; local mallards and geese building."},
    {"from": "11-01", "front_min": 7, "or_flag": True,
     "text": "Front up north: fresh mallards, black ducks and Canada geese likely; divers (bluebills, buffleheads, goldeneye) moving on the big lakes."},
    {"from": "11-01", "temp_max": -5,
     "text": "Hard cold: mallards, black ducks and geese on the move; small water freezing, divers on big open water."},
    {"from": "11-01", "temp_min": 3, "text": "Mild, open water: local mallards and geese; a few divers on the big lakes."},
    {"from": "12-01", "text": "Late season: mallards, black ducks and Canada geese, with divers (bluebills, buffleheads, goldeneye) on open big water."},
    {"from": "11-01", "text": "Seasonable: mallards, black ducks and Canada geese; divers (bluebills, buffleheads, goldeneye) building on the big lakes."},
]
# Every run appends its Simcoe outlook here; earlier rows are never rewritten.
ARCHIVE_CSV = os.path.join(OUT_DIR, "forecast_archive.csv")
ARCHIVE_COLS = ["run_at", "issued", "simcoe_date", "days_ahead", "chance", "level", "normal", "cold_front", "flying", "hunt_score", "front_arrival", "s_wind_release"]


def append_archive(days, issued):
    """Append this run's outlook (Simcoe days from the issue date on) to the archive and return the
    whole archive. Opened in append mode, so earlier rows are never overwritten."""
    run_at = pd.Timestamp.now().strftime("%Y-%m-%d %H:%M:%S")
    new = pd.DataFrame([{"run_at": run_at, "issued": issued, "simcoe_date": d["date"], "days_ahead": d["days_ahead"],
                         "chance": d["chance"], "level": d["level"], "normal": d["normal"],
                         "cold_front": d["cold_front"], "flying": d["flying"] or "",
                         "hunt_score": "" if d.get("hunt_score") is None else int(d["hunt_score"]),
                         "front_arrival": d["front_arrival"], "s_wind_release": d["s_release"] is not None} for d in days], columns=ARCHIVE_COLS)
    exists = os.path.exists(ARCHIVE_CSV) and os.path.getsize(ARCHIVE_CSV) > 0
    if exists:
        old = pd.read_csv(ARCHIVE_CSV, keep_default_na=False, dtype=str)
        missing = [c for c in ARCHIVE_COLS if c not in old.columns]
        if missing:            # one-time: add the new column, blank for earlier runs (their values are unchanged)
            for c in missing:
                old[c] = ""
            old[ARCHIVE_COLS].to_csv(ARCHIVE_CSV, index=False)
    with open(ARCHIVE_CSV, "a", encoding="utf-8", newline="") as f:
        new.to_csv(f, header=not exists, index=False)
    return pd.read_csv(ARCHIVE_CSV, keep_default_na=False)

# Approximate outline of Simcoe County (lat, lon), drawn by hand from the shorelines of
# Nottawasaga Bay / Georgian Bay, the Severn River, Lake Couchiching and Lake Simcoe.
SIMCOE_OUTLINE = [
    [44.50, -80.23], [44.51, -80.10], [44.53, -80.01], [44.62, -80.03], [44.72, -80.08],
    [44.83, -80.10], [44.80, -79.98], [44.77, -79.93], [44.75, -79.88], [44.76, -79.78],
    [44.80, -79.72], [44.85, -79.62], [44.80, -79.45], [44.75, -79.33], [44.64, -79.37],
    [44.60, -79.42], [44.50, -79.45], [44.42, -79.58], [44.38, -79.68], [44.33, -79.60],
    [44.28, -79.53], [44.20, -79.54], [44.11, -79.56], [44.07, -79.61], [44.02, -79.66],
    [44.00, -79.80], [44.03, -79.95], [44.08, -80.06], [44.18, -80.12], [44.30, -80.12],
    [44.40, -80.20], [44.45, -80.26],
]


def num(v, nd=4):
    return None if v is None or (isinstance(v, float) and np.isnan(v)) or pd.isna(v) else round(float(v), nd)


def txt(v):
    return v if isinstance(v, str) and v else None


GEO_FILES = {"basemap": "basemap_10m.geojson", "push_area": "forecast_area.geojson", "zones": "hunting_zones.geojson",
             "roads": "roads_10m.geojson"}   # roads: made once by prep_roads.py
# Small files the daily build reads live in assets/ (copied there by export_site_data.py), so the repo needs no data/ folder.
# On the PC, data/ is used if assets/ doesn't have the file.
ASSETS_DIR = "assets"
def asset_path(f):
    p = os.path.join(ASSETS_DIR, f)
    return p if os.path.exists(p) else os.path.join("data", f)
LIMITS_JSON = asset_path("bag_limits_2026.json")
# Town labels on the forecast map: (name, lat, lon, label side "r"/"l", tier). Tier 1 = main Simcoe towns,
# 2 = other Simcoe towns, 3 = surrounding towns for reference. Lower tiers win when labels overlap; the page
# hides any label that would overlap one already placed, or fall off the map, at the current zoom.
TOWNS = [["Barrie", 44.389, -79.690, "r", 1], ["Orillia", 44.608, -79.420, "r", 1], ["Collingwood", 44.500, -80.217, "l", 1],
         ["Midland", 44.750, -79.887, "r", 1],
         ["Penetanguishene", 44.770, -79.934, "l", 2], ["Wasaga Beach", 44.520, -80.016, "r", 2],
         ["Alliston", 44.153, -79.868, "r", 2], ["Innisfil", 44.300, -79.567, "r", 2],
         ["Toronto", 43.653, -79.383, "r", 3], ["Sudbury", 46.490, -80.990, "r", 3], ["North Bay", 46.309, -79.461, "r", 3],
         ["Parry Sound", 45.347, -80.035, "r", 3], ["Huntsville", 45.326, -79.218, "r", 3], ["Bracebridge", 45.041, -79.307, "r", 3],
         ["Gravenhurst", 44.918, -79.373, "r", 3], ["Owen Sound", 44.567, -80.943, "l", 3], ["Meaford", 44.607, -80.591, "r", 3],
         ["Peterborough", 44.305, -78.320, "r", 3], ["Lindsay", 44.356, -78.739, "r", 3], ["Orangeville", 43.920, -80.094, "l", 3],
         ["Newmarket", 44.050, -79.461, "r", 3], ["Kitchener", 43.452, -80.493, "r", 3], ["Hamilton", 43.256, -79.869, "r", 3],
         ["London", 42.984, -81.246, "r", 3], ["Sarnia", 42.975, -82.406, "r", 3], ["Goderich", 43.743, -81.714, "r", 3],
         ["Kincardine", 44.177, -81.637, "r", 3], ["Tobermory", 45.255, -81.665, "r", 3],
         ["Little Current", 45.979, -81.925, "r", 3], ["Espanola", 46.258, -81.767, "r", 3], ["Elliot Lake", 46.383, -82.653, "r", 3],
         ["Sault Ste. Marie", 46.522, -84.346, "r", 3], ["Wawa", 47.990, -84.774, "r", 3], ["Chapleau", 47.840, -83.400, "r", 3],
         ["Temiskaming Shores", 47.510, -79.680, "r", 3], ["Mattawa", 46.317, -78.701, "r", 3], ["Pembroke", 45.826, -77.111, "r", 3],
         ["Bancroft", 45.057, -77.857, "r", 3], ["Oshawa", 43.897, -78.863, "r", 3], ["Belleville", 44.163, -77.383, "r", 3],
         ["Kingston", 44.231, -76.486, "l", 3],   # Ottawa (75.7 W) is east of the map edge at 76 W, so left out
         ["Buffalo", 42.886, -78.878, "r", 3], ["Rochester", 43.156, -77.612, "r", 3], ["Detroit", 42.331, -83.046, "r", 3],
         ["Flint", 43.012, -83.687, "r", 3], ["Bay City", 43.594, -83.889, "r", 3], ["Alpena", 45.062, -83.433, "r", 3],
         ["Cheboygan", 45.647, -84.474, "r", 3]]


def load_geo():
    """Offline map layers (made once by prep_map_zones.py) and the 2026-2027 bag limits, baked into the page."""
    geo = {"towns": TOWNS}
    for k, f in GEO_FILES.items():
        path = asset_path(f)
        geo[k] = json.load(open(path, encoding="utf-8")) if os.path.exists(path) else None
    geo["limits"] = json.load(open(LIMITS_JSON, encoding="utf-8")) if os.path.exists(LIMITS_JSON) else None
    return geo


# Driver groups for the "why" panel. Each group's effect on a day is the sum of weight x standardised input
# over its features, exactly as the live model scores the day (log-odds units). Features a model doesn't use
# are skipped, so for October days the northern cold/snow and ice groups are "not used".
DRIVER_GROUPS = {
    "pressure": ["pressure_change"], "cold_drop": ["temp_change"], "nw": ["nw_next_day"], "since_front": ["days_since_front"],
    "built_up": ["cold_moosonee", "cold_geraldton", "frost_moosonee", "frost_geraldton",
                 "snow5_days_moosonee", "snow5_days_geraldton", "sudbury_anom30"],
    "ice": ["ice_gl"], "other": ["sudbury_anom", "moosonee_anom", "day_of_season"],
}
NORTH_FIELDS = ["cold_moosonee", "cold_geraldton", "frost_moosonee", "frost_geraldton",
                "snow5_days_moosonee", "snow5_days_geraldton", "ice_gl", "sudbury_anom30"]


def driver_effects(m, row):
    """Per-group effect (log-odds) and, for built_up and ice, how far the inputs sit from their usual level (mean z)."""
    eff, zs = {}, {}
    for g, feats in DRIVER_GROUPS.items():
        tot, zl, used = 0.0, [], False
        for f in feats:
            if f not in m["features"]:
                continue
            k = m["features"].index(f)
            x = row.get(f, np.nan)
            if pd.isna(x):
                continue
            z = (float(x) - m["mean"][k]) / m["std"][k]
            tot += m["weights"][k + 1] * z; zl.append(z); used = True
        eff[g] = round(tot, 3) if used else None
        zs[g] = round(float(np.mean(zl)), 2) if zl else None
    return eff, zs


DAY_WX = ["simcoe_tmax", "simcoe_tmin", "simcoe_wind_from", "simcoe_wind_kmh", "sudbury_tmax", "sudbury_tmin"]


def day_wx(r):
    """Daily weather for the Home strip: Simcoe (Barrie) and Sudbury high/low, Simcoe wind from and km/h."""
    return {c: num(r.get(f"day_{c}", np.nan), 0) for c in DAY_WX}


def fly_part(r, tag):
    """One flying-conditions window for a hunt day: 'night' (18:00 the evening before -> 06:00) or 'day' (06:00 -> 18:00)."""
    g = lambda c, dp: num(r.get(f"simcoe_fly_{tag}_{c}", np.nan), dp)
    return {"flying": txt(r.get(f"simcoe_fly_{tag}")), "tailwind": g("tailwind", 1), "precip": g("precip", 1),
            "wind_to": g("wind_to", 0), "wind_speed": g("wind_speed", 1)}


def hs_of(r):
    """Raw inputs so the page can recompute the hunt score for a saved spot (same rule as forecast_today.hunt_score)."""
    return {"pp": num(r.get("simcoe_hs_pp", np.nan), 4), "late": str(r.get("simcoe_hs_late", False)) == "True",
            "fn": txt(r.get("simcoe_fly_night")), "fd": txt(r.get("simcoe_fly_day")),
            "front": str(r.get("simcoe_front_flag", False)) == "True",
            "wf": num(r.get("simcoe_hunt_wind_from", np.nan), 4), "wk": num(r.get("simcoe_hunt_wind_kmh", np.nan), 4),
            "pr": num(r.get("simcoe_score_precip", np.nan), 4), "mpr": num(r.get("simcoe_hunt_precip", np.nan), 4),
            "fnh": txt(r.get("simcoe_held_fly_night")), "nrain": num(r.get("simcoe_held_night_precip", np.nan), 2), "dws": num(r.get("simcoe_fly_day_wind_speed", np.nan), 4),
            "dwt": num(r.get("simcoe_fly_day_wind_to", np.nan), 4), "setup": num(r.get("simcoe_setup_strength", np.nan), 0),
            "level": txt(r.get("simcoe_level")), "full": num(r.get("simcoe_fullday_precip", np.nan), 2)}


# Wind tab: hourly wind on a 6 x 4 grid over the forecast box, ground (10 m) and 925 hPa (about 750 m up).
WIND_GRID_JSON = os.path.join(OUT_DIR, "wind_grid.json")
WIND_LONS = [round(-81.7 + i * (3.3 / 5), 3) for i in range(6)]       # covers the forecast area with a margin
WIND_LATS = [round(43.85 + j * (1.2 / 3), 3) for j in range(4)]


def wind_grid():
    """One batched Open-Meteo call for all 24 points; saved to output/wind_grid.json and reused if the call fails."""
    from weather_step2 import fetch_json
    pts = [(la, lo) for la in WIND_LATS for lo in WIND_LONS]             # latitude-major order
    try:
        js = fetch_json(FT.FORECAST_URL, {"latitude": ",".join(str(a) for a, _ in pts), "longitude": ",".join(str(b) for _, b in pts),
                                          "hourly": "wind_speed_10m,wind_direction_10m,wind_gusts_10m,wind_speed_925hPa,wind_direction_925hPa",
                                          "past_days": 1, "forecast_days": 16, "timezone": FT.TZ, "wind_speed_unit": "kmh"})
        js = js if isinstance(js, list) else [js]
        times = js[0]["hourly"]["time"]
        out = {"lats": WIND_LATS, "lons": WIND_LONS, "times": times, "fetched": pd.Timestamp.now().strftime("%Y-%m-%d %H:%M")}
        for key, sp, dr in (("g", "wind_speed_10m", "wind_direction_10m"), ("a", "wind_speed_925hPa", "wind_direction_925hPa")):
            U, V = [], []
            for t in range(len(times)):
                u, v = [], []
                for j in js:
                    S, D = j["hourly"][sp][t], j["hourly"][dr][t]
                    if S is None or D is None: u.append(None); v.append(None); continue
                    r = np.deg2rad(D)                                   # D = direction the wind comes FROM
                    u.append(round(float(-S * np.sin(r)), 1)); v.append(round(float(-S * np.cos(r)), 1))
                U.append(u); V.append(v)
            out[key] = {"u": U, "v": V}
        out["g"]["gust"] = [[None if j["hourly"]["wind_gusts_10m"][t] is None else round(float(j["hourly"]["wind_gusts_10m"][t]), 1)
                             for j in js] for t in range(len(times))]         # gusts exist at ground level only
        json.dump(out, open(WIND_GRID_JSON, "w"), separators=(",", ":"))
        return out
    except Exception as e:
        print(f"  Wind grid unavailable, using the saved copy: {e}")
        try:
            return json.load(open(WIND_GRID_JSON))
        except Exception:
            return None


# ---- Forecast tab extras, read only from files already in output/ ----
def push_history():
    """Weekly count of radar push events Oct 1 - Dec 31, 1996-2025, using the app's own definitions:
    October from regional_events_night.csv (3+ radars), November-December from regional_events_late.csv (2+ radars).
    Also the last season's event dates and the 5 biggest push nights (push_night.csv, summed multiple of normal)."""
    try:
        oct_ = pd.read_csv(os.path.join(OUT_DIR, "regional_events_night.csv"), parse_dates=["start"])
        late = pd.read_csv(os.path.join(OUT_DIR, "regional_events_late.csv"), parse_dates=["start"])
    except FileNotFoundError:
        return None
    oct_ = oct_[oct_.start.dt.month == 10]
    late = late[late.start.dt.month.isin([11, 12])]
    ev = pd.concat([oct_.assign(src="3+ radars"), late.assign(src="2+ radars")], ignore_index=True)
    ev = ev[(ev.season >= 1996) & (ev.season <= 2025)]
    doy = (ev.start - pd.to_datetime(ev.start.dt.year.astype(str) + "-10-01")).dt.days
    wk = np.minimum(doy // 7, 12)
    weeks = []
    for k in range(13):
        a = pd.Timestamp("2026-10-01") + pd.Timedelta(days=7 * k)
        b = pd.Timestamp("2026-12-31") if k == 12 else a + pd.Timedelta(days=6)
        weeks.append({"start": f"{a:%m-%d}", "end": f"{b:%m-%d}", "n": int((wk == k).sum())})
    ev10 = ev[ev.season >= 2016]
    wk10 = np.minimum(((ev10.start - pd.to_datetime(ev10.start.dt.year.astype(str) + "-10-01")).dt.days) // 7, 12)
    weeks10 = [int((wk10 == k).sum()) for k in range(13)]
    last = int(ev.season.max())
    top = []
    top_json = os.path.join(OUT_DIR, "push_top10.json")      # written by export_site_data.py from push_night.csv
    if os.path.exists(top_json):
        top = json.load(open(top_json, encoding="utf-8"))
    else:
      try:
        pn = pd.read_csv(os.path.join(OUT_DIR, "push_night.csv"), parse_dates=["date"],
                         usecols=["station", "date", "season", "ratio", "push"])
        top = push_top10_from(pn)
      except (FileNotFoundError, ValueError):
        pass
    return {"weeks": weeks, "weeks10": weeks10, "n_seasons10": 10, "seasons": "1996-2025", "n_events": int(len(ev)), "n_seasons": 30,
            "last_season": last, "last_dates": sorted(f"{d:%Y-%m-%d}" for d in ev[ev.season == last].start),
            "top": top}


def push_top10_from(pn):
    """The 10 biggest push nights 1996-2025 from push_night.csv rows (October needs 3+ radars, Nov-Dec 2+)."""
    pn = pn[(pn.push == True) & pn.date.dt.month.isin([10, 11, 12]) & (pn.season >= 1996) & (pn.season <= 2025)]
    g = pn.groupby("date").agg(n=("station", "count"), tot=("ratio", "sum"), mean=("ratio", "mean"),
                               st=("station", lambda x: ",".join(sorted(x))))
    g = g[g.n >= np.where(g.index.month == 10, 3, 2)].sort_values("tot", ascending=False).head(10)
    return [{"date": f"{d:%Y-%m-%d}", "n": int(r.n), "mean": round(float(r["mean"]), 1), "tot": round(float(r.tot), 1), "stations": r.st} for d, r in g.iterrows()]


def north_normals():
    """Snow depth and Great Lakes ice vs their 1996-2025 means, by week: output/north_normals.json (written by
    export_site_data.py), or parsed from the step 18 log if that file isn't there."""
    js = os.path.join(OUT_DIR, "north_normals.json")
    if os.path.exists(js):
        return json.load(open(js, encoding="utf-8"))
    return north_normals_from_log()


def north_normals_from_log():
    path = os.path.join(OUT_DIR, "step18_log.txt")
    if not os.path.exists(path):
        return []
    rows, on = [], False
    for line in open(path, encoding="utf-8"):
        if "Moosonee 1996-2025 mean" in line:
            on = True; continue
        if on:
            parts = line.split()
            if len(parts) == 7 and parts[0][:4].isdigit() and parts[0][4] == "-":
                v = [float(x) for x in parts[1:]]
                rows.append({"date": parts[0], "moos": v[0], "moos_mean": v[1], "ger": v[2], "ger_mean": v[3], "ice": v[4], "ice_mean": v[5]})
            elif rows:
                break
    return rows


def build_data():
    write_forecast()                                   # refreshes output/forecast.csv
    out = pd.read_csv(FORECAST_CSV, parse_dates=["date", "issued"])
    cfg = read_models()
    today, last_day, era5_to = out.issued.iloc[0], out.weather_to.iloc[0], out.era5_to.iloc[0]
    rows = out.set_index("date")
    shift = cfg.get("simcoe_shift_days", 1)
    lv = cfg["levels"]

    days = []
    for d, r in rows[rows.index >= today].iterrows():
        if pd.isna(r.get("simcoe_probability", np.nan)):
            continue
        drv_date = d + pd.Timedelta(days=shift)
        drv = rows.loc[drv_date]
        m = cfg["models"][drv.model]
        days.append({
            "date": f"{d:%Y-%m-%d}", "days_ahead": int((d - today).days),
            "chance": num(r.simcoe_probability), "level": txt(r.simcoe_level), "multiple": num(r.simcoe_multiple, 2),
            "normal": num(drv.normal_chance), "regional_chance": num(r.probability), "regional_level": txt(r.level),
            "driver_date": f"{drv_date:%Y-%m-%d}", "model": drv.model, "front_drop": m["front_drop"],
            "pressure_change": num(drv.pressure_change, 1), "temp_change": num(drv.temp_change, 1),
            "nw_next_day": num(drv.nw_next_day, 0), "nw_wind_from": num(drv.get("nw_wind_from", np.nan), 0), "days_since_front": num(drv.days_since_front, 0),
            "flying": txt(r.get("simcoe_flying")),
            "fly_night": fly_part(r, "night"), "fly_day": fly_part(r, "day"), "fly_worse_of": txt(r.get("simcoe_fly_worse_of")),
            **{k: v for k, v in fly_part(r, txt(r.get("simcoe_fly_worse_of")) or "night").items() if k != "flying"},
            "hunt_temp": num(r.get("simcoe_hunt_temp", np.nan), 1), "hunt_wind_from": num(r.get("simcoe_hunt_wind_from", np.nan), 0),
            "hunt_wind_kmh": num(r.get("simcoe_hunt_wind_kmh", np.nan), 0),
            "hunt_precip": num(r.get("simcoe_score_precip", np.nan), 1), "sunrise": txt(r.get("simcoe_sunrise")),
            # raw inputs so the page can recompute the hunt score for a saved spot (same rule as forecast_today.hunt_score)
            "hs": hs_of(r),
            "wx": day_wx(r),
            "setup": num(r.get("simcoe_setup_strength", np.nan), 0),
            "held_up": str(r.get("simcoe_held_up", False)) == "True",
            "held_carry": num(r.get("simcoe_held_carry", np.nan), 1), "held_from": txt(r.get("simcoe_held_from")),
            "held_why": txt(r.get("simcoe_held_why")), "fullday_precip": num(r.get("simcoe_fullday_precip", np.nan), 1),
            "birds": num(r.get("simcoe_birds_around", np.nan), 2),
            "birds_shift": num(r.get("simcoe_birds_shift_days", np.nan), 1),
            "outlook": num(r.get("simcoe_push_outlook", np.nan), 0),
            "hunt_score": num(r.get("simcoe_hunt_score", np.nan), 0), "hunt_score_why": txt(r.get("simcoe_hunt_score_why")),
            "front_arrival": str(r.get("simcoe_front_arrival", False)) == "True",
            "evening": {k: num(r.get(f"simcoe_evening_{k}", np.nan), 1 if k == "tailwind" else 0) for k in ("from", "kmh", "tailwind")},
            "s_release": {k: num(r.get(f"simcoe_s_release_{k}", np.nan), 0) for k in ("held_from", "held_kmh", "eve_from", "eve_kmh")}
                         if str(r.get("simcoe_s_release", False)) == "True" else None,
            "waterfowl_hint": str(r.get("simcoe_fast_hint", False)) == "True",
            "cold_front": str(r.get("simcoe_front_flag", False)) == "True",
            "effects": driver_effects(m, drv)[0], "effect_z": driver_effects(m, drv)[1],
            "north": {f: num(drv.get(f, np.nan), 1) for f in NORTH_FIELDS},
        })

    season = {}
    for d, r in rows.iterrows():
        if isinstance(r.get("simcoe_level"), str) and r.simcoe_level:
            season[f"{d:%Y-%m-%d}"] = {"level": r.simcoe_level, "chance": num(r.simcoe_probability),
                                        "flying": txt(r.get("simcoe_flying")),
                                        "cold_front": str(r.get("simcoe_front_flag", False)) == "True",
                                        "score": num(r.get("simcoe_hunt_score", np.nan), 0),
                                        "score_why": txt(r.get("simcoe_hunt_score_why")),
                                        "setup": num(r.get("simcoe_setup_strength", np.nan), 0),
                                        "source": "hindcast" if d < today else "forecast"}
    recent = []
    for d, r in rows[(rows.index < today) & (rows.index >= today - pd.Timedelta(days=4))].iterrows():
        if isinstance(r.get("simcoe_level"), str) and r.simcoe_level:
            recent.append({"date": f"{d:%Y-%m-%d}", "level": r.simcoe_level, "chance": num(r.simcoe_probability), "setup": num(r.get("simcoe_setup_strength", np.nan), 0),
                           "cold_front": str(r.get("simcoe_front_flag", False)) == "True", "wx": day_wx(r),
                           "hunt_score": num(r.get("simcoe_hunt_score", np.nan), 0),
                           "held_up": str(r.get("simcoe_held_up", False)) == "True", "hs": hs_of(r)})
    arch = append_archive(days, f"{today:%Y-%m-%d}")
    archive = [{"run_at": a.run_at, "issued": a.issued, "date": a.simcoe_date, "days_ahead": int(a.days_ahead),
                "chance": num(a.chance) if a.chance != "" else None, "level": a.level,
                "normal": num(a.normal) if a.normal != "" else None,
                "cold_front": str(a.cold_front) == "True", "flying": a.flying or None,
                "score": num(float(a.hunt_score)) if str(getattr(a, "hunt_score", "")) not in ("", "nan") else None} for a in arch.itertuples()]
    return {
        "issued": f"{today:%Y-%m-%d}",
        "built_at": pd.Timestamp.now().strftime("%Y-%m-%dT%H:%M"),
        "archive": archive,
        "weather_to": str(last_day),
        "era5_to": str(era5_to),
        "history": push_history(), "north_normals": north_normals(),
        "days": days, "recent": recent, "season": season, "count_guide": COUNT_GUIDE, "shoot_minutes": SHOOT_MINUTES, "far_days": FAR_DAYS, "species_rules": SPECIES_RULES, "score_rules": {
            "fly_points": FT.FLY_POINTS, "poor_penalty": FT.FLY_POOR_PENALTY, "gale_kmh": FT.GALE_KMH, "gale_cap": FT.GALE_CAP,
            "gale_from": list(FT.GALE_CAP_FROM), "gale_tail_ok": list(FT.GALE_TAIL_OK), "held": FT.held_rule(),
            "ceiling": FT.HUNT_CEILING_OVER_FRONT, "wind_kmh": list(FT.SCORE_WIND_KMH), "bad_from": list(FT.SCORE_BAD_FROM), "bad_kmh": FT.SCORE_BAD_KMH, "low_front": FT.SCORE_LOW_FRONT,
            "wet_mm": FT.SCORE_WET_MM, "good_tail": FT.GOOD_TAILWIND, "poor_head": FT.POOR_HEADWIND, "dry_mm": FT.DRY_MM,
            "poor_mm": FT.POOR_PRECIP_MM, "late_note": FT.LATE_SCORE_NOTE, "morning_end_h": FT.MORNING_END_H}, "late_start": list(LATE_SEASON_START), "late_label": LATE_SEASON_LABEL, "shift": shift, "geo": load_geo(), "wind": wind_grid(),
        "levels": level_settings(cfg),
        "models": {k: m["variant"] for k, m in cfg["models"].items()},
    }


# ---------- Flock Finder logo (inline SVG, no outside files) ----------
# Icon: a flying duck (the same silhouette as the page's waterfowl-hint icon) crossing a low sunrise over
# marsh water and reeds, inside a deep marsh-green circle. Colours from the app palette.
BRAND, ACCENT, MIDGREEN, LIGHTBLUE, OFFWHITE = "#2F4A3A", "#E8A05A", "#9CCB8A", "#A9D4F0", "#F7F5F0"
_DUCK = ('<ellipse cx="15" cy="12.2" rx="9" ry="3.2"/><path d="M21.5 11.2 L24.6 8.4 L26.6 10.6 L23.2 13.2 Z"/>'
         '<circle cx="26.2" cy="8.8" r="2.3"/><path d="M28.1 8.3 L31.6 9.2 L28.2 10.3 Z"/>'
         '<path d="M10.5 11 L16.5 1.6 L19.2 2.6 L16.4 11.4 Z"/><path d="M6.4 11 L1.4 9.4 L6.2 13.8 Z"/>')


def _icon_body(cid, simple=False):
    """simple=True drops the reeds and ripples, for the 16 px favicon."""
    reeds = "".join(f'<path d="M{x} 54 Q{x + b} {top + 8} {x + b * 1.6} {top}" />' for x, b, top in
                    [(8.5, -1.5, 37), (12, 0.8, 32), (15.5, 2, 39), (49, -2, 39), (52.5, -0.8, 33), (56, 1.4, 38)])
    heads = "".join(f'<rect x="{x - 1.4}" y="{y}" width="2.8" height="6.5" rx="1.4"/>' for x, y in
                    [(10.3, 34.5), (13.3, 29.5), (51.3, 30.5)])
    marsh = "" if simple else (
        f'<path d="M15 51 H27 M37 51 H49 M21 56 H43" stroke="#ffffff" stroke-opacity=".75" stroke-width="1.4" stroke-linecap="round"/>'
        f'<g fill="none" stroke="{MIDGREEN}" stroke-width="2" stroke-linecap="round">{reeds}</g><g fill="#6F9A5E">{heads}</g>')
    return (f'<defs><clipPath id="{cid}"><circle cx="32" cy="32" r="30"/></clipPath></defs>'
            f'<circle cx="32" cy="32" r="30" fill="{BRAND}"/>'
            f'<g clip-path="url(#{cid})">'
            f'<circle cx="32" cy="47" r="18" fill="{ACCENT}"/>'
            f'<rect x="0" y="46" width="64" height="20" fill="{LIGHTBLUE}"/>{marsh}'
            f'<g transform="translate(4.7 16.2) rotate(-14) scale(1.5)" fill="{OFFWHITE}">{_DUCK}</g>'
            f'</g><circle cx="32" cy="32" r="30" fill="none" stroke="{OFFWHITE}" stroke-opacity=".9" stroke-width="1.6"/>')


def logo_icon(cid="ffclip-i", simple=False):
    return f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 64 64" class="logo-icon" role="img" aria-label="Flock Finder">{_icon_body(cid, simple)}</svg>'


def logo_full(cid="ffclip-f"):
    """Icon plus the word 'Flock Finder'. The word uses currentColor, so it suits dark or light backgrounds."""
    return (f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 250 64" class="logo-full" role="img" aria-label="Flock Finder">'
            f'{_icon_body(cid)}<text x="76" y="42" fill="currentColor" font-family="system-ui, -apple-system, \'Segoe UI\', Roboto, sans-serif" '
            f'font-size="29" font-weight="700" letter-spacing="-0.3">Flock <tspan fill="{ACCENT}">Finder</tspan></text></svg>')


def favicon_uri():
    from urllib.parse import quote
    return "data:image/svg+xml," + quote(logo_icon("ffclip-fav", simple=True))


PAGE = r"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Flock Finder · Waterfowl forecast</title>
<link rel="icon" type="image/svg+xml" href="__FAVICON__">
<link rel="stylesheet" href="https://unpkg.com/leaflet@1.9.4/dist/leaflet.css">
<script src="https://unpkg.com/leaflet@1.9.4/dist/leaflet.js"></script>
<style>
  :root { --ink:#1f2a24; --ink2:#5e6a62; --line:#e6e2d8; --bg:#F7F5F0; --card:#fff;
          --brand:#2F4A3A; --accent:#E8A05A; --land:#9CCB8A; --water:#A9D4F0; --offwhite:#F7F5F0;
          --low:#8a8f98; --watch:#f2c230; --likely:#d93025;
          --poor:#c6dbef; --fair:#6baed6; --good:#08519c; }
  * { box-sizing: border-box; }
  body { margin:0; font:15px/1.5 system-ui, -apple-system, "Segoe UI", Roboto, "Helvetica Neue", Arial, sans-serif; color:var(--ink); background:var(--bg); }
  a { color:var(--brand); }
  /* header: logo left, tabs right, the same on every tab */
  .topbar { background:var(--brand); color:var(--offwhite); display:flex; align-items:center; justify-content:space-between; gap:12px 24px;
            flex-wrap:wrap; padding:10px 28px; position:sticky; top:0; z-index:1100; box-shadow:0 2px 10px rgba(0,0,0,.18); }
  .brand { display:flex; align-items:center; gap:14px; color:var(--offwhite); }
  .brand .logo-full { height:46px; width:auto; display:block; }
  .tagline { font-size:12.5px; opacity:.78; border-left:1px solid rgba(247,245,240,.3); padding-left:14px; line-height:1.3; }
  .infoline { font-size:12.5px; color:var(--ink2); margin:0 0 14px; display:flex; gap:6px 14px; flex-wrap:wrap; }
  h2 { font-size:16px; margin:0 0 10px; }
  .sub { color:var(--ink2); font-size:13px; }
  main { padding:20px 28px 28px; max-width:1320px; margin:0 auto; }
  .tabpanel[hidden] { display:none !important; }
  #panel-forecast { display:grid; grid-template-columns: minmax(0,1.4fr) minmax(320px,1fr); gap:20px; }
  .tabs { display:flex; gap:6px; }
  .tabs button { font:inherit; font-weight:600; padding:8px 18px; border:0; border-radius:999px; background:transparent;
                 color:rgba(247,245,240,.8); cursor:pointer; }
  .tabs button:hover { background:rgba(247,245,240,.1); color:var(--offwhite); }
  .tabs button[aria-selected="true"] { background:var(--accent); color:#2a1c0c; }
  .tabs button:focus-visible { outline:2px solid var(--offwhite); outline-offset:2px; }
  /* Home */
  #panel-home { display:flex; flex-direction:column; gap:20px; max-width:1040px; margin:0 auto; }
  .homegrid { display:grid; grid-template-columns: minmax(0, 1fr) minmax(0, 1fr); gap:20px; }
  .kicker { font-size:12px; font-weight:700; letter-spacing:.06em; text-transform:uppercase; color:var(--ink2); margin:0 0 6px; }
  .hero { padding:26px 28px; border-top:5px solid var(--accent); }
  .hero .answer { font-size:30px; font-weight:750; line-height:1.15; margin:0 0 4px; letter-spacing:-.01em; }
  .hero .answer .lvl { display:inline-block; width:.62em; height:.62em; border-radius:50%; margin-right:10px; vertical-align:.04em; }
  .hero .today { color:var(--ink2); margin:0 0 18px; }
  .weekwrap { display:flex; gap:6px; margin:0 0 14px; min-width:0; max-width:100%; }
  #panel-home > *, .hero { min-width:0; }
  .weeklab { display:flex; flex-direction:column; gap:4px; font-size:10.5px; color:var(--ink2); text-align:right; flex:none; }
  .weeklab span { height:16px; line-height:16px; white-space:nowrap; } .weeklab span:nth-child(2) { height:22px; }
  .week { display:flex; gap:6px; list-style:none; margin:0; padding:0 0 4px; flex-wrap:nowrap; min-width:0; flex:1 1 auto; overflow-x:auto; -webkit-overflow-scrolling:touch; }
  .week li { display:flex; flex-direction:column; align-items:center; gap:4px; min-width:58px; flex:none; font-size:12px; color:var(--ink2); position:relative; }
  .week li .wd { height:16px; line-height:16px; font-weight:600; color:var(--ink); }
  .week li .wx { height:16px; line-height:16px; font-size:11.5px; white-space:nowrap; } .week li .wx b { color:var(--ink); font-weight:600; }
  .week li .sud { color:var(--ink2); }
  .week li .hl { color:var(--brand); line-height:0; }
  .week li.past { opacity:.5; }
  .week li.todaydiv { min-width:0; width:14px; border-left:2px dashed var(--accent); margin:0 2px; }
  .week li.todaydiv span { writing-mode:vertical-rl; transform:rotate(180deg); font-size:10px; color:var(--accent); font-weight:700; margin-top:30px; }
  .week .dot { width:22px; height:22px; border-radius:50%; border:2px solid #fff; box-shadow:0 0 0 1px rgba(0,0,0,.12); }
  .week .dot.Low { background:var(--low); } .week .dot.Watch { background:var(--watch); } .week .dot.Likely { background:var(--likely); }
  .week .fr { position:absolute; top:16px; right:6px; color:#1f4e79; line-height:0; }
  .heroft { display:flex; align-items:center; gap:10px 18px; flex-wrap:wrap; }
  .frontline { display:flex; align-items:center; gap:6px; font-size:14px; color:#1f4e79; }
  .keyline { font-size:12px; color:var(--ink2); }
  .cardh { display:flex; align-items:center; gap:10px; margin:0 0 12px; font-size:17px; }
  .cardh svg { flex:none; }
  .lrows { display:flex; flex-direction:column; }
  .lrow { display:grid; grid-template-columns: minmax(0,1fr) auto; gap:4px 12px; padding:11px 0; border-top:1px solid var(--line); }
  .lrow .sp { font-weight:650; } .lrow .val { text-align:right; font-weight:650; }
  .lrow .sub, .lrow .small { font-size:12px; color:var(--ink2); font-weight:400; }
  .lrow .out { color:#a8321e; }
  .small { font-size:12px; color:var(--ink2); }
  .limitsfoot { margin:10px 0 0; }
  .lasthunt dl { display:grid; grid-template-columns: auto 1fr; gap:6px 14px; margin:0 0 16px; }
  .lasthunt dt { color:var(--ink2); font-size:13px; } .lasthunt dd { margin:0; font-weight:600; }
  .learn { display:flex; flex-direction:column; gap:10px; }
  .learn h2 { font-size:15px; margin:4px 2px 2px; color:var(--ink2); text-transform:uppercase; letter-spacing:.06em; }
  details.lcard { padding:0; }
  details.lcard summary { list-style:none; cursor:pointer; padding:14px 20px; display:flex; align-items:center; gap:12px; font-weight:650; font-size:16px; }
  details.lcard summary::-webkit-details-marker { display:none; }
  details.lcard summary::after { content:"+"; margin-left:auto; font-size:20px; color:var(--ink2); font-weight:400; }
  details.lcard[open] summary::after { content:"–"; }
  details.lcard summary:focus-visible { outline:2px solid var(--brand); outline-offset:-2px; border-radius:14px; }
  .licon { width:34px; height:34px; border-radius:10px; background:#eef4ea; color:var(--brand); display:flex; align-items:center; justify-content:center; flex:none; }
  .lbody { padding:0 20px 16px 66px; } .lbody p, .lbody ul { margin:0 0 10px; } .lbody ul { padding-left:18px; }
  footer.credits { max-width:1040px; margin:8px auto 28px; padding:0 28px; font-size:12px; color:var(--ink2); }
  .mapwrap { position:relative; }
  /* ---- Wind tab ---- */
  #windcard { padding:0; overflow:hidden; border:0; }
  .whead { background:#2F4A3A; color:#fff; padding:14px 20px 12px; display:flex; flex-wrap:wrap; align-items:baseline; gap:4px 14px; }
  .whead h2 { margin:0; font-size:20px; font-weight:800; color:#fff; letter-spacing:-.01em; }
  .whead .wwhen { font-weight:700; color:#E8A05A; font-size:16px; font-variant-numeric:tabular-nums; }
  .whead .wsubt { flex-basis:100%; color:rgba(255,255,255,.8); font-size:13.5px; margin:2px 0 0; }
  .whead details { flex-basis:100%; font-size:13px; color:rgba(255,255,255,.88); }
  .whead summary { cursor:pointer; color:#fff; font-weight:600; list-style:none; display:inline-flex; gap:5px; align-items:center; }
  .whead summary::-webkit-details-marker { display:none; }
  .whead details p { margin:6px 0 2px; line-height:1.45; max-width:70em; }
  .wbody { padding:16px 18px 18px; background:#F7F5F0; }
  .wdays { flex-basis:100%; display:flex; gap:6px; overflow-x:auto; padding:6px 2px 4px; scrollbar-width:thin; }
  .wday { flex:none; display:flex; flex-direction:column; align-items:center; gap:3px; min-width:54px; padding:6px 6px 7px; border-radius:12px;
          border:1px solid rgba(247,245,240,.18); background:rgba(247,245,240,.07); color:#F7F5F0; font:inherit; cursor:pointer; }
  .wday:hover { background:rgba(247,245,240,.14); }
  .wday .wdw { font-size:11px; text-transform:uppercase; letter-spacing:.05em; opacity:.75; }
  .wday .wdd { font-size:14px; font-weight:700; }
  .wday .hscore { font-size:11.5px; padding:1px 7px; }
  .wday.sel { background:#F7F5F0; color:#2F4A3A; border-color:#E8A05A; box-shadow:0 0 0 2px #E8A05A; }
  .wday.far { opacity:.65; } .wday.sel.far { opacity:1; }
  .wverdict { display:flex; align-items:center; gap:10px; margin:0 0 10px; padding:9px 14px; border-radius:12px; font-size:14px; font-weight:600;
              background:#eef0ee; color:#3b4540; box-shadow:inset 0 0 0 1px rgba(47,74,58,.12); }
  .wverdict .vdot { width:10px; height:10px; border-radius:50%; background:#8a8f98; flex:none; }
  .wverdict.good { background:#e6f2e6; color:#22502c; box-shadow:inset 0 0 0 1px rgba(63,143,79,.35); } .wverdict.good .vdot { background:#3f8f4f; }
  .wverdict.bad { background:#fbeedd; color:#7a4a12; box-shadow:inset 0 0 0 1px rgba(217,140,43,.45); } .wverdict.bad .vdot { background:#d98c2b; }
  .wverdict.cross .vdot { background:#6baed6; }
  .wverdict small { font-weight:400; color:inherit; opacity:.75; margin-left:auto; white-space:nowrap; }
  .bwcard { margin-top:16px; background:#fff; border-radius:14px; overflow:hidden; box-shadow:0 1px 2px rgba(31,42,36,.05), 0 6px 18px rgba(47,74,58,.08); }
  .bwcard .shbar { background:#2F4A3A; color:#F7F5F0; display:flex; align-items:center; gap:12px; padding:12px 16px; }
  .bwcard .shico { width:34px; height:34px; border-radius:10px; background:rgba(247,245,240,.12); display:inline-flex; align-items:center; justify-content:center; flex:none; }
  .bwcard .shtxt { display:flex; flex-direction:column; gap:3px; min-width:0; }
  .bwcard h3 { margin:0; font-size:17px; font-weight:800; color:#F7F5F0; align-self:flex-start; padding-bottom:3px; border-bottom:2px solid #E8A05A; }
  .bwcard .shsub { font-size:12.5px; color:rgba(247,245,240,.72); }
  .bwlist { padding:6px 10px 10px; }
  .bwrow { display:flex; align-items:center; gap:14px; width:100%; text-align:left; font:inherit; color:inherit; background:transparent; border:0; border-bottom:1px solid var(--line);
           padding:10px 8px; cursor:pointer; border-radius:10px; }
  .bwrow:last-child { border-bottom:0; } .bwrow:hover { background:#F7F5F0; } .bwrow.on { background:#FDF3E6; box-shadow:inset 0 0 0 1px rgba(232,160,90,.6); }
  .bwrose { flex:none; }
  .bwmain { flex:1; min-width:0; display:flex; flex-direction:column; gap:4px; }
  .bwname { font-weight:700; font-size:15px; color:#2F4A3A; }
  .bwline { font-size:13.5px; } .bwline b { color:#22502c; }
  .bwtag { display:inline-block; font-size:11px; font-weight:700; text-transform:uppercase; letter-spacing:.04em; background:#f3ead9; color:#8a5a14; border-radius:6px; padding:1px 6px; margin-left:6px; vertical-align:1px; }
  .bwpick { display:inline-block; font-size:12.5px; font-weight:600; background:#EAF3E4; color:#2F4A3A; border-radius:999px; padding:2px 10px; margin-left:6px; }
  .bwprog { height:7px; border-radius:4px; background:#E6E3DC; overflow:hidden; max-width:260px; } .bwprog i { display:block; height:100%; background:#E8A05A; border-radius:4px; }
  .bwsub { font-size:12px; color:var(--ink2); }
  .bwsplit { font-size:12.5px; margin-top:2px; } .bwsplit b { color:#22502c; } .bwsplit svg { vertical-align:-2px; margin-right:2px; }
  .bwempty { padding:12px 8px; color:var(--ink2); font-size:13.5px; }
  #wmap .whl { pointer-events:none; }
  .wsky { position:absolute; inset:0; pointer-events:none; transition:background-color .4s linear; }
  .wcompass { position:absolute; top:10px; right:10px; z-index:2; width:58px; height:58px; border-radius:50%; background:rgba(255,255,255,.85);
              box-shadow:0 1px 5px rgba(0,0,0,.18); pointer-events:auto; }
  .wcompass svg { display:block; }
  .wmapwrap { position:relative; width:100%; aspect-ratio: 2.4 / 1.3; border-radius:14px; overflow:hidden; background:#A9D4F0;
              box-shadow:0 1px 2px rgba(31,42,36,.06), 0 10px 28px rgba(47,74,58,.14); }
  #wmap, #wcanvas { position:absolute; inset:0; width:100%; height:100%; display:block; }
  #wcanvas { pointer-events:none; }
  #wmap { cursor:crosshair; }
  #wmap .wpin { cursor:pointer; } #wmap .tlabel { fill:#2b2b2b; paint-order:stroke; stroke:#fff; pointer-events:none; font-weight:600; }
  #wmap .wlab text { font-weight:700; fill:#1f2a24; paint-order:stroke; stroke:#fff; pointer-events:none; }
  #wmap .wlab { opacity:.8; pointer-events:none; }
  .wlegend { position:absolute; right:10px; bottom:10px; z-index:2; display:flex; gap:3px 9px; align-items:center; flex-wrap:wrap; justify-content:flex-end;
             background:rgba(255,255,255,.82); backdrop-filter:blur(3px); border-radius:999px; padding:5px 12px; font-size:11.5px; color:#1f2a24;
             box-shadow:0 1px 4px rgba(0,0,0,.12); max-width:calc(100% - 20px); }
  .wlegend b { font-weight:800; } .wlegend span { white-space:nowrap; }
  .wlegend .wduckchip { flex:1 1 100%; display:flex; align-items:center; gap:6px; white-space:normal; justify-content:flex-end; color:#1f2a24; max-width:300px; margin-left:auto; }
  .wlegend .wduckchip[hidden] { display:none; } .wlegend .wduckchip em { font-style:normal; line-height:1.25; } .wlegend .wduckchip svg { flex:none; }
  .wlegend i { display:inline-block; width:14px; height:5px; border-radius:3px; vertical-align:middle; margin-right:3px; box-shadow:0 0 0 1px rgba(31,42,36,.25); }
  .wpop { position:absolute; z-index:3; background:#fff; border-radius:12px; box-shadow:0 6px 22px rgba(31,42,36,.22); padding:10px 34px 10px 12px;
          font-size:13px; line-height:1.45; min-width:170px; max-width:250px; color:#1f2a24; }
  .wpop .wpt { font-weight:800; font-size:14px; display:block; margin-bottom:2px; }
  .wpop .wpsub { color:var(--ink2); font-size:12px; display:block; margin-bottom:4px; }
  .wpop .wprow { display:flex; align-items:center; gap:6px; }
  .wpop .wpbig { font-weight:800; font-size:18px; font-variant-numeric:tabular-nums; }
  .wpop .wpdim { color:var(--ink2); font-size:12px; }
  .wpop button { position:absolute; top:6px; right:8px; width:24px; height:24px; border:0; border-radius:50%; background:#F0EEE8; font-size:15px; line-height:1; cursor:pointer; color:#555; }
  .wpop .warr { display:inline-block; vertical-align:-3px; }
  .wbar { margin-top:14px; padding:12px 14px 6px; border-radius:14px; background:#fff;
          box-shadow:0 1px 2px rgba(31,42,36,.05), 0 6px 18px rgba(47,74,58,.08); }
  .wbar-row { display:flex; flex-wrap:wrap; gap:10px; align-items:center; }
  .wpill { font:inherit; font-weight:700; font-size:14px; color:#1f2a24; background:#F7F5F0; border:1px solid rgba(47,74,58,.18); border-radius:999px; padding:8px 14px; }
  select.wpill { padding-right:30px; appearance:none; -webkit-appearance:none; cursor:pointer;
                 background:#F7F5F0 url("data:image/svg+xml,%3Csvg xmlns='http://www.w3.org/2000/svg' width='12' height='8'%3E%3Cpath d='M1 1l5 5 5-5' fill='none' stroke='%232F4A3A' stroke-width='2'/%3E%3C/svg%3E") no-repeat right 12px center; }
  .wseg { display:inline-flex; background:#F7F5F0; border:1px solid rgba(47,74,58,.18); border-radius:999px; padding:3px; }
  .wseg button { border:0; background:transparent; padding:6px 14px; font:inherit; font-weight:700; font-size:14px; cursor:pointer; color:var(--ink2); border-radius:999px; }
  .wseg button.on { background:#2F4A3A; color:#fff; box-shadow:0 1px 3px rgba(0,0,0,.2); }
  .wplay { width:44px; height:44px; border-radius:50%; border:0; background:#E8A05A; color:#fff; cursor:pointer; display:inline-flex; align-items:center; justify-content:center;
           box-shadow:0 2px 8px rgba(232,160,90,.45); flex:none; }
  .wplay:hover { background:#dc8f45; } .wplay svg { display:block; }
  .wspd { display:inline-flex !important; flex-direction:row !important; gap:7px; align-items:center; cursor:pointer; margin-left:auto; white-space:nowrap;
          font-size:13.5px; font-weight:600; color:var(--ink2); }
  .wspd input { margin:0; width:16px; height:16px; accent-color:#2F4A3A; }
  .wslider { position:relative; margin:12px 2px 4px; }
  .wtrack { position:absolute; left:0; right:0; top:10px; height:6px; border-radius:3px; background:#E6E3DC; pointer-events:none; }
  .whunt { position:absolute; top:-1px; bottom:-1px; background:#E8A05A; border-radius:4px; }
  #whour { position:relative; width:100%; background:transparent; margin:0; padding:0; border:0; box-shadow:none; outline:none; height:26px; -webkit-appearance:none; appearance:none; }
  #whour:focus-visible::-webkit-slider-thumb { box-shadow:0 0 0 4px rgba(232,160,90,.45); }
  #whour::-webkit-slider-runnable-track { background:transparent; height:26px; }
  #whour::-moz-range-track { background:transparent; }
  #whour::-webkit-slider-thumb { -webkit-appearance:none; width:22px; height:22px; margin-top:2px; border-radius:50%; background:#2F4A3A; border:3px solid #fff; box-shadow:0 1px 5px rgba(0,0,0,.35); cursor:pointer; }
  #whour::-moz-range-thumb { width:16px; height:16px; border-radius:50%; background:#2F4A3A; border:3px solid #fff; box-shadow:0 1px 5px rgba(0,0,0,.35); cursor:pointer; }
  .wticks { display:flex; justify-content:space-between; color:var(--ink2); font-size:12px; }
  .wticks .wh { color:#b86f2a; font-weight:700; }
  .wnote { margin:10px 2px 0; color:var(--ink2); font-size:12px; }
  @media (max-width: 600px) {
    .whead { padding:12px 14px 10px; } .whead h2 { font-size:18px; } .whead .wwhen { font-size:15px; }
    .wbody { padding:12px 10px 14px; } .wbar { padding:10px 10px 4px; } .wbar-row { gap:8px; }
    .wday { min-width:48px; padding:5px 4px 6px; } .wcompass { width:48px; height:48px; top:8px; right:8px; }
    .wverdict { font-size:13px; padding:8px 11px; } .wverdict small { display:none; } .wseg button { padding:6px 11px; } .wspd { margin-left:auto; }
    .wlegend { left:8px; right:8px; bottom:8px; border-radius:12px; justify-content:center; font-size:10px; padding:4px 6px; gap:2px 6px; }
    .wlegend i { width:10px; } }
  #fmap { width:100%; height:520px; display:block; border-radius:8px; background:#A9D4F0; }
  #fmap .rlabel { fill:#555; font-weight:700; paint-order:stroke; stroke:#fff; pointer-events:none; }
  #fmap .town { fill:#333; } #fmap .tlabel { fill:#2b2b2b; paint-order:stroke; stroke:#fff; pointer-events:none; }
  #fmap .town.t3 { fill:#666; } #fmap .tlabel.t3 { fill:#555; }
  .corner-tl { position:absolute; top:10px; left:10px; display:flex; flex-direction:column; gap:5px; align-items:flex-start; }
  .areanote { background:#fff; border:1px solid rgba(0,0,0,.18); border-radius:6px; padding:2px 8px; font-size:11.5px; color:var(--ink2); }
  .corner-tr { position:absolute; top:10px; right:10px; display:flex; flex-direction:column; gap:6px; align-items:flex-end; }
  .pushlabel { position:absolute; bottom:10px; left:10px; background:rgba(255,255,255,.92); border:1px solid #999; border-radius:6px;
               padding:4px 8px; font-weight:600; font-size:13px; }
  .mapctl { display:flex; gap:10px; align-items:center; flex-wrap:wrap; margin-top:10px; }
  label.chk { flex-direction:row; align-items:center; gap:6px; font-size:14px; color:var(--ink); }
  .card { background:var(--card); border:1px solid rgba(47,74,58,.08); border-radius:16px; padding:20px 22px;
          box-shadow:0 1px 2px rgba(31,42,36,.04), 0 8px 24px rgba(47,74,58,.07); }
  #map { height:520px; border-radius:8px; }
  .maperr { padding:24px; color:var(--ink2); }
  .maplabel { background:rgba(255,255,255,.9); border:1px solid #999; font-weight:600; }
  .duck { background:#fff; border:2px solid rgba(0,0,0,.25); border-radius:6px; padding:4px 6px 2px;
          line-height:0; cursor:help; color:#2f3b30; }
  .duckin { color:#2f3b30; vertical-align:-3px; }
  .rightcol { display:flex; flex-direction:column; gap:20px; min-width:0; }
  .pickcard .slider { margin:2px 0 6px; }
  .whytop { display:flex; align-items:center; justify-content:space-between; gap:8px 14px; flex-wrap:wrap; }
  .whydate { font-size:18px; font-weight:700; }
  .whylevel { display:flex; align-items:center; gap:10px; }
  .whylevel .chance { font-size:30px; }
  .whylevel { flex-wrap:wrap; }
  .hpill { display:inline-block; border-radius:999px; color:#fff; background:var(--low); cursor:help; }
  .whylevel .hpill, .whylevel .pill { font-size:16px; font-weight:800; line-height:1.2; padding:4px 14px; }
  .hpill.red { background:#c0392b; } .hpill.amber { background:#d98c2b; } .hpill.green { background:#3f8f4f; }
  .hpill.gold10 { outline-offset:2px; } .hpill.gold9 { outline-offset:2px; }
  .huntwhy { margin:6px 0 4px; font-size:15px; font-weight:600; color:var(--ink); }
  #hsbreak { padding:6px 0 2px; }
  .pill { display:inline-block; padding:3px 12px; border-radius:999px; font-weight:700; font-size:14px; color:#fff; background:var(--low); }
  .pill.Watch { background:var(--watch); color:#1f2a24; } .pill.Likely { background:var(--likely); }
  .summary { font-size:15.5px; margin:10px 0 14px; padding:10px 12px; background:#f6f3ec; border-radius:10px; border-left:4px solid var(--accent); }
  .drvhead { display:flex; justify-content:space-between; align-items:center; gap:8px; margin-bottom:4px; flex-wrap:wrap; }
  .dkey { font-size:11.5px; color:var(--ink2); display:flex; align-items:center; gap:4px; }
  .dkey .ddot { margin-left:6px; }
  ul.drivers { list-style:none; margin:0; padding:0; }
  ul.drivers li { display:grid; grid-template-columns: 30px minmax(0,1fr) auto 14px; align-items:center; gap:4px 10px;
                  padding:8px 0; border-top:1px solid var(--line); }
  ul.drivers .di { width:28px; height:28px; border-radius:8px; background:#eef4ea; color:var(--brand); display:flex; align-items:center; justify-content:center; }
  ul.drivers .dl { font-size:14px; font-weight:600; line-height:1.25; }
  ul.drivers .dl .small { display:block; font-weight:400; }
  ul.drivers .dv { font-size:13.5px; text-align:right; color:var(--ink); }
  ul.drivers li.vstack .dv { grid-column: 2 / 4; grid-row: 2; text-align:left; font-weight:600; }
  ul.drivers li.vstack .ddot { grid-column: 4; grid-row: 1; }
  ul.drivers li.flag { background:#eaf2fb; border-radius:10px; border-top-color:transparent; padding:8px 8px; margin:4px -8px; }
  ul.drivers li.flag .di { background:#fff; color:#1f4e79; }
  ul.drivers li.hint { background:#f4f1e8; border-radius:10px; border-top-color:transparent; padding:8px 8px; margin:4px -8px; }
  .ddot { display:inline-block; width:11px; height:11px; border-radius:50%; }
  .ddot.help { background:#4c9a5a; } .ddot.neutral { background:var(--accent); } .ddot.hurt { background:#b4b9bf; } .ddot.none { visibility:hidden; }
  .whyfoot { margin:12px 0 4px; }
  .basis { margin:6px 0 0; color:var(--ink2); }
  .setupline { margin-top:4px; } .setupline b { cursor:help; border-bottom:1px dotted var(--ink2); }
  .strip button .stn { display:block; font-size:9px; font-weight:600; opacity:.85; }
  details.defs summary { cursor:pointer; margin-top:4px; }
  details.defs div { margin-top:6px; }
  .frontbadge { background:#fff; border:2px solid rgba(0,0,0,.25); border-radius:6px; padding:3px 5px;
                line-height:0; cursor:help; color:#1f4e79; }
  .frontin { color:#1f4e79; vertical-align:-4px; }
  .strip button { position:relative; }
  .strip button .fmark { position:absolute; top:-7px; right:-5px; color:#1f4e79; line-height:0; }
  .flybadge { background:#fff; border:2px solid rgba(0,0,0,.25); border-radius:8px; padding:5px 10px 5px 6px;
              font-weight:700; font-size:14px; line-height:1.25; }
  .flybadge .fwin { display:flex; align-items:center; gap:8px; } .flybadge .fwin + .fwin { margin-top:5px; }
  .flybadge .fnote { margin-top:4px; }
  .flybadge .arrow { flex:none; width:26px; height:26px; border-radius:50%; display:flex; align-items:center; justify-content:center; }
  .flybadge .arrow svg { transition: transform .2s; }
  .flybadge .sub2 { font-weight:400; font-size:12px; color:var(--ink2); display:block; }
  .flystrip { display:flex; gap:3px; margin-top:3px; }
  .flystrip span { flex:1; height:6px; border-radius:2px; background:#e6e6e6; }
  .flystrip .Poor { background:var(--poor); } .flystrip .Fair { background:var(--fair); } .flystrip .Good { background:var(--good); }
  .striplab { font-size:12px; color:var(--ink2); margin-top:3px; }
  .big { display:flex; align-items:baseline; gap:14px; flex-wrap:wrap; margin:6px 0 4px; }
  .chance { font-size:44px; font-weight:700; line-height:1; }
  .badge { display:inline-block; padding:4px 12px; border-radius:999px; font-weight:700; font-size:15px; }
  .badge.Low { background:var(--low); color:#fff; }
  .badge.Watch { background:var(--watch); color:#191919; }
  .badge.Likely { background:var(--likely); color:#fff; }
  .badge.Poor { background:var(--poor); color:#191919; }
  .badge.Fair { background:var(--fair); color:#191919; }
  .badge.Good { background:var(--good); color:#fff; }
  .rowlab { font-size:13px; color:var(--ink2); width:120px; display:inline-block; }
  .move { display:flex; align-items:baseline; gap:14px; flex-wrap:wrap; margin:10px 0 4px; }
  .movex { font-size:28px; font-weight:700; line-height:1; }
  .mult { font-size:15px; color:var(--ink2); }
  .slider { width:100%; margin:14px 0 4px; }
  .strip { display:flex; gap:3px; margin-top:4px; }
  .strip button { flex:1; min-width:0; height:30px; border:2px solid transparent; border-radius:4px; cursor:pointer;
                  font-size:11px; padding:0; color:#191919; }
  .strip button.sel { border-color:#191919; }
  .strip button { height:54px; line-height:1.05; } .strip button .scn { display:block; font-size:9.5px; font-weight:700; opacity:.9; }
  .warrow { display:inline-flex; vertical-align:-2px; margin-right:6px; color:var(--brand); cursor:help; }
  .hscore { display:inline-block; padding:2px 9px; border-radius:999px; font-weight:700; color:#fff; cursor:help; }
  .hscore.red { background:#c0392b; } .hscore.amber { background:#d98c2b; } .hscore.green { background:#3f8f4f; }
  .pill.S-grey, .strip button.S-grey { background:var(--low); color:#fff; } .pill.S-amber, .strip button.S-amber { background:#d98c2b; color:#fff; }
  .pill.S-green, .strip button.S-green { background:#3f8f4f; color:#fff; }
  .latetag { display:inline-block; font-size:10.5px; font-weight:700; letter-spacing:.02em; text-transform:uppercase; color:#1f4e79;
             background:#e3eef8; border:1px solid #b9d0e6; border-radius:999px; padding:1px 7px; margin-left:6px; vertical-align:middle; cursor:help; }
  /* Gold days: hunt score 10/10 = gold border + soft glow + duck badge; 9/10 = thin gold border only */
  :root { --gold:#C9A227; }
  .gold10 { outline:2px solid var(--gold); outline-offset:1px; box-shadow:0 0 0 3px rgba(201,162,39,.18), 0 0 12px rgba(201,162,39,.45); }
  .gold9 { outline:1px solid var(--gold); outline-offset:1px; }
  .goldduck { display:inline-flex; align-items:center; justify-content:center; width:18px; height:18px; border-radius:50%;
              background:#fff8e1; border:1px solid var(--gold); color:#a8831a; line-height:0; cursor:help; }
  .strip button .goldduck { position:absolute; bottom:-8px; left:50%; transform:translateX(-50%); width:15px; height:15px; z-index:1; }
  .week li .goldduck { position:absolute; top:14px; left:4px; width:15px; height:15px; }
  .whycard.gold10 { outline-offset:0; } .whycard .goldduck { margin-left:8px; vertical-align:middle; }
  .week li.gold10, .week li.gold9 { border-radius:8px; }
  .stripscroll { overflow-x:auto; -webkit-overflow-scrolling:touch; padding:2px 4px 10px; margin:0 -4px; }
  @media (max-width: 600px) { .stripscroll > div { min-width:calc(var(--ndays, 13) * 44px); } }
  .heldtag { display:inline-block; font-size:10px; font-weight:700; color:#7a4a12; background:#fbecd9; border:1px solid #e8c49a;
             border-radius:999px; padding:0 6px; margin-left:6px; vertical-align:middle; cursor:help; white-space:nowrap; }
  .strip button .heldtag { position:absolute; top:-8px; left:50%; transform:translateX(-50%); margin:0; font-size:7.5px; padding:0 3px; line-height:11px; z-index:1; }
  .week li .heldtag { margin:0; font-size:9px; padding:0 4px; }
  .spotpickrow { display:flex; align-items:center; gap:8px; flex-wrap:wrap; margin:4px 0 6px; }
  .spotpickrow select { max-width:100%; padding:4px 8px; border-radius:8px; border:1px solid #c9c9c9; font:inherit; font-size:14px; }
  .spotnote { color:var(--ink2); } .spotnote.warn { color:#9a3b12; }
  .scorefor { width:100%; color:var(--ink2); font-weight:600; margin-bottom:-4px; }
  .spotpin { cursor:pointer; } .spotpin text { font-weight:800; pointer-events:none; }
  .latebar { display:flex; gap:3px; margin-top:6px; } .latebar span { flex:1; min-width:0; padding-bottom:4px; }
  .latebar span.on { border-bottom:3px solid #b9d0e6; }
  .strip button.far, .flystrip span.far, .week li.far { opacity:.6; } .strip button.far.sel { opacity:1; }
  .fartag { display:inline-block; margin-left:6px; padding:0 7px; border-radius:999px; background:#eceae4; color:#5d6168; font-size:11px; font-weight:700; vertical-align:middle; cursor:help; }
  .shootline { color:var(--ink2); margin-top:4px; } .expect { margin:6px 0 0; font-size:14px; } .expect .rot { color:var(--ink2); font-size:11.5px; cursor:help; }
  .latebar b { display:block; line-height:14px; white-space:nowrap; font-size:10.5px; font-weight:800; text-transform:uppercase; letter-spacing:.03em; color:#1f4e79; cursor:help; }
  .strip button.late { height:54px; } .strip button .lsw { display:block; font-size:8.5px; font-weight:600; opacity:.9; }
  .strip button .lsv { display:block; font-size:11px; font-weight:800; }
  .strip button .sv { display:block; font-size:12px; font-weight:800; line-height:1.15; }
  .strip button .hmain { display:block; font-size:15px; font-weight:800; line-height:1.05; margin:1px 0; } .strip button .hmain small { font-size:8px; font-weight:600; opacity:.85; }
  .strip button .lt { position:absolute; top:-7px; left:-3px; font-size:7.5px; font-weight:800; color:#1f4e79; background:#e3eef8;
                      border:1px solid #b9d0e6; border-radius:4px; padding:0 2px; line-height:10px; text-transform:uppercase; }
  .radarsmall { font-size:12.5px; color:var(--ink2); cursor:help; border-bottom:1px dotted #aaa; }
  .week .dot.snum { display:flex; align-items:center; justify-content:center; font-size:11px; font-weight:800; color:#fff; }
  .week .dot.S-grey { background:var(--low); } .week .dot.S-amber { background:#d98c2b; } .week .dot.S-green { background:#3f8f4f; }
  .strip .Low { background:var(--low); color:#fff; } .strip .Watch { background:var(--watch); } .strip .Likely { background:var(--likely); color:#fff; }
  .why li { margin:6px 0; }
  .legend { display:flex; gap:14px; font-size:13px; color:var(--ink2); margin-top:8px; flex-wrap:wrap; }
  .sw { display:inline-block; width:12px; height:12px; border-radius:3px; vertical-align:-1px; margin-right:4px; }
  .full { grid-column: 1 / -1; }
  form { display:grid; grid-template-columns: repeat(auto-fit, minmax(150px, 1fr)); gap:10px; align-items:end; }
  label { font-size:13px; color:var(--ink2); display:flex; flex-direction:column; gap:3px; }
  input, select, textarea { font:inherit; padding:6px 8px; border:1px solid #c9c9c9; border-radius:6px; }
  textarea { min-height:38px; }
  .wide { grid-column: span 2; }
  button.act { font:inherit; font-weight:600; padding:8px 16px; border-radius:10px; border:1px solid var(--brand); background:var(--brand); color:#fff; cursor:pointer; }
  button.act:hover { filter:brightness(1.12); }
  button.ghost { background:#fff; color:var(--brand); }
  button.accent { background:var(--accent); border-color:var(--accent); color:#2a1c0c; }
  button.act:focus-visible { outline:2px solid var(--accent); outline-offset:2px; }
  form.hl { display:flex; flex-direction:column; gap:12px; align-items:stretch; }
  .hlrow { display:flex; align-items:center; gap:8px; flex-wrap:wrap; }
  .hlrow input[type=text] { flex:1; min-width:200px; }
  .hlfc { background:#f3f4f6; border-radius:8px; padding:8px 12px; font-size:14px; line-height:1.7; }
  .hlfc .rowlab { width:170px; }
  .hlbtns { display:flex; gap:8px; align-items:center; flex-wrap:wrap; }
  fieldset.seg { border:0; padding:0; margin:0; display:flex; gap:6px; align-items:center; flex-wrap:wrap; }
  fieldset.seg legend { float:left; width:120px; font-size:13px; color:var(--ink2); padding:0; }
  fieldset.seg input { position:absolute; opacity:0; pointer-events:none; }
  fieldset.seg label { display:inline-block; font-size:14px; color:var(--ink); padding:9px 18px; border:1px solid var(--brand); border-radius:20px; cursor:pointer; background:#fff; user-select:none; }
  fieldset.seg input:checked + label { background:var(--brand); color:#fff; }
  .seghint { margin:-6px 0 4px 126px; color:var(--ink2); }
  @media (max-width: 640px) { .seghint { margin-left:0; } }
  .tip { display:inline-block; width:16px; height:16px; border-radius:50%; border:1px solid var(--ink2); font-size:11px;
         line-height:14px; text-align:center; cursor:help; margin-left:2px; }
  fieldset.seg input:focus-visible + label { outline:2px solid #1f4e79; outline-offset:2px; }
  table { border-collapse:collapse; width:100%; margin-top:12px; font-size:14px; }
  th, td { text-align:left; padding:6px 8px; border-bottom:1px solid var(--line); vertical-align:top; }
  th { color:var(--ink2); font-weight:600; font-size:13px; }
  .note { font-size:12px; color:var(--ink2); margin-top:10px; }
  .warn { color:#a14f00; font-size:13px; }
  .spotsgrid { display:grid; grid-template-columns: minmax(0,1.6fr) minmax(260px,1fr); gap:16px; margin-top:8px; }
  #spotmap { height:380px; border-radius:8px; }
  .spoth { margin:0 0 8px; font-size:15px; }
  .newspot { background:#f3f4f6; border-radius:8px; padding:10px 12px; margin-bottom:10px; display:flex; flex-direction:column; gap:8px; }
  .spotlist { list-style:none; margin:0; padding:0; max-height:330px; overflow:auto; }
  .spotlist li { padding:8px 0; border-bottom:1px solid var(--line); display:flex; flex-wrap:wrap; gap:4px 8px; align-items:center; }
  .spotlist .spotname { font-weight:600; }
  .spotbtns { margin-left:auto; display:flex; gap:4px; }
  .spotbtns button { padding:4px 10px; font-size:13px; }
  /* ---- Hunt log tab ---- */
  #huntlog.lgcard { padding:0; overflow:hidden; border:0; }
  .lghead { background:#2F4A3A; color:#fff; padding:16px 20px 14px; }
  .lghead h2 { margin:0; font-size:20px; font-weight:800; color:#fff; }
  .lgsubt { margin:3px 0 10px; color:rgba(255,255,255,.8); font-size:13.5px; }
  .lgstats { display:flex; flex-wrap:wrap; gap:8px; }
  .lgstat { background:rgba(255,255,255,.1); border:1px solid rgba(255,255,255,.16); border-radius:12px; padding:6px 12px; min-width:96px; }
  .lgstat b { display:block; font-size:17px; color:#E8A05A; font-weight:800; line-height:1.2; white-space:nowrap; overflow:hidden; text-overflow:ellipsis; max-width:190px; }
  .lgstat span { font-size:11.5px; color:rgba(255,255,255,.75); text-transform:uppercase; letter-spacing:.04em; }
  .lgbody { padding:16px 18px 18px; background:#F7F5F0; display:flex; flex-direction:column; gap:16px; }
  .lgbar { display:flex; gap:10px; align-items:center; flex-wrap:wrap; }
  button.act.accent { background:#E8A05A; border-color:#E8A05A; color:#fff; font-weight:700; box-shadow:0 2px 8px rgba(232,160,90,.35); border-radius:999px; padding:9px 20px; }
  button.act.accent:hover { filter:none; background:#dc8f45; }
  #huntlog button.act.ghost { background:#fff; color:#2F4A3A; border:1px solid rgba(47,74,58,.2); border-radius:999px; }
  #huntlog button.act.ghost:hover { background:#F0EEE8; filter:none; }
  .lgsubcard, .lgform { background:#fff; border-radius:14px; padding:16px 18px; box-shadow:0 1px 2px rgba(31,42,36,.05), 0 6px 18px rgba(47,74,58,.08); }
  .lgsubcard h3 { margin:0 0 10px; font-size:16px; }
  form.lgform { gap:0; }
  .lgsec { padding:12px 0 14px; border-bottom:1px solid var(--line); display:flex; flex-direction:column; gap:10px; }
  .lgsec:first-child { padding-top:0; }
  .lgsech { margin:0; font-size:15px; display:flex; align-items:center; gap:8px; color:#2F4A3A; }
  .lgico { width:28px; height:28px; border-radius:50%; background:#EAF3E4; color:#2F4A3A; display:inline-flex; align-items:center; justify-content:center; flex:none; }
  .lgauto { font-size:12px; font-weight:400; color:var(--ink2); }
  .lgsech .sptotal { margin-left:auto; font-size:14px; background:#F7F5F0; border-radius:999px; padding:3px 12px; }
  .lggrid2 { display:grid; grid-template-columns:repeat(auto-fit, minmax(200px, 1fr)); gap:10px; }
  .lgfield { display:flex; flex-direction:column; gap:4px; }
  .lgstep { display:flex; gap:6px; align-items:center; }
  .lglab { font-size:12.5px; font-weight:600; color:var(--ink2); }
  #huntlog select, #huntlog input[type=date], #huntlog input[type=text], #huntlog input[type=number] {
     font:inherit; font-size:14.5px; padding:8px 12px; border:1px solid rgba(47,74,58,.2); border-radius:10px; background:#fff; color:var(--ink); }
  #huntlog input.harv { padding:6px 4px; }
  .lgsave { padding-top:14px; }
  .hlfc { background:transparent; padding:0; line-height:1.5; }
  .lgchips { display:flex; flex-wrap:wrap; gap:6px; align-items:center; }
  .lgchip { display:inline-flex; align-items:center; gap:5px; background:#F7F5F0; border:1px solid rgba(47,74,58,.12); border-radius:999px; padding:4px 11px; font-size:13px; color:var(--ink); white-space:nowrap; }
  .lgchip.k { color:var(--ink2); background:transparent; border:0; padding-left:0; font-weight:600; font-size:12.5px; }
  .lgchip.front { background:#e7f0fb; border-color:#bcd3ee; }
  .lgchip.Watch { background:#fdf3c7; border-color:#efd77a; } .lgchip.Likely { background:#f9d6d2; border-color:#e8a198; }
  .lgchip .hscore { font-size:12px; padding:1px 7px; }
  .lgdet { font-size:12.5px; color:var(--ink2); margin-top:4px; } .lgdet summary { cursor:pointer; }
  .lgdet div { margin-top:4px; line-height:1.5; }
  fieldset.seg legend { width:110px; font-weight:600; font-size:12.5px; }
  fieldset.seg label { border-color:rgba(47,74,58,.25); padding:7px 16px; font-weight:600; }
  fieldset.seg input:checked + label { background:#2F4A3A; border-color:#2F4A3A; }
  .seghint { margin:-4px 0 2px; }
  .limrow { display:flex; flex-wrap:wrap; align-items:center; gap:6px 12px; }
  .limchk { display:inline-flex !important; flex-direction:row !important; align-items:center; gap:8px; font-weight:700; color:#2F4A3A; cursor:pointer;
            padding:6px 12px; border-radius:999px; border:1px solid rgba(201,162,39,.55); background:#fffaf0; }
  .limchk input { width:17px; height:17px; margin:0; accent-color:#b8901c; }
  .lgentry.gold10 { outline-offset:0; border-color:transparent; background:#fffdf6; }
  .limitbadge { display:inline-flex; align-items:center; gap:4px; margin-left:8px; padding:1px 9px 1px 6px; border-radius:999px; vertical-align:2px;
                background:linear-gradient(180deg,#f7dc7a,#e0b53a); color:#5a4205; font-size:11.5px; font-weight:800; letter-spacing:.02em; box-shadow:0 1px 3px rgba(150,110,10,.35); }
  .cntrow { display:flex; align-items:center; gap:10px; margin:-2px 0 2px; padding-left:110px; }
  .cntrow[hidden] { display:none; }
  .cntrow label { font-size:12.5px; font-weight:600; color:var(--ink2); }
  #huntlog input.cntother { width:130px; padding:7px 12px; border-color:#E8A05A; box-shadow:0 0 0 2px rgba(232,160,90,.25); }
  @media (max-width: 600px) { .cntrow { padding-left:0; } }
  .lglisthead { display:flex; align-items:center; gap:10px; flex-wrap:wrap; margin-bottom:6px; }
  .lglisthead h3 { margin:0; } .lgfilter { margin-left:auto; display:flex !important; flex-direction:row !important; align-items:center; gap:8px; font-size:13px; color:var(--ink2); }
  .lgmonth { font-size:12px; font-weight:700; text-transform:uppercase; letter-spacing:.06em; color:var(--ink2); margin:14px 2px 8px; display:flex; align-items:center; gap:10px; }
  .lgmonth::after { content:""; flex:1; height:1px; background:var(--line); }
  .lgmonth:first-child { margin-top:4px; }
  .lgentry { display:flex; gap:12px; align-items:flex-start; padding:12px 14px; border-radius:12px; background:#FBFAF7; border:1px solid rgba(47,74,58,.08); margin-bottom:8px; }
  .lgbadge { flex:none; width:46px; height:46px; border-radius:12px; color:#fff; display:flex; flex-direction:column; align-items:center; justify-content:center; font-weight:800; font-size:17px; line-height:1; background:#8a8f98; }
  .lgbadge small { font-size:9.5px; font-weight:600; opacity:.85; margin-top:2px; }
  .lgbadge.red { background:#c0392b; } .lgbadge.amber { background:#d98c2b; } .lgbadge.green { background:#3f8f4f; }
  .lgemain { flex:1; min-width:0; display:flex; flex-direction:column; gap:6px; }
  .lgetitle { font-weight:700; font-size:15px; } .lgetitle span { font-weight:400; color:var(--ink2); }
  .lgtags { display:flex; flex-wrap:wrap; gap:5px; }
  .lgtag { font-size:12.5px; font-weight:600; background:#EAF3E4; color:#2F4A3A; border-radius:6px; padding:2px 8px; }
  .lgchip.sess svg { vertical-align:-2px; margin-right:3px; }
  .sesstbl { margin-top:14px; } .sesstbl h4 { margin:0 0 6px; font-size:13.5px; color:#2F4A3A; } .sesstbl svg { vertical-align:-2px; margin-right:4px; }
  .lgtag.none { background:#F0EEE8; color:var(--ink2); font-weight:400; }
  .lgentry.scout { background:#F1F7FC; border-color:rgba(59,127,176,.22); border-left:4px solid #5b9bd0; }
  .lgbadge.scout { background:#3b7fb0; } .lgbadge.scout svg { width:22px; height:22px; }
  .scouttag { display:inline-flex; align-items:center; gap:4px; margin-left:8px; font-size:11.5px; font-weight:700; color:#fff !important; background:#3b7fb0; border-radius:999px; padding:2px 9px 2px 7px; vertical-align:middle; }
  .scouttag svg, .hunttag svg { width:13px; height:13px; }
  .hunttag { display:inline-flex; align-items:center; gap:4px; margin-left:8px; font-size:11.5px; font-weight:700; color:#fff !important; background:#2F4A3A; border-radius:999px; padding:2px 9px 2px 7px; vertical-align:middle; }
  .lgkind { display:flex; align-items:center; gap:12px; flex-wrap:wrap; padding:0 0 12px; border-bottom:1px solid var(--line); }
  .lgkind .seg label { display:inline-flex; flex-direction:column; align-items:center; justify-content:center; gap:3px; line-height:1.1; }
  #kindseg label svg { width:22px !important; height:22px !important; flex:none; }
  #kindseg input:checked + label[for="k_s"] { background:#3b7fb0; border-color:#3b7fb0; color:#fff; }
  #logform:not(.scout) .scoutonly, #logform.scout .huntonly { display:none !important; }
  .lgfilters { margin-left:auto; display:flex; gap:8px; flex-wrap:wrap; } .lgfilters .lgfilter { margin-left:0; }
  .lgnoteline { font-size:13px; color:var(--ink2); font-style:italic; }
  .lgacts { display:flex; gap:4px; flex:none; }
  .lgicon { width:34px; height:34px; border-radius:50%; border:1px solid rgba(47,74,58,.15); background:#fff; cursor:pointer; display:inline-flex; align-items:center; justify-content:center; color:#2F4A3A; padding:0; }
  .lgicon:hover { background:#F0EEE8; } .lgicon.del:hover { color:#c0392b; }
  .lgfill { font-size:12.5px !important; padding:3px 10px !important; }
  .lgempty { color:var(--ink2); padding:10px 2px; }
  #spmonth { font-size:13.5px; }
  #spmonth tr:nth-child(even) td { background:#F7F5F0; }
  #spmonth th { font-size:12px; text-transform:uppercase; letter-spacing:.04em; color:var(--ink2); border-bottom:2px solid var(--line); }
  #spmonth td { border-bottom:0; }
  #spmonth td.mcell { font-weight:700; color:#2F4A3A; }
  .spbar { display:inline-block; height:8px; border-radius:4px; background:#E8A05A; vertical-align:middle; margin-right:8px; min-width:4px; }
  .spbarcell { min-width:140px; white-space:nowrap; }
  #spmonth td { vertical-align:middle; }
  #spotmap { border-radius:12px; }
  .newspot { background:#F7F5F0; border-radius:12px; }
  .spotlist li { padding:9px 4px; }
  .bkbar { display:flex; flex-wrap:wrap; gap:8px 12px; align-items:center; background:#fff; border-radius:14px; padding:10px 14px;
           box-shadow:0 1px 2px rgba(31,42,36,.05), 0 6px 18px rgba(47,74,58,.08); font-size:13.5px; color:var(--ink2); }
  .bkbar:empty { display:none; }
  .bkbar b { color:var(--ink); }
  .bkbar .bkico { width:28px; height:28px; border-radius:50%; background:#EAF3E4; color:#2F4A3A; display:inline-flex; align-items:center; justify-content:center; flex:none; }
  .bkbar.due { background:#FDF3E6; box-shadow:inset 0 0 0 1px rgba(232,160,90,.55); }
  .bkbar.due .bkico { background:#E8A05A; color:#fff; }
  .bkbar.fresh { box-shadow:inset 0 0 0 1px rgba(63,143,79,.45); }
  .bkbar .bkmsg { flex:1 1 220px; }
  .bkbar .bkbtns { display:flex; gap:6px; flex-wrap:wrap; }
  /* Home cards: same header bars as Hunt log and Wind */
  .hcard.shcard { padding:0; overflow:hidden; }
  #panel-home { display:flex; flex-direction:column; gap:16px; }
  #panel-home .homegrid { gap:16px; }
  .hcard .shbody p:first-child { margin-top:0; }
  .hcard .shbody > :last-child { margin-bottom:0; }
  .hero2 .wdays { padding-bottom:2px; }
  .wday.best { background:#F7F5F0; color:#2F4A3A; border-color:#E8A05A; box-shadow:0 0 0 2px #E8A05A; position:relative; }
  .wday .besttag { position:absolute; top:-8px; left:50%; transform:translateX(-50%); background:#E8A05A; color:#fff; font-size:9px; font-weight:800;
                   letter-spacing:.06em; padding:1px 6px; border-radius:999px; text-transform:uppercase; white-space:nowrap; }
  .hero2 .wdays { padding-top:10px; }
  .hanswer { font-size:24px; font-weight:800; line-height:1.2; margin:0 0 4px; color:#1f2a24; letter-spacing:-.01em; }
  .hanswer .hscore { font-size:15px; vertical-align:.15em; margin-left:6px; }
  .houtlook { margin:0 0 12px; color:var(--ink2); line-height:1.6; }
  .houtlook .lvl { display:inline-block; width:12px; height:12px; border-radius:50%; margin-right:8px; vertical-align:-1px; }
  .houtlook .latetag { margin-left:8px; }
  .fresh { margin:4px 0 10px; font-size:12.5px; color:var(--ink2); }
  .fresh button { font:inherit; color:inherit; background:none; border:0; padding:0; text-decoration:underline; cursor:pointer; }
  .fresh.old { color:#7a4a12; background:#fbeedd; box-shadow:inset 0 0 0 1px rgba(217,140,43,.45); border-radius:10px; padding:7px 12px; font-weight:600; }
  .glance { display:grid; grid-template-columns:repeat(4, minmax(0, 1fr)); gap:10px; }
  .gtile { background:#F7F5F0; border-radius:12px; padding:10px 12px; display:flex; flex-direction:column; gap:3px; min-width:0; }
  .gtile .glab { font-size:11px; text-transform:uppercase; letter-spacing:.06em; color:var(--ink2); font-weight:700; }
  .gtile .gval { font-size:18px; font-weight:800; color:#1f2a24; line-height:1.2; display:flex; align-items:center; gap:8px; }
  .gtile .gsub { font-size:12px; color:var(--ink2); }
  .gcomp { flex:none; }
  .gtoday { margin:12px 0 0; font-size:13.5px; color:var(--ink2); }
  .gltabs { display:inline-flex; gap:4px; background:rgba(247,245,240,.1); padding:3px; border-radius:999px; }
  .gltab { border:0; background:transparent; color:rgba(247,245,240,.5); font:inherit; font-weight:800; font-size:15px; padding:4px 14px; border-radius:999px; cursor:pointer; }
  .gltab.on { background:#F7F5F0; color:#2F4A3A; } .gltab:not(.on):hover { color:rgba(247,245,240,.85); } .gltab:disabled { opacity:.35; cursor:default; }
  #glance .shbar h3 { border-bottom:0; padding-bottom:0; } #glance .shbar h3::after { display:none; }
  label.glloc { display:inline-flex; flex-direction:row; align-items:center; gap:6px; }
  .glloc select { max-width:190px; background:#F7F5F0; border:0; border-radius:999px; padding:5px 28px 5px 12px; font-size:13px; font-weight:600; color:#2F4A3A; }
  .glhunt { display:flex; align-items:center; gap:10px; margin:0 0 10px; flex-wrap:wrap; } .glhunt .hscore { font-size:13px; padding:2px 10px; }
  .glfade { animation:glfade .35s ease; } @keyframes glfade { from { opacity:0; transform:translateY(3px); } to { opacity:1; transform:none; } }
  @media (prefers-reduced-motion: reduce) { .glfade { animation:none; } }
  .quickacts { display:grid; grid-template-columns:1fr 1fr; gap:16px; }
  .qact { display:flex; align-items:center; gap:14px; padding:16px 18px; border-radius:16px; border:0; cursor:pointer; text-align:left; font:inherit;
          background:#2F4A3A; color:#F7F5F0; box-shadow:0 1px 2px rgba(31,42,36,.06), 0 8px 24px rgba(47,74,58,.12); }
  .qact:hover { background:#3a5a47; } .qact:focus-visible { outline:3px solid #E8A05A; outline-offset:2px; }
  .qact.scout { background:#2f5f7a; } .qact.scout:hover { background:#386e8c; }
  .qico { width:46px; height:46px; border-radius:12px; background:rgba(247,245,240,.14); display:inline-flex; align-items:center; justify-content:center; flex:none; }
  .qico svg { width:28px; height:28px; }
  .qtxt { display:flex; flex-direction:column; gap:2px; } .qtxt b { font-size:17px; } .qtxt small { font-size:12.5px; opacity:.8; }
  .seasonstats { display:grid; grid-template-columns:repeat(2, minmax(0, 1fr)); gap:10px; }
  .seasonstats .sst { background:#F7F5F0; border-radius:12px; padding:10px 12px; }
  .seasonstats .sst b { display:block; font-size:22px; color:#1f2a24; line-height:1.1; } .seasonstats .sst span { font-size:12px; color:var(--ink2); }
  .seasonstats .sst.gold { background:#fbf3dc; box-shadow:inset 0 0 0 1px rgba(201,162,39,.5); }
  .seasonstats .sst.wide { grid-column:1 / -1; } .seasonstats .sst.wide b { font-size:17px; }
  .dexteaser { display:flex; align-items:center; gap:14px; width:100%; background:none; border:0; padding:0; font:inherit; color:inherit; text-align:left; cursor:pointer; }
  .dexteaser .dtart { width:120px; flex:none; background:#F7F5F0; border-radius:12px; padding:6px; }
  .dexteaser .dtart svg { width:100%; height:auto; display:block; }
  .dexteaser .dtinfo { flex:1; min-width:0; display:flex; flex-direction:column; gap:6px; }
  .dexteaser .dtnum { font-size:22px; font-weight:800; color:#1f2a24; }
  .dtbar { height:10px; border-radius:999px; background:#e6e9e4; overflow:hidden; } .dtbar i { display:block; height:100%; background:#E8A05A; border-radius:999px; }
  .dexteaser .dtgo { color:#2F4A3A; font-weight:700; font-size:13.5px; }
  .learnbody { display:flex; flex-direction:column; gap:8px; }
  .learnbody .lcard { box-shadow:none; background:#F7F5F0; border:0; }
  .past4 .week li { min-width:64px; }
  @media (max-width: 640px) {
    .glance { grid-template-columns:repeat(2, minmax(0, 1fr)); } .quickacts { grid-template-columns:1fr; gap:10px; }
    .hanswer { font-size:20px; } .qact { padding:12px 14px; } .dexteaser .dtart { width:92px; }
  }
  /* welcome card */
  .welcome .welbar { padding:10px 16px; }
  .welcome .wlogo { color:#F7F5F0; line-height:0; } .welcome .wlogo .logo-full { height:44px; width:auto; }
  .wabout { margin-left:auto; background:rgba(247,245,240,.12); color:#F7F5F0; border:1px solid rgba(247,245,240,.3); border-radius:999px;
            padding:4px 12px; font:inherit; font-size:12.5px; font-weight:600; cursor:pointer; }
  .wabout:hover { background:rgba(247,245,240,.22); }
  .wblurb { font-size:15px; line-height:1.5; margin:0 0 12px; max-width:60em; }
  .wwhy { max-width:60em; margin:0 0 14px; padding:0 0 12px; border-bottom:1px solid rgba(47,74,58,.12); }
  .wwhy p { margin:0 0 9px; font-size:14.5px; line-height:1.55; color:#2b3530; } .wwhy p:last-child { margin-bottom:0; }
  .wwhy .wwhyh { font-weight:800; font-size:17px; color:#2F4A3A; margin-bottom:6px; }
  .ttile.thome { grid-column:1 / -1; flex-direction:row; align-items:flex-start; gap:10px; cursor:default; }
  .ttile.thome b { flex:none; margin-top:5px; } .ttile.thome .ttl { margin-top:6px; }
  .ttiles { display:grid; grid-template-columns:repeat(5, minmax(0, 1fr)); gap:10px; }
  .ttile { display:flex; flex-direction:column; align-items:flex-start; gap:6px; padding:11px 12px; border-radius:12px; border:0; background:#F7F5F0;
           font:inherit; color:inherit; text-align:left; cursor:pointer; box-shadow:inset 0 0 0 1px rgba(47,74,58,.08); }
  .ttile:hover { box-shadow:inset 0 0 0 2px #E8A05A; } .ttile:focus-visible { outline:3px solid #E8A05A; outline-offset:2px; }
  .ttile .tti { width:30px; height:30px; border-radius:9px; background:#2F4A3A; color:#F7F5F0; display:inline-flex; align-items:center; justify-content:center; }
  .ttile b { font-size:14.5px; color:#2F4A3A; } .ttile span.ttl { font-size:12px; color:var(--ink2); line-height:1.35; }
  /* 9-day strip */
  .nine { display:flex; gap:7px; overflow-x:auto; padding:10px 2px 4px; scrollbar-width:thin; }
  .nday { flex:none; min-width:66px; display:flex; flex-direction:column; align-items:center; gap:4px; padding:8px 6px 8px; border-radius:12px; border:0;
          background:#F7F5F0; font:inherit; color:inherit; position:relative; box-shadow:inset 0 0 0 1px rgba(47,74,58,.08); }
  button.nday { cursor:pointer; } button.nday:hover { box-shadow:inset 0 0 0 2px #E8A05A; }
  .nday .ndw { font-size:11px; text-transform:uppercase; letter-spacing:.05em; color:var(--ink2); }
  .nday .ndd { font-size:14px; font-weight:700; color:#1f2a24; }
  .nday .hscore { font-size:11.5px; padding:1px 7px; }
  .nday .ndx { height:18px; display:flex; align-items:center; gap:4px; color:var(--ink2); font-size:11px; }
  .nday.past { opacity:.62; background:#eeece6; } .nday.past .hscore { filter:saturate(.6); }
  .nday.today { background:#fff; box-shadow:0 0 0 2px #E8A05A; opacity:1; }
  .nday .ntag { position:absolute; top:-8px; left:50%; transform:translateX(-50%); background:#E8A05A; color:#fff; font-size:9px; font-weight:800;
                letter-spacing:.06em; padding:1px 6px; border-radius:999px; text-transform:uppercase; }
  .nday .nlog { color:#2F4A3A; line-height:0; } .nday .nlog.scout { color:#2f5f7a; } .nday .nlog.gold { color:#b8860b; }
  .nday .nlog svg { width:15px; height:15px; }
  .nday.far { opacity:.75; }
  .ninekey { margin:8px 0 0; font-size:12px; color:var(--ink2); display:flex; gap:6px 14px; flex-wrap:wrap; align-items:center; }
  .ninekey span { display:inline-flex; align-items:center; gap:4px; } .ninekey svg { width:14px; height:14px; }
  @media (max-width: 640px) {
    .ttiles { grid-template-columns:1fr 1fr; } .ttile:last-child { grid-column:1 / -1; }
    .ttile.thome { flex-direction:column; gap:6px; cursor:pointer; } .ttile.thome b, .ttile.thome .ttl { margin-top:0; }
    .ttile.thome .ttl { display:-webkit-box; -webkit-line-clamp:2; -webkit-box-orient:vertical; overflow:hidden; }
    .ttile.thome.open .ttl { -webkit-line-clamp:unset; display:block; } .welcome .wlogo .logo-full { height:36px; }
  }
  /* section header bars */
  .lgsubcard.shcard { padding:0; overflow:hidden; }
  .shbar { background:#2F4A3A; color:#F7F5F0; display:flex; align-items:center; gap:12px; padding:12px 16px; flex-wrap:wrap; }
  .shico { width:34px; height:34px; border-radius:10px; background:rgba(247,245,240,.12); color:#F7F5F0; display:inline-flex; align-items:center; justify-content:center; flex:none; }
  .shtxt { display:flex; flex-direction:column; gap:3px; min-width:0; flex:1 1 180px; }
  .shbar h3 { margin:0; font-size:17px; font-weight:800; color:#F7F5F0; letter-spacing:-.01em; display:inline-block; align-self:flex-start;
              padding-bottom:3px; border-bottom:2px solid #E8A05A; }
  .shsub { font-size:12.5px; color:rgba(247,245,240,.72); }
  .shbody { padding:14px 16px 16px; }
  .shpill { margin-left:auto; color:rgba(247,245,240,.8) !important; font-size:12.5px !important; }
  #huntlog .shpill select { background:#F7F5F0; border:0; border-radius:999px; padding:5px 28px 5px 12px; font-size:13px; font-weight:600; color:#2F4A3A;
     appearance:none; -webkit-appearance:none; cursor:pointer;
     background-image:url("data:image/svg+xml,%3Csvg xmlns='http://www.w3.org/2000/svg' width='10' height='7'%3E%3Cpath d='M1 1l4 4 4-4' fill='none' stroke='%232F4A3A' stroke-width='2'/%3E%3C/svg%3E");
     background-repeat:no-repeat; background-position:right 10px center; }
  .spcard #spotmap { height:380px; border-radius:0 0 14px 14px; margin:0; }
  .spribbon { padding:12px 16px 16px; display:flex; flex-direction:column; gap:10px; }
  .spribbon .newspot { margin:0; }
  .spotlist.spchips { display:flex; flex-wrap:wrap; gap:8px; max-height:none; overflow:visible; }
  .spotlist.spchips li { border:0; padding:3px 4px 3px 3px; background:#F7F5F0; border:1px solid rgba(47,74,58,.14); border-radius:999px; gap:2px; flex-wrap:nowrap; }
  .spotlist.spchips li.sub { background:transparent; border:0; padding:0; }
  .spchipname { display:inline-flex; align-items:center; gap:6px; border:0; background:transparent; cursor:pointer; font:inherit; font-size:13.5px; color:#2F4A3A; padding:4px 8px; border-radius:999px; }
  .spchipname:hover { background:#EAF3E4; } .spchipname svg { color:#E8A05A; flex:none; }
  .spotbtns { margin-left:0; gap:2px; }
  .spotbtns .spib { padding:0; font-size:inherit; }
  .spib svg { flex:none; }
  .spib { width:28px; height:28px; min-width:28px; border:0; border-radius:50%; background:transparent; color:#7a857e; cursor:pointer; display:inline-flex; align-items:center; justify-content:center; padding:0; }
  .spib:hover { background:#EAF3E4; color:#2F4A3A; } .spib.del:hover { background:#f9e0dd; color:#c0392b; }
  #huntlog select.spbw { padding:2px 4px !important; font-size:12px !important; border-radius:999px !important; background:#fff; color:#5b6660; border:1px solid rgba(47,74,58,.15) !important; max-width:96px; }
  .spotlist.spchips li .rn { width:150px; padding:4px 8px !important; font-size:13px !important; }
  .lgfoot { background:#fff; border-radius:14px; padding:12px 16px; box-shadow:0 1px 2px rgba(31,42,36,.05), 0 6px 18px rgba(47,74,58,.08); display:flex; flex-direction:column; gap:8px; }
  .lgfootbtns { display:flex; gap:8px; align-items:center; flex-wrap:wrap; }
  .lgnote summary { cursor:pointer; font-size:13px; color:var(--ink2); font-weight:600; }
  .lgnote .note { margin-top:8px; }
  @media (max-width: 600px) {
    .lghead { padding:14px 14px 12px; } .lgbody { padding:12px 10px 14px; gap:12px; }
    .lgsubcard, .lgform { padding:14px 12px; } .lgstat { min-width:0; flex:1 1 40%; }
    fieldset.seg legend { float:none; width:100%; margin-bottom:4px; }
    .lgentry { padding:10px; gap:10px; flex-wrap:wrap; } .lgbadge { width:40px; height:40px; font-size:15px; }
    .lgacts { width:100%; justify-content:flex-end; margin-top:-4px; } .lgfilter, .lgfilters { margin-left:0; }
    #huntlog .sprow select { flex:1 1 100%; min-width:0; }
    .shbar { padding:10px 12px; gap:10px; } .shbody { padding:12px 10px 14px; } .shpill { margin-left:0; }
    .spcard #spotmap { height:300px; } .spribbon { padding:10px 10px 14px; } #huntlog .sprow .spx { margin-left:auto; }
    #spmonth td, #spmonth th { white-space:nowrap; }
    #spmonth { font-size:12.5px; } #spmonth th, #spmonth td { padding:6px 6px; }
    .spbarcell { min-width:0; } .spbar { max-width:48px; } }
  button.step { padding:6px 14px; font-size:18px; line-height:1; }
  input.harv { width:64px; text-align:center; }
  .sphead { align-items:baseline; } .sptotal { font-weight:700; color:var(--ink); }
  .sprows { display:flex; flex-direction:column; gap:8px; margin:4px 0 6px; }
  .sprow { display:flex; flex-wrap:wrap; gap:6px; align-items:center; background:#F7F5F0; border-radius:12px; padding:6px 8px; }
  .sprow select { flex:1 1 170px; min-width:150px; }
  .sprow input.spother { flex:1 1 140px; min-width:120px; }
  .sprow input.spfind { flex:1 1 100%; min-width:0; font-size:13px; padding:5px 9px; border:1px solid rgba(47,74,58,.18); border-radius:999px; background:#fff; }
  .sprow .spfindnote { flex:1 1 100%; color:var(--ink2); margin-top:-2px; }
  .nick { display:block; font-size:12px; font-style:italic; color:var(--ink2); font-weight:400; line-height:1.25; }
  .sprow .spx { margin-left:auto; padding:4px 10px; }
  .spcaps { display:flex; flex-direction:column; gap:4px; margin:2px 0 8px; font-size:12.5px; }
  .capline { color:var(--ink2); padding:3px 10px; border-radius:8px; background:#F7F5F0; align-self:flex-start; }
  .capline.at { color:#7a4a12; background:#fbeedd; box-shadow:inset 0 0 0 1px rgba(217,140,43,.45); font-weight:600; }
  .capline.over { color:#8a1f12; background:#fde8e4; box-shadow:inset 0 0 0 1px rgba(192,57,43,.45); font-weight:600; }
  .capline.none { color:#5b6168; font-style:italic; }
  .capsrc { font-size:11.5px; color:var(--ink2); opacity:.85; padding:0 2px; }
  .spempty { color:var(--ink2); font-size:13px; }
  #spmonth { width:100%; border-collapse:collapse; font-size:13.5px; }
  #spmonth th, #spmonth td { text-align:left; padding:6px 8px; border-bottom:1px solid var(--line); }
  #spmonth td.num, #spmonth th.num { text-align:right; font-variant-numeric:tabular-nums; }
  #spmonth tr.mstart td { border-top:2px solid rgba(47,74,58,.18); }
  @media (max-width: 860px) { #panel-forecast { grid-template-columns: 1fr; } .wide { grid-column: auto; } .spotsgrid { grid-template-columns: 1fr; }
    .homegrid { grid-template-columns: minmax(0, 1fr); } #homezone, #zonesel { max-width:100%; min-width:0; width:100%; } }
  @media (max-width: 640px) {
    ul.drivers li { grid-template-columns: 28px minmax(0,1fr) 12px; } ul.drivers .dv { grid-column: 2 / 3; text-align:left; color:var(--ink2); }
    ul.drivers .ddot { grid-column: 3; grid-row: 1; }
    .topbar { padding:8px 14px; } .brand .logo-full { height:36px; } .tagline { display:none; }
    .tabs { width:100%; min-width:0; overflow-x:auto; scrollbar-width:none; -webkit-overflow-scrolling:touch; } .tabs::-webkit-scrollbar { display:none; }
    .tabs button { flex:1 0 auto; padding:8px 10px; font-size:14.5px; white-space:nowrap; }
    main { padding:14px 12px 20px; } .card { padding:16px; border-radius:14px; } .hero { padding:20px 18px; }
    .hero .answer { font-size:24px; } .week li { min-width:54px; } .weeklab { display:none; } .lbody { padding:0 16px 14px 16px; }
    #fmap { height:420px; } footer.credits { padding:0 14px; } }
  /* ---- Featherdex ---- */
  #dexcard { padding:0; overflow:hidden; }
  .dexhd { background:#2F4A3A; color:#F7F5F0; padding:18px 22px 16px; }
  .dexhd h2 { margin:0; font-size:22px; color:#F7F5F0; } .dexsub { margin:4px 0 12px; font-size:13.5px; opacity:.85; }
  .dexprogtop { font-size:14px; margin-bottom:6px; }
  .dexbar { height:10px; background:rgba(247,245,240,.22); border-radius:999px; overflow:hidden; }
  .dexbar i { display:block; height:100%; background:#E8A05A; border-radius:999px; transition:width .6s ease; }
  .dexchips { display:flex; flex-wrap:wrap; gap:6px; margin-top:10px; }
  .dexchip { background:rgba(247,245,240,.14); border-radius:999px; padding:3px 11px; font-size:12.5px; font-weight:600; }
  .dexbody { padding:4px 22px 20px; }
  .dexsec { display:flex; align-items:center; gap:10px; margin:20px 2px 10px; }
  .dexsec h3 { margin:0; font-size:16px; color:#2F4A3A; }
  .dexcount { font-size:12px; font-weight:700; color:#8a6408; background:#fbf3df; border-radius:999px; padding:2px 10px; }
  .dexcards { display:grid; grid-template-columns:repeat(auto-fill, minmax(190px, 1fr)); gap:12px; }
  .dexcard { position:relative; overflow:hidden; display:flex; flex-direction:column; align-items:center; gap:3px; padding:10px 10px 12px; border-radius:14px;
    background:linear-gradient(180deg, #fdfcf9 0%, #eef6fb 100%); border:1px solid rgba(47,74,58,.1); box-shadow:0 2px 8px rgba(47,74,58,.08);
    font:inherit; color:inherit; text-align:center; transition:transform .15s ease, box-shadow .15s ease; }
  button.dexcard { cursor:pointer; } button.dexcard:hover, button.dexcard:focus-visible { transform:translateY(-2px); box-shadow:0 6px 16px rgba(47,74,58,.16); }
  .dexcard.locked { background:#ebe8e1; }
  .dexnum { align-self:flex-start; font-size:11px; font-weight:800; color:#8a8f98; letter-spacing:.05em; }
  .dexart { width:100%; height:auto; aspect-ratio:264.2 / 73; display:block; overflow:visible; } .dexart.big { max-width:440px; margin:6px auto 2px; }
  .dexname { font-weight:700; font-size:14px; color:#2F4A3A; line-height:1.2; } .locked .dexname { color:#7a807b; letter-spacing:.25em; }
  .dexn { font-size:12px; color:var(--ink2); }
  .dexbird { transform-box:fill-box; transform-origin:center; }
  @keyframes dexbob { 0%, 100% { transform:translateY(0); } 50% { transform:translateY(-2.2px); } }
  .dexcard.on .dexbird, .dexsheet .dexbird { animation:dexbob 3.2s ease-in-out infinite; }
  .dexcard.on .dexbird.hen, .dexsheet .dexbird.hen { animation-delay:-1.6s; }
  @keyframes dexpop { 0% { transform:scale(.8); opacity:.2; } 60% { transform:scale(1.07); opacity:1; } 100% { transform:scale(1); } }
  @keyframes dexshine { 0% { transform:translateX(-150%) skewX(-20deg); } 100% { transform:translateX(330%) skewX(-20deg); } }
  .dexcard.fresh { animation:dexpop .7s cubic-bezier(.2,.8,.3,1.3) both; box-shadow:0 0 0 2px var(--gold), 0 0 16px rgba(201,162,39,.45); }
  .dexcard.fresh::after { content:""; position:absolute; top:0; bottom:0; left:0; width:40%; pointer-events:none;
    background:linear-gradient(90deg, rgba(255,255,255,0), rgba(255,255,255,.9), rgba(255,255,255,0)); animation:dexshine 1.1s .4s ease-out both; }
  body.dexpaused .dexcard, body.dexpaused .dexcard *, body.dexpaused .dexsheet * { animation-play-state:paused !important; }
  @media (prefers-reduced-motion: reduce) { .dexcard, .dexcard *, .dexsheet * { animation:none !important; } .dexcard.fresh::after { display:none; } }
  #dexdetail { position:fixed; inset:0; background:rgba(20,30,25,.45); display:flex; align-items:center; justify-content:center; z-index:3000; padding:16px; }
  #dexdetail[hidden] { display:none; }
  .dexsheet { position:relative; background:#F7F5F0; border-radius:18px; max-width:560px; width:100%; max-height:90vh; overflow:auto; padding:18px 22px 22px; box-shadow:0 12px 40px rgba(0,0,0,.3); }
  .dexclose { position:absolute; top:10px; right:12px; width:34px; height:34px; border-radius:50%; border:0; background:#e7e3da; color:#2F4A3A; font-size:20px; line-height:1; cursor:pointer; }
  .dexdhead h3 { margin:2px 0; font-size:20px; color:#2F4A3A; } .dexdhead .small { color:var(--ink2); }
  .dexstats { display:grid; grid-template-columns:auto 1fr; gap:6px 14px; margin:10px 0 12px; font-size:14px; }
  .dexstats dt { color:var(--ink2); } .dexstats dd { margin:0; font-weight:600; }
  .dexmarks { display:grid; grid-template-columns:1fr 1fr; gap:12px; border-top:1px solid var(--line); padding-top:8px; }
  .dexmarks h4 { margin:6px 0 4px; color:#2F4A3A; font-size:14px; } .dexmarks ul { margin:0; padding-left:18px; font-size:13.5px; }
  .dexfoot { margin-top:16px; }
  body.dexmodal { overflow:hidden; }
  @media (max-width: 600px) {
    .dexcards { grid-template-columns:repeat(2, minmax(0, 1fr)); gap:8px; } .dexbody { padding:2px 12px 16px; } .dexhd { padding:16px; }
    .dexcard { padding:8px 6px 10px; } .dexname { font-size:13px; }
    #dexdetail { align-items:flex-end; padding:0; } .dexsheet { border-radius:18px 18px 0 0; max-height:88vh; } .dexmarks { grid-template-columns:1fr; }
  }
  /* ---- ID tab ---- */
  #idcardwrap { padding:0; overflow:hidden; }
  .idsearch { width:100%; box-sizing:border-box; padding:11px 16px; border-radius:999px; border:0; font:inherit; font-size:15px; margin:2px 0 4px; background:#F7F5F0; color:#2F4A3A; }
  .idfilters { margin-top:14px; } .idfilters summary { cursor:pointer; font-weight:700; color:#2F4A3A; font-size:14px; padding:4px 0; }
  .idrow { display:flex; flex-wrap:wrap; gap:6px; align-items:center; margin:7px 0; }
  .idlab { font-size:11.5px; font-weight:700; text-transform:uppercase; letter-spacing:.05em; color:var(--ink2); width:88px; flex:none; }
  .idchip { font:inherit; font-size:13px; padding:5px 12px; border-radius:999px; border:1px solid rgba(47,74,58,.25); background:#fff; color:#2F4A3A; cursor:pointer; }
  .idchip:hover { border-color:#2F4A3A; } .idchip.on { background:#2F4A3A; color:#F7F5F0; border-color:#2F4A3A; }
  .idbar { display:flex; align-items:center; gap:10px; margin:12px 0 2px; } #idcount { font-weight:700; color:#2F4A3A; }
  .idsec { margin:20px 2px 10px; font-size:16px; color:#2F4A3A; display:flex; align-items:center; gap:10px; }
  .idcards { display:grid; grid-template-columns:repeat(auto-fill, minmax(330px, 1fr)); gap:12px; }
  .idcard { background:#FBFAF7; border:1px solid rgba(47,74,58,.1); border-radius:14px; padding:12px 14px; box-shadow:0 2px 8px rgba(47,74,58,.06); display:flex; flex-direction:column; gap:7px; }
  .idhead { display:flex; align-items:baseline; gap:8px; flex-wrap:wrap; } .idhead h4 { margin:0; font-size:16px; color:#2F4A3A; }
  .idtag { margin-left:auto; font-size:12px; color:var(--ink2); }
  .idart { display:grid; grid-template-columns:minmax(0, 3fr) minmax(0, 1.15fr); gap:6px; align-items:center; background:linear-gradient(180deg, #fdfcf9 0%, #eef6fb 100%); border-radius:10px; padding:4px 8px; }
  .idfly { width:100%; height:auto; display:block; }
  .idmarks { margin:0; padding-left:18px; font-size:13.5px; } .idmarks li { margin:1px 0; }
  .idvs p, .idhab { margin:0; font-size:13px; } .idvs b, .idhab b { color:#2F4A3A; }
  .idrule { margin:0; font-size:12.5px; padding:5px 10px; border-radius:8px; }
  .idrule.special { background:#fbf3df; border-left:3px solid #E8A05A; color:#5a3d0c; }
  .idrule.none { background:#F0EEE8; color:var(--ink2); } .idrule.gen { background:#EAF3E4; color:#2F4A3A; }
  @media (max-width: 600px) { .idlab { width:100%; } .idcards { grid-template-columns:minmax(0, 1fr); } .idchip { padding:6px 12px; } }

  /* ---------- Forecast tab, polished ---------- */
  #panel-forecast { grid-template-columns: minmax(0,1.35fr) minmax(320px,1fr); align-items:start; interpolate-size:allow-keywords;
     grid-template-areas: "head head" "map hero" "why why" "three three"; }
  @media (min-width: 1000px) { #why { display:grid; grid-template-columns:repeat(2, minmax(0,1fr)); column-gap:32px; align-items:start; } }
  @media (min-width: 1700px) { #why { grid-template-columns:repeat(3, minmax(0,1fr)); } }
  .fhead { grid-area:head; } .fhero { grid-area:hero; align-self:start; } .fmapcard { grid-area:map; } .fwhy { grid-area:why; }
  .fthree { grid-area:three; display:grid; grid-template-columns:repeat(3, minmax(0,1fr)); gap:20px; align-items:start; }
  #fhead .slider { display:none; }
  #fhead .shpill { display:inline-flex; align-items:center; gap:8px; }
  #fhead .shpill select { background:#F7F5F0; border:0; border-radius:999px; padding:5px 28px 5px 12px; font-size:13px; font-weight:600; color:#2F4A3A;
     appearance:none; -webkit-appearance:none; cursor:pointer; max-width:190px;
     background-image:url("data:image/svg+xml,%3Csvg xmlns='http://www.w3.org/2000/svg' width='10' height='7'%3E%3Cpath d='M1 1l4 4 4-4' fill='none' stroke='%232F4A3A' stroke-width='2'/%3E%3C/svg%3E");
     background-repeat:no-repeat; background-position:right 10px center; }
  .fpickrow { display:flex; align-items:baseline; gap:10px; flex-wrap:wrap; } .fpickrow .kicker { margin:0; }
  #stripscroll { padding:12px 6px 12px; margin:0 -6px; }
  #stripscroll > div { display:grid; grid-auto-flow:column; grid-auto-columns:80px; gap:8px; width:max-content; min-width:0 !important; }
  #stripscroll .latebar { margin:0 0 10px; align-items:stretch; } #stripscroll .latebar + .strip { margin-top:20px; } #stripscroll .flystrip { margin-top:8px; }
  #stripscroll .flystrip span { height:6px; border-radius:3px; }
  #strip.ftiles { margin-top:6px; }
  #strip.ftiles button { height:auto; min-height:0; background:#fff; color:var(--ink); border:1px solid rgba(47,74,58,.13); border-radius:16px;
     padding:13px 4px 9px; display:flex; flex-direction:column; align-items:center; gap:3px; cursor:pointer; font:inherit; line-height:1.1;
     box-shadow:0 1px 2px rgba(31,42,36,.05), 0 3px 8px rgba(47,74,58,.06); transition:transform .18s ease, box-shadow .18s ease; position:relative; }
  #strip.ftiles button::before { content:""; position:absolute; top:-1px; left:14px; right:14px; height:5px; border-radius:0 0 5px 5px; background:#e3e6e4; }
  #strip.ftiles button.Low::before, #strip.ftiles button.S-grey::before { background:var(--low); }
  #strip.ftiles button.Watch::before { background:var(--watch); } #strip.ftiles button.Likely::before { background:var(--likely); }
  #strip.ftiles button.S-amber::before { background:#d98c2b; } #strip.ftiles button.S-green::before { background:#3f8f4f; }
  #strip.ftiles button:hover { transform:translateY(-1px); }
  #strip.ftiles button.sel { transform:translateY(-4px); box-shadow:0 0 0 2px #E8A05A, 0 10px 20px rgba(47,74,58,.2); border-color:transparent; }
  #strip.ftiles button.gold10.sel { box-shadow:0 0 0 2px #E8A05A, 0 0 0 5px rgba(201,162,39,.25), 0 0 16px rgba(201,162,39,.55), 0 10px 20px rgba(47,74,58,.2); }
  #strip.ftiles button.gold10, #strip.ftiles button.gold9 { background:linear-gradient(110deg, #fff 35%, #fff4d6 50%, #fff 65%); background-size:260% 100%;
     animation:fshimmer 3.6s linear infinite; }
  #strip.ftiles button.gold9 { animation-duration:5.5s; }
  @keyframes fshimmer { from { background-position:130% 0; } to { background-position:-130% 0; } }
  @media (prefers-reduced-motion: reduce) { #strip.ftiles button { animation:none !important; transition:none; } }
  #strip.ftiles .twk { font-size:11px; font-weight:800; letter-spacing:.05em; text-transform:uppercase; color:#5b6660; }
  #strip.ftiles .tdt { font-size:12px; color:var(--ink2); }
  #strip.ftiles .tring { width:40px; height:40px; border-radius:50%; border:3px solid #c9cdca; display:flex; align-items:center; justify-content:center;
     font-size:18px; font-weight:800; margin:4px 0 2px; color:var(--ink); background:#fff; box-sizing:border-box; }
  #strip.ftiles .tring.red { border-color:#c0392b; color:#a5301f; } #strip.ftiles .tring.amber { border-color:#d98c2b; color:#9a5d12; }
  #strip.ftiles .tring.green { border-color:#3f8f4f; color:#2c6e3a; }
  #strip.ftiles .tmeta { display:flex; align-items:center; gap:6px; color:#5b6660; height:16px; }
  #strip.ftiles .tmeta svg { display:block; }
  #strip.ftiles .stn { font-size:10px; font-weight:700; color:#5b6660; opacity:1; }
  #strip.ftiles .fmark { top:-8px; right:-6px; background:#fff; border-radius:50%; padding:2px; line-height:0; box-shadow:0 1px 3px rgba(0,0,0,.15); }
  #strip.ftiles .goldduck { bottom:-9px; }
  /* hero */
  .fhero .whydate { font-size:21px; font-weight:800; letter-spacing:-.01em; }
  .fhero .whylevel { margin-top:10px; gap:8px; }
  .fhero .whylevel .chance { font-size:22px; font-weight:800; }
  .pill.fly-Good { background:var(--good); color:#fff; } .pill.fly-Fair { background:var(--fair); color:#191919; } .pill.fly-Poor { background:var(--poor); color:#191919; }
  .fheadline { font-size:19px !important; font-weight:700; line-height:1.3; margin:12px 0 6px !important; color:var(--ink); }
  .cfbadge { display:inline-flex; align-items:center; gap:8px; background:#1f4e79; color:#fff; font-weight:800; font-size:14px; border-radius:999px;
     padding:6px 14px 6px 8px; margin:4px 0 2px; cursor:help; box-shadow:0 2px 8px rgba(31,78,121,.25); }
  .arrbadge { display:inline-block; margin-top:4px; border:1px dashed #1f4e79; color:#1f4e79; background:#fff; border-radius:999px; padding:5px 12px; font-size:13px; font-weight:700; }
  .strip button .farr { font-size:9.5px; line-height:1.15; font-weight:700; color:#1f4e79; white-space:normal; }
  .cfbadge .cfi { background:#fff; color:#1f4e79; border-radius:50%; width:24px; height:24px; display:inline-flex; align-items:center; justify-content:center; }
  .fhero .huntwhy { margin:8px 0 4px; } .fhero .expect { margin:6px 0; }
  .fmeta { margin-top:10px; padding-top:10px; border-top:1px solid rgba(47,74,58,.1); color:var(--ink2); }
  .fmeta .basis { margin:6px 0 0; }
  /* map card */
  .fmapcard #fmap { border-radius:0; }
  .fmapfoot .mapctl { margin-top:0; } .fareanote { margin:10px 0 0; }
  .fmlegend { position:absolute; right:10px; bottom:10px; display:flex; flex-wrap:wrap; align-items:center; gap:4px 10px; max-width:calc(100% - 20px);
     background:rgba(247,245,240,.86); backdrop-filter:blur(3px); border-radius:999px; padding:5px 12px; font-size:11.5px; color:#2F4A3A;
     box-shadow:0 2px 8px rgba(31,42,36,.12); }
  .fmlegend span { display:inline-flex; align-items:center; gap:4px; } .fmlegend i { width:10px; height:10px; border-radius:3px; display:inline-block; }
  .fmlegend .fl-h { font-weight:800; } .fmlegend .fl-sep { width:1px; height:12px; background:rgba(47,74,58,.25); }
  #mapwrap .pushlabel { border:0; border-radius:10px; background:rgba(247,245,240,.9); box-shadow:0 2px 8px rgba(31,42,36,.12); bottom:46px; }
  #mapwrap .areanote { border:0; border-radius:8px; background:rgba(247,245,240,.9); box-shadow:0 1px 4px rgba(31,42,36,.1); }
  /* why card */
  .fwhykey { display:flex; flex-wrap:wrap; align-items:center; gap:4px 8px; margin-bottom:8px; color:var(--ink2); }
  .fwhykey .dkey { margin-left:auto; }
  ul.drivers li { grid-template-columns: 30px minmax(0,1fr) auto auto; }
  .effchip { display:inline-block; min-width:44px; text-align:center; border-radius:999px; padding:2px 8px; font-size:12px; font-weight:800;
     font-variant-numeric:tabular-nums; cursor:help; background:#eef0ee; color:#5b6660; }
  .effchip.pos { background:#e3f1df; color:#2c6e3a; } .effchip.neg { background:#f9e2de; color:#a5301f; }
  .fwhykey .effchip { min-width:0; }
  ul.drivers li.vstack .effchip { grid-column:4; grid-row:1; }
  /* smooth collapsible sections */
  #panel-forecast details > summary { list-style:none; cursor:pointer; display:flex; align-items:center; gap:6px; font-weight:600; color:#2F4A3A; padding:6px 0; }
  #panel-forecast details > summary::-webkit-details-marker { display:none; }
  #panel-forecast details > summary::before { content:""; width:7px; height:7px; border-right:2px solid currentColor; border-bottom:2px solid currentColor;
     transform:rotate(-45deg); transition:transform .25s ease; margin:0 4px 0 2px; }
  #panel-forecast details[open] > summary::before { transform:rotate(45deg); }
  #panel-forecast details::details-content { block-size:0; overflow:clip; transition:block-size .28s ease, content-visibility .28s allow-discrete; }
  #panel-forecast details[open]::details-content { block-size:auto; }
  @media (prefers-reduced-motion: reduce) { #panel-forecast details::details-content { transition:none; } }
  #panel-forecast details.fold { border-top:1px solid rgba(47,74,58,.1); margin-top:8px; padding-top:2px; }
  /* three cards */
  .fchart { width:100%; height:auto; display:block; overflow:visible; }
  .fchart text { font-size:10.5px; fill:#5b6660; font-family:inherit; }
  .fchart .lab { font-weight:700; fill:#2F4A3A; }
  .frows { list-style:none; margin:10px 0 0; padding:0; }
  .frows li { display:flex; flex-wrap:wrap; align-items:baseline; gap:2px 8px; padding:8px 0; border-top:1px solid rgba(47,74,58,.08); font-size:13.5px; }
  .frows li b { font-weight:700; } .frows .fval { margin-left:auto; font-weight:700; }
  .vsn { display:inline-block; font-size:11.5px; font-weight:700; border-radius:999px; padding:1px 8px; background:#eef0ee; color:#5b6660; cursor:help; }
  .vsn.warm { background:#fbe6d4; color:#9a5d12; } .vsn.cold { background:#dceaf7; color:#1f4e79; } .vsn.low { background:#fbe6d4; color:#9a5d12; }
  .vsn.high { background:#dceaf7; color:#1f4e79; } .vsn.na { background:transparent; color:#8a8f98; font-weight:600; padding-left:0; }
  .fpeaks { font-weight:700; color:#2F4A3A; margin:8px 0 4px; }
  .ftop10 { list-style:none; margin:0; padding:0; }
  .ftop10 li { display:grid; grid-template-columns:22px 128px minmax(0,1fr); align-items:center; gap:8px; padding:7px 0; border-top:1px solid rgba(47,74,58,.08); font-size:13.5px; cursor:help; }
  .ftop10 li:first-child { border-top:0; }
  .ftop10 .frk { width:22px; height:22px; border-radius:50%; background:#EAF3E4; color:#2F4A3A; font-size:11.5px; font-weight:800; display:flex; align-items:center; justify-content:center; }
  .ftop10 .fdt { font-weight:700; color:var(--ink); white-space:nowrap; }
  .ftop10 .fbar { height:10px; border-radius:5px; background:#eef0ee; overflow:hidden; } .ftop10 .fbar i { display:block; height:100%; border-radius:5px; background:#2F4A3A; }
  .ftop10 li:nth-child(n+4) .fbar i { background:#6d9a63; }
  .fhowto { margin-top:12px; padding-top:10px; border-top:1px solid rgba(47,74,58,.1); font-size:12px; line-height:1.5; color:#6b746f; }
  .fhowto b { display:block; font-size:11.5px; font-weight:800; letter-spacing:.04em; text-transform:uppercase; color:#5b6660; margin-bottom:3px; }
  .fhowto p { margin:0; }
  .fhowto .fsw { display:inline-block; width:9px; height:9px; vertical-align:middle; margin:0 1px 1px; }
  .fmchips { display:flex; flex-wrap:wrap; gap:6px; margin-top:10px; }
  .fmchip { font-size:12px; font-weight:700; border-radius:999px; padding:3px 10px; }
  .fmchip.ok { background:#e3f1df; color:#2c6e3a; } .fmchip.need { background:#fbe6d4; color:#9a5d12; }
  .fcap { margin:10px 0 0; color:var(--ink2); font-size:13px; }
  .fkey { display:flex; flex-wrap:wrap; gap:4px 12px; font-size:11.5px; color:var(--ink2); margin-top:6px; }
  .fkey span { display:inline-flex; align-items:center; gap:5px; } .fkey i { width:10px; height:10px; border-radius:50%; display:inline-block; }
  .fkey i.bar { border-radius:2px; }
  @media (max-width: 1100px) { .fthree { grid-template-columns:1fr 1fr; } .fthree > :last-child { grid-column:1 / -1; } }
  @media (max-width: 860px) {
    #panel-forecast { grid-template-columns:1fr; grid-template-areas:"head" "hero" "map" "why" "three"; }
    .fthree { grid-template-columns:1fr; } .fthree > :last-child { grid-column:auto; }
    ul.drivers li { grid-template-columns: 28px minmax(0,1fr) auto; } ul.drivers .effchip { grid-column:3; grid-row:1; }
    ul.drivers li.vstack .effchip { grid-column:3; }
    #stripscroll > div { grid-auto-columns:72px; }
    .fmlegend { position:static; border-radius:12px; margin:8px 10px 0; max-width:none; } #mapwrap .pushlabel { display:none; }
    #fhead .shpill { flex-direction:row; }
    .fwhykey .dkey { margin-left:0; }
  }
  /* private areas */
  .lgprivnote { display:flex; gap:7px; align-items:flex-start; color:#6b746f; margin:6px 0 10px; line-height:1.45; }
  .lgprivnote .infoi { color:#2F4A3A; flex:none; margin-top:1px; }
  fieldset.locseg label svg { vertical-align:-3px; margin-right:2px; }
  .areawrap { margin:0 0 12px; max-width:620px; }
  .areawrap .arealabel { display:block; margin-top:6px; line-height:1.45; }
  .areawrap .arealabel svg { vertical-align:-2px; margin-right:4px; }
  #areamap { width:100%; display:block; border-radius:12px; background:#A9D4F0; box-shadow:inset 0 0 0 1px rgba(47,74,58,.12); touch-action:manipulation; }
  #areamap .areacell { cursor:pointer; }
  #areamap .areacell:hover { fill:#E8A05A; fill-opacity:.32; }
  #areamap .areacell.sel { fill:#E8A05A; fill-opacity:.6; stroke:#b86d24; stroke-opacity:1; stroke-width:2; }
  #areamap .tlabel { fill:#2b2b2b; paint-order:stroke; stroke:#fff; pointer-events:none; font-weight:600; }
  .arealabel { margin-top:6px; font-weight:700; color:#2F4A3A; display:flex; align-items:center; gap:6px; }
  .arealabel svg { color:#b86d24; }
  .lgetitle .locico { display:inline-flex; vertical-align:-3px; margin:0 3px 0 2px; color:#b86d24; }
  .lgetitle .locico.area { color:#1f4e79; }

  /* Hunt history tab: forecast check */
  #panel-hist { display:flex; flex-direction:column; gap:16px; }
  .hhnote { background:#EEF5FB; border-radius:10px; padding:9px 12px; font-size:13px; color:#1f3b52; display:flex; gap:8px; align-items:flex-start; margin:0 0 12px; }
  .hhnote svg { flex:none; margin-top:1px; }
  .hhsum { display:flex; flex-wrap:wrap; gap:8px; margin:0 0 12px; }
  .hhstat { background:#F7F5F0; border-radius:10px; padding:8px 12px; min-width:92px; }
  .hhstat b { display:block; font-size:20px; color:#2F4A3A; line-height:1.1; } .hhstat span { font-size:12px; color:#5d655f; }
  .hhstat.m b { color:#2f7a40; } .hhstat.o b { color:#b0601a; } .hhstat.u b { color:#1f6fb2; }
  .hhfilters { display:flex; flex-wrap:wrap; gap:8px; margin:0 0 10px; }
  .hhfilters label { display:inline-flex; flex-direction:row; align-items:center; gap:6px; background:#F7F5F0; border-radius:999px; padding:4px 6px 4px 12px; font-size:13px; color:#2F4A3A; font-weight:600; }
  .hhfilters select { border:1px solid #d8d4c9; border-radius:999px; padding:5px 10px; background:#fff; font:inherit; font-weight:500; max-width:220px; }
  .hhmap { font-size:12.5px; color:#5d655f; margin:0; line-height:1.5; }
  .hhgrid2 { display:grid; grid-template-columns:minmax(0,1.6fr) minmax(0,1fr); gap:16px; }
  @media (max-width:900px) { .hhgrid2 { grid-template-columns:1fr; } }
  .hhleg { display:flex; flex-wrap:wrap; gap:12px; font-size:12.5px; color:#3d4540; margin:0 0 6px; align-items:center; }
  .hhleg i { display:inline-block; vertical-align:-2px; margin-right:5px; }
  #hhchart svg { width:100%; height:auto; display:block; overflow:visible; }
  #hhchart .hhpt { cursor:default; }
  .hhmx { border-collapse:separate; border-spacing:4px; width:100%; font-size:13px; }
  .hhmx th { font-weight:600; color:#5d655f; font-size:12px; padding:2px 4px; }
  .hhmx th.rh { text-align:right; white-space:nowrap; }
  .hhmx td { text-align:center; border-radius:8px; height:46px; font-weight:800; font-size:16px; color:#2F4A3A; position:relative; }
  .hhmx td.match { box-shadow:inset 0 0 0 2px #3f8f4f; }
  .hhmx td small { display:block; font-size:9.5px; font-weight:700; letter-spacing:.04em; text-transform:uppercase; opacity:.75; }
  .hhmx .axis { font-size:11.5px; color:#5d655f; text-align:center; font-weight:600; }
  .hhtablewrap { overflow-x:auto; }
  .hhtable { width:100%; border-collapse:collapse; font-size:13px; min-width:760px; }
  .hhtable th { text-align:left; font-size:11.5px; text-transform:uppercase; letter-spacing:.04em; color:#5d655f; padding:6px 8px; border-bottom:2px solid #E8A05A; white-space:nowrap; }
  .hhtable td { padding:9px 8px; border-bottom:1px solid #ece8de; vertical-align:top; }
  .hhtable tr:nth-child(even) td { background:#FBFAF7; }
  .hhtable .sub { color:#6b726d; font-size:12px; }
  .hhpill { display:inline-block; border-radius:999px; padding:1px 8px; font-size:12px; font-weight:700; margin:0 4px 3px 0; white-space:nowrap; }
  .hhpill.lv-Low { background:#e6e7e9; color:#3d4247; } .hhpill.lv-Watch { background:#FBE7A1; color:#6b5200; } .hhpill.lv-Likely { background:#F6C9C3; color:#8a2318; }
  .hhpill.sc { color:#fff; background:#8a8f98; } .hhpill.sc.red { background:#c0392b; } .hhpill.sc.amber { background:#d98c2b; } .hhpill.sc.green { background:#3f8f4f; }
  .hhpill.cf { background:#E3EEF8; color:#1f4e79; }
  .hhbadge { display:inline-block; border-radius:8px; padding:3px 9px; font-weight:800; font-size:12.5px; white-space:nowrap; }
  .hhbadge.Match { background:#DDEFD9; color:#2f6b3a; } .hhbadge.Over { background:#FCE6CF; color:#97500f; } .hhbadge.Under { background:#DCEAF7; color:#1a5c94; }
  .hhbadge.none { background:#efede7; color:#6b726d; font-weight:600; }
  .hhempty { color:#6b726d; font-size:13.5px; padding:10px 0; }
  @media (max-width:640px) {
    .hhtable { min-width:0; } .hhtable thead { display:none; }
    .hhtable tr { display:block; padding:10px 0; border-bottom:1px solid #ece8de; } .hhtable tr:nth-child(even) td { background:none; }
    .hhtable td { display:block; border:0; padding:2px 0; } .hhtable td:last-child { padding-top:6px; }
  }

  /* Account (Supabase sign-in) */
  .acctbtn { font:inherit; font-weight:600; font-size:14px; display:inline-flex; align-items:center; gap:7px; padding:7px 14px; border-radius:999px;
             border:1px solid rgba(247,245,240,.35); background:transparent; color:var(--offwhite); cursor:pointer; white-space:nowrap; }
  .acctbtn:hover { background:rgba(247,245,240,.1); } .acctbtn:focus-visible { outline:2px solid var(--offwhite); outline-offset:2px; }
  .acctbtn .adot { width:8px; height:8px; border-radius:50%; background:#9aa39c; flex:none; }
  .acctbtn .adot.ok { background:#7fd08a; } .acctbtn .adot.wait { background:#E8A05A; } .acctbtn .adot.err { background:#e5675a; }
  .tabs { margin-left:auto; }
  .acctwrap { position:fixed; inset:0; background:rgba(20,30,24,.45); z-index:3000; display:flex; align-items:flex-start; justify-content:center; padding:70px 14px 14px; overflow:auto; }
  .acctwrap[hidden] { display:none; }
  .acctbox { background:#fff; border-radius:16px; width:100%; max-width:400px; box-shadow:0 12px 40px rgba(0,0,0,.25); overflow:hidden; }
  .acctbox .shbar { margin:0; }
  .acctbody { padding:16px 18px 18px; display:flex; flex-direction:column; gap:12px; font-size:14px; }
  .acctbody label { display:flex; flex-direction:column; gap:4px; font-size:13px; font-weight:600; color:#2F4A3A; }
  .acctbody input { font:inherit; font-size:16px; padding:9px 11px; border:1px solid #d8d4c9; border-radius:10px; }
  .acctbody .row { display:flex; gap:8px; flex-wrap:wrap; align-items:center; }
  .acctbody .msg { font-size:13px; color:#5d655f; margin:0; } .acctbody .msg.bad { color:#b3261e; } .acctbody .msg.good { color:#2f6b3a; }
  .acctbody .linkbtn { background:none; border:0; padding:0; color:#2F4A3A; text-decoration:underline; cursor:pointer; font:inherit; font-size:13px; }
  .acctbody .stat { background:#F7F5F0; border-radius:10px; padding:9px 12px; font-size:13px; }
  .acctbody .consent { background:#F7F5F0; border-left:3px solid #E8A05A; border-radius:10px; padding:11px 13px; margin:0; font-size:14px; line-height:1.5; color:#24302a; }
  .acctbody .datause { font-size:13px; color:#5d655f; margin:0; line-height:1.45; } .acctbody .datause b { color:#2F4A3A; }
  details.lcard[hidden] { display:none; }
  .cloudnote { margin:10px 0 0; background:#EEF5FB; border-radius:12px; padding:10px 14px; font-size:13.5px; color:#1f3b52; display:flex; flex-direction:column; gap:8px; }
  .cloudnote p { margin:0; } .cloudnote .row { display:flex; gap:10px; align-items:center; flex-wrap:wrap; }
  .cloudnote.done { background:#E6F2E3; color:#2f6b3a; }
  .cloudstat { font-size:12.5px; color:#5d655f; } .cloudstat.wait { color:#97500f; } .cloudstat.err { color:#b3261e; }
  @media (max-width:760px) {
    .acctbtn { order:2; padding:6px 11px; font-size:13px; } .acctbtn .alab { display:none; }
    .tabs { order:3; margin-left:0; }
  }
</style>
__SUPABASE__
</head>
<body>
<header class="topbar">
  <div class="brand">__LOGO_FULL__<span class="tagline">Waterfowl forecast<br>Simcoe County</span></div>
  <nav class="tabs" role="tablist" aria-label="Sections" id="tabbar"></nav>
  <button type="button" class="acctbtn" id="acctbtn" hidden aria-haspopup="dialog"></button>
</header>
<div class="acctwrap" id="acctwrap" hidden><div class="acctbox" role="dialog" aria-modal="true" aria-labelledby="accttitle" id="acctbox"></div></div>
<main>
<div class="infoline"><span>Dates are Simcoe hunt days: one day before the US radars see the push.</span><span id="issued"></span></div>
<p class="fresh" id="fresh"></p>
<div class="tabpanel" data-tab="home" role="tabpanel" id="panel-home" aria-labelledby="tab-home">
  <section class="card shcard hcard welcome" id="welcome">
    <div class="shbar welbar"><span class="wlogo">__LOGO_WELCOME__</span><button type="button" class="wabout" id="wabout" aria-expanded="true" aria-controls="welcomebody">About</button></div>
    <div class="shbody" id="welcomebody">
      <div class="wwhy">
        <p class="wwhyh">Why Flock Finder?</p>
        <p>Every waterfowler knows the feeling: you hear about the big push a day too late, after the marsh was black with fresh birds and you were stuck at work. Migration isn't random. Ducks and geese ride the weather. A hard cold front up north, a freeze-up on the James Bay lowlands, a night of strong north-west tailwinds, and thousands of birds lift off at dusk and drop into Simcoe County by morning.</p>
        <p>Flock Finder was built to read those signals ahead of time. It learned from years of historical migration and weather data, then applies those patterns to the latest forecast, so you can see the big push days coming and plan your hunts around them.</p>
        <p>Between the big pushes there's also the trickle: a steady flow of birds moving through on quieter nights, with the species shifting as the season goes on. Teal and wood ducks go early, mallards and blacks come with the hard cold, and divers arrive late. Flock Finder helps you understand both, so you know when to burn a vacation day and when a regular morning is still worth the alarm clock.</p>
      </div>
      <p class="wblurb">Flock Finder forecasts when new ducks and geese are likely to push into Simcoe County. It uses 30 years of weather radar and weather patterns, applied to the latest forecast.</p>
      <div class="ttiles" id="ttiles"></div>
    </div>
  </section>
  <section class="card shcard hcard" id="headline" aria-live="polite"></section>
  <section class="card shcard hcard" id="nineday"></section>
  <section class="card shcard hcard" id="glance"></section>
  <section class="quickacts" aria-label="Quick actions">
    <button type="button" class="qact" id="qa_hunt"><span class="qico" id="qa_hunt_i"></span><span class="qtxt"><b>Log a hunt</b><small>Harvest, birds seen and conditions</small></span></button>
    <button type="button" class="qact scout" id="qa_scout"><span class="qico" id="qa_scout_i"></span><span class="qtxt"><b>Log a scout</b><small>Birds seen, no harvest</small></span></button>
  </section>
  <div class="homegrid">
    <section class="card shcard hcard" id="limitsbox"></section>
    <section class="card shcard hcard lasthunt" id="lasthunt"></section>
    <section class="card shcard hcard" id="seasonbox"></section>
    <section class="card shcard hcard" id="dexteaser"></section>
  </div>
  <section class="card shcard hcard learn" aria-labelledby="learnh">
    <div class="shbar"><span class="shico" aria-hidden="true"><svg width="18" height="18" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"><path d="M4 5.5A2.5 2.5 0 0 1 6.5 3H20v16H6.5A2.5 2.5 0 0 0 4 21.5z"/><path d="M4 21.5V5.5"/></svg></span><div class="shtxt"><h3 id="learnh">Learn</h3><span class="shsub">How the forecast works, in plain words</span></div></div>
    <div class="shbody learnbody">
    <details class="card lcard"><summary><span class="licon"><svg width="20" height="20" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true"><path d="M4 7l4 3 4-3M12 7l4 3 4-3M8 14l4 3 4-3"/></svg></span>What's a push?</summary><div class="lbody">
      <p>A push is a night when a big wave of migrating birds moves south across the region at once, seen on several
      weather radars together. It usually follows a strong cold front with a northwest wind, and pushes bring fresh birds into Simcoe County.</p></div></details>
    <details class="card lcard"><summary><span class="licon"><svg width="20" height="20" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" aria-hidden="true"><path d="M3 8c3-3 5 3 9 0s6 3 9 0M3 16c3-3 5 3 9 0s6 3 9 0"/></svg></span>Push vs steady flow</summary><div class="lbody">
      <p>A <b>push</b> is a big one-night wave of new birds, so hunt the next morning for fresh, unpressured birds.
      <b>Steady flow</b> means birds trickle through most nights, which is good for routine hunts without a big change in numbers.</p></div></details>
    <details class="card lcard"><summary><span class="licon"><svg width="20" height="20" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" aria-hidden="true"><circle cx="12" cy="12" r="2"/><path d="M12 12l6-6M5.6 18.4A9 9 0 1 1 18.4 18.4M8.5 15.5a5 5 0 1 1 7 0"/></svg></span>How it works</summary><div class="lbody"><ul>
      <li>30 years of US weather radar (1996–2025) show when big pushes happened.</li>
      <li>Weather up north (Sudbury, Moosonee, Geraldton) shows what came before them: falling pressure, then a cold drop
        with a northwest wind, plus how much cold and snow have built up.</li>
      <li>The model applies that pattern to the current forecast and gives each day a chance of a push.</li>
      <li>Dates are Simcoe hunt days, one day before the US radars see the push.</li>
      <li>Levels: <b>Low</b> means nothing unusual; <b>Watch</b> means the chance is clearly above normal for the date, so keep an
        eye on it; <b>Likely</b> means a push is more likely than not to be close (30% or more; October only).</li>
      <li>The <b>cold front flag</b> is a separate rule: a 5 °C drop at Sudbury with a northwest wind. It isn't part of the push model.</li>
    </ul></div></details>
    <details class="card lcard"><summary><span class="licon"><svg width="20" height="20" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" aria-hidden="true"><circle cx="12" cy="12" r="9"/><path d="M12 11v6M12 7.5v.5"/></svg></span>Limits</summary><div class="lbody"><ul>
      <li>December is hard to forecast: the radar sees little late movement, so there are few December pushes to learn from.</li>
      <li>The forecast has only been tested 2–4 days out; days further ahead are a rough guide.</li>
      <li>Your hunt logs will help improve it.</li>
    </ul></div></details>
    <details class="card lcard" id="learnconsent" hidden><summary><span class="licon"><svg width="20" height="20" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true"><path d="M12 3l7 3v5c0 4.5-3 8.2-7 10-4-1.8-7-5.5-7-10V6z"/><path d="M9 12l2 2 4-4"/></svg></span>How your data is used</summary><div class="lbody"><p id="learnconsenttext"></p></div></details>
  </div>
  </section>
</div>
<div class="tabpanel" data-tab="forecast" role="tabpanel" id="panel-forecast" aria-labelledby="tab-forecast">
  <section class="card hcard shcard fhead" id="fhead" aria-label="Pick a day">
    <div class="shbar"><span class="shico"><svg width="22" height="22" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true"><circle cx="12" cy="12" r="9"/><circle cx="12" cy="12" r="5"/><path d="M12 12l6-6"/><circle cx="12" cy="12" r="1" fill="currentColor"/></svg></span>
      <div class="shtxt"><h3>Forecast</h3><span class="shsub" id="fsub">Push outlook for Simcoe County</span></div>
      <label class="shpill fspot" for="spotpick">Spot <select id="spotpick"></select></label></div>
    <div class="shbody">
      <div class="fpickrow"><span class="kicker" id="pickhead">Pick a day</span><span class="small spotnote" id="spotnote"></span></div>
      <input type="range" class="slider" id="slider" min="0" max="0" value="0" aria-label="Forecast day">
      <div class="stripscroll" id="stripscroll">
        <div class="latebar" id="latebar"></div>
        <div class="latebar" id="farbar"></div>
        <div class="strip ftiles" id="strip"></div>
        <div class="flystrip" id="flystrip" aria-hidden="true"></div>
      </div>
      <details class="defs fold"><summary class="small">How to read the day tiles</summary><div class="small striplab" id="striplab">Each tile is one Simcoe hunt day: the big number in the ring is the hunt score (red 0–3, amber 4–6, green 7–10), with the radar push chance under it when it's 1% or more. The coloured band on top is the push level (grey Low, yellow Watch, red Likely); late-season days (under the Late season bar) use front strength instead (grey 0–3, amber 4–6, green 7–10). The arrow shows the morning wind at Barrie (or your spot), pointing where the wind blows to; the cloud means 1 mm or more of rain or snow from 6 am that day to 6 am the next, the crossed drop means dry. Gold tiles are 9/10 or better. Thin strip underneath: flying conditions (light = Poor, mid = Fair, dark = Good).</div></details>
    </div>
  </section>
  <section class="card hcard shcard fhero whycard" aria-live="polite">
    <div class="shbody">
      <div class="whytop"><div class="whydate" id="dayTitle">Forecast</div><div class="small scorefor" id="scorefor"></div></div>
      <div class="whylevel"><span class="hpill" id="huntpill">–</span><span class="pill" id="frontpill"></span><span class="pill" id="flypill"></span><span class="pill" id="level">–</span><span class="chance" id="chance">–</span></div>
      <p class="summary fheadline" id="summary"></p>
      <div id="herofront"></div>
      <p class="huntwhy" id="huntwhy"></p>
      <p class="expect" id="expect"></p>
      <div class="small shootline" id="shoot"></div>
      <div class="fmeta"><div class="small" id="mult"></div><div class="small setupline" id="setup"></div><p class="small basis" id="basis"></p></div>
    </div>
  </section>
  <section class="card hcard shcard fmapcard">
    <div class="shbar"><span class="shico"><svg width="22" height="22" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true"><path d="M9 4 3 6v14l6-2 6 2 6-2V4l-6 2-6-2z"/><path d="M9 4v14M15 6v14"/></svg></span><div class="shtxt"><h3>Push area</h3><span class="shsub">Shaded by the selected day's push level, with your saved spots</span></div></div>
    <div class="mapwrap" id="mapwrap">
      <svg id="fmap" role="img" aria-label="Map of the forecast area around Simcoe County and Georgian Bay, shaded by the forecast level"></svg>
      <div class="corner-tl"><div class="flybadge" id="flybadge"></div>
        <div class="areanote" id="areanote">Forecast applies to the shaded area.</div></div>
      <div class="corner-tr"><div class="duck" id="duck" role="img" style="display:none"></div>
        <div class="frontbadge" id="frontbadge" role="img" style="display:none"></div></div>
      <div class="pushlabel" id="pushlabel"></div>
      <div class="fmlegend" id="fmlegend"><span class="fl-h">Push</span><span><i style="background:var(--low)"></i>Low</span><span><i style="background:var(--watch)"></i>Watch</span><span><i style="background:var(--likely)"></i>Likely</span><span class="fl-sep"></span><span class="fl-h">Flying</span><span><i style="background:var(--poor)"></i>Poor</span><span><i style="background:var(--fair)"></i>Fair</span><span><i style="background:var(--good)"></i>Good</span></div>
    </div>
    <div class="shbody fmapfoot">
    <div class="mapctl">
      <button class="act ghost" type="button" id="viewbtn">Show whole region</button>
      <button class="act" type="button" id="checkzone">Check zone</button>
      <span class="sub" id="zonestatus"></span>
    </div>
    <div class="hlrow" id="zonepick" style="display:none;margin-top:8px"><label for="zonesel" class="rowlab">Pick your zone</label>
      <select id="zonesel"></select></div>
    <div class="hlrow" id="zonepick" style="display:none;margin-top:8px"><label for="zonesel" class="rowlab">Pick your zone</label>
      <select id="zonesel"></select></div>
    <p class="small muted fareanote">The shaded forecast area is land from the Lake Huron shore at the base of the Bruce Peninsula (81.4°W) east to Lindsay (78.7°W), and from Newmarket (44.05°N) north to just above Midland and Penetanguishene (44.85°N); the lakes are left out. Map and main roads: Natural Earth; works offline.</p>
    </div>
  </section>
  <section class="card hcard shcard fwhy">
    <div class="shbar"><span class="shico"><svg width="22" height="22" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true"><path d="M4 6h16M4 12h10M4 18h7"/><circle cx="18" cy="16" r="3"/></svg></span><div class="shtxt"><h3>Why</h3><span class="shsub">What's behind the selected day</span></div></div>
    <div class="shbody">
      <div class="fwhykey small"><span class="effchip pos">+0.2</span> raises the push odds <span class="effchip neg">−0.2</span> lowers them <span class="muted">(the model's pull, in log-odds)</span>
        <span class="dkey"><span class="ddot help"></span>helps <span class="ddot neutral"></span>neutral <span class="ddot hurt"></span>hurts <span class="muted">(rows outside the model)</span></span></div>
      <ul class="drivers" id="why"></ul>
      <p class="small whyfoot" id="whyfoot"></p>
      <details class="defs fold" id="hsdetails"><summary class="small">Hunt score breakdown</summary><div class="small" id="hsbreak"></div></details>
      <details class="defs fold"><summary class="small">Definitions</summary><div><div class="small" id="defs"></div><div class="small" id="regional"></div></div></details>
    </div>
  </section>
  <div class="fthree">
    <section class="card hcard shcard" id="fnorth" aria-label="Up north right now"></section>
    <section class="card hcard shcard" id="fhist" aria-label="Push history"></section>
    <section class="card hcard shcard" id="fseason" aria-label="This season"></section>
  </div>
</div>
<div class="tabpanel" data-tab="wind" role="tabpanel" id="panel-wind" aria-labelledby="tab-wind">
  <section class="card full" id="windcard">
    <div class="whead">
      <h2>Wind</h2><span class="wwhen" id="wtime">–</span>
      <div class="wdays" id="wdays" role="tablist" aria-label="Pick a day"></div>
      <p class="wsubt">Wind across the forecast area, hour by hour. Tap the map for the wind anywhere.</p>
      <details><summary>ⓘ How to read this</summary>
        <p>Streaks drift the way the air moves; their colour shows the speed (pale blue calm, orange strong). <b>750 m</b> is about where migrating
        birds fly (925 hPa); <b>Ground</b> is the wind at 10 m. Pick a day, then drag the slider or press play to run from 6 pm the evening before
        to 6 pm on the day (1 hour per second). The orange band on the slider is the hunt window, sunrise to 10 am. Your saved spots show as pins
        with an arrow pointing where the wind blows to; tap one for its wind and gusts. "Show speeds" labels the forecast grid points in km/h.</p>
      </details>
    </div>
    <div class="wbody">
      <div class="wverdict" id="wverdict" role="status" aria-live="polite"></div>
      <div class="wmapwrap" id="wmapwrap">
        <svg id="wmap" role="img" aria-label="Map of the forecast area with wind streaks. Tap anywhere for the wind there."></svg>
        <div class="wsky" id="wsky" aria-hidden="true"></div><div class="wsky" id="wdawn" aria-hidden="true"></div>
        <canvas id="wcanvas" aria-hidden="true"></canvas>
        <div class="wcompass" id="wcompass"></div>
        <div class="wlegend" id="wlegend"></div>
        <div class="wpop" id="wpop" hidden></div>
        <div class="wpop" id="wtappop" hidden></div>
      </div>
      <div class="wbar">
        <div class="wbar-row">
          <div class="wseg" role="group" aria-label="Height">
            <button type="button" id="wlev-a" class="on" aria-pressed="true">750 m</button><button type="button" id="wlev-g" aria-pressed="false">Ground</button>
          </div>
          <button type="button" class="wplay" id="wplay" aria-label="Play"></button>
          <label class="wspd"><input type="checkbox" id="wspeeds"> Show speeds</label>
        </div>
        <div class="wslider">
          <div class="wtrack" id="wtrack"><span class="whunt" id="whunt" title="Hunt window: sunrise to 10 am"></span></div>
          <input type="range" id="whour" min="0" max="1440" step="15" value="0" aria-label="Hour, from 6 pm the evening before to 6 pm on the day">
          <div class="wticks"><span>6 pm</span><span>midnight</span><span>6 am</span><span>noon</span><span>6 pm</span></div>
        </div>
      </div>
      <p class="wnote" id="wnote"></p>
      <div class="bwcard" id="bwcard">
        <div class="shbar"><span class="shico" aria-hidden="true"><svg width="18" height="18" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"><circle cx="12" cy="12" r="8.5"/><path d="M12 3.5v3M12 17.5v3M3.5 12h3M17.5 12h3"/><path d="M14.5 9.5l-5 5M9.5 9.5l1.6 4.9"/></svg></span>
          <div class="shtxt"><h3>Best wind by spot</h3><span class="shsub">From your hunt log: morning wind at each spot against birds per hunter. Tap a row to find the spot on the map.</span></div></div>
        <div class="bwlist" id="bwlist"></div>
      </div>
    </div>
  </section>
</div>
<div class="tabpanel" data-tab="log" role="tabpanel" id="panel-log" aria-labelledby="tab-log">
  <section class="card full lgcard" id="huntlog">
    <div class="lghead">
      <h2>Hunt log</h2>
      <p class="lgsubt">What you saw and took, next to what the forecast said. <span id="lgwhere">Saved in this browser.</span></p>
      <div class="lgstats" id="lgstats" aria-label="This season"></div>
    </div>
    <div class="lgbody">

    <div class="lgbar"><button class="act accent" type="button" id="newentry">+ New log entry</button><span class="warn" id="storewarn"></span><span class="cloudstat" id="cloudstat"></span></div>
    <div class="cloudnote" id="cloudnote" hidden></div>
    <div class="bkbar" id="bkbar" role="status" aria-live="polite"></div>
    <form id="logform" class="hl lgform" style="display:none">
      <div class="lgkind"><fieldset class="seg kindseg" id="kindseg"><legend>Entry type</legend>
        <input type="radio" name="kind" id="k_h" value="Hunt" checked><label for="k_h" title="A hunt: harvest, hunters and limits are recorded"><svg width="16" height="16" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true"><path d="M1.5 8.5H15l7.5 2.6-1 4-6-2.3H8.5L7.5 11h-6z"/><path d="M13.5 12.8c0 1.9 1.5 2.7 2.8 1.9"/></svg> Hunt</label>
        <input type="radio" name="kind" id="k_s" value="Scout"><label for="k_s" title="A scouting trip: what you saw, no harvest"><svg width="16" height="16" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true"><circle cx="6.5" cy="16" r="3.5"/><circle cx="17.5" cy="16" r="3.5"/><path d="M10 16h4M4 14l2.2-8.5h3.3L10 14M20 14l-2.2-8.5h-3.3L14 14"/></svg> Scout</label></fieldset>
        <span class="small sub" id="kind_hint">Scout: what you saw on a scouting trip. No harvest, hunters or limits.</span></div>
      <div class="lgsec"><h3 class="lgsech"><span class="lgico"><svg width="18" height="18" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true"><path d="M12 21s-7-6.3-7-11.5A7 7 0 0 1 19 9.5C19 14.7 12 21 12 21z"/><circle cx="12" cy="9.5" r="2.5"/></svg></span>Where &amp; when</h3>
        <fieldset class="seg locseg" id="locseg"><legend>Location</legend>
          <input type="radio" name="loc" id="l_spot" value="spot" checked><label for="l_spot" title="Record your saved spot"><svg width="16" height="16" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true"><path d="M12 21s-7-6.3-7-11.5A7 7 0 0 1 19 9.5C19 14.7 12 21 12 21z"/><circle cx="12" cy="9.5" r="2.5"/></svg> Exact spot</label>
          <input type="radio" name="loc" id="l_area" value="area"><label for="l_area" title="Record only a 10 km square, never a pin"><svg width="16" height="16" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-dasharray="3 2.5" aria-hidden="true"><rect x="3.5" y="3.5" width="17" height="17" rx="1.5"/></svg> General area (10 km square)</label></fieldset>
        <p class="small lgprivnote"><span class="infoi"><svg width="15" height="15" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" aria-hidden="true"><circle cx="12" cy="12" r="9.5"/><path d="M12 11v6"/><circle cx="12" cy="7.5" r="1" fill="currentColor"/></svg></span><span>Exact spot: lets Flock Finder analyse that spot for you, showing which wind directions and temperatures work best there over time. General area: keeps your spot private by only recording a 10 km square. It won't give you spot-by-spot analysis, but your sightings still help improve the overall forecast for everyone.</span></p>
        <div class="areawrap" id="f_areawrap" style="display:none">
          <svg id="areamap" role="application" aria-label="10 km grid over the forecast area: tap a square to choose your general area"></svg>
          <div class="small arealabel" id="f_arealabel">Tap a square to choose your general area.</div></div>
        <div class="lggrid2">
          <label class="lgfield" id="f_spotfield"><span class="lglab">Spot</span><select id="f_spot"></select></label>
          <label class="lgfield"><span class="lglab">Date</span><input type="date" id="f_date"></label>
          <label class="lgfield"><span class="lglab">Logged by</span><input type="text" id="f_by" maxlength="40" placeholder="Your name" autocomplete="name" title="Your name, so logs from friends can be told apart after Import CSV. Remembered for your next entry."></label>
          <div class="lgfield huntonly"><span class="lglab" id="hunters_l">Hunters in group</span>
            <div class="lgstep"><button class="act ghost step" type="button" id="hn_minus" aria-label="One fewer hunter">−</button>
            <input type="number" id="f_hunters" class="harv" min="1" max="20" step="1" value="1" inputmode="numeric" aria-labelledby="hunters_l">
            <button class="act ghost step" type="button" id="hn_plus" aria-label="One more hunter">+</button></div></div>
        </div>
        <fieldset class="seg" id="todseg"><legend>Time of day</legend>
          <input type="radio" name="tod" id="t_m" value="Morning" checked><label for="t_m" title="Weather from sunrise to 10 am"><svg width="14" height="14" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true"><path d="M2 18h20M5.5 18a6.5 6.5 0 0 1 13 0M12 2v5M9 4.5l3-2.5 3 2.5M4.2 11.2l1.4 1M19.8 11.2l-1.4 1"/></svg> Morning</label>
          <input type="radio" name="tod" id="t_d" value="Midday" class="scoutonly"><label for="t_d" class="scoutonly" title="Weather from 11 am to 2 pm">Midday</label>
          <input type="radio" name="tod" id="t_e" value="Evening"><label for="t_e" id="t_e_l" title="Weather from 3 pm to sunset"><svg width="14" height="14" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true"><path d="M2 18h20M5.5 18a6.5 6.5 0 0 1 13 0M12 2v5M9 4.5l3 2.5 3-2.5M4.2 11.2l1.4 1M19.8 11.2l-1.4 1"/></svg> Evening</label></fieldset>
        <span class="sub" id="f_spothint"></span></div>
      <div class="lgsec"><h3 class="lgsech"><span class="lgico"><svg width="18" height="18" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true"><path d="M7 17h10a4 4 0 0 0 0-8 5.5 5.5 0 0 0-10.6 1.5A3.3 3.3 0 0 0 7 17z"/></svg></span>Conditions <span class="lgauto">filled in automatically</span></h3>
        <div class="hlfc" id="f_fc" aria-live="polite"></div>
        <div class="hlfc" id="f_wx" aria-live="polite"></div></div>
      <div class="lgsec"><h3 class="lgsech"><span class="lgico"><svg width="18" height="18" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true"><path d="M2 12s3.6-6.5 10-6.5S22 12 22 12s-3.6 6.5-10 6.5S2 12 2 12z"/><circle cx="12" cy="12" r="3"/></svg></span>What you saw</h3>
      <fieldset class="seg"><legend>Ducks seen</legend>
        <input type="radio" name="ducks" id="d_n" value="None" checked><label for="d_n">None</label>
        <input type="radio" name="ducks" id="d_l" value="Low"><label for="d_l">Low</label>
        <input type="radio" name="ducks" id="d_m" value="Medium"><label for="d_m">Med</label>
        <input type="radio" name="ducks" id="d_h" value="High"><label for="d_h">High</label>
        <input type="radio" name="ducks" id="d_x" value="Extremely high"><label for="d_x">Extremely high</label>
        <input type="radio" name="ducks" id="d_o" value="Other"><label for="d_o">Other</label></fieldset>
      <div class="cntrow" id="ducks_countrow" hidden><label for="ducks_count">Ducks counted</label>
        <input type="number" class="cntother" id="ducks_count" min="0" step="1" inputmode="numeric" placeholder="How many?" aria-label="Ducks seen: how many?"></div>
      <p class="small seghint" id="ducks_hint"></p>
      <fieldset class="seg"><legend>Geese seen</legend>
        <input type="radio" name="geese" id="g_n" value="None" checked><label for="g_n">None</label>
        <input type="radio" name="geese" id="g_l" value="Low"><label for="g_l">Low</label>
        <input type="radio" name="geese" id="g_m" value="Medium"><label for="g_m">Med</label>
        <input type="radio" name="geese" id="g_h" value="High"><label for="g_h">High</label>
        <input type="radio" name="geese" id="g_x" value="Extremely high"><label for="g_x">Extremely high</label>
        <input type="radio" name="geese" id="g_o" value="Other"><label for="g_o">Other</label></fieldset>
      <div class="cntrow" id="geese_countrow" hidden><label for="geese_count">Geese counted</label>
        <input type="number" class="cntother" id="geese_count" min="0" step="1" inputmode="numeric" placeholder="How many?" aria-label="Geese seen: how many?"></div>
      <p class="small seghint" id="geese_hint"></p>
      <fieldset class="seg" id="birdtype"><legend>Birds were <span class="tip" aria-hidden="true">?</span></legend>
        <input type="radio" name="moving" id="m_g" value="Migrating"><label for="m_g">Migrating</label>
        <input type="radio" name="moving" id="m_l" value="Local"><label for="m_l">Local</label>
        <input type="radio" name="moving" id="m_b" value="Both"><label for="m_b" title="Both: local birds working the decoys and lots of migrants passing overhead.">Both</label>
        <input type="radio" name="moving" id="m_n" value="Not sure" checked><label for="m_n">Not sure</label></fieldset>
      <p class="small seghint" id="moving_hint">Both: local birds working the decoys and lots of migrants passing overhead.</p></div>
      <div class="lgsec"><h3 class="lgsech huntonly"><span class="lgico"><svg width="18" height="18" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true"><path d="M4 14c2 4 12 5 15 0l2-3h-4c-1-3-6-3-6 0-2 0-5 1-7 3z"/><circle cx="15.5" cy="9" r=".6" fill="currentColor"/></svg></span><span id="harv_l">Harvest</span> <span class="sptotal" id="sp_total">Total: 0</span></h3>
        <div id="sp_rows" class="sprows huntonly" aria-labelledby="harv_l"></div>
        <div class="spcaps huntonly" id="sp_caps" aria-live="polite"></div>
        <div class="huntonly"><button class="act ghost" type="button" id="sp_add">+ Add species</button></div>
        <div class="limrow huntonly"><label class="limchk"><input type="checkbox" id="f_limited"> <span>Limited out</span></label>
          <span class="small sub" id="f_limit_hint">Worked out from the species counts, hunters and the daily bag limit; tick it yourself if the check misses.</span></div>
        <label class="lgfield"><span class="lglab">Note (optional)</span>
          <input type="text" id="f_note" maxlength="140" placeholder="direction, decoys, anything else…"></label></div>
      <div class="hlbtns lgsave"><button class="act accent" type="submit" id="f_save">Save entry</button>
        <button class="act ghost" type="button" id="f_cancel">Cancel</button>
        <span class="warn" id="f_msg"></span></div>
    </form>

    <div class="lgsubcard shcard">
      <div class="shbar"><span class="shico" aria-hidden="true"><svg width="18" height="18" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"><rect x="3.5" y="5" width="17" height="15" rx="2"/><path d="M3.5 10h17M8 3v4M16 3v4"/></svg></span><div class="shtxt"><h3>Your hunts</h3><span class="shsub" id="hunts_sub">Your hunts this season</span></div>
        <div class="lgfilters"><label class="lgfilter shpill" id="filterbyw" hidden><span>By</span><select id="filterby" aria-label="Show entries logged by"></select></label>
        <label class="lgfilter shpill"><span>Type</span><select id="filterkind" aria-label="Show hunts, scouts or both"><option value="">All</option><option value="Hunt">Hunts</option><option value="Scout">Scouts</option></select></label>
        <label class="lgfilter shpill"><span>Show</span><select id="filterspot" aria-label="Show entries for"></select></label></div></div>
      <div class="shbody"><div id="logtable" class="lglist"></div></div>
    </div>

    <div class="lgsubcard shcard">
      <div class="shbar"><span class="shico" aria-hidden="true"><svg width="18" height="18" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"><path d="M4 20h16"/><rect x="5.5" y="11" width="3" height="7" rx="1"/><rect x="10.5" y="6" width="3" height="12" rx="1"/><rect x="15.5" y="13" width="3" height="5" rx="1"/></svg></span><div class="shtxt"><h3>Species by month</h3><span class="shsub">Harvest by species and month</span></div></div>
      <div class="shbody">
      <p class="small sub" style="margin:0 0 10px">Birds per species each month, with the average temperature and wind at the spot during those hunts (sunrise–10 am, or 2 pm–sunset for evening hunts). Old entries without species count as "Unspecified".</p>
      <div style="overflow-x:auto"><table id="spmonth"><tbody></tbody></table></div>
      <div id="sesssplit" class="sesstbl"></div>
    </div></div>

    <div class="lgsubcard shcard spcard">
      <div class="shbar"><span class="shico" aria-hidden="true"><svg width="18" height="18" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"><path d="M12 21s-7-6.3-7-11.5A7 7 0 0 1 19 9.5C19 14.7 12 21 12 21z"/><circle cx="12" cy="9.5" r="2.5"/></svg></span><div class="shtxt"><h3>Your spots</h3><span class="shsub">Tap the map to add a spot; drag a pin to move it</span></div></div>
      <div id="spotmap" role="application" aria-label="Map of your hunting spots"></div>
      <div class="spribbon">
        <div class="sub small" id="spothelp">Click the map to drop a pin for a new spot. Drag a pin to move it.</div>
        <div id="newspot" class="newspot" style="display:none">
          <label class="lgfield"><span class="lglab">Spot name</span>
            <input type="text" id="ns_name" maxlength="60" placeholder="e.g. Nottawasaga marsh"></label>
          <div class="sub small" id="ns_pos"></div>
          <div class="hlbtns"><button class="act accent" type="button" id="ns_save">Save spot</button>
            <button class="act ghost" type="button" id="ns_cancel">Cancel</button><span class="warn" id="ns_msg"></span></div>
        </div>
        <ul id="spotlist" class="spotlist spchips"></ul>
      </div>
    </div>

    <div class="lgfoot">
      <div class="lgfootbtns">
        <button class="act ghost" id="export" type="button">⤓ Export CSV</button>
        <button class="act ghost" id="importbtn" type="button">⤒ Import CSV</button>
        <input type="file" id="importfile" accept=".csv,text/csv,.json,application/json" style="display:none">
        <span class="sub small" id="importmsg"></span></div>
      <details class="lgnote"><summary>ⓘ Where your log is kept</summary>
      <div class="note">Spots and entries are saved in this browser on this computer only, so a browser reset or a different browser loses them.
      <b>Export CSV</b> saves one file, <code>hunt_log_&lt;date&gt;.csv</code>, holding both your spots and your entries, to your browser's
      download folder (normally <i>Downloads</i>); keep it somewhere safe, such as OneDrive. <b>Import CSV</b> reads such a file back
      (older hunt log exports work too) and adds any spots and entries not already here.
      "Level" is the latest forecast issued before the day (from the forecast archive, which starts Dec 14, 2026), or the value
      worked out after the fact if there was none; hover over it for both. Wind and temperature are Open-Meteo values at the
      spot for 6–10 am, fetched once and kept with the entry.</div></details>
    </div>
    </div>
  </section>
</div>
<div class="tabpanel" data-tab="hist" role="tabpanel" id="panel-hist" aria-labelledby="tab-hist" hidden>
  <section class="card hcard shcard" id="hhhead"></section>
  <div class="hhgrid2"><section class="card hcard shcard" id="hhchartcard"></section><section class="card hcard shcard" id="hhmxcard"></section></div>
  <section class="card hcard shcard" id="hhtablecard"></section>
</div>
<div class="tabpanel" data-tab="dex" role="tabpanel" id="panel-dex" aria-labelledby="tab-dex" hidden>
  <section class="card full" id="dexcard">
    <div class="dexhd"><h2>Featherdex</h2>
      <p class="dexsub">One card per species. Log a harvest in the Hunt log to unlock its card, then tap it for your stats and field marks.</p>
      <div id="dexprog"></div></div>
    <div class="dexbody"><div id="dexgrid"></div>
      <p class="small sub dexfoot">Unlocks come from your Hunt log, so they come back with Import CSV. Old "Diver (any)" entries don't unlock a card.
        The birds are simple cartoons drawn for this app, not field-guide art.</p></div>
  </section>
</div>
<div id="dexdetail" hidden></div>
<div class="tabpanel" data-tab="id" role="tabpanel" id="panel-id" aria-labelledby="tab-id" hidden>
  <section class="card full" id="idcardwrap">
    <div class="dexhd"><h2>Bird ID</h2>
      <p class="dexsub">The same 30 species. Search, or tap the clues you saw to narrow the list. A rule of thumb, not a field guide.</p>
      <input type="search" id="idq" class="idsearch" placeholder="Search: name, nickname, field mark or habit (e.g. greenhead, bluebill, crest)" aria-label="Search species" autocomplete="off"></div>
    <div class="dexbody">
      <details class="idfilters" open><summary>Filter by clue</summary><div id="idchips"></div></details>
      <div class="idbar"><span id="idcount"></span><button type="button" class="act ghost" id="idclear" hidden>Clear filters</button></div>
      <p class="small sub" id="idlimnote"></p>
      <div id="idlist"></div>
      <p class="small sub dexfoot">Bird drawings are simple cartoons drawn for this app; the flight sketch shows the bird from above, flying left. Habits are general notes, not survey data. Always check the official regulations before hunting.</p>
    </div>
  </section>
</div>
</main>
<footer class="credits">Bird data: Dark Ecology dataset (CC BY 4.0). Weather: ERA5 and forecasts via Open-Meteo; NOAA NARR; NOAA GLERL ice.
  Map and roads: Natural Earth (public domain). Hunting zones from Ontario Wildlife Management Units (Ontario GeoHub, Open Government
  Licence – Ontario) and the federal Ontario migratory bird regulations summary. Spots map imagery: Esri.</footer>

<script>
const DATA = __DATA__;
const COLORS = { Low: "#8a8f98", Watch: "#f2c230", Likely: "#d93025",
                 Poor: "#c6dbef", Fair: "#6baed6", Good: "#08519c" };
const HINT_TEXT = "Waterfowl hint: the radar may show fast-flying birds like ducks and geese tonight, " +
  "not just songbirds. Experimental, not yet reliable.";
// Small flying-duck silhouette, inline SVG (no outside files)
const DUCK_SVG = (size) => `<svg width="${size}" height="${Math.round(size * 0.62)}" viewBox="0 0 32 20" ` +
  `fill="currentColor" aria-hidden="true" focusable="false">` +
  `<ellipse cx="15" cy="12.2" rx="9" ry="3.2"/>` +                       // body
  `<path d="M21.5 11.2 L24.6 8.4 L26.6 10.6 L23.2 13.2 Z"/>` +           // neck
  `<circle cx="26.2" cy="8.8" r="2.3"/>` +                               // head
  `<path d="M28.1 8.3 L31.6 9.2 L28.2 10.3 Z"/>` +                       // bill
  `<path d="M10.5 11 L16.5 1.6 L19.2 2.6 L16.4 11.4 Z"/>` +              // raised wing
  `<path d="M6.4 11 L1.4 9.4 L6.2 13.8 Z"/></svg>`;                     // tail
const FRONT_TEXT = "Strong cold front up north. Birds often move behind fronts like this, especially late in the " +
  "season. Not part of the push model; log what you see.";
// Snowflake with an arrow pointing down-right (cold air pushing south-east), inline SVG
const FRONT_SVG = (size) => `<svg width="${size}" height="${size}" viewBox="0 0 24 24" fill="none" ` +
  `stroke="currentColor" stroke-width="1.8" stroke-linecap="round" aria-hidden="true" focusable="false">` +
  `<g><path d="M9 2v14M3 9h12M4.6 4.6l8.8 8.8M13.4 4.6l-8.8 8.8"/>` +
  `<path d="M7 3.2L9 5l2-1.8M7 14.8L9 13l2 1.8M3.2 7L5 9l-1.8 2M14.8 7L13 9l1.8 2"/></g>` +
  `<path d="M14 14l7.5 7.5M21.5 16.5v5h-5" stroke-width="2.2"/></svg>`;
// Map and day buttons: push chance only. Flying conditions: corner badge and thin strip.
const compass = (deg) => ["N", "NE", "E", "SE", "S", "SW", "W", "NW"][Math.round(((deg % 360) + 360) % 360 / 45) % 8];
const FLY_DESC = { Good: "tailwind of 11 km/h or more, dry", Fair: "light or cross winds, or a little rain or snow",
                   Poor: "headwind of 11 km/h or more, or 2 mm or more of rain or snow" };
// "Mon night → Tue morning" for a hunt day
// Flying is always worded as its two windows; colours use the worse one
const flyBoth = (x) => `night before ${(x.fly_night || {}).flying || "–"}, morning ${(x.fly_day || {}).flying || "–"}`;
const flyNight = (s) => `${wkd(addDays(s, -1))} night → ${wkd(s)} morning`;
const STORE_KEY = "waterfowl_hunt_log_v1";

const $ = (id) => document.getElementById(id);
const pct = (v) => v == null ? "–" : (v < 0.01 ? "<1%" : Math.round(v * 100) + "%");
const addDays = (s, n) => { const d = new Date(s + "T12:00:00"); d.setDate(d.getDate() + n); return d.toISOString().slice(0, 10); };
const nice = (s, long) => new Date(s + "T12:00:00").toLocaleDateString(undefined,
  long ? { weekday: "long", month: "long", day: "numeric" } : { weekday: "short", month: "short", day: "numeric" });
const esc = (s) => String(s ?? "").replace(/[&<>"']/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" }[c]));

$("issued").textContent = `Issued ${nice(DATA.issued, true)}. Weather through ${nice(DATA.weather_to)} ` +
  `(observed to ${nice(DATA.era5_to)}, Open-Meteo after that).`;
const LV = DATA.levels;
const lvText = (name, lv) => `${name}: Likely at ${lv.likely == null ? "(never; this model's chances stay too low)" :
  Math.round(lv.likely * 100) + "% chance or more"}; Watch at ${lv.watch_multiple}× the normal chance for the date or more, ` +
  `and at least ${Math.round(lv.watch_min * 100)}%.`;
$("defs").textContent = `Flying conditions for a hunt day are rated twice, for the night before it (6 pm to 6 am) and the hunt morning (sunrise to 10 am), ` +
  `from the wind about 750 m up and rain or snow averaged over the shaded area (for the night before, only rain or snow from 12:01 am counts); the badge, strip and Home show the worse of the two: ` +
  `Good with a tailwind toward the south-southeast of 3 m/s or more and no rain or snow (under 0.2 mm); ` +
  `Poor with a headwind of 3 m/s or more or 2 mm or more of rain or snow; Fair otherwise. ` +
  `Push chance: the chance a regional push starts. ${lvText("October", LV.combined)} ${lvText("November-December", LV.nov_dec)} ` +
  `Hunt score (rule of thumb, not yet tested against hunts): up to 6 points from the push chance (Low 0–2 up to the Watch line, ` +
  `Watch 3–5 up to the Likely cut-off, or 3–6 up to three times the Watch line when there is no Likely, Likely 6); flying for each of the night before and the hunt day ` +
  `(Good +2, Fair +1, Poor −1, so −2 to +4); +1 for the cold front flag; +1 for a hunt-morning ground wind from W, NW or N at 10–30 km/h when Front strength is above 3; ` +
  `−1 for 2 mm or more of rain or snow at Barrie from 12:01 am to 10 am on the hunt day, and rain or snow before or after that never costs points; −1 for a strong hunt-morning ground wind (30 km/h or more) from S, SE or E, while light or calm wind costs nothing; rounded and kept within 0–10, and never more than Front strength + 2 (so a 10 needs Front 8+, and the full gold 10/10 needs Front 9+); if the hunt-morning wind about 750 m up (sunrise to 10 am) is over 50 km/h from S, SE, SW, E or W (head- or crosswind), the score is capped at 3/10 (gale: birds unlikely to fly well); N, NW and NE gales are tailwinds and aren't capped, nor is a W gale that gives birds at least an 11 km/h tailwind. Held-up birds: a day with Front 6+ but Poor flying (tagged held up) carries half its front points (front × 0.3) to the next day with Fair or Good flying, within 3 days. ` +
  `From ${DATA.late_label || "Dec 8"} on (late season), the hunt score uses weather only, with no calendar or push chance: front/10 × 6, plus the same flying, cold front and morning-wind points; and Front strength becomes the headline number, coloured grey 0–3, amber 4–6, green 7–10, with the radar push chance shown smaller. ` +
  `Front strength: how much the weather looks like past push setups, ignoring the calendar — a weather-only model (pressure fall, ` +
  `cold drop, NW wind, days since the last front, cold front flag) fitted on all Oct–Dec radar pushes 1996–2025; 6/10 means more push-like than about 60% of fall days. ` +
  `Red 0–3, amber 4–6, green 7–10. ` +
  `Simcoe's chance for a hunt day is the regional chance for the following date, ` +
  `because the radars south of Simcoe see the birds a day after they pass.`;

// ---------- map ----------
// ---------- forecast map: offline SVG from Natural Earth (no tiles) ----------
const SVGNS = "http://www.w3.org/2000/svg";
const LAND = "#9CCB8A", WATER = "#A9D4F0";
const KX = Math.cos(45 * Math.PI / 180);                 // simple equirectangular, scaled at 45 N
const proj = (lon, lat) => [(lon + 86) * KX, 48 - lat];
const VIEWS = { simcoe: { lon: [-81.75, -78.35], lat: [43.75, 45.4] }, region: { lon: [-86, -76], lat: [42, 48] } };
let mapView = "simcoe", pushPath = null, gpsDot = null;
function ringsPath(geom) {
  const polys = geom.type === "Polygon" ? [geom.coordinates] : geom.type === "MultiPolygon" ? geom.coordinates : [];
  let dstr = "";
  for (const poly of polys) for (const ring of poly) {
    dstr += ring.map((c, k) => { const [x, y] = proj(c[0], c[1]); return (k ? "L" : "M") + x.toFixed(4) + " " + y.toFixed(4); }).join("") + "Z";
  }
  return dstr;
}
function svgEl(tag, attrs, parent) {
  const el = document.createElementNS(SVGNS, tag);
  for (const [k, v] of Object.entries(attrs || {})) el.setAttribute(k, v);
  if (parent) parent.appendChild(el);
  return el;
}
function setView(name) {
  mapView = name;
  const v = VIEWS[name], [x0, y1] = proj(v.lon[0], v.lat[0]), [x1, y0] = proj(v.lon[1], v.lat[1]);
  const svg = $("fmap"); svg.setAttribute("viewBox", `${x0} ${y0} ${x1 - x0} ${y1 - y0}`);
  const fs = (x1 - x0) / 55;
  // label halo width is in map units, so it scales with the font (a px value would be huge here)
  svg.querySelectorAll(".tlabel").forEach((t) => {
    const f = t.classList.contains("t3") ? fs * 0.82 : fs * 0.95, cx = +t.dataset.cx, left = t.dataset.side === "l";
    t.setAttribute("font-size", f); t.setAttribute("stroke-width", f * 0.18);
    t.setAttribute("x", left ? cx - fs * 0.4 : cx + fs * 0.4); t.setAttribute("y", +t.dataset.cy - fs * 0.25);
  });
  svg.querySelectorAll(".rlabel").forEach((t) => { t.setAttribute("font-size", fs * 0.8); t.setAttribute("stroke-width", fs * 0.25); });
  svg.querySelectorAll(".town").forEach((c) => c.setAttribute("r", fs * (c.classList.contains("t3") ? 0.17 : 0.22)));
  declutter();
  if (gpsDot) gpsDot.setAttribute("r", fs * 0.35);
  if (DATA.days.length) renderPins();
  $("viewbtn").textContent = name === "simcoe" ? "Show whole region" : "Zoom to Simcoe";
}
// Hide labels that would overlap an already-placed label, the map badges, or fall off the map, at the current zoom.
// Labels are placed in priority order: tier 1 towns, tier 2 towns, highway numbers, then surrounding towns.
let declutterPending = false;
function declutter() {
  const svg = $("fmap"), box = svg.getBoundingClientRect();
  if (!box.width) { declutterPending = true; return; }           // map tab hidden: redo when it's shown
  declutterPending = false;
  const pad = 2, hit = (a, b) => a.left < b.right + pad && b.left < a.right + pad && a.top < b.bottom + pad && b.top < a.bottom + pad;
  const placed = [$("flybadge"), $("areanote"), $("pushlabel"), $("fmlegend"), document.querySelector("#mapwrap .corner-tr")]
    .filter((el) => el && el.offsetParent !== null && el.getBoundingClientRect().width).map((el) => el.getBoundingClientRect());
  const items = [...svg.querySelectorAll(".tlabel.t1"), ...svg.querySelectorAll(".tlabel.t2"),
                 ...svg.querySelectorAll(".rlabel"), ...svg.querySelectorAll(".tlabel.t3")];
  for (const t of items) {
    t.setAttribute("display", "inline");
    const r = t.getBoundingClientRect();
    const inside = r.left >= box.left && r.right <= box.right && r.top >= box.top && r.bottom <= box.bottom;
    const ok = inside && !placed.some((p) => hit(r, p));
    t.setAttribute("display", ok ? "inline" : "none");
    if (ok) placed.push(r);
    const dot = t.dataset.dot && svg.querySelector(`circle[data-dot="${t.dataset.dot}"]`);
    if (dot && !t.classList.contains("t1")) dot.setAttribute("display", ok ? "inline" : "none");
  }
}
function initMap() {
  const svg = $("fmap"), G = DATA.geo || {};
  svg.setAttribute("preserveAspectRatio", "xMidYMid meet");
  svgEl("rect", { x: -1, y: -1, width: 20, height: 20, fill: WATER }, svg);
  for (const f of (G.basemap ? G.basemap.features : [])) {
    svgEl("path", { d: ringsPath(f.geometry), fill: f.properties.kind === "land" ? LAND : WATER, "fill-rule": "evenodd", stroke: "none" }, svg);
  }
  const area = G.push_area && G.push_area.features[0];
  // main roads (Natural Earth): thin grey lines under the push area so its colour stays clear
  const rg = svgEl("g", { id: "roadsG", fill: "none", stroke: "#8A8A8A", "stroke-width": 1,
                          "vector-effect": "non-scaling-stroke", "stroke-linejoin": "round" }, svg);
  for (const f of (G.roads ? G.roads.features : [])) {
    const g = f.geometry, lines = g.type === "LineString" ? [g.coordinates] : g.type === "MultiLineString" ? g.coordinates : [];
    const d = lines.map((ln) => ln.map((c, k) => { const [x, y] = proj(c[0], c[1]); return (k ? "L" : "M") + x.toFixed(4) + " " + y.toFixed(4); }).join("")).join("");
    if (d) svgEl("path", { d, "vector-effect": "non-scaling-stroke" }, rg);
  }
  // forecast area (prep_forecast_area.py): one solid, semi-transparent fill with a thin outline, both in the level's colour
  if (area) pushPath = svgEl("path", { d: ringsPath(area.geometry), "fill-rule": "evenodd", "fill-opacity": 0.28,
                                       "stroke-width": 1, "stroke-opacity": 0.5, "vector-effect": "non-scaling-stroke",
                                       "stroke-linejoin": "round" }, svg);
  for (const r of ((G.roads && G.roads.labels) || [])) {           // a few highway numbers
    const [x, y] = proj(r.lon, r.lat);
    svgEl("text", { x, y, class: "rlabel", "text-anchor": "middle", "dominant-baseline": "middle" }, svg).textContent = r.route;
  }
  (G.towns || []).forEach(([name, lat, lon, side, tier], k) => {
    const [x, y] = proj(lon, lat);
    svgEl("circle", { cx: x, cy: y, r: 0.01, class: `town t${tier}`, "data-dot": k }, svg);
    svgEl("text", { x, y, class: `tlabel t${tier}`, "data-dot": k, "data-cx": x, "data-cy": y, "data-side": side,
                    "text-anchor": side === "l" ? "end" : "start" }, svg).textContent = name;
  });
  $("duck").innerHTML = DUCK_SVG(34); $("duck").title = HINT_TEXT; $("duck").setAttribute("aria-label", HINT_TEXT);
  $("frontbadge").innerHTML = FRONT_SVG(30); $("frontbadge").title = FRONT_TEXT; $("frontbadge").setAttribute("aria-label", FRONT_TEXT);
  setView("simcoe");
  $("viewbtn").addEventListener("click", () => setView(mapView === "simcoe" ? "region" : "simcoe"));
  window.addEventListener("resize", () => { clearTimeout(window.__dcT); window.__dcT = setTimeout(declutter, 150); });
  $("checkzone").addEventListener("click", checkZone);
  $("zonesel").innerHTML = `<option value="">Choose…</option>` + zoneList().map((z) =>
    `<option value="${esc(z.id)}">${esc(z.id)}: ${esc(z.name)} (WMUs ${esc(z.wmus)})</option>`).join("");
  $("zonesel").addEventListener("change", () => { if ($("zonesel").value) setZone($("zonesel").value, "picked"); });
  showZoneStatus();
}

// ---------- zones and bag limits ----------
const ZONE_KEY = "waterfowl_zone_v1";
const LIM = () => (DATA.geo && DATA.geo.limits) || null;
const zoneList = () => { const L0 = LIM(); return L0 ? Object.entries(L0.zones).map(([id, z]) => ({ id, ...z })) : []; };
function getZone() { try { return JSON.parse(localStorage.getItem(ZONE_KEY) || "null"); } catch (e) { return null; } }
function setZone(id, source, lat, lon) {
  const z = { id, source, at: new Date().toISOString(), lat: lat ?? null, lon: lon ?? null };
  try { localStorage.setItem(ZONE_KEY, JSON.stringify(z)); } catch (e) {}
  showZoneStatus(); renderLimits();
}
function showZoneStatus() {
  const z = getZone(), L0 = LIM();
  $("zonestatus").textContent = z && L0 && L0.zones[z.id] ? `Current zone: ${z.id}, ${L0.zones[z.id].name} (${z.source === "gps" ? "from GPS" : "picked"})` : "No zone set yet.";
  if (z) $("zonesel").value = z.id;
}
function inRing(x, y, ring) {
  let ins = false;
  for (let i = 0, j = ring.length - 1; i < ring.length; j = i++) {
    const [xi, yi] = ring[i], [xj, yj] = ring[j];
    if ((yi > y) !== (yj > y) && x < (xj - xi) * (y - yi) / (yj - yi) + xi) ins = !ins;
  }
  return ins;
}
function zoneAt(lon, lat) {
  for (const f of (DATA.geo && DATA.geo.zones ? DATA.geo.zones.features : [])) {
    const g = f.geometry, polys = g.type === "Polygon" ? [g.coordinates] : g.coordinates;
    for (const poly of polys) if (inRing(lon, lat, poly[0]) && !poly.slice(1).some((h) => inRing(lon, lat, h))) return f.properties.zone_id;
  }
  return null;
}
function checkZone() {
  const fail = (why) => { $("zonestatus").textContent = `Couldn't get your location (${why}). Pick your zone from the list.`; $("zonepick").style.display = ""; };
  if (!navigator.geolocation) return fail("this browser has no GPS access");
  $("zonestatus").textContent = "Finding your location…";
  navigator.geolocation.getCurrentPosition((pos) => {
    const lat = pos.coords.latitude, lon = pos.coords.longitude, id = zoneAt(lon, lat);
    const [x, y] = proj(lon, lat);
    if (gpsDot) gpsDot.remove();
    gpsDot = svgEl("circle", { cx: x, cy: y, r: 0.02, fill: "#1f6feb", stroke: "#fff", "stroke-width": 2, "vector-effect": "non-scaling-stroke" }, $("fmap"));
    setView(mapView);
    if (!id) return fail("you seem to be outside Ontario's hunting zones");
    setZone(id, "gps", lat, lon);
  }, (err) => fail(err.code === 1 ? "permission denied" : err.code === 3 ? "timed out" : "position unavailable"),
     { enableHighAccuracy: false, timeout: 15000, maximumAge: 600000 });
}
const fmtDay = (s) => new Date(s + "T12:00:00").toLocaleDateString(undefined, { month: "short", day: "numeric" });
const fmtYDay = (s) => new Date(s + "T12:00:00").toLocaleDateString(undefined, { month: "short", day: "numeric", year: "numeric" });
function limitsFor(zoneId, date) {
  const L0 = LIM(); if (!L0 || !L0.zones[zoneId]) return null;
  const z = L0.zones[zoneId], out = {};
  for (const [sp, label] of Object.entries(L0.species)) {
    const wins = (z.species[sp] || []).slice().sort((a, b) => a.start.localeCompare(b.start));
    const now = wins.find((w) => w.start <= date && date <= w.end);
    const next = wins.find((w) => w.start > date);
    out[sp] = { label, now, next, wins };
  }
  return { zone: z, species: out };
}
function limitsHtml(zoneId, date, compact) {
  const r = limitsFor(zoneId, date), L0 = LIM();
  if (!r) return "";
  const rows = Object.values(r.species).map((s) => {
    const today = s.now ? `${s.now.daily} a day; possession ${s.now.possession == null ? "no limit" : s.now.possession}` +
      (s.now.note ? `<div class="sub">${esc(s.now.note)}</div>` : "") + (s.now.flag ? `<div class="warn">Unclear: ${esc(s.now.flag)}</div>` : "")
      : `<span class="out">Out of season</span>${s.next ? ` <span class="sub">(opens ${esc(fmtYDay(s.next.start))})</span>` : ` <span class="sub">(no more openings this season)</span>`}`;
    const dates = s.wins.length ? s.wins.map((w) => `${fmtDay(w.start)} – ${fmtDay(w.end)}${w.note && /Early|Winter|Spring/.test(w.note) ? ` (${w.note.split(",")[0].split(";")[0]})` : ""}`).join("; ") : "no open season";
    return `<tr><th scope="row">${esc(s.label)}</th><td>${today}</td>${compact ? "" : `<td class="sub">${esc(dates)}</td>`}</tr>`;
  }).join("");
  return `<table><thead><tr><th>Species</th><th>Today (${esc(fmtDay(date))})</th>${compact ? "" : "<th>Season dates</th>"}</tr></thead><tbody>${rows}</tbody></table>`;
}
const SP_SHORT = { ducks: "Ducks", canada_geese: "Canada geese", snow_geese: "Snow geese" };
const ICON_SHIELD = '<svg width="22" height="22" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linejoin="round" aria-hidden="true"><path d="M12 3l7 3v5c0 4.5-3 8-7 10-4-2-7-5.5-7-10V6z"/><path d="M9 12l2 2 4-4" stroke-linecap="round"/></svg>';
function renderLimits() {
  const L0 = LIM(), z = getZone(), today = isoToday(), box = $("limitsbox");
  const head = (sub) => shHead(ICON_SHIELD, "Today's limits", sub || "Daily and possession limits for your zone");
  if (!L0) { box.innerHTML = head() + "<div class='shbody'><p class='sub'>Bag limits aren't loaded.</p></div>"; return; }
  const link = `<a href="${esc(L0.source_url)}" target="_blank" rel="noopener">Official regulations</a>`;
  const foot = `<p class="small limitsfoot">Season ${esc(L0.season)} · checked ${esc(L0.checked)} · ${link}. Check the official regulations before hunting.</p>`;
  if (!z || !L0.zones[z.id]) {
    box.innerHTML = head() + `<div class="shbody"><p>No zone set yet. Use <b>Check zone</b> on the <a href="#forecast" data-goto="forecast">Forecast</a> tab, or pick one:</p>` +
      `<select id="homezone" aria-label="Pick your zone" style="max-width:100%"><option value="">Choose a zone…</option>` +
      zoneList().map((x) => `<option value="${esc(x.id)}">${esc(x.id)}: ${esc(x.name)} (WMUs ${esc(x.wmus)})</option>`).join("") + `</select>` + foot + `</div>`;
    $("homezone").addEventListener("change", () => { if ($("homezone").value) setZone($("homezone").value, "picked"); });
    return;
  }
  const zz = L0.zones[z.id], r = limitsFor(z.id, today);
  const rows = Object.entries(r.species).map(([key, sp]) => {
    const dates = sp.wins.length ? sp.wins.map((w) => `${fmtDay(w.start)} – ${fmtDay(w.end)}`).join(", ") : "No open season";
    const val = sp.now
      ? `${esc(sp.now.daily)} a day<div class="small">possession ${sp.now.possession == null ? "no limit" : esc(sp.now.possession)}</div>`
      : `<span class="out">Out of season</span><div class="small">${sp.next ? "opens " + esc(fmtYDay(sp.next.start)) : "no more openings this season"}</div>`;
    const extra = (sp.now && sp.now.note ? `<div class="small">${esc(sp.now.note)}</div>` : "") +
                  (sp.now && sp.now.flag ? `<div class="small warn">Unclear: ${esc(sp.now.flag)}</div>` : "");
    return `<div class="lrow"><div><div class="sp" title="${esc(sp.label)}">${esc(SP_SHORT[key] || sp.label)}</div><div class="small">Season: ${esc(dates)}</div>${extra}</div>` +
           `<div class="val">${val}</div></div>`;
  }).join("");
  box.innerHTML = head(`${esc(zz.name)} · WMUs ${esc(zz.wmus)} · <a href="#forecast" data-goto="forecast">change zone</a>`) +
    `<div class="shbody"><div class="lrows">${rows}</div>` + foot + `</div>`;
}

// ---------- Home: last hunt ----------
const ICON_LOG = '<svg width="22" height="22" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true"><rect x="5" y="3" width="14" height="18" rx="2"/><path d="M9 8h6M9 12h6M9 16h3"/></svg>';
function renderLastHunt() {
  const box = $("lasthunt"); if (!box) return;
  const log = load().filter((x) => !isScout(x)).sort((a, b) => b.date.localeCompare(a.date));
  const r = log[0];
  let body;
  if (!r) body = `<p class="sub">No hunts logged yet. Log your first one to compare what you saw with the forecast.</p>`;
  else {
    const birds = esc(seenLine(r)) + (r.moving ? ` · ${esc(movingTxt(r.moving))}` : "");
    body = `<dl><dt>Spot</dt><dd>${esc(spotName(r))}</dd><dt>Date</dt><dd>${esc(nice(r.date, true))}</dd>` +
           `<dt>Birds</dt><dd>${birds}</dd><dt>Harvest</dt><dd>${r.harvested === "" || r.harvested == null ? "–" : esc(r.harvested + (speciesText(r) ? ` (${speciesText(r)})` : ""))}</dd>` +
           (r.note ? `<dt>Note</dt><dd style="font-weight:400">${esc(r.note)}</dd>` : "") + `</dl>`;
  }
  box.innerHTML = shHead(ICON_LOG, "Your last hunt", r ? `${log.length} hunt${log.length === 1 ? "" : "s"} logged` : "Nothing logged yet") + `<div class="shbody">` + body + `</div>`;
  renderSeasonBox(); renderDexTeaser(); if ($("nineday") && $("nineday").innerHTML) renderNineDay();
  if ($("fseason") && $("fseason").innerHTML) renderFSeason();
}

// ---------- Home ----------
const shHead = (icon, title, sub, extra) => `<div class="shbar"><span class="shico" aria-hidden="true">${icon}</span><div class="shtxt"><h3>${title}</h3>` +
  (sub ? `<span class="shsub">${sub}</span>` : "") + `</div>${extra || ""}</div>`;
const HI_STAR = '<svg width="18" height="18" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linejoin="round"><path d="M12 3l2.7 5.6 6.1.9-4.4 4.3 1 6.1L12 17l-5.4 2.9 1-6.1-4.4-4.3 6.1-.9z"/></svg>';
const HI_SUN = '<svg width="18" height="18" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round"><circle cx="12" cy="12" r="4"/><path d="M12 2v2M12 20v2M4.9 4.9l1.4 1.4M17.7 17.7l1.4 1.4M2 12h2M20 12h2M4.9 19.1l1.4-1.4M17.7 6.3l1.4-1.4"/></svg>';
const HI_CHART = '<svg width="18" height="18" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round"><path d="M4 20V10M10 20V4M16 20v-7M22 20H2"/></svg>';
const HI_BOOK = '<svg width="18" height="18" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"><rect x="4" y="3" width="16" height="18" rx="2"/><path d="M9 3v18M13 8h4M13 12h4"/></svg>';
const HI_BACK = '<svg width="18" height="18" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"><path d="M3 12a9 9 0 1 0 3-6.7L3 8"/><path d="M3 3v5h5M12 7v5l3 2"/></svg>';
const dayLong = (s) => new Date(s + "T12:00:00").toLocaleDateString(undefined, { weekday: "long", month: "short", day: "numeric" });
const degTxt = (v) => v == null ? "–" : `${v < 0 ? "−" : ""}${Math.abs(v)}°`;
// Past-4-days cell (as before, now in its own card)
function weekCell(d, past, logged) {
  const w = d.wx || {}, lab = new Date(d.date + "T12:00:00").toLocaleDateString(undefined, { weekday: "short" }), deg = degTxt;
  const wind = w.simcoe_wind_kmh == null ? "–" : `${compass(w.simcoe_wind_from)} ${w.simcoe_wind_kmh}`;
  const tip = (late(d) ? `${nice(d.date)}: Front ${d.setup}/10 (late season), radar push chance ${pct(d.chance)}${d.cold_front ? ", cold front flag" : ""}. `
    : `${nice(d.date)}: push ${d.level} (${pct(d.chance)})${d.cold_front ? ", cold front flag" : ""}. `) +
    `Simcoe (Barrie) high ${deg(w.simcoe_tmax)} low ${deg(w.simcoe_tmin)}, wind from ${wind} km/h (${DAY_WIND_LAB}); Sudbury high ${deg(w.sudbury_tmax)} low ${deg(w.sudbury_tmin)}` +
    (logged.has(d.date) ? ". Hunt logged" : "");
  return `<li class="${past ? "past" : ""} ${goldCls(d.hunt_score, d.setup)}" title="${esc((isGold10(d.hunt_score, d.setup) ? GOLD_TIP + " " : "") + tip + ". " + stripExtra(d))}"><span class="wd">${esc(lab)}</span>` + goldDuck(d.hunt_score, d.setup) +
    (late(d) ? `<span class="dot snum ${setupCls(d.setup)}">${d.setup}</span>` : `<span class="dot ${esc(d.level)}"></span>`) + (d.cold_front ? `<span class="fr">${FRONT_SVG(14)}</span>` : "") +
    `<span class="wx"><b>${deg(w.simcoe_tmax)}</b>/${deg(w.simcoe_tmin)}</span><span class="wx">${esc(wind)}</span>` +
    `<span class="wx sud">${deg(w.sudbury_tmax)}/${deg(w.sudbury_tmin)}</span>` + heldTag(d) +
    (logged.has(d.date) ? `<span class="hl" title="Hunt logged">${DUCK_SVG(14)}</span>` : "") + `</li>`;
}
function renderHeadline() {
  const days = DATA.days || [], wk = days.filter((d) => d.days_ahead >= 0 && d.days_ahead <= 6);
  const nextW = wk.find((d) => d.level === "Watch" || d.level === "Likely");
  const lateWk = wk.filter(late), Lt = late(wk[0]);
  const strong = lateWk.length ? lateWk.reduce((a, b) => (b.setup > a.setup ? b : a)) : null;
  const scored = wk.filter((d) => d.hunt_score != null);
  const best = scored.length ? scored.reduce((a, b) => (b.hunt_score > a.hunt_score ? b : a)) : null;
  const outlook = Lt && strong
    ? `<span class="lvl" style="background:${{ "S-grey": "var(--low)", "S-amber": "#d98c2b", "S-green": "#3f8f4f" }[setupCls(strong.setup)]}"></span>Strongest front: ${esc(dayLong(strong.date))}, Front ${strong.setup}/10`
    : nextW ? `<span class="lvl" style="background:${COLORS[nextW.level]}"></span>Push ${esc(nextW.level)}: ${esc(dayLong(nextW.date))}`
    : `<span class="lvl" style="background:var(--low)"></span>Next Watch: none in the next 7 days`;
  const fronts = wk.filter((d) => d.cold_front);
  const tiles = wk.map((d) => {
    const k = days.indexOf(d), dt = new Date(d.date + "T12:00:00"), hs = d.hunt_score, isBest = best && d === best;
    return `<button type="button" class="wday ${isBest ? "best" : ""} ${isFar(d) ? "far" : ""}" data-k="${k}" ` +
      `title="${esc(nice(d.date))}: hunt score ${hs ?? "–"}/10${isBest ? " (best day this week)" : ""}. Tap for the forecast.">` +
      (isBest ? `<span class="besttag">Best</span>` : "") +
      `<span class="wdw">${d.days_ahead === 0 ? "Today" : dt.toLocaleDateString("en-US", { weekday: "short" })}</span>` +
      `<span class="wdd">${dt.toLocaleDateString("en-US", { month: "short", day: "numeric" })}</span>` +
      `${hs != null ? `<span class="hscore ${scoreCls(hs)}">${hs}/10</span>` : `<span class="hscore">–</span>`}</button>`;
  }).join("");
  const el = $("headline"); el.classList.add("hero2");
  el.innerHTML = shHead(HI_STAR, "Best day this week", "Hunt score by day for Simcoe · tap a day for its forecast", `<div class="wdays" role="list">${tiles}</div>`) +
    `<div class="shbody"><p class="hanswer">${best ? `${esc(dayLong(best.date))}<span class="hscore ${scoreCls(best.hunt_score)}">Hunt ${best.hunt_score}/10</span>` : "No hunt scores this week yet"}</p>` +
    `<p class="houtlook">${outlook}${wk.some(late) ? lateTag() : ""}</p>` +
    `<div class="heroft"><button class="act accent" type="button" data-goto="forecast">See forecast</button>` +
    (fronts.length ? `<span class="frontline">${FRONT_SVG(18)} Cold front flag: ${fronts.map((d) => esc(nice(d.date))).join(", ")}</span>` : "") + `</div></div>`;
  el.querySelector(".wdays").addEventListener("click", (e) => {
    const b = e.target.closest("button[data-k]"); if (!b) return;
    showTab("forecast"); const t = document.querySelector(`#strip button[data-k="${b.dataset.k}"]`); if (t) t.click();
  });
  { const sb = el.querySelector(".wday.best"), ws = el.querySelector(".wdays"); if (sb && ws.scrollWidth > ws.clientWidth) ws.scrollLeft = Math.max(0, sb.offsetLeft - ws.clientWidth / 2); }
  renderFresh(); renderGlance(); renderNineDay();
}
// Forecast freshness, on every tab: orange once the forecast is more than 12 hours old. Rechecked every few minutes,
// because a tab left open doesn't load the new page by itself.
const FRESH_HOURS = 12;
function renderFresh() {
  const t = DATA.built_at ? new Date(DATA.built_at) : new Date(DATA.issued + "T12:00:00");
  const txt = t.toLocaleDateString("en-US", { weekday: "short", month: "short", day: "numeric" }) +
    (DATA.built_at ? ", " + t.toLocaleTimeString("en-US", { hour: "numeric", minute: "2-digit" }).replace("AM", "am").replace("PM", "pm") : "");
  const old = (Date.now() - t.getTime()) > FRESH_HOURS * 3600000, el = $("fresh"), web = /^https?:$/.test(location.protocol);
  el.className = "fresh" + (old ? " old" : "");
  el.innerHTML = `Forecast updated: ${esc(txt)}` + (old ? `. More than ${FRESH_HOURS} hours old. ` +
    (web ? `<button type="button" id="freshreload">Reload for the latest</button>` : "Get a fresh copy.") : "");
  el.title = old && !web ? "This copy doesn't update itself. Run Refresh Waterfowl Forecast, or get a fresh copy of the page." : "";
  if ($("freshreload")) $("freshreload").onclick = () => location.reload();
}
setInterval(renderFresh, 300000);
document.addEventListener("visibilitychange", () => { if (document.visibilityState === "visible") renderFresh(); });
// Today / Tomorrow at a glance, for Barrie or a saved spot (remembered; default: the spot of the last entry logged, else Barrie)
const GL_LOC_KEY = "waterfowl_glance_loc_v1", GL_CACHE_KEY = "waterfowl_glance_wx_v1";
let glDay = null, glWx = {}, glTried = {};
function glLoc() {
  const spots = loadSpots(); let id = null;
  try { id = localStorage.getItem(GL_LOC_KEY); } catch (e) {}
  if (id === "barrie") return { id: "barrie", name: "Barrie", lat: BARRIE_LL[0], lon: BARRIE_LL[1] };
  let s = id && spots.find((x) => x.id === id);
  if (!s) { const last = load().filter((r) => r.spot_id).sort((a, b) => (b.date || "").localeCompare(a.date || ""))[0]; s = last && spots.find((x) => x.id === last.spot_id); }
  return s ? { id: s.id, name: s.name, lat: +s.lat, lon: +s.lon } : { id: "barrie", name: "Barrie", lat: BARRIE_LL[0], lon: BARRIE_LL[1] };
}
const glKey = (L) => `${(+L.lat).toFixed(3)},${(+L.lon).toFixed(3)}`;
function glFetch(L) {
  const k = glKey(L); if (glTried[k]) return; glTried[k] = true;
  try { const c = JSON.parse(localStorage.getItem(GL_CACHE_KEY) || "{}")[k]; if (c && !glWx[k]) glWx[k] = { ...c, cached: true }; } catch (e) {}
  const url = `https://api.open-meteo.com/v1/forecast?latitude=${(+L.lat).toFixed(4)}&longitude=${(+L.lon).toFixed(4)}` +
    `&current=temperature_2m,wind_speed_10m,wind_direction_10m,wind_gusts_10m&hourly=temperature_2m,wind_speed_10m,wind_direction_10m,wind_gusts_10m` +
    `&wind_speed_unit=kmh&timezone=America%2FToronto&forecast_days=3`;
  fetch(url).then((r) => r.ok ? r.json() : Promise.reject()).then((j) => {
    if (!j || !j.hourly) throw 0;
    glWx[k] = { current: j.current, hourly: j.hourly, at: Date.now() };
    try { const all = JSON.parse(localStorage.getItem(GL_CACHE_KEY) || "{}"); all[k] = glWx[k]; localStorage.setItem(GL_CACHE_KEY, JSON.stringify(all)); } catch (e) {}
    renderGlance();
  }).catch(() => { if (glWx[k]) glWx[k].failed = true; else glWx[k] = { failed: true }; renderGlance(); });
}
const localHour = (ms) => { const p = new Date(ms).toLocaleTimeString("en-GB", { hour: "2-digit", minute: "2-digit", hour12: false, timeZone: "America/Toronto" }).split(":"); return +p[0] + +p[1] / 60; };
// Average the hourly forecast over a window (vector-averaged wind) and give the day's high and low
function glDaySummary(W, date, from, to) {
  if (!W || !W.hourly) return null;
  const H = W.hourly, idx = H.time.map((t, i) => [t, i]).filter(([t]) => t.slice(0, 10) === date);
  if (!idx.length) return null;
  const win = idx.filter(([t]) => { const h = +t.slice(11, 13); return h >= Math.round(from) && h <= to; }).map(([, i]) => i);
  const temps = idx.map(([, i]) => H.temperature_2m[i]).filter((v) => v != null);
  let u = 0, v = 0, sp = 0, gu = 0, n = 0, tt = 0;
  win.forEach((i) => { const d = H.wind_direction_10m[i] * Math.PI / 180, w = H.wind_speed_10m[i]; if (w == null) return;
    u += Math.sin(d) * w; v += Math.cos(d) * w; sp += w; gu = Math.max(gu, H.wind_gusts_10m[i] || 0); tt += H.temperature_2m[i]; n++; });
  return { from: n ? (Math.atan2(u, v) * 180 / Math.PI + 360) % 360 : null, kmh: n ? Math.round(sp / n) : null, gust: n ? Math.round(gu) : null,
           temp: n ? Math.round(tt / n) : null, hi: temps.length ? Math.round(Math.max(...temps)) : null, lo: temps.length ? Math.round(Math.min(...temps)) : null };
}
const compSvg = (from) => `<svg class="gcomp" width="30" height="30" viewBox="-15 -15 30 30" aria-hidden="true"><circle r="13.5" fill="#fff" stroke="rgba(47,74,58,.25)"/>` +
  `<text y="-7.5" text-anchor="middle" font-size="6" font-weight="700" fill="#c0392b">N</text>` +
  (from == null ? "" : `<g transform="rotate(${(+from + 180) % 360})"><path d="M0 -9 L3.6 -2 L1.2 -2 L1.2 9 L-1.2 9 L-1.2 -2 L-3.6 -2 Z" fill="#E8A05A" stroke="#a8641f" stroke-width=".6"/></g>`) + `</svg>`;
const hmLocal = (iso) => new Date(iso).toLocaleTimeString("en-US", { hour: "numeric", minute: "2-digit" }).replace("AM", "am").replace("PM", "pm");
function renderGlance(fade) {
  const el = $("glance"), days = DATA.days || [], L = glLoc(), k = glKey(L), W = glWx[k];
  const today = days.find((x) => x.days_ahead === 0), tom = days.find((x) => x.days_ahead === 1);
  if (glDay == null) glDay = new Date().getHours() >= 18 && tom ? "tomorrow" : "today";
  const d = glDay === "tomorrow" ? tom : today, date = d ? d.date : isoToday(), isT = glDay === "today";
  const sh = shootInfo(L.lat, L.lon, date), st = sunTimes(L.lat, L.lon, date), rise = st ? localHour(st.rise) : 7;
  const isBarrie = L.id === "barrie", wxd = (d && d.wx) || {}, sum = glDaySummary(W, date, rise, 10);
  const state = !W ? "checking…" : W.failed && !W.hourly ? "couldn't load (offline?)" : W.failed ? "saved copy (offline)" : "";
  let wind, temp;
  if (isT && W && W.current && !W.failed) {
    wind = { from: W.current.wind_direction_10m, val: `from ${compass(W.current.wind_direction_10m)}, ${Math.round(W.current.wind_speed_10m)} km/h`,
             sub: `${W.current.wind_gusts_10m != null ? `gusts ${Math.round(W.current.wind_gusts_10m)} km/h · ` : ""}now, ${hmLocal(W.current.time)}` };
    temp = { val: `${degTxt(Math.round(W.current.temperature_2m))}C`, sub: sum ? `High ${degTxt(sum.hi)} · low ${degTxt(sum.lo)}` : "now" };
  } else if (sum && sum.kmh != null) {
    wind = { from: sum.from, val: `from ${compass(sum.from)}, ${sum.kmh} km/h`, sub: `${sum.gust ? `gusts ${sum.gust} km/h · ` : ""}sunrise–10 am${state ? " · " + state : ""}` };
    temp = { val: `${degTxt(sum.temp)}C`, sub: `sunrise–10 am · high ${degTxt(sum.hi)}, low ${degTxt(sum.lo)}` };
  } else if (isBarrie && wxd.simcoe_wind_kmh != null) {     // offline: the forecast's own Barrie values
    wind = { from: wxd.simcoe_wind_from, val: `from ${compass(wxd.simcoe_wind_from)}, ${wxd.simcoe_wind_kmh} km/h`, sub: `${DAY_WIND_LAB}${state ? " · live " + state : ""}` };
    temp = { val: `${degTxt(wxd.simcoe_tmax)} / ${degTxt(wxd.simcoe_tmin)}`, sub: "high / low" };
  } else {
    wind = { from: null, val: "–", sub: state || "no forecast for this day" }; temp = { val: "–", sub: state || "" };
  }
  const tile = (lab, val, sub, tip) => `<div class="gtile"${tip ? ` title="${esc(tip)}"` : ""}><span class="glab">${lab}</span><span class="gval">${val}</span>${sub ? `<span class="gsub">${sub}</span>` : ""}</div>`;
  const spots = loadSpots();
  const locSel = `<label class="glloc shpill" title="Where the times, wind and temperature are for"><span aria-hidden="true">📍</span><select id="glloc" aria-label="At-a-glance location">` +
    `<option value="barrie"${isBarrie ? " selected" : ""}>Barrie</option>` + spots.map((x) => `<option value="${esc(x.id)}"${x.id === L.id ? " selected" : ""}>${esc(x.name)}</option>`).join("") + `</select></label>`;
  const tabs = `<div class="gltabs" role="tablist" aria-label="Day">` + [["today", "Today", today], ["tomorrow", "Tomorrow", tom]].map(([key, lab, dd]) =>
    `<button type="button" role="tab" class="gltab ${glDay === key ? "on" : ""}" data-gl="${key}" aria-selected="${glDay === key}"${dd ? "" : " disabled"}>${lab}</button>`).join("") + `</div>`;
  const hs = d && d.hunt_score != null ? Math.round(d.hunt_score) : null;
  const windLab = isT && W && W.current && !W.failed ? "Wind now" : "Morning wind";
  el.innerHTML = shHead(HI_SUN, `${tabs}`, `${esc(dayLong(date))} · ${esc(L.name)}`, locSel) +
    `<div class="shbody glbody${fade ? " glfade" : ""}"><div class="glhunt">${hs != null ? `<span class="hscore ${scoreCls(hs)}" title="Simcoe-wide Hunt score for ${esc(nice(date))}">Hunt ${hs}/10</span>` : ""}` +
      `<span class="small">${isT ? "Today" : "Tomorrow"} for ${esc(L.name)}${hs != null ? " · Hunt score is Simcoe-wide" : ""}</span></div><div class="glance">` +
    tile("Legal shooting", sh ? `${sh.start} – ${sh.end}` : "–", "½ hour before sunrise to ½ hour after sunset", SHOOT_TIP()) +
    tile("Sun", sh ? `↑ ${sh.sunrise}` : "–", sh ? `sunset ${sh.sunset}` : "") +
    tile(windLab, `${compSvg(wind.from)}<span>${esc(wind.val)}</span>`, esc(wind.sub), "Arrow shows where the wind is blowing to.") +
    tile(isT && W && W.current && !W.failed ? "Temperature now" : "Temperature", esc(temp.val), esc(temp.sub)) + `</div>` +
    (d ? `<p class="gtoday">${isT ? "Today" : "Tomorrow"}: ${d.flying ? `flying: ${esc(flyBoth(d))} · ` : ""}${late(d) ? `Front ${d.setup}/10` : `push ${esc(d.level)}`}. ${expectHtml(d)}</p>` : "") + `</div>`;
  el.querySelectorAll(".gltab").forEach((b) => b.addEventListener("click", () => { if (glDay !== b.dataset.gl) { glDay = b.dataset.gl; renderGlance(true); } }));
  $("glloc").addEventListener("change", (e) => { try { localStorage.setItem(GL_LOC_KEY, e.target.value); } catch (er) {} renderGlance(true); });
  glFetch(L);
}
function initGlanceSwipe() {
  const el = $("glance"); let x0 = null, y0 = 0;
  el.addEventListener("touchstart", (e) => { if (e.target.closest("select")) return; x0 = e.touches[0].clientX; y0 = e.touches[0].clientY; }, { passive: true });
  el.addEventListener("touchend", (e) => {
    if (x0 == null) return; const dx = e.changedTouches[0].clientX - x0, dy = e.changedTouches[0].clientY - y0; x0 = null;
    if (Math.abs(dx) < 50 || Math.abs(dx) < Math.abs(dy) * 1.5) return;
    const want = dx < 0 ? "tomorrow" : "today"; if (want !== glDay && !document.querySelector(`.gltab[data-gl="${want}"]`).disabled) { glDay = want; renderGlance(true); }
  }, { passive: true });
}
function quickLog(kind) {
  showTab("log"); resetForm(); openForm(); setRadio("kind", kind); applyKind();
  setTimeout(() => { $("logform").scrollIntoView({ behavior: "smooth", block: "start" }); $("f_spot").focus({ preventScroll: true }); }, 50);
}
function renderSeasonBox() {
  const box = $("seasonbox"); if (!box) return;
  const now = new Date(DATA.issued + "T12:00:00"), y = now.getMonth() >= 8 ? now.getFullYear() : now.getFullYear() - 1;
  const all = load().filter((r) => r.date >= `${y}-09-01` && r.date <= `${y + 1}-08-31`), hunts = all.filter((r) => !isScout(r)), scouts = all.length - hunts.length;
  const spot = new Map(); let birds = 0, lim = 0;
  hunts.forEach((r) => {
    const n = parseSpecies(r).reduce((a, [, c]) => a + c, 0); birds += n; if (limitCheck(r).on) lim++;
    const nm = spotName(r), o = spot.get(nm) || { n: 0, h: 0 }; o.n += n; o.h++; spot.set(nm, o);
  });
  const best = [...spot.entries()].filter(([k]) => k !== "(no spot)").sort((a, b) => b[1].n - a[1].n || b[1].h - a[1].h)[0];
  const st = (v, l, cls, tip) => `<div class="sst ${cls || ""}"${tip ? ` title="${esc(tip)}"` : ""}><b>${esc(String(v))}</b><span>${l}</span></div>`;
  box.innerHTML = shHead(HI_CHART, "Your season", `Fall ${y}`) + `<div class="shbody"><div class="seasonstats">` +
    st(hunts.length, `hunt${hunts.length === 1 ? "" : "s"} logged`) + st(scouts, `scout${scouts === 1 ? "" : "s"} logged`) +
    st(birds, "birds harvested") + st(lim, `limit${lim === 1 ? "" : "s"} (gold hunts)`, lim ? "gold" : "", "Hunts where the group limited out") +
    st(best ? best[0] : "–", best ? `top spot · ${best[1].n} birds over ${best[1].h} hunt${best[1].h === 1 ? "" : "s"}` : "top spot (log hunts at a saved spot)", "wide") + `</div></div>`;
}
function renderDexTeaser() {
  const box = $("dexteaser"); if (!box) return;
  const st = dexStats(), got = Object.keys(st), tot = SPECIES_ORDER.length;
  const last = got.slice().sort((a, b) => (st[a].first.date || "").localeCompare(st[b].first.date || ""))[got.length - 1];
  box.innerHTML = shHead(HI_BOOK, "Featherdex", "Every species you harvest fills a card") +
    `<div class="shbody"><button type="button" class="dexteaser" id="dtgo"><span class="dtart">${last ? dexArt(last, false) : dexArt("Mallard", true)}</span>` +
    `<span class="dtinfo"><span class="dtnum">Featherdex ${got.length} / ${tot}</span><span class="dtbar"><i style="width:${(100 * got.length / tot).toFixed(1)}%"></i></span>` +
    `<span class="small">${last ? `Latest unlock: <b>${esc(last)}</b>, ${esc(nice(st[last].first.date))}` : "No species unlocked yet. Harvest one to fill your first card."}</span>` +
    `<span class="dtgo">Open Featherdex →</span></span></button></div>`;
  $("dtgo").addEventListener("click", () => showTab("dex"));
}
function renderPast4() {
  const logged = new Set(load().map((r) => r.date)), rec = DATA.recent || [];
  $("past4").className = "card shcard hcard past4";
  $("past4").innerHTML = shHead(HI_BACK, "Past 4 days", "Push level, Simcoe and Sudbury weather, and hunts you logged") +
    `<div class="shbody"><div class="weekwrap"><span class="weeklab" aria-hidden="true"><span></span><span></span><span>Simcoe hi/lo</span><span>wind from, km/h</span><span>Sudbury hi/lo</span></span>` +
    `<ul class="week" aria-label="Past 4 days">${rec.length ? rec.map((d) => weekCell(d, false, logged)).join("") : "<li>No past days in this copy.</li>"}</ul></div>` +
    `<div class="heroft" style="margin-top:8px"><span class="keyline"><span class="sw" style="background:var(--low)"></span>Low <span class="sw" style="background:var(--watch)"></span>Watch ` +
    `<span class="sw" style="background:var(--likely)"></span>Likely</span>` +
    (rec.some(late) ? `<span class="keyline">Late-season numbers = Front: <span class="sw" style="background:var(--low)"></span>0–3 ` +
      `<span class="sw" style="background:#d98c2b"></span>4–6 <span class="sw" style="background:#3f8f4f"></span>7–10</span>` : "") + `</div></div>`;
}
const HI_WIND = '<svg width="18" height="18" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round"><path d="M3 8h11a3 3 0 1 0-3-3M3 12h16a3 3 0 1 1-3 3M3 16h8"/></svg>';
const HI_LOOK = '<svg width="18" height="18" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round"><circle cx="10.5" cy="10.5" r="6.5"/><path d="M15.5 15.5L21 21"/></svg>';
const HI_CAL = '<svg width="18" height="18" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"><rect x="3.5" y="5" width="17" height="15" rx="2"/><path d="M3.5 10h17M8 3v4M16 3v4"/></svg>';
const HI_HOME = '<svg width="18" height="18" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"><path d="M3 11l9-7 9 7"/><path d="M5 10v10h14V10"/><path d="M10 20v-5h4v5"/></svg>';
const HOME_TILE = "Your morning glance. Best day this week, a 9-day strip (past 4 days, today, next 4), today's shooting hours and wind, today's bag limits, quick buttons to log a hunt or scout, your last hunt, season stats, Featherdex progress, and a Learn section on pushes and how the forecast works.";
const TAB_TILES = [["forecast", "Forecast", "Push outlook and Hunt scores by day", HI_CHART], ["wind", "Wind", "Live wind map, timing and your spots", HI_WIND],
  ["log", "Hunt log", "Log hunts and scouts, spots and season stats", ICON_LOG], ["hist", "Hunt history", "What was forecast vs what you logged", HI_BACK], ["dex", "Featherdex", "Your harvested-bird collection", HI_BOOK],
  ["id", "ID", "Identify birds, nicknames and limits", HI_LOOK]];
const WELCOME_KEY = "waterfowl_welcome_seen_v1";
function initWelcome() {
  $("ttiles").innerHTML = `<button type="button" class="ttile thome" id="thome" aria-expanded="false" title="Tap to show all"><span class="tti" aria-hidden="true">${HI_HOME}</span><b>Home</b><span class="ttl">${HOME_TILE}</span></button>` + TAB_TILES.map(([k, t, l, ic]) => `<button type="button" class="ttile" data-goto="${k}"><span class="tti" aria-hidden="true">${ic}</span><b>${t}</b><span class="ttl">${l}</span></button>`).join("");
  let seen = false; try { seen = !!localStorage.getItem(WELCOME_KEY); localStorage.setItem(WELCOME_KEY, "1"); } catch (e) {}
  const set = (open) => { $("welcomebody").hidden = !open; $("wabout").setAttribute("aria-expanded", open); $("wabout").textContent = open ? "Hide" : "About"; };
  set(!seen);       // first visit: open; after that just the logo row
  $("wabout").addEventListener("click", () => set($("welcomebody").hidden));
  // you're already on Home, so its tile just opens its full text (phones clamp it to two lines)
  $("thome").addEventListener("click", () => { const t = $("thome"), o = !t.classList.contains("open"); t.classList.toggle("open", o); t.setAttribute("aria-expanded", o); });
}
// 9-day strip: past 4 days, today, next 4 days
const tinyArrow = (from) => from == null ? "" : `<svg width="14" height="14" viewBox="-7 -7 14 14" aria-hidden="true"><g transform="rotate(${(+from + 180) % 360})"><path d="M0 -6 L3 -1 L1 -1 L1 6 L-1 6 L-1 -1 L-3 -1 Z" fill="#2F4A3A"/></g></svg>`;
function renderNineDay() {
  const days = DATA.days || [], rec = (DATA.recent || []).slice(-4), fut = days.filter((d) => d.days_ahead >= 0 && d.days_ahead <= 4);
  const byDate = new Map(); load().forEach((r) => { if (!r.date) return; const o = byDate.get(r.date) || { hunt: 0, scout: 0, gold: false }; if (isScout(r)) o.scout++; else { o.hunt++; if (limitCheck(r).on) o.gold = true; } byDate.set(r.date, o); });
  const logIcon = (date) => { const o = byDate.get(date); if (!o) return "";
    return o.hunt ? `<span class="nlog ${o.gold ? "gold" : ""}" title="${o.gold ? "Limit hunt logged" : "Hunt logged"}">${GUN}</span>` : `<span class="nlog scout" title="Scout logged">${BINOC}</span>`; };
  const tile = (d, kind) => {
    const dt = new Date(d.date + "T12:00:00"), hs = d.hunt_score == null ? null : Math.round(d.hunt_score), k = days.indexOf(d), w = d.wx || {};
    const badge = hs != null ? `<span class="hscore ${scoreCls(hs)}">${hs}/10</span>` : `<span class="hscore">–</span>`;
    const tip = `${nice(d.date)}: Hunt score ${hs ?? "–"}/10` + (kind === "past" ? " (as forecast that day)" : "") +
      (w.simcoe_wind_kmh != null ? `, wind from ${compass(w.simcoe_wind_from)} ${w.simcoe_wind_kmh} km/h (${DAY_WIND_LAB})` : "") + (kind !== "past" ? ". Tap for the forecast." : "");
    const inner = (kind === "today" ? `<span class="ntag">Today</span>` : "") +
      `<span class="ndw">${kind === "today" ? "Today" : dt.toLocaleDateString("en-US", { weekday: "short" })}</span>` +
      `<span class="ndd">${dt.toLocaleDateString("en-US", { month: "short", day: "numeric" })}</span>` + badge +
      `<span class="ndx">${kind === "past" ? logIcon(d.date) : tinyArrow(w.simcoe_wind_from) + (w.simcoe_wind_kmh != null ? `${w.simcoe_wind_kmh}` : "") + logIcon(d.date)}</span>`;
    return kind === "past" ? `<div class="nday past" title="${esc(tip)}">${inner}</div>`
      : `<button type="button" class="nday ${kind} ${isFar(d) ? "far" : ""}" data-k="${k}" title="${esc(tip)}">${inner}</button>`;
  };
  const el = $("nineday");
  el.innerHTML = shHead(HI_CAL, "Past 4 days, today and next 4", "Hunt scores by day · tap today or a future day for its forecast") +
    `<div class="shbody"><div class="nine">${rec.map((d) => tile(d, "past")).join("")}${fut.map((d) => tile(d, d.days_ahead === 0 ? "today" : "next")).join("")}</div>` +
    `<p class="ninekey"><span>${GUN} hunt logged</span><span class="nlogk" style="color:#b8860b">${GUN} limit hunt</span><span style="color:#2f5f7a">${BINOC} scout logged</span>` +
    `<span>${tinyArrow(315)} wind (km/h): ${DAY_WIND_LAB}; arrow shows where it blows to</span><span>Past days show the score as forecast that day.</span></p></div>`;
  el.querySelector(".nine").addEventListener("click", (e) => {
    const b = e.target.closest("button[data-k]"); if (!b) return;
    showTab("forecast"); const t = document.querySelector(`#strip button[data-k="${b.dataset.k}"]`); if (t) t.click();
  });
  const nine = el.querySelector(".nine"), td = nine.querySelector(".today");
  if (td && nine.scrollWidth > nine.clientWidth) nine.scrollLeft = Math.max(0, td.offsetLeft - nine.offsetLeft - nine.clientWidth / 2 + td.offsetWidth / 2);
}
function initHome() {
  initWelcome(); initGlanceSwipe();
  $("qa_hunt_i").innerHTML = GUN; $("qa_scout_i").innerHTML = BINOC;
  $("qa_hunt").addEventListener("click", () => quickLog("Hunt")); $("qa_scout").addEventListener("click", () => quickLog("Scout"));
}

// ---------- wind tab ----------
// Hourly wind from output/wind_grid.json (built in): bilinear between grid points, linear between hours.
// Streaks are drawn on a small canvas over a plain SVG base; the animation runs only while the tab is visible.
const WIND = DATA.wind;
// speed colours: pale blue when calm to orange when strong (drawn over a thin dark underlay so they read on land and water)
const WSPEED = [[10, "#d6ecfa"], [20, "#8cc4ea"], [30, "#f3e3a2"], [40, "#f2c47c"], [50, "#E8A05A"], [Infinity, "#c8611d"]];
const WSP_LAB = ["under 10", "10–20", "20–30", "30–40", "40–50", "50+"];
const wColor = (kmh) => WSPEED.find(([m]) => kmh < m)[1];
const WTRAIL = 14;                              // positions kept per streak
let wLev = "a", wDay = 0, wMin = 0, wPlay = false, wOn = false, wRaf = 0, wLast = 0, wParts = [], wPop = null, wView = null, wInit = false;
const wLonLat = { lon: [-81.75, -78.35], lat: [43.8, 45.1] };
function wViewBox() {
  const narrow = $("wmapwrap").clientWidth < 600, lat = narrow ? [43.5, 45.4] : wLonLat.lat, lon = narrow ? [-81.55, -78.55] : wLonLat.lon;
  const [x0, y1] = proj(lon[0], lat[0]), [x1, y0] = proj(lon[1], lat[1]);
  return { lon, lat, x0, y0, w: x1 - x0, h: y1 - y0 };
}
function wBase() {
  const svg = $("wmap"), G = DATA.geo || {};
  svg.innerHTML = "";
  svg.setAttribute("preserveAspectRatio", "none");
  wView = wViewBox();
  svg.setAttribute("viewBox", `${wView.x0} ${wView.y0} ${wView.w} ${wView.h}`);
  svgEl("rect", { x: -1, y: -1, width: 20, height: 20, fill: WATER }, svg);
  for (const f of (G.basemap ? G.basemap.features : [])) svgEl("path", { d: ringsPath(f.geometry), fill: f.properties.kind === "land" ? LAND : WATER, "fill-rule": "evenodd" }, svg);
  svgEl("rect", { x: -1, y: -1, width: 20, height: 20, fill: "#F7F5F0", opacity: 0.28 }, svg);      // soften the base so streaks and pins stand out
  const area = G.push_area && G.push_area.features[0];
  if (area) svgEl("path", { d: ringsPath(area.geometry), fill: "none", stroke: "#2F4A3A", "stroke-width": 1.5, "stroke-opacity": 0.7,
                            "vector-effect": "non-scaling-stroke", "stroke-linejoin": "round", "stroke-dasharray": "5 3" }, svg);
  const fs = 16 * wView.w / Math.max(1, $("wmapwrap").clientWidth), sy = (wView.h / $("wmapwrap").clientHeight) / (wView.w / $("wmapwrap").clientWidth);
  // sizes in screen pixels: fs = map units for 16 px, so labels and pins stay readable on phones
  (G.towns || []).filter((t) => t[4] === 1).forEach(([name, lat, lon, side]) => {
    const [x, y] = proj(lon, lat);
    svgEl("ellipse", { cx: x, cy: y, rx: fs * 0.18, ry: fs * 0.18 * sy, fill: "#333" }, svg);
    const t = svgEl("text", { x: side === "l" ? x - fs * 0.35 : x + fs * 0.35, y: y - fs * 0.2 * sy, class: "tlabel", "text-anchor": side === "l" ? "end" : "start",
                              "font-size": fs * 0.8, "stroke-width": fs * 0.15, transform: `translate(0 ${y}) scale(1 ${sy}) translate(0 ${-y})` }, svg);
    t.textContent = name;
  });
  const pg = svgEl("g", { id: "wpins" }, svg);
  for (const s of loadSpots()) {
    const [x, y] = proj(+s.lon, +s.lat);
    const g = svgEl("g", { class: "wpin", tabindex: 0, role: "button", "data-id": s.id }, pg);
    svgEl("title", {}, g).textContent = s.name;
    svgEl("ellipse", { class: "wglow", cx: x, cy: y, rx: fs * 0.78, ry: fs * 0.78 * sy, fill: "none", opacity: 0 }, g);
    svgEl("path", { class: "wparr", "data-x": x, "data-y": y, fill: "none", stroke: "#2F4A3A", "stroke-width": 2.4, "stroke-linecap": "round", "stroke-linejoin": "round", "vector-effect": "non-scaling-stroke" }, g);
    svgEl("ellipse", { cx: x, cy: y, rx: fs * 0.36, ry: fs * 0.36 * sy, fill: "#E8A05A", stroke: "#fff", "stroke-width": 2.5, "vector-effect": "non-scaling-stroke" }, g);
    const open = () => { wPop = s.id; wShowPop(); };
    g.addEventListener("click", (e) => { e.stopPropagation(); open(); });
    g.addEventListener("keydown", (e) => { if (e.key === "Enter" || e.key === " ") { e.preventDefault(); open(); } });
  }
}
// arrows on the spot pins: point the way the wind blows at the current hour and height
function wPinArrows() {
  if (!wView) return;
  const W = $("wmapwrap").clientWidth, H = $("wmapwrap").clientHeight, fs = 16 * wView.w / W, sy = (wView.h / H) / (wView.w / W);
  document.querySelectorAll("#wpins .wpin").forEach((g) => {
    const s = loadSpots().find((x) => x.id === g.dataset.id), a = g.querySelector(".wparr"); if (!s || !a) return;
    const gl = g.querySelector(".wglow"), fit = wSpotFit(s);
    if (gl) { gl.setAttribute("fill", fit == null ? "none" : fit.ok ? "#3f8f4f" : "#8a8f98"); gl.setAttribute("opacity", fit == null ? 0 : fit.ok ? 0.55 : 0.35); }
    const tt = g.querySelector("title"); if (tt) tt.textContent = s.name + (fit == null ? "" : fit.ok ? ` · ground wind from ${fit.from} suits it (best ${s.best_wind})` : ` · ground wind from ${fit.from}; best is ${s.best_wind}`);
    const w = wAt(+s.lon, +s.lat); if (!w) { a.setAttribute("d", ""); return; }
    const x = +a.dataset.x, y = +a.dataset.y, rad = wToDeg(w) * Math.PI / 180, r0 = fs * 0.5, r1 = fs * 1.35, hl = fs * 0.42;
    const ex = x + Math.sin(rad) * r1, ey = y - Math.cos(rad) * r1 * sy;
    const pt = (ang, len) => `${ex - Math.sin(ang) * len} ${ey + Math.cos(ang) * len * sy}`;
    a.setAttribute("d", `M${x + Math.sin(rad) * r0} ${y - Math.cos(rad) * r0 * sy}L${ex} ${ey}M${pt(rad - 0.5, hl)}L${ex} ${ey}L${pt(rad + 0.5, hl)}`);
  });
}
// hour index of 6 pm the evening before the selected day
function wStartIdx() {
  if (!WIND) return -1;
  const d = DATA.days[wDay].date, prev = new Date(d + "T12:00:00"); prev.setDate(prev.getDate() - 1);
  const p = `${prev.getFullYear()}-${String(prev.getMonth() + 1).padStart(2, "0")}-${String(prev.getDate()).padStart(2, "0")}T18:00`;
  return WIND.times.indexOf(p);
}
// bilinear in space and linear in time for one hourly array (rows = hours, columns = grid points)
function wInterp(arr, lon, lat) {
  const i0 = wStartIdx(); if (i0 < 0 || !arr) return null;
  const th = i0 + wMin / 60, ta = Math.floor(th), tb = Math.min(ta + 1, WIND.times.length - 1), ft = th - ta;
  const LO = WIND.lons, LA = WIND.lats, nx = LO.length;
  const fx = Math.max(0, Math.min(nx - 1.0001, (lon - LO[0]) / (LO[1] - LO[0]))), fy = Math.max(0, Math.min(LA.length - 1.0001, (lat - LA[0]) / (LA[1] - LA[0])));
  const ix = Math.floor(fx), iy = Math.floor(fy), ax = fx - ix, ay = fy - iy;
  const val = (t) => { const a = arr[t]; if (!a) return null;
    const p = [a[iy * nx + ix], a[iy * nx + ix + 1], a[(iy + 1) * nx + ix], a[(iy + 1) * nx + ix + 1]];
    return p.some((q) => q == null) ? null : (p[0] * (1 - ax) + p[1] * ax) * (1 - ay) + (p[2] * (1 - ax) + p[3] * ax) * ay; };
  const a = val(ta), b = val(tb);
  return a == null ? null : a + ((b ?? a) - a) * ft;
}
const wGust = (lon, lat) => WIND && WIND.g.gust ? wInterp(WIND.g.gust, lon, lat) : null;
// small arrow pointing the way the air moves (SVG, rotated)
const wArrow = (to, size, col) => `<svg class="warr" width="${size}" height="${size}" viewBox="-12 -12 24 24" aria-hidden="true"><g transform="rotate(${to.toFixed(0)})"><path d="M0 9V-8M-5 -3L0 -9L5 -3" fill="none" stroke="${col || "#1f2a24"}" stroke-width="2.6" stroke-linecap="round" stroke-linejoin="round"/></g></svg>`;
const wToDeg = (w) => (Math.atan2(w.u, w.v) * 180 / Math.PI + 360) % 360;
function wPx(lon, lat) {
  const [x, y] = proj(lon, lat), W = $("wmapwrap").clientWidth, H = $("wmapwrap").clientHeight;
  return [(x - wView.x0) / wView.w * W, (y - wView.y0) / wView.h * H];
}
// tap anywhere: marker + live popup
let wTap = null;
function wShowTap() {
  const el = $("wtappop"), m = document.getElementById("wtapmark");
  if (!wTap) { el.hidden = true; if (m) m.remove(); return; }
  const w = wAt(wTap.lon, wTap.lat), gst = wGust(wTap.lon, wTap.lat), W = $("wmapwrap").clientWidth, H = $("wmapwrap").clientHeight;
  const [px, py] = wPx(wTap.lon, wTap.lat);
  const lab = wLev === "a" ? "750 m up" : "Ground (10 m)";
  const from = w ? compass((Math.atan2(-w.u, -w.v) * 180 / Math.PI + 360) % 360) : "";
  el.innerHTML = `<button type="button" aria-label="Close">×</button><span class="wpt">${wTap.lat.toFixed(3)}° N, ${Math.abs(wTap.lon).toFixed(3)}° W</span>` +
    `<span class="wpsub">${esc(wTimeLabel(true))} · ${lab}</span>` +
    (w ? `<div class="wprow"><span title="Arrow shows where the wind is blowing to.">${wArrow(wToDeg(w), 20, "#2F4A3A")}</span>` +
         `<span class="wpbig">${Math.round(Math.hypot(w.u, w.v))} km/h</span><span>from ${from}</span></div>` : `<div class="wprow">no data</div>`) +
    `<div class="wpdim">${wLev === "g" ? `Gusts: ${gst != null ? Math.round(gst) + " km/h" : "not available"}` : `Gusts are only forecast at ground level${gst != null ? ` (${Math.round(gst)} km/h there)` : ""}.`}</div>`;
  el.hidden = false;
  el.style.left = Math.min(Math.max(4, px + 12), W - 230) + "px"; el.style.top = Math.min(Math.max(4, py - 24), H - 100) + "px";
  el.querySelector("button").addEventListener("click", (e) => { e.stopPropagation(); wTap = null; wShowTap(); });
  // marker in map units
  const svg = $("wmap"), fs = 16 * wView.w / W, sy = (wView.h / H) / (wView.w / W);
  const [x, y] = proj(wTap.lon, wTap.lat);
  let g = document.getElementById("wtapmark");
  if (!g) g = svgEl("g", { id: "wtapmark" }, svg);
  g.innerHTML = "";
  svgEl("ellipse", { cx: x, cy: y, rx: fs * 0.22, ry: fs * 0.22 * sy, fill: "#fff", stroke: "#1f2a24", "stroke-width": 2, "vector-effect": "non-scaling-stroke" }, g);
  svgEl("ellipse", { cx: x, cy: y, rx: fs * 0.08, ry: fs * 0.08 * sy, fill: "#1f2a24" }, g);
}
// speed labels at every grid point
let wSpeedsOn = false;
function wSpeeds() {
  const svg = $("wmap"); let g = document.getElementById("wlabs");
  if (!wSpeedsOn || !WIND || !wView) { if (g) g.remove(); return; }
  if (!g) { g = svgEl("g", { id: "wlabs", class: "wlab" }, svg); const pins = document.getElementById("wpins"); if (pins) svg.appendChild(pins); }
  const W = $("wmapwrap").clientWidth, H = $("wmapwrap").clientHeight, fs = 16 * wView.w / W, sy = (wView.h / H) / (wView.w / W);
  let html = "";
  for (const la of WIND.lats) for (const lo of WIND.lons) {
    if (lo < wView.lon[0] || lo > wView.lon[1] || la < wView.lat[0] || la > wView.lat[1]) continue;
    const w = wAt(lo, la); if (!w) continue;
    const [x, y] = proj(lo, la), to = wToDeg(w), r = fs * 0.55, rad = to * Math.PI / 180, right = x > wView.x0 + wView.w - fs * 3;
    const dx = Math.sin(rad) * r, dy = -Math.cos(rad) * r * sy, hx = Math.sin(rad) * r * 0.45, hy = -Math.cos(rad) * r * 0.45 * sy;
    const l1 = (rad + 2.6), l2 = (rad - 2.6), hl = r * 0.4;
    html += `<path d="M${x - dx} ${y - dy}L${x + dx} ${y + dy}M${x + dx} ${y + dy}L${x + dx + Math.sin(l1) * hl} ${y + dy - Math.cos(l1) * hl * sy}M${x + dx} ${y + dy}L${x + dx + Math.sin(l2) * hl} ${y + dy - Math.cos(l2) * hl * sy}" ` +
            `fill="none" stroke="#1f2a24" stroke-width="1.6" stroke-linecap="round" vector-effect="non-scaling-stroke"/>` +
            `<text x="${right ? x - fs * 0.75 : x + fs * 0.75}" text-anchor="${right ? "end" : "start"}" y="${y}" font-size="${fs * 0.8}" stroke-width="${fs * 0.16}" dominant-baseline="central" transform="translate(0 ${y}) scale(1 ${sy}) translate(0 ${-y})">${Math.round(Math.hypot(w.u, w.v))}</text>`;
  }
  g.innerHTML = html;
}
function wAt(lon, lat) {                       // {u, v} in km/h at the current time, or null
  const i0 = wStartIdx(); if (i0 < 0) return null;
  const th = i0 + wMin / 60, ta = Math.floor(th), tb = Math.min(ta + 1, WIND.times.length - 1), ft = th - ta;
  const L = WIND[wLev], LO = WIND.lons, LA = WIND.lats, nx = LO.length;
  const fx = Math.max(0, Math.min(nx - 1.0001, (lon - LO[0]) / (LO[1] - LO[0]))), fy = Math.max(0, Math.min(LA.length - 1.0001, (lat - LA[0]) / (LA[1] - LA[0])));
  const ix = Math.floor(fx), iy = Math.floor(fy), ax = fx - ix, ay = fy - iy;
  const val = (arr, t) => {
    const a = arr[t]; if (!a) return null;
    const p = [a[iy * nx + ix], a[iy * nx + ix + 1], a[(iy + 1) * nx + ix], a[(iy + 1) * nx + ix + 1]];
    if (p.some((q) => q == null)) return null;
    return (p[0] * (1 - ax) + p[1] * ax) * (1 - ay) + (p[2] * (1 - ax) + p[3] * ax) * ay;
  };
  const ua = val(L.u, ta), ub = val(L.u, tb), va = val(L.v, ta), vb = val(L.v, tb);
  if (ua == null || va == null) return null;
  return { u: ua + ((ub ?? ua) - ua) * ft, v: va + ((vb ?? va) - va) * ft };
}
const wFromTxt = (w) => { const k = Math.hypot(w.u, w.v); return `from ${compass((Math.atan2(-w.u, -w.v) * 180 / Math.PI + 360) % 360)}, ${Math.round(k)} km/h`; };
function wHead() { $("wtime").textContent = `${wLev === "a" ? "750 m" : "Ground"}, ${wTimeLabel(true)}`; }
function wTimeLabel(long) {
  const d = new Date(DATA.days[wDay].date + "T18:00:00"); d.setDate(d.getDate() - 1); d.setMinutes(d.getMinutes() + Math.round(wMin));
  const t = d.toLocaleTimeString("en-US", { hour: "numeric", minute: "2-digit" }).replace(" AM", " am").replace(" PM", " pm");
  return long ? `${d.toLocaleDateString("en-US", { weekday: "short", month: "short", day: "numeric" }).replace(",", "")} · ${t}`
              : `${d.toLocaleDateString("en-US", { weekday: "short" })} ${t}`;
}
function wSunMin() {                           // sunrise at Barrie, minutes after 6 pm the evening before
  const d = DATA.days[wDay].date, t = sunTimes(BARRIE_LL[0], BARRIE_LL[1], d);
  if (!t) return 13 * 60;
  const loc = new Date(new Date(t.rise).toLocaleString("en-US", { timeZone: "America/Toronto" }));
  return 6 * 60 + loc.getHours() * 60 + loc.getMinutes();
}
function wUpdateLabels() {
  wHead();
  $("whour").value = Math.round(wMin / 15) * 15;
  wPinArrows(); wVerdict(); wCompass(); wSky();
  if (wPop) wShowPop();
  if (wTap) wShowTap();
  if (wSpeedsOn) wSpeeds();
}
function wShowPop() {
  const s = loadSpots().find((x) => x.id === wPop), el = $("wpop");
  if (!s) { el.hidden = true; wPop = null; return; }
  const ga = wLev; wLev = "a"; const wa = wAt(+s.lon, +s.lat); wLev = "g"; const wg = wAt(+s.lon, +s.lat), gst = wGust(+s.lon, +s.lat); wLev = ga;
  const cur = ga === "a" ? wa : wg, [px, py] = wPx(+s.lon, +s.lat), W = $("wmapwrap").clientWidth, H = $("wmapwrap").clientHeight;
  const from = (w) => compass((Math.atan2(-w.u, -w.v) * 180 / Math.PI + 360) % 360);
  el.innerHTML = `<button type="button" aria-label="Close">×</button><span class="wpt">${esc(s.name)}</span>` +
    `<span class="wpsub">${esc(wTimeLabel(true))} · ${ga === "a" ? "750 m up" : "ground"}</span>` +
    (cur ? `<div class="wprow"><span title="Arrow shows where the wind is blowing to.">${wArrow(wToDeg(cur), 20, "#2F4A3A")}</span>` +
           `<span class="wpbig">${Math.round(Math.hypot(cur.u, cur.v))} km/h</span><span>from ${from(cur)}</span></div>` : `<div class="wprow">no data</div>`) +
    `<div class="wpdim">${ga === "a" ? `Ground: ${wg ? `from ${from(wg)}, ${Math.round(Math.hypot(wg.u, wg.v))} km/h` : "–"}` : `750 m up: ${wa ? `from ${from(wa)}, ${Math.round(Math.hypot(wa.u, wa.v))} km/h` : "–"}`}</div>` +
    `<div class="wpdim">Gusts (ground): ${gst != null ? Math.round(gst) + " km/h" : "–"}</div>` +
    (() => { const f = wSpotFit(s); return f == null ? "" : `<div class="wpdim" style="color:${f.ok ? "#22502c" : "#6b7069"};font-weight:600">${f.ok ? "✓ Suits this spot" : "Not this spot's wind"} (best ${esc(s.best_wind)}, ground wind from ${f.from})</div>`; })();
  el.hidden = false;
  el.style.left = Math.min(Math.max(6, px + 14), W - 260) + "px"; el.style.top = Math.min(Math.max(6, py - 30), H - 140) + "px";
  el.querySelector("button").addEventListener("click", (e) => { e.stopPropagation(); el.hidden = true; wPop = null; });
}
// ---- Best wind by spot: hunt log entries grouped by morning wind direction ----
const BW_MIN_HUNTS = 5, BW_SOLID = 10;
const SEEN_IDX = { None: 0, Low: 1, Medium: 2, High: 3, "Extremely high": 4 };
let wHl = null;
function bwStats(s, sess) {
  const all = load().filter((r) => r.spot_id === s.id && (!sess || sessOf(r) === sess)), withWx = all.filter((r) => r.wx_wind_dir !== "" && r.wx_wind_dir != null && !isNaN(+r.wx_wind_dir));
  const by = {};
  withWx.forEach((r) => {
    const dir = W_DIRS[Math.round(((+r.wx_wind_dir % 360) + 360) % 360 / 45) % 8], g = by[dir] || (by[dir] = { n: 0, h: 0, sc: 0, birds: 0, hunters: 0, seen: 0 });
    g.n++;
    if (isScout(r)) g.sc++;
    else { g.h++; g.birds += parseSpecies(r).reduce((a, [, c]) => a + c, 0); g.hunters += huntersOf(r); }
    g.seen += Math.max(SEEN_IDX[r.ducks] ?? 0, SEEN_IDX[r.geese] ?? 0);
  });
  Object.values(by).forEach((g) => { g.bph = g.hunters ? g.birds / g.hunters : null; g.avgSeen = g.seen / g.n; g.good = (g.bph || 0) + g.avgSeen * 0.25; });
  const dirs = Object.keys(by), best = dirs.slice().sort((a, b) => by[b].good - by[a].good || by[b].n - by[a].n)[0];
  return { total: all.length, n: withWx.length, scouts: withWx.filter(isScout).length, by, dirs, best };
}
const bwCount = (g) => [g.h ? `${g.h} hunt${g.h === 1 ? "" : "s"}` : "", g.sc ? `${g.sc} scout${g.sc === 1 ? "" : "s"}` : ""].filter(Boolean).join(" + ");
const bwBph = (g) => g.bph == null ? "no hunts yet" : `${g.bph.toFixed(1)} birds/hunter`;
const SEEN_NAMES = ["None", "Low", "Med", "High", "Extremely high"];
function bwRose(st) {
  const max = Math.max(0.0001, ...st.dirs.map((d) => st.by[d].good));
  const col = (d) => { const g = st.by[d]; if (!g) return "#ECEAE4"; const t = g.good / max; return `rgb(${Math.round(214 - 150 * t)}, ${Math.round(232 - 89 * t)}, ${Math.round(205 - 126 * t)})`; };
  const wedge = (k) => { const a0 = (k * 45 - 22.5) * Math.PI / 180, a1 = (k * 45 + 22.5) * Math.PI / 180, R = 26;
    return `M0 0L${(Math.sin(a0) * R).toFixed(2)} ${(-Math.cos(a0) * R).toFixed(2)}A${R} ${R} 0 0 1 ${(Math.sin(a1) * R).toFixed(2)} ${(-Math.cos(a1) * R).toFixed(2)}Z`; };
  return `<svg class="bwrose" width="62" height="62" viewBox="-31 -31 62 62" aria-hidden="true">` +
    W_DIRS.map((d, k) => `<path d="${wedge(k)}" fill="${col(d)}" stroke="#fff" stroke-width="1.4"><title>${d}: ${st.by[d] ? `${bwCount(st.by[d])}, ${bwBph(st.by[d])}, birds seen ${SEEN_NAMES[Math.round(st.by[d].avgSeen)]}` : "no hunts"}</title></path>`).join("") +
    (st.best && st.n >= BW_MIN_HUNTS && st.dirs.length >= 2 ? (() => { const k = W_DIRS.indexOf(st.best), a = k * 45 * Math.PI / 180; return `<circle cx="${(Math.sin(a) * 17).toFixed(1)}" cy="${(-Math.cos(a) * 17).toFixed(1)}" r="3.2" fill="#E8A05A" stroke="#fff" stroke-width="1"/>`; })() : "") +
    `<text x="0" y="-27.5" text-anchor="middle" font-size="7" font-weight="800" fill="#c0392b" dominant-baseline="auto">N</text></svg>`;
}
function wBestWind() {
  const el = $("bwlist"); if (!el) return;
  const spots = loadSpots().slice().sort((a, b) => a.name.localeCompare(b.name));
  if (!spots.length) { el.innerHTML = `<div class="bwempty">No spots yet. Add your spots under Hunt log › Your spots, then log hunts there.</div>`; return; }
  el.innerHTML = spots.map((s) => {
    const st = bwStats(s), pick = s.best_wind ? `<span class="bwpick" title="Set under Hunt log › Your spots">Your pick: ${esc(s.best_wind)}</span>` : "";
    let body;
    if (st.n < BW_MIN_HUNTS || st.dirs.length < 2) {
      const k = Math.min(st.n, BW_MIN_HUNTS);
      body = `<div class="bwline">Collecting data: ${k} of ${BW_MIN_HUNTS} ${st.scouts ? "hunts or scouts" : "hunts"} logged${pick}</div><div class="bwprog" role="progressbar" aria-valuemin="0" aria-valuemax="${BW_MIN_HUNTS}" aria-valuenow="${k}"><i style="width:${k / BW_MIN_HUNTS * 100}%"></i></div>` +
        `<div class="bwsub">${st.n >= BW_MIN_HUNTS ? `All ${st.n} hunts so far had a ${esc(st.dirs[0])} wind; a second direction is needed to compare.` : `Needs ${BW_MIN_HUNTS} hunts with morning wind${st.total > st.n ? ` (${st.total - st.n} logged without weather; use Fill weather)` : ""} across at least 2 directions.`}</div>`;
    } else {
      const g = st.by[st.best];
      body = `<div class="bwline">Best so far: <b>${esc(st.best)}</b> (${bwCount(g)}, ${g.bph == null ? "no hunts yet" : `avg ${g.bph.toFixed(1)} birds/hunter`}, birds seen ${SEEN_NAMES[Math.round(g.avgSeen)]})${st.n < BW_SOLID ? `<span class="bwtag" title="Fewer than ${BW_SOLID} hunts: treat as a first impression">early read</span>` : ""}${pick}</div>` +
        `<div class="bwsub">${st.n} ${st.scouts ? "hunts and scouts" : "hunts"} across ${st.dirs.length} wind directions: ` + st.dirs.slice().sort((a, b) => st.by[b].good - st.by[a].good).map((d) => `${d} ${st.by[d].bph == null ? `seen ${SEEN_NAMES[Math.round(st.by[d].avgSeen)]}` : `${st.by[d].bph.toFixed(1)}/hunter`} (${st.by[d].n})`).join(" · ") + `${st.scouts ? ". Scouts count for birds seen only." : ""}</div>`;
    }
    { const sp = ["Morning", "Evening"].map((x) => [x, bwStats(s, x)]);
      if (sp.every(([, t]) => t.n >= BW_MIN_HUNTS && t.dirs.length >= 2))
        body += `<div class="bwsplit">` + sp.map(([x, t]) => { const g = t.by[t.best];
          return `${x === "Evening" ? SUNDN : SUNUP}${x}: best <b>${esc(t.best)}</b> (${bwCount(g)}, ${bwBph(g)})`; }).join(" · ") + `</div>`;
      else if (sp[1][1].total)
        body += `<div class="bwsub">Morning / evening split appears at ${BW_MIN_HUNTS} of each across 2+ wind directions (so far morning ${sp[0][1].n}, evening ${sp[1][1].n}).</div>`; }
    return `<button type="button" class="bwrow ${wHl === s.id ? "on" : ""}" data-id="${esc(s.id)}" aria-pressed="${wHl === s.id}">${bwRose(st)}<div class="bwmain"><span class="bwname">${esc(s.name)}</span>${body}</div></button>`;
  }).join("");
}
function wHighlight(id) {
  wHl = wHl === id ? null : id;
  document.querySelectorAll("#bwlist .bwrow").forEach((b) => { const on = b.dataset.id === wHl; b.classList.toggle("on", on); b.setAttribute("aria-pressed", on); });
  wPinHl();
  if (wHl) { $("wmapwrap").scrollIntoView({ behavior: "smooth", block: "center" }); const s = loadSpots().find((x) => x.id === wHl); if (s) { wPop = s.id; wShowPop(); } }
}
function wPinHl() {
  document.querySelectorAll("#wpins .whl").forEach((e) => e.remove());
  if (!wHl || !wView) return;
  const g = document.querySelector(`#wpins .wpin[data-id="${CSS.escape(wHl)}"]`); if (!g) return;
  const s = loadSpots().find((x) => x.id === wHl); if (!s) return;
  const W = $("wmapwrap").clientWidth, H = $("wmapwrap").clientHeight, fs = 16 * wView.w / W, sy = (wView.h / H) / (wView.w / W), [x, y] = proj(+s.lon, +s.lat);
  const ring = svgEl("ellipse", { class: "whl", cx: x, cy: y, rx: fs * 1.1, ry: fs * 1.1 * sy, fill: "none", stroke: "#E8A05A", "stroke-width": 3, "vector-effect": "non-scaling-stroke" }, g);
  svgEl("animate", { attributeName: "stroke-opacity", values: "1;0.25;1", dur: "1.6s", repeatCount: "indefinite" }, ring);
  g.parentNode.appendChild(g);
}

// ---- wind tab extras: day tiles, verdict, compass, sky tint, spot fit, duck flock ----
const W_CENTER = [-80.05, 44.45], W_FLIGHT = 157.5;      // middle of the forecast area; migration heading (SSE), as in the flying rule
const W_FLY_KMH = 10.8, W_CALM_KMH = 5;                  // 3 m/s tailwind/headwind line from the flying rule; calm under 5 km/h
function wAtLev(lev, lon, lat) { const o = wLev; wLev = lev; const w = wAt(lon, lat); wLev = o; return w; }
const wFromDeg = (w) => (Math.atan2(-w.u, -w.v) * 180 / Math.PI + 360) % 360;
function wDayStrip() {
  const el = $("wdays"); if (!el) return;
  el.innerHTML = DATA.days.map((d0, k) => {
    const d = effDay(d0, k), dt = new Date(d.date + "T12:00:00"), hs = d.hunt_score;
    return `<button type="button" role="tab" class="wday ${k === wDay ? "sel" : ""} ${isFar(d) ? "far" : ""}" aria-selected="${k === wDay}" data-k="${k}" ` +
      `title="${esc(nice(d.date))}: hunt score ${hs ?? "–"}/10${d.days_ahead === 0 ? " (today)" : ""}">` +
      `<span class="wdw">${d.days_ahead === 0 ? "Today" : dt.toLocaleDateString("en-US", { weekday: "short" })}</span>` +
      `<span class="wdd">${dt.toLocaleDateString("en-US", { month: "short", day: "numeric" })}</span>` +
      `${hs != null ? `<span class="hscore ${scoreCls(hs)}">${hs}/10</span>` : `<span class="hscore">–</span>`}</button>`;
  }).join("");
  const sel = el.querySelector(".sel"); if (sel && el.scrollWidth > el.clientWidth) el.scrollLeft = Math.max(0, sel.offsetLeft - el.clientWidth / 2 + sel.offsetWidth / 2);
}
function wVerdict() {
  const el = $("wverdict"); if (!el) return;
  const w = WIND && wStartIdx() >= 0 ? wAtLev("a", W_CENTER[0], W_CENTER[1]) : null;
  if (!w) { el.className = "wverdict"; el.innerHTML = `<span class="vdot"></span>No wind data for this hour.`; return; }
  const kmh = Math.hypot(w.u, w.v), from = compass(wFromDeg(w)), to = wToDeg(w) * Math.PI / 180, fl = W_FLIGHT * Math.PI / 180;
  const tail = kmh * Math.cos(to - fl);                     // + toward SSE
  let cls, txt;
  if (kmh < W_CALM_KMH) { cls = ""; txt = `Calm aloft (${Math.round(kmh)} km/h): birds can move in any direction`; }
  else if (tail >= W_FLY_KMH) { cls = "good"; txt = `${from} ${Math.round(kmh)} km/h aloft: tailwind for migrating birds`; }
  else if (tail <= -W_FLY_KMH) { cls = "bad"; txt = `${from} ${Math.round(kmh)} km/h aloft: headwind, birds sit tight`; }
  else { cls = "cross"; txt = `${from} ${Math.round(kmh)} km/h aloft: crosswind, birds drift or wait`; }
  el.className = "wverdict " + cls;
  el.innerHTML = `<span class="vdot"></span><span>${txt}</span><small>${esc(wTimeLabel(true))} · about 750 m up, middle of the shaded area</small>`;
}
function wCompass() {
  const el = $("wcompass"); if (!el) return;
  const w = WIND && wStartIdx() >= 0 ? wAt(W_CENTER[0], W_CENTER[1]) : null;
  const rot = w ? wToDeg(w) : 0, kmh = w ? Math.round(Math.hypot(w.u, w.v)) : null;
  const lab = (t, x, y) => `<text x="${x}" y="${y}" text-anchor="middle" dominant-baseline="central" font-size="8" font-weight="700" fill="${t === "N" ? "#c0392b" : "#5b6660"}">${t}</text>`;
  el.title = w ? `Wind ${wLev === "a" ? "750 m up" : "at ground level"} from ${compass(wFromDeg(w))}, ${kmh} km/h. Arrow shows where the wind is blowing to.` : "No wind data";
  el.innerHTML = `<svg viewBox="-30 -30 60 60" width="100%" height="100%" aria-hidden="true"><circle r="27" fill="none" stroke="rgba(47,74,58,.25)" stroke-width="1"/>` +
    [0, 45, 90, 135, 180, 225, 270, 315].map((a) => { const r = a * Math.PI / 180, l = a % 90 ? 2 : 4; return `<line x1="${Math.sin(r) * (27 - l)}" y1="${-Math.cos(r) * (27 - l)}" x2="${Math.sin(r) * 27}" y2="${-Math.cos(r) * 27}" stroke="#5b6660" stroke-width="1"/>`; }).join("") +
    lab("N", 0, -19) + lab("E", 19, 0) + lab("S", 0, 19) + lab("W", -19, 0) +
    (w && kmh >= 1 ? `<g transform="rotate(${rot.toFixed(0)})"><path d="M0 12V-11M-5 -5L0 -12L5 -5" fill="none" stroke="#E8A05A" stroke-width="3.2" stroke-linecap="round" stroke-linejoin="round"/></g>` : `<circle r="3" fill="#8a8f98"/>`) + `</svg>`;
}
function wSunMinutes() {                       // previous evening's sunset, sunrise and the day's sunset, in minutes after 6 pm the evening before
  const d = DATA.days[wDay].date, prev = new Date(d + "T12:00:00"); prev.setDate(prev.getDate() - 1);
  const ps = `${prev.getFullYear()}-${String(prev.getMonth() + 1).padStart(2, "0")}-${String(prev.getDate()).padStart(2, "0")}`;
  const loc = (ms) => { const t = new Date(new Date(ms).toLocaleString("en-US", { timeZone: "America/Toronto" })); return t.getHours() * 60 + t.getMinutes(); };
  const a = sunTimes(BARRIE_LL[0], BARRIE_LL[1], ps), b = sunTimes(BARRIE_LL[0], BARRIE_LL[1], d);
  return { set0: a ? loc(a.set) - 18 * 60 : -60, rise: b ? loc(b.rise) + 6 * 60 : 13 * 60, set1: b ? loc(b.set) + 6 * 60 : 23 * 60 };
}
let wSunCache = null;
function wSky() {
  const sky = $("wsky"), dawn = $("wdawn"); if (!sky) return;
  if (!wSunCache || wSunCache.day !== wDay) wSunCache = { day: wDay, ...wSunMinutes() };
  const m = wMin, cl = (x) => Math.max(0, Math.min(1, x)), S = wSunCache;
  const light = Math.max(cl((S.set0 + 30 - m) / 60), Math.min(cl((m - (S.rise - 30)) / 60), cl((S.set1 + 30 - m) / 60)));
  sky.style.backgroundColor = `rgba(18, 30, 70, ${(0.2 * (1 - light)).toFixed(3)})`;
  const g = Math.max(cl(1 - Math.abs(m - S.rise) / 70), cl(1 - Math.abs(m - S.set1) / 70) * 0.6);
  dawn.style.backgroundColor = `rgba(200, 222, 255, ${(0.16 * g).toFixed(3)})`;
}
const W_DIRS = ["N", "NE", "E", "SE", "S", "SW", "W", "NW"];
function wSpotFit(s) {                         // null if no best wind set; {ok, from} using the ground wind at the spot
  if (!s || !s.best_wind || !W_DIRS.includes(s.best_wind)) return null;
  const w = WIND && wStartIdx() >= 0 ? wAtLev("g", +s.lon, +s.lat) : null; if (!w) return null;
  const kmh = Math.hypot(w.u, w.v), fd = wFromDeg(w), bd = W_DIRS.indexOf(s.best_wind) * 45;
  const diff = Math.abs(((fd - bd + 540) % 360) - 180);
  return { ok: kmh >= W_CALM_KMH && diff <= 45, from: kmh < W_CALM_KMH ? "calm" : compass(fd) };
}
// duck flock: a loose V drifting with the 750 m wind on days with a hunt score of 7+
// [rows behind the lead duck, sideways]: the lead flies at the point and the two lines trail back behind it
const W_FLOCK = [[0, 0], [1, -0.8], [1, 0.8], [2, -1.6], [2, 1.6], [3, -2.3], [3, 2.4]];
let wFlock = null;
const wFlockOn = () => { const d = DATA.days[wDay]; if (!d) return false; const e = effDay(d, wDay); return e.hunt_score != null && e.hunt_score >= 7; };
function wFlockSpawn(head) {
  const cx = (wView.lon[0] + wView.lon[1]) / 2, cy = (wView.lat[0] + wView.lat[1]) / 2, r = head * Math.PI / 180;
  const sx = (wView.lon[1] - wView.lon[0]) * 0.55, sy = (wView.lat[1] - wView.lat[0]) * 0.55, off = (Math.random() - 0.5) * 0.6;
  return { lon: cx - Math.sin(r) * sx + Math.cos(r) * off * sx, lat: cy - Math.cos(r) * sy - Math.sin(r) * off * sy, head, t: Math.random() * 10 };
}
function wDrawFlock(ctx, dt, toPx, k, W) {
  { const c = $("wduckchip"), on = wFlockOn(); if (c && c.hidden === on) c.hidden = !on; }   // keeps the legend chip in step (e.g. after a spot change)
  if (!wFlockOn()) { wFlock = null; return; }
  const w = wAtLev("a", W_CENTER[0], W_CENTER[1]); if (!w) return;
  let kmh = Math.hypot(w.u, w.v), head = kmh >= W_CALM_KMH ? wToDeg(w) : W_FLIGHT;
  if (!wFlock) wFlock = wFlockSpawn(head);
  const f = wFlock, dh = ((head - f.head + 540) % 360) - 180; f.head = (f.head + dh * Math.min(1, dt * 0.8) + 360) % 360;
  const sp = Math.max(kmh, 15) * 0.6, r = f.head * Math.PI / 180;     // a bit slower than the streaks
  f.lon += Math.sin(r) * sp * k / Math.cos(f.lat * Math.PI / 180); f.lat += Math.cos(r) * sp * k; f.t += dt;
  const [px, py] = toPx(f.lon, f.lat), pad = 0.15 * W;
  if (px < -pad || px > W + pad || py < -pad || py > ctx.canvas.height / (ctx.getTransform().d || 1) + pad) { wFlock = wFlockSpawn(head); return; }
  const s = Math.max(5, Math.min(9, W / 110)), gap = s * 3.1, ca = Math.cos(r), sa = Math.sin(r);
  ctx.save(); ctx.globalAlpha = 0.85;
  W_FLOCK.forEach(([back, side], i) => {
    const bx = px - sa * back * gap + ca * side * gap, by = py + ca * back * gap + sa * side * gap;
    const flap = 0.75 + 0.25 * Math.sin(f.t * 7 + i * 0.9);
    ctx.save(); ctx.translate(bx, by); ctx.rotate(r);              // nose points up the screen before rotation
    ctx.beginPath();
    ctx.moveTo(0, -s * 1.15);                                        // head
    ctx.quadraticCurveTo(s * 0.32, -s * 0.5, s * 0.25, 0);
    ctx.lineTo(s * 1.5 * flap, s * 0.55);                            // right wing
    ctx.lineTo(s * 0.3, s * 0.35); ctx.lineTo(s * 0.2, s * 1.0);     // tail
    ctx.lineTo(-s * 0.2, s * 1.0); ctx.lineTo(-s * 0.3, s * 0.35);
    ctx.lineTo(-s * 1.5 * flap, s * 0.55);                           // left wing
    ctx.lineTo(-s * 0.25, 0); ctx.quadraticCurveTo(-s * 0.32, -s * 0.5, 0, -s * 1.15);
    ctx.closePath();
    ctx.lineWidth = 2; ctx.strokeStyle = "rgba(255,255,255,.85)"; ctx.stroke();
    ctx.fillStyle = "#1f2a24"; ctx.fill();
    ctx.restore();
  });
  ctx.restore();
}
function wResize() {
  { const v = wViewBox(); $("wmapwrap").style.aspectRatio = `${v.w.toFixed(4)} / ${v.h.toFixed(4)}`; }
  const c = $("wcanvas"), r = $("wmapwrap").getBoundingClientRect(), dpr = Math.min(2, window.devicePixelRatio || 1);
  c.width = Math.max(1, Math.round(r.width * dpr)); c.height = Math.max(1, Math.round(r.height * dpr));
  const ctx = c.getContext("2d"); ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
  wBase(); wPinHl();
  const n = Math.round(Math.min(600, Math.max(150, r.width * r.height / 1100)));
  wParts = Array.from({ length: n }, () => wSpawn());
  if (wPop) wShowPop();
  if (wTap) wShowTap();
  if (wSpeedsOn) wSpeeds();
}
function wSpawn() {
  return { lon: wView.lon[0] + Math.random() * (wView.lon[1] - wView.lon[0]), lat: wView.lat[0] + Math.random() * (wView.lat[1] - wView.lat[0]), age: Math.random() * 240, tr: [] };
}
function wFrame() {
  if (!wOn) return;
  const ts = performance.now(), dt = Math.min(0.1, wLast ? (ts - wLast) / 1000 : 0.016); wLast = ts;
  if (wPlay) { wMin += 60 * dt; if (wMin >= 1440) wMin = 0; wUpdateLabels(); }
  const c = $("wcanvas"), ctx = c.getContext("2d"), W = $("wmapwrap").clientWidth, H = $("wmapwrap").clientHeight;
  ctx.clearRect(0, 0, W, H); ctx.lineWidth = 2; ctx.lineCap = "round";
  const toPx = (lon, lat) => { const [x, y] = proj(lon, lat); return [(x - wView.x0) / wView.w * W, (y - wView.y0) / wView.h * H]; };
  const k = 0.0033 * (wView.lon[1] - wView.lon[0]) * dt;             // degrees per (km/h) per frame: 30 km/h crosses about half the map in 5 s
  for (let i = 0; i < wParts.length; i++) {
    let p = wParts[i];
    const w = wAt(p.lon, p.lat);
    if (!w || p.age > 240 || p.lon < wView.lon[0] || p.lon > wView.lon[1] || p.lat < wView.lat[0] || p.lat > wView.lat[1]) { p = wParts[i] = wSpawn(); p.age = 0; continue; }
    p.lon += w.u * k / Math.cos(p.lat * Math.PI / 180); p.lat += w.v * k; p.age += 60 * dt;
    p.tr.push(toPx(p.lon, p.lat)); if (p.tr.length > WTRAIL) p.tr.shift();
    const col = wColor(Math.hypot(w.u, w.v));
    for (let j = 1; j < p.tr.length; j++) {                          // tail fades out behind the head
      ctx.globalAlpha = j / p.tr.length;
      ctx.beginPath(); ctx.moveTo(p.tr[j - 1][0], p.tr[j - 1][1]); ctx.lineTo(p.tr[j][0], p.tr[j][1]);
      ctx.strokeStyle = "rgba(31,42,36,.22)"; ctx.lineWidth = 3.4; ctx.stroke();
      ctx.strokeStyle = col; ctx.lineWidth = 2.2; ctx.stroke();
    }
  }
  ctx.globalAlpha = 1;
  wDrawFlock(ctx, dt, toPx, k, W);
  wRaf = requestAnimationFrame(wFrame);
}
function wRun() {
  cancelAnimationFrame(wRaf);
  wOn = !$("panel-wind").hidden && document.visibilityState === "visible" && !!WIND && wStartIdx() >= 0;
  if (wOn) { wLast = 0; wRaf = requestAnimationFrame(wFrame); }
}
const W_PLAY = '<svg width="18" height="18" viewBox="0 0 18 18" aria-hidden="true"><path d="M5 3.2v11.6L14.6 9z" fill="#fff"/></svg>';
const W_PAUSE = '<svg width="18" height="18" viewBox="0 0 18 18" aria-hidden="true"><rect x="4" y="3" width="3.6" height="12" rx="1" fill="#fff"/><rect x="10.4" y="3" width="3.6" height="12" rx="1" fill="#fff"/></svg>';
function wSetPlay(on) { wPlay = on; $("wplay").innerHTML = on ? W_PAUSE : W_PLAY; $("wplay").setAttribute("aria-label", on ? "Pause" : "Play"); $("wplay").title = on ? "Pause" : "Play (1 hour per second)"; }
function wDuckChip() { const c = $("wduckchip"); if (c) c.hidden = !wFlockOn(); }
function wSetDay(i) {
  wDay = i; wDayStrip(); wDuckChip();
  const sr = wSunMin(), end = 16 * 60;                              // 10 am = 16 h after 6 pm
  $("whunt").style.left = (sr / 1440 * 100) + "%"; $("whunt").style.width = (Math.max(0, end - sr) / 1440 * 100) + "%";
  wMin = sr; wFlock = null; wSunCache = null; wUpdateLabels();
  const ok = WIND && wStartIdx() >= 0;
  $("wnote").textContent = !WIND ? "No wind data: the wind grid couldn't be downloaded and no saved copy exists."
    : ok ? `Open-Meteo hourly forecast on a 6 × 4 grid, downloaded ${WIND.fetched}. Orange band on the slider: hunt window, sunrise to 10 am at Barrie. Click a pin for the wind there.` +
           (wFlockOn() ? " Ducks fly across the map on days with a hunt score of 7 or more." : "") + " Pins glow green when the ground wind suits a spot's best wind (set it under Hunt log › Your spots)."
    : "No wind data for this day.";
  const c = $("wcanvas"); c.getContext("2d").clearRect(0, 0, c.width, c.height);
  wRun();
}
function wMapClick(e) {
  if (!wView) return;
  const r = $("wmap").getBoundingClientRect(), x = wView.x0 + (e.clientX - r.left) / r.width * wView.w, y = wView.y0 + (e.clientY - r.top) / r.height * wView.h;
  wTap = { lon: x / KX - 86, lat: 48 - y }; wShowTap();
}
function initWind() {
  $("wmap").addEventListener("click", wMapClick);
  $("wspeeds").addEventListener("change", () => { wSpeedsOn = $("wspeeds").checked; wSpeeds(); });
  $("bwlist").addEventListener("click", (e) => { const b = e.target.closest(".bwrow"); if (b) wHighlight(b.dataset.id); });
  $("wdays").addEventListener("click", (e) => { const b = e.target.closest("button[data-k]"); if (b) wSetDay(+b.dataset.k); });
  $("wlegend").innerHTML = `<b>km/h</b> ` + WSPEED.map(([, c], k) => `<span><i style="background:${c}"></i>${WSP_LAB[k].replace("under ", "&lt;")}</span>`).join("") +
    `<span class="wduckchip" id="wduckchip" hidden>${DUCK_SVG(18)}<em>Flying ducks: Hunt score 7+ with a tailwind. Good odds of new birds arriving.</em></span>`;
  wDuckChip();
  wSetPlay(false);
  const lev = (l) => { wLev = l; ["a", "g"].forEach((x) => { $("wlev-" + x).classList.toggle("on", x === l); $("wlev-" + x).setAttribute("aria-pressed", x === l); });
    const c = $("wcanvas"); c.getContext("2d").clearRect(0, 0, c.width, c.height); if (wPop) wShowPop(); if (wTap) wShowTap(); if (wSpeedsOn) wSpeeds(); wHead(); };
  $("wlev-a").addEventListener("click", () => lev("a")); $("wlev-g").addEventListener("click", () => lev("g"));
  $("whour").addEventListener("input", () => { wMin = +$("whour").value; wUpdateLabels(); });
  $("wplay").addEventListener("click", () => wSetPlay(!wPlay));
  document.addEventListener("visibilitychange", wRun);
  window.addEventListener("resize", () => { if (!$("panel-wind").hidden) { clearTimeout(window.__wrT); window.__wrT = setTimeout(wResize, 150); } });
}
function windShown(on) {
  if (!on) { wRun(); return; }
  wBestWind();
  if (!wInit) { wInit = true; wResize(); wSetDay(Math.max(0, DATA.days.findIndex((d) => d.days_ahead === 0))); }
  else { wResize(); wRun(); }
}

// ---------- tabs (add a History tab later by adding an entry here and a matching .tabpanel) ----------
const TABS = [{ id: "home", label: "Home" }, { id: "forecast", label: "Forecast" }, { id: "wind", label: "Wind" }, { id: "log", label: "Hunt log" }, { id: "hist", label: "Hunt history" }, { id: "dex", label: "Featherdex" }, { id: "id", label: "ID" }];
const TAB_KEY = "waterfowl_tab_v1";
function showTab(id) {
  if (!TABS.some((t) => t.id === id)) id = "home";
  TABS.forEach((t) => {
    const b = $("tab-" + t.id), p = $("panel-" + t.id), on = t.id === id;
    b.setAttribute("aria-selected", on); b.tabIndex = on ? 0 : -1; p.hidden = !on;
  });
  try { localStorage.setItem(TAB_KEY, id); } catch (e) {}
  { const tb = $("tabbar"), sb = $("tab-" + id); if (tb.scrollWidth > tb.clientWidth) tb.scrollLeft = sb.offsetLeft - (tb.clientWidth - sb.offsetWidth) / 2; }
  if (id === "log" && spotMap) setTimeout(() => spotMap.invalidateSize(), 0);
  if (id === "forecast") setTimeout(declutter, 0);                // label sizes are only known once the map is visible
  if (typeof windShown === "function") windShown(id === "wind");
  if (typeof dexShown === "function") dexShown(id === "dex");
  if (typeof idShown === "function") idShown(id === "id");
  if (id === "hist" && typeof renderHuntHistory === "function") renderHuntHistory();
}
function initTabs() {
  $("tabbar").innerHTML = TABS.map((t) => `<button type="button" role="tab" id="tab-${t.id}" aria-controls="panel-${t.id}" data-tab="${t.id}">${esc(t.label)}</button>`).join("");
  $("tabbar").addEventListener("click", (e) => { const b = e.target.closest("button"); if (b) showTab(b.dataset.tab); });
  $("tabbar").addEventListener("keydown", (e) => {
    if (e.key !== "ArrowRight" && e.key !== "ArrowLeft") return;
    const k = TABS.findIndex((t) => $("tab-" + t.id).getAttribute("aria-selected") === "true");
    const n = TABS[(k + (e.key === "ArrowRight" ? 1 : TABS.length - 1)) % TABS.length].id;
    showTab(n); $("tab-" + n).focus();
  });
  document.addEventListener("click", (e) => { const a = e.target.closest("[data-goto]"); if (a) { e.preventDefault(); showTab(a.dataset.goto); window.scrollTo(0, 0); } });
  let start = null; try { start = localStorage.getItem(TAB_KEY); } catch (e) {}
  showTab(start || "home");
}

// ---------- why ----------
// Each driver row: helps / neutral / hurts comes from that driver's actual effect on the day's chance in the model
// (weight x standardised input, log-odds), with a small dead band so tiny effects read as neutral.
const EFF_EPS = 0.1;
const effClass = (e) => e == null ? "neutral" : e > EFF_EPS ? "help" : e < -EFF_EPS ? "hurt" : "neutral";
const EFF_WORD = { help: "helps", neutral: "neutral", hurt: "hurts" };
const wkd = (s) => new Date(s + "T12:00:00").toLocaleDateString(undefined, { weekday: "short" });
const wkdLong = (s) => new Date(s + "T12:00:00").toLocaleDateString(undefined, { weekday: "long" });
const MON0 = ["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"];
const md = (s) => { const [, m, d] = s.split("-"); return `${wkd(s)} ${MON0[+m - 1]} ${+d}`; };
const DAY_WIND_LAB = "Barrie, day average, ground";      // label for wx.simcoe_wind_*, so it is not taken for the Wind tab's hourly wind
const windFrom = (to, ms) => `from ${compass((to + 180) % 360)}, ${Math.round(ms * 3.6)} km/h`;
const signed = (v, dp) => `${v > 0 ? "+" : v < 0 ? "−" : ""}${Math.abs(v).toFixed(dp)}`;
const avg2 = (a, b) => a == null ? b : b == null ? a : (a + b) / 2;
const ic = (path) => `<svg width="16" height="16" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true">${path}</svg>`;
const DRV_ICON = {
  // barometer: round dial with tick marks and a needle
  pressure: ic('<circle cx="12" cy="12" r="9"/><circle cx="12" cy="12" r="1.2"/><path d="M12 12l3.5-4M7 9.5l-1-.6M12 5.5V4.3M17 9.5l1-.6M6.5 15h1.3M16.2 15h1.3"/>'),
  // plain thermometer
  cold_drop: ic('<path d="M10 4a2 2 0 0 1 4 0v9.3a4 4 0 1 1-4 0z"/><path d="M12 9v7"/>'),
  // wind: curved gust lines (no direction)
  nw: ic('<path d="M3 8h10a3 3 0 1 0-3-3M3 12h15a3 3 0 1 1-3 3M3 16h7"/>'),
  since_front: ic('<rect x="4" y="5" width="16" height="15" rx="2"/><path d="M4 10h16M9 3v4M15 3v4"/>'),
  built_up: ic('<path d="M12 3v18M4.2 7.5l15.6 9M4.2 16.5l15.6-9M9.5 4.5L12 7l2.5-2.5M9.5 19.5L12 17l2.5 2.5"/>'),
  // ice: a floe on the water
  ice: ic('<path d="M5 13l3-6h8l3 6z"/><path d="M9 7l1.5 6M14 7l-1 6"/><path d="M2 17c2-1.5 4 1.5 6 0s4 1.5 6 0 4 1.5 6 0"/>'),
  score: ic('<path d="M12 3l2.6 5.6 6 .7-4.5 4.1 1.2 6-5.3-3-5.3 3 1.2-6L3.4 9.3l6-.7z"/>'),
  hunt: ic('<circle cx="12" cy="12" r="4"/><path d="M12 2v3M12 19v3M2 12h3M19 12h3M5 5l2 2M17 17l2 2M5 19l2-2M17 7l2-2"/>'),
  flying: ic('<path d="M3 13l7-1 5-7h2l-2 7 5 1-1 2-5-1-3 5h-2l1-5-7 1z"/>'),
};
const rainNight = (s) => `${md(s)} 12:01–6 am`, rainMorn = (s) => `${md(s)} sunrise–10 am`, rainScore = (s) => `${md(s)} 12:01–10 am`;   // every rain amount names its day and hours
function flyReason(d, win) {
  const at = win ? `, ${win}` : "";
  const from = d.wind_to != null ? compass((d.wind_to + 180) % 360) : null;
  const kmh = d.wind_speed != null ? Math.round(d.wind_speed * 3.6) : null;
  const wind = from ? ` from ${from}, ${kmh} km/h` : "";
  const pr = d.precip, tw = d.tailwind;
  if (d.flying === "Poor") {
    // name every cause: headwind (3 m/s or more against the SSE flight line) and/or 2 mm or more of rain or snow
    const why = [];
    if (tw != null && tw <= -3) why.push(`headwind${wind}`);
    if (pr != null && pr >= 2) why.push(`${pr.toFixed(1)} mm of rain or snow${at}`);
    if (!why.length) why.push(`headwind${wind}`);
    return `Poor, ${why.join(" and ")}${why[0].startsWith("headwind") || !wind ? "" : ` (wind${wind}, ${tw != null && tw >= 3 ? "a tailwind" : "a crosswind"})`}`;
  }
  if (d.flying === "Good") return `Good, tailwind${wind}, dry${pr != null ? ` (${pr.toFixed(1)} mm${at})` : ""}`;
  if (d.flying === "Fair") {
    if (pr != null && pr >= 0.2 && tw != null && tw >= 3) return `Fair, tailwind${wind} but a little rain or snow (${pr.toFixed(1)} mm${at})`;
    return `Fair, ${kmh != null && kmh < 11 ? "light wind" : "crosswind"}${wind}${pr != null && pr >= 0.2 ? `, ${pr.toFixed(1)} mm of rain or snow${at}` : ""}`;
  }
  return "–";
}
const SCORE_TIP = "Rule of thumb, not yet tested against hunts.";
const BIRDS_TIP = "Birds around: how many birds are usually still migrating this week of the fall (30 years of radar, peak week = 1.0, never below 0.3). Read later in falls with little snow and ice up north. The outlook is for comparison only; the push level still comes from the push model, which tested better.";
const SETUP_TIP = "How strongly the weather up north looks like past push fronts. It doesn't include local hunting wind; see Flying.";
const RADAR_TIP = "Few December pushes in 30 years of radar, so this stays low. Front strength shows how push-like the weather is.";
const HELD_TIP = () => { const H = (DATA.score_rules || {}).held || {};
  return `Held up: a strong front up north (Front ${H.front_min}+), but bad weather here: ${H.rain_full_day_mm} mm or more of rain or snow over the day (6 am to 6 am), ` +
    `a head- or crosswind gale in the hunt morning, or Poor flying the night before. Its birds carry to the first day with Fair or Good morning flying and a dry morning, ` +
    `within ${H.max_days} days: ${Math.round(H.share * 100)}% of its front points, fading ${(H.fade || []).map((f) => Math.round(f * 100) + "%").join(", ")} by days waited. ` +
    `Tuned on 30 years of radar: the first clear night after a blocked front was about ${(1 + (H.share || 0)).toFixed(1)}× a usual one.`; };
const heldTag = (d, long) => d && d.held_up ? `<span class="heldtag" title="${esc(HELD_TIP())}">held up${long && d.held_why ? ` (${esc(d.held_why)})` : ""}</span>` : "";
function huntShort(d) {
  if (d.hunt_score == null) return "Not enough data to score this day.";
  const why = d.hunt_score_why || "";
  const fn = (d.fly_night || {}).flying, fdy = (d.fly_day || {}).flying;
  if (/Gale:/.test(why)) { const m = why.match(/from (\w+) 750 m up/); return `${m ? m[1] + " gale" : "Gale"} on the hunt day: birds unlikely to fly well.`; }
  const parts = [];
  const f = d.setup;
  if (late(d)) parts.push(f == null ? "Front unknown" : f >= 7 ? `Strong front (${f}/10)` : f >= 4 ? `Moderate front (${f}/10)` : `Weak front (${f}/10)`);
  else parts.push(`Push ${d.level} (${pct(d.chance)})`);
  const poor = [fn, fdy].filter((x) => x === "Poor").length, good = [fn, fdy].filter((x) => x === "Good").length;
  parts.push(poor === 2 ? "but Poor flying night and day" : poor === 1 ? "but Poor flying for part of it" : good ? "with flyable winds" : "with Fair flying");
  const extra = [];
  if (d.held_carry > 0 && d.held_from) extra.push(`held-up birds from ${d.held_from}`);
  if (d.cold_front) extra.push("a cold front behind it");
  if (/morning wind from \w+ \d+ km\/h \+1/.test(why)) extra.push("a good morning wind");
  if (/rain or snow, [^·]*12:01–10 am −1/.test(why)) extra.push("a wet morning");
  if (/strong morning wind/.test(why)) extra.push("a strong wind from a bad direction");
  const cap = f != null && d.hunt_score >= Math.min(10, f + 2) && f + 2 < 10 ? ` Front ${f} limits the score to ${f + 2}.` : "";
  return parts.join(" ") + (extra.length ? `, plus ${extra.join(", ")}` : "") + "." + cap;
}
const GOLD_TIP = "Perfect setup: everything lines up.";
// Gold: 10/10 with Front 9+ = gold border, glow and duck; 9/10 (or 10/10 with a weaker front) = thin gold border.
const isGold10 = (v, f) => v != null && v >= 10 && f != null && f >= 9;
const goldCls = (v, f) => v == null ? "" : isGold10(v, f) ? "gold10" : v >= 9 ? "gold9" : "";
const goldDuck = (v, f) => isGold10(v, f) ? `<span class="goldduck" title="${GOLD_TIP}">${DUCK_SVG(12)}</span>` : "";
const LATE_NOTE_TIP = "Late season: based on weather setup, not the calendar. Front × 0.6, flying, cold front flag and hunt-morning wind. Rule of thumb, not yet tested against hunts.";
const LATE_TIP = () => `Late season (from ${DATA.late_label || "Dec 8"}): the radar has almost no pushes after early December, so Front strength is the headline number.`;
const isLate = (s) => { const L = DATA.late_start || [12, 8]; const [, m, d] = s.split("-").map(Number); return m >= L[0] && (m > L[0] || d >= L[1]); };
const late = (d) => d && d.setup != null && isLate(d.date);
const setupCls = (v) => v == null ? "" : v <= 3 ? "S-grey" : v <= 6 ? "S-amber" : "S-green";
const lateTag = () => `<span class="latetag" title="${esc(LATE_TIP())}">Late season</span>`;
const radarSmall = (d) => `<span class="radarsmall" title="${esc(RADAR_TIP)}">Radar push chance: ${esc(pct(d.chance))}</span>`;
const scoreCls = (v) => v == null ? "" : v <= 3 ? "red" : v <= 6 ? "amber" : "green";
const scorePill = (v) => v == null ? "–" : `<span class="hscore ${scoreCls(v)}" title="${SCORE_TIP}">${v}/10</span>`;
// small arrow for an actual forecast wind: points the way the air moves
const WIND_TIP = "Arrow shows where the wind is blowing to.";
const windArrow = (toDeg) => toDeg == null ? "" :
  `<span class="warrow" title="${WIND_TIP}"><svg width="14" height="14" viewBox="0 0 22 22" aria-label="${WIND_TIP}" style="transform:rotate(${Math.round(toDeg)}deg)">` +
  `<path d="M11 2 L17 12 H13 V20 H9 V12 H5 Z" fill="currentColor"/></svg></span>`;
const huntMorning = (d) => d.hunt_wind_kmh == null ? "–" :
  `wind from ${compass(d.hunt_wind_from)}, ${d.hunt_wind_kmh} km/h, ${(() => { const r = Math.round(d.hunt_temp); return (r < 0 ? "−" : "") + Math.abs(r); })()} °C` +
  (d.hunt_precip != null ? `, ${d.hunt_precip.toFixed(1)} mm rain or snow, ${rainScore(d.date)}` : "");
// short phrases for the one-line summary (Sudbury phrases use Sudbury's own wind, never Simcoe's)
const WIND_WORD = { N: "north", NE: "northeast", E: "east", SE: "southeast", S: "south", SW: "southwest", W: "west" };
function drvPhrase(g, d, cls) {
  const drv = d.driver_date, p = d.pressure_change, t = d.temp_change, ez = d.effect_z || {};
  if (g === "pressure") return p == null ? "pressure" : p <= -1.5 ? `pressure falls at Sudbury ${md(addDays(drv, -3))} → ${md(addDays(drv, -1))}` : p < 1.5 ? `pressure holds steady at Sudbury to ${md(addDays(drv, -1))}` : `pressure rises at Sudbury to ${md(addDays(drv, -1))}`;
  if (g === "cold_drop") return t == null ? "temperatures" : t <= -3 ? `Sudbury turns ${Math.abs(t).toFixed(0)} °C colder by ${md(addDays(drv, 2))}` : t < 0 ? `only a small cold drop at Sudbury by ${md(addDays(drv, 2))}` : `Sudbury stays mild through ${md(addDays(drv, 2))}`;
  if (g === "nw") {
    if (d.nw_next_day >= 1) return `a northwest wind blows at Sudbury on ${md(addDays(drv, 1))}`;
    return d.nw_wind_from != null ? `the wind at Sudbury is ${WIND_WORD[compass(d.nw_wind_from)] || "not northwest"}, not northwest, on ${md(addDays(drv, 1))}` : `no northwest wind at Sudbury on ${md(addDays(drv, 1))}`;
  }
  if (g === "since_front") return d.days_since_front == null ? "front timing" : d.days_since_front >= 30 ? `no strong front since before ${md(addDays(drv, -30))}` : d.days_since_front <= 3 ? `a front just passed on ${md(addDays(drv, -d.days_since_front))}` : `no strong front since ${md(addDays(drv, -d.days_since_front))}`;
  // this group mixes inputs that pull different ways, so describe it by its overall effect, not by "more or less snow"
  if (g === "built_up") return cls === "help" ? "the cold and snow up north help" : "the cold and snow up north weigh against it";
  if (g === "ice") return (ez.ice ?? 0) > 0 ? "there's more lake ice than usual" : "there's little lake ice";
  return cls === "help" ? "the season and temperatures help" : "the season works against it";
}
function summarySentence(d) {
  const eff = d.effects || {}, cap = (x) => x.charAt(0).toUpperCase() + x.slice(1);
  const ent = Object.entries(eff).filter(([, v]) => v != null);
  const helps = ent.filter(([, v]) => v > EFF_EPS).sort((a, b) => b[1] - a[1]).map(([g]) => drvPhrase(g, d, "help"));
  const hurts = ent.filter(([, v]) => v < -EFF_EPS).sort((a, b) => a[1] - b[1]).map(([g]) => drvPhrase(g, d, "hurt"));
  const two = (l) => l.slice(0, 2).join(" and ");
  if (d.level === "Likely" || d.level === "Watch") {
    const end = d.level === "Likely" ? "a strong setup" : "a setup worth watching";
    return helps.length ? `${cap(two(helps))}${hurts.length ? `, though ${hurts[0]}` : ""}, so ${end}.` : `${cap(end)}.`;
  }
  if (helps.length && hurts.length) return `${cap(helps[0])}, but ${hurts[0]}, so a weak setup.`;
  if (hurts.length) return `${cap(two(hurts))}, so a weak setup.`;
  return "Nothing stands out either way, so a quiet day.";
}
const EFF_CHIP_TIP = "The push model's pull from this input, in log-odds: + raises the chance of a push for this day, − lowers it. Shown to 2 decimals.";
function drvRow(icon, label, sub, value, cls, extra, effv) {
  const mark = effv != null && !Number.isNaN(effv)
    ? `<span class="effchip ${effv > EFF_EPS ? "pos" : effv < -EFF_EPS ? "neg" : ""}" title="${EFF_CHIP_TIP}" aria-label="${EFF_WORD[cls] || ""} ${signed(effv, 2)}">${signed(effv, 2)}</span>`
    : `<span class="ddot ${cls}" title="${EFF_WORD[cls] || ""}" aria-label="${EFF_WORD[cls] || ""}"></span>`;
  return `<li class="${extra || ""}"><span class="di">${icon}</span><span class="dl">${label}${sub ? `<span class="small">${sub}</span>` : ""}</span>` +
         `<span class="dv">${value}</span>${mark}</li>`;
}
// Front arrival: an unscored note to check against hunt logs (forecast_today.launch_evenings)
const arrivalWhy = (d) => `A front passes Sudbury in the 24 hours before dusk on ${md(addDays(d.date, -1))}, the evening is colder and the wind aloft is a N or NW tailwind, so birds leaving then could reach Simcoe by this morning.`;
const ARRIVAL_NOTE = "Not part of any score, and unproven: on 30 years of radar this rule did no better than luck. Log what you see.";
// The hunt day's own evening: after both flying windows, so it isn't part of that day's rating
const eveningLine = (d) => { const e = d.evening || {}; if (e.from == null || e.kmh == null) return "";
  const kind = e.tailwind >= 3 ? "tailwind" : e.tailwind <= -3 ? "headwind" : e.kmh < 11 ? "light wind" : "crosswind";
  return `<span class="sub2 fnote feve">${wkd(d.date)} 4 pm–midnight: ${compass(e.from)} ${e.kmh} km/h, ${kind}<br>(for ${wkdLong(addDays(d.date, 1))}; not scored here)</span>`; };
// Held by wind, released: an unscored note to check against hunt logs (forecast_today.wind_release)
const relName = (d) => `Held by ${compass(d.s_release.held_from)} wind, released ${wkdLong(addDays(d.date, -1))} evening`;
const relWhy = (d) => { const r = d.s_release; return `${wkd(addDays(d.date, -2))} 4 pm–midnight: headwind from ${compass(r.held_from)}, ${r.held_kmh} km/h. ` +
  `${wkd(addDays(d.date, -1))} 4 pm–midnight: tailwind from ${compass(r.eve_from)}, ${r.eve_kmh} km/h. 750 m up, shaded-area average.`; };
const REL_NOTE = "Not part of any score. On 30 years of radar, evenings like this had about 1.3× the movement of similar tailwind evenings (all birds, not just waterfowl), but it didn't pick out pushes better. Log what you see.";
function whyHtml(d) {
  const drv = d.driver_date, eff = d.effects || {}, n = d.north || {}, rows = [];
  if (d.cold_front) rows.push(drvRow(`<span class="frontin">${FRONT_SVG(18)}</span>`, "Cold front flag",
    `Sudbury: 5 °C or more colder ${md(drv)} → ${md(addDays(drv, 2))}, NW wind on ${md(addDays(drv, 1))}. Birds often move behind fronts like this. Not part of the push model.`, "On", "help", "flag"));
  if (d.front_arrival) rows.push(drvRow(DRV_ICON.flying, "Front arrival", `${esc(arrivalWhy(d))} ${ARRIVAL_NOTE}`, "Possible", "neutral", "hint"));
  if (d.s_release) rows.push(drvRow(DRV_ICON.flying, esc(relName(d)), `${esc(relWhy(d))} ${REL_NOTE}`, "Possible", "neutral", "hint"));
  if (d.waterfowl_hint) rows.push(drvRow(`<span class="duckin">${DUCK_SVG(20)}</span>`, "Waterfowl hint", "Experimental, not yet reliable.", "On", "neutral", "hint"));
  const p = d.pressure_change, t = d.temp_change;
  rows.push(drvRow(DRV_ICON.pressure, "Pressure falling at Sudbury", `${md(addDays(drv, -3))} → ${md(addDays(drv, -1))}`,
    p == null ? "–" : `${signed(p, 1)} hPa${p <= -1.5 ? ", falling" : p >= 1.5 ? ", rising" : ", steady"}`, effClass(eff.pressure), "", eff.pressure));
  rows.push(drvRow(DRV_ICON.cold_drop, "Cold drop at Sudbury", `${md(drv)} → ${md(addDays(drv, 2))}`,
    t == null ? "–" : `${signed(t, 1)} °C${t > 0 ? ", warmer" : ""}`, effClass(eff.cold_drop), "", eff.cold_drop));
  rows.push(drvRow(DRV_ICON.nw, "NW wind behind the front (night of the push)",
    `NW wind at Sudbury on ${md(addDays(drv, 1))}, after the push night of ${md(drv)} → ${md(addDays(drv, 1))} on the US radars`,
    d.nw_next_day == null ? "–" : (d.nw_next_day >= 1 ? "Yes" : "No") + (d.nw_wind_from != null ? `, from ${compass(d.nw_wind_from)}` : ""), effClass(eff.nw), "", eff.nw));
  const dsf = d.days_since_front;
  rows.push(drvRow(DRV_ICON.since_front, "Last strong front",
    `Sudbury, ${d.front_drop} °C drop with a NW wind${dsf == null ? "" : dsf >= 30 ? "" : ` · ${dsf} day${dsf == 1 ? "" : "s"} before ${md(drv)}`}`,
    dsf == null ? "–" : dsf >= 30 ? `none since before ${md(addDays(drv, -30))}` : md(addDays(drv, -dsf)), effClass(eff.since_front), "", eff.since_front));
  const frost = avg2(n.frost_moosonee, n.frost_geraldton), snow = avg2(n.snow5_days_moosonee, n.snow5_days_geraldton);
  const oct = eff.built_up == null;
  rows.push(drvRow(DRV_ICON.built_up, "Cold and snow built up north", `Moosonee and Geraldton, to ${md(drv)}${oct ? "; not used by the October model" : ""}`,
    frost == null ? "–" : `${Math.round(frost)} frost days · ${snow ? `first 5 cm snow ${Math.round(snow)} days ago` : "no 5 cm snow yet"}`, effClass(eff.built_up), "", eff.built_up));
  rows.push(drvRow(DRV_ICON.ice, "Great Lakes ice", eff.ice == null ? "not used by the October model" : `share of the lakes frozen, ${md(drv)}`,
    n.ice_gl == null ? "–" : `${n.ice_gl.toFixed(n.ice_gl < 10 ? 1 : 0)}%`, effClass(eff.ice), "", eff.ice));
  const fn = d.fly_night || d, fd = d.fly_day || {};
  const flyCls = (f) => f === "Good" ? "help" : f === "Poor" ? "hurt" : "neutral";
  rows.push(drvRow(DRV_ICON.flying, `Flying conditions, ${flyNight(d.date)}`,
    `${md(addDays(d.date, -1))} 6 pm → ${md(d.date)} 6 am, about 750 m up over the shaded area; rain counts from 12:01 am; not part of the push model`,
    windArrow(fn.wind_to) + esc(flyReason(fn, rainNight(d.date))), flyCls(fn.flying), "vstack"));
  rows.push(drvRow(DRV_ICON.flying, `Flying on ${wkdLong(d.date)} morning${d.spot_name ? ` at ${d.spot_name}` : ""}`,
    `${md(d.date)} sunrise${d.sunrise ? ` (${d.sunrise})` : ""} → 10 am, about 750 m up ${d.spot_name ? `at ${d.spot_name}` : "over the shaded area"}; not part of the push model`,
    windArrow(fd.wind_to) + esc(flyReason(fd, rainMorn(d.date))), flyCls(fd.flying), "vstack"));
  rows.push(drvRow(DRV_ICON.hunt, `Hunt morning at ${d.spot_name || "Barrie"}, ground, 6–10 am`, md(d.date), windArrow(d.hunt_wind_from == null ? null : (d.hunt_wind_from + 180) % 360) + esc(huntMorning(d)), "none", "vstack"));
  return rows.join("");
}

// ---------- sun times, shooting hours, less-certain days, species note ----------
// Sunrise and sunset from the standard solar formula (NOAA / Wikipedia "sunrise equation", about 1 minute accurate),
// so they work for any date and spot, offline. Times shown in Ontario time.
const BARRIE_LL = [44.39, -79.69];
function sunTimes(lat, lon, date) {
  const rad = Math.PI / 180, J0 = Date.UTC(+date.slice(0, 4), +date.slice(5, 7) - 1, +date.slice(8, 10), 12) / 864e5 + 2440587.5;
  const n = Math.round(J0 - 2451545.0 + 0.0008), Js = n - lon / 360;
  const M = (357.5291 + 0.98560028 * Js) % 360, C = 1.9148 * Math.sin(M * rad) + 0.02 * Math.sin(2 * M * rad) + 0.0003 * Math.sin(3 * M * rad);
  const lam = (M + C + 180 + 102.9372) % 360, Jt = 2451545.0 + Js + 0.0053 * Math.sin(M * rad) - 0.0069 * Math.sin(2 * lam * rad);
  const sd = Math.sin(lam * rad) * Math.sin(23.4397 * rad), cd = Math.cos(Math.asin(sd));
  const cw = (Math.sin(-0.833 * rad) - Math.sin(lat * rad) * sd) / (Math.cos(lat * rad) * cd);
  if (cw < -1 || cw > 1) return null;
  const w = Math.acos(cw) / rad, toMs = (J) => (J - 2440587.5) * 864e5;
  return { rise: toMs(Jt - w / 360), set: toMs(Jt + w / 360) };
}
const hm = (ms) => new Date(ms).toLocaleTimeString("en-US", { hour: "numeric", minute: "2-digit", timeZone: "America/Toronto" }).replace(" AM", " am").replace(" PM", " pm");
function shootInfo(lat, lon, date) {
  const t = sunTimes(lat, lon, date); if (!t) return null;
  const m = (DATA.shoot_minutes || 30) * 60e3;
  return { start: hm(t.rise - m), end: hm(t.set + m), sunrise: hm(t.rise), sunset: hm(t.set) };
}
const SHOOT_TIP = () => `Legal shooting hours for migratory game birds: ${DATA.shoot_minutes || 30} minutes before sunrise to ${DATA.shoot_minutes || 30} minutes after sunset (federal rule). Check the regulations for your zone.`;
function shootLine(d) {
  const s = pickedSpot(), ll = s && d.spot_name ? [+s.lat, +s.lon] : BARRIE_LL, where = s && d.spot_name ? s.name : "Barrie";
  const k = shootInfo(ll[0], ll[1], d.date);
  return k ? `<span title="${esc(SHOOT_TIP())}">Shoot ${k.start} – ${k.end} · Sunrise ${k.sunrise} · Sunset ${k.sunset}</span> <span class="sub">(${esc(where)})</span>` : "";
}
const FAR_TIP = "Forecasts more than 4 days out change often.";
const isFar = (d) => d && d.days_ahead != null && d.days_ahead >= (DATA.far_days || 5);
const farTag = (d) => isFar(d) ? `<span class="fartag" title="${FAR_TIP}">less certain</span>` : "";
const SPECIES_TIP = "Rule of thumb from the date, Front strength, the cold front flag and the hunt-morning temperature. Early birds (teal, wood ducks) follow the calendar; late birds (mallards, black ducks, Canada geese, divers) follow cold and fronts.";
function speciesNote(d) {
  const md = d.date.slice(5), T = d.hunt_temp, fl = !!d.cold_front, f = d.setup;
  for (const r of DATA.species_rules || []) {
    if (r.from && md < r.from) continue;
    if (r.to && md > r.to) continue;
    if (r.front_min != null && !((f != null && f >= r.front_min) || (r.or_flag && fl))) continue;
    if (r.temp_max != null && !(T != null && T <= r.temp_max)) continue;
    if (r.temp_min != null && !(T != null && T >= r.temp_min)) continue;
    return r.text;
  }
  return "";
}
const expectHtml = (d) => { const t = speciesNote(d); return t ? `<b>What to expect:</b> ${esc(t)} <span class="rot" title="${esc(SPECIES_TIP)}">rule of thumb</span>` : ""; };

// ---------- day view ----------
let curIdx = 0;
function show(i) {
  curIdx = i;
  const A = DATA.days[i], d = effDay(A, i);
  $("scorefor").textContent = `Hunt score at ${spotLabel()}`;
  $("dayTitle").innerHTML = esc(`${nice(d.date, true)}${d.days_ahead === 0 ? " (today)" : ` (in ${d.days_ahead} day${d.days_ahead > 1 ? "s" : ""})`}`) + goldDuck(d.hunt_score, d.setup) + farTag(d);
  $("shoot").innerHTML = shootLine(d);
  $("expect").innerHTML = expectHtml(d);
  const L = late(d);
  { const hp = $("huntpill");
    hp.textContent = d.hunt_score == null ? "Hunt –" : `Hunt ${d.hunt_score}/10`;
    hp.className = "hpill " + scoreCls(d.hunt_score) + " " + goldCls(d.hunt_score, d.setup);
    hp.title = (isGold10(d.hunt_score, d.setup) ? GOLD_TIP + " " : "") + SCORE_TIP;
    $("huntwhy").textContent = huntShort(d);
    $("hsbreak").textContent = d.hunt_score_why || "not enough data for this day"; }
  const wc = document.querySelector(".whycard"); wc.classList.remove("gold10", "gold9"); if (goldCls(d.hunt_score, d.setup)) wc.classList.add(goldCls(d.hunt_score, d.setup));
  wc.title = isGold10(d.hunt_score, d.setup) ? GOLD_TIP : "";
  { const fp = $("frontpill");
    fp.textContent = d.setup == null ? "Front –" : `Front ${d.setup}/10`; fp.className = "pill " + setupCls(d.setup); fp.title = SETUP_TIP;
    const yp = $("flypill"), fl = worseFly((d.fly_night || {}).flying, (d.fly_day || {}).flying);
    yp.textContent = `Flying: ${flyBoth(d)}`; yp.className = "pill fly-" + (fl || "none");
    yp.title = `Night before: ${md(addDays(d.date, -1))} 6 pm to ${md(d.date)} 6 am, shaded area. Morning: sunrise to 10 am, ${d.spot_name || "shaded area"}. Wind about 750 m up. The colour shows the worse of the two.`;
    $("herofront").innerHTML = (d.cold_front ? `<span class="cfbadge" title="Strong cold front up north: Sudbury 5 °C or more colder over 2 days with a NW wind. Birds often move behind fronts like this, especially late in the season. Not part of the push model; log what you see."><span class="cfi">${FRONT_SVG(16)}</span>Cold front flag</span>` : "") + (d.front_arrival ? ` <span class="arrbadge" title="${esc(arrivalWhy(d))} ${ARRIVAL_NOTE}">Front arrival possible (not scored)</span>` : "") +
      (d.s_release ? ` <span class="arrbadge" title="${esc(relWhy(d))} ${REL_NOTE}">${esc(relName(d))} (not scored)</span>` : ""); }
  $("level").style.display = L ? "none" : "";
  if (L) {
    $("chance").innerHTML = lateTag();
    $("mult").innerHTML = radarSmall(d) + (d.multiple != null ? ` · ${d.multiple.toFixed(1)}× normal for the date` : "");
  } else {
    $("chance").textContent = pct(d.chance);
    $("level").textContent = d.level;
    $("level").className = "pill " + d.level;
    $("level").title = "";
    $("mult").textContent = d.multiple != null ? `${d.multiple.toFixed(1)}× normal for the date (normal ${pct(d.normal)})` : "No normal chance for this date.";
  }
  { const old = document.getElementById("heldwhy"); if (old) old.remove();
    if (d.held_up) $("level").insertAdjacentHTML("afterend", `<span id="heldwhy">${heldTag(d, true)}</span>`); }
  $("summary").textContent = summarySentence(d);
  $("setup").innerHTML = d.setup == null ? "" : `<span title="${SETUP_TIP}">Front strength: how strongly the weather up north looks like past push fronts</span>`;
  if (d.setup != null && d.birds != null && d.outlook != null)
    $("setup").innerHTML += `<br><span title="${BIRDS_TIP}">Front ${d.setup}/10 × Birds around ${Number(d.birds).toFixed(1)} → Outlook ${d.outlook}/10</span>` +
      (d.birds_shift > 0 ? ` <span class="muted">(read ${Math.round(d.birds_shift)} days earlier: little snow and ice up north)</span>` : "");
  const S1 = addDays(d.date, 1), D1 = addDays(d.driver_date, 1);
  $("basis").textContent = L
    ? `${wkdLong(d.date)}'s front strength: how much the weather up north looks like past push setups for birds moving through Simcoe on ${wkdLong(d.date)}, ` +
      `if birds are still around (weather behind the push the US radars would see ${wkd(d.driver_date)} night → ${wkd(D1)}).`
    : `${wkdLong(d.date)}'s rating: chance birds move through Simcoe on ${wkdLong(d.date)}, ahead of the front up north ` +
      `(based on the push the US radars see ${wkd(d.driver_date)} night → ${wkd(D1)}).`;
  $("whyfoot").textContent = `Timing: ${wkd(d.date)}'s rating comes from the push the US radars would see ${md(d.driver_date)} night → ${md(D1)}. ` +
    `Birds pass Simcoe about a day before that, ${wkd(d.date)} night → ${wkd(S1)}, so the weather up north behind the push can be dated after your hunt day. ` +
    `Flying conditions cover the night before your hunt day (6 pm–6 am) and the hunt morning (sunrise–10 am; the badge shows the worse); the Barrie row is the hunt morning.`;
  $("regional").textContent = `Regional radar chance for ${nice(d.date)}: ${pct(d.regional_chance)} (${d.regional_level}).`;
  $("why").innerHTML = whyHtml(d);
  const duck = $("duck"); if (duck) duck.style.display = d.waterfowl_hint ? "" : "none";
  const fb = $("frontbadge"); if (fb) fb.style.display = d.cold_front ? "" : "none";
  if ($("flybadge")) {
    const row = (w, name, when) => `<div class="fwin"><span class="arrow" title="Arrow shows where the wind is blowing to." style="background:${COLORS[w.flying] || "#e6e6e6"};color:${w.flying === "Good" ? "#fff" : "#191919"}">` +
      (w.wind_to != null ? `<svg width="19" height="19" viewBox="0 0 22 22" aria-hidden="true" style="transform:rotate(${w.wind_to}deg)"><path d="M11 2 L17 12 H13 V20 H9 V12 H5 Z" fill="currentColor"/></svg>` : "") +
      `</span><span>${name}: ${w.flying || "–"}<span class="sub2">${w.wind_to != null ? `${compass((w.wind_to + 180) % 360)} ${Math.round(w.wind_speed * 3.6)} km/h · ` : ""}${when}</span></span></div>`;
    $("flybadge").innerHTML = row(A.fly_night || {}, "Night before", `${wkd(addDays(A.date, -1))} 6 pm–${wkd(A.date)} 6 am`) +
      row(A.fly_day || {}, "Morning", `${wkd(A.date)} sunrise–10 am`) + eveningLine(A) + `<span class="sub2 fnote">Wind 750 m up, shaded-area average</span>`;
    $("flybadge").title = `Flying conditions for ${wkdLong(A.date)}. ` + [...new Set([(A.fly_night || {}).flying, (A.fly_day || {}).flying])].filter(Boolean).map((x) => `${x}: ${FLY_DESC[x]}.`).join(" ");
  }
  document.querySelectorAll("#flystrip span").forEach((b, k) => b.style.outline = k === i ? "1px solid #191919" : "");
  document.querySelectorAll("#strip button").forEach((b, k) => b.classList.toggle("sel", k === i));
  if (pushPath) { const c = COLORS[d.level] || COLORS.Low; pushPath.setAttribute("fill", c); pushPath.setAttribute("stroke", c); }
  $("pushlabel").textContent = L ? `Forecast area: Front ${d.setup}/10 (late season), radar push chance ${pct(d.chance)}; flying: ${flyBoth(A)}`
    : `Forecast area: push ${d.level} ${pct(d.chance)}; flying: ${flyBoth(A)}`;
  renderPins();
  declutter();                                                   // badges change size per day
}

// ---------- Forecast: header subtitle and the three cards under the map (data already in the page only) ----------
const F_ICO = {
  north: '<svg width="22" height="22" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"><path d="M12 2v20M4.9 7l14.2 10M19.1 7 4.9 17"/><path d="M9 3.5 12 6l3-2.5M9 20.5 12 18l3 2.5"/></svg>',
  hist: '<svg width="22" height="22" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"><path d="M4 20h16"/><path d="M6 16v-5M10 16V6M14 16v-8M18 16v-3"/></svg>',
  season: '<svg width="22" height="22" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"><rect x="3" y="5" width="18" height="16" rx="2"/><path d="M3 10h18M8 3v4M16 3v4"/><circle cx="12" cy="15" r="1.5" fill="currentColor"/></svg>',
};
const tC = (v) => v == null ? "–" : `${v < 0 ? "−" : ""}${Math.abs(Math.round(v))}`;
const mmdd = (s) => `${MON0[+s.slice(0, 2) - 1]} ${+s.slice(3, 5)}`;
const weekRange = (a, b) => a.slice(0, 2) === b.slice(0, 2) ? `${mmdd(a)}–${+b.slice(3, 5)}` : `${mmdd(a)}–${mmdd(b)}`;
function fSubtitle() {
  const b = DATA.built_at; if (!b || !$("fsub")) return;
  const t = new Date(b);
  $("fsub").textContent = `Push outlook for Simcoe County · updated ${t.toLocaleDateString("en-US", { weekday: "short" })} ` +
    t.toLocaleTimeString("en-US", { hour: "numeric", minute: "2-digit" }).replace(" AM", " am").replace(" PM", " pm");
}
function nwOnDate(date) {                     // daily dominant NW wind at Sudbury on this date, from any day's driver inputs
  let r = null;
  for (const d of DATA.days) if (d.driver_date && addDays(d.driver_date, 1) === date && d.nw_next_day != null) r = d.nw_next_day >= 1;
  return r;
}
function renderNorth() {
  const box = $("fnorth"); if (!box) return;
  const days = DATA.days.filter((d) => d.days_ahead != null && d.days_ahead <= 4 && d.wx && d.wx.sudbury_tmax != null).slice(0, 5);
  const d0 = DATA.days[0] || {}, n = d0.north || {}, NN = DATA.north_normals || [], last = NN[NN.length - 1];
  let chart = "";
  if (days.length) {
    const W = 300, H = 150, top = 22, bot = 112, lo = Math.min(...days.map((d) => d.wx.sudbury_tmin)) - 2, hi = Math.max(...days.map((d) => d.wx.sudbury_tmax)) + 2;
    const y = (v) => top + (hi - v) / (hi - lo) * (bot - top), cw = W / days.length;
    let g = "";
    if (lo < 0 && hi > 0) g += `<line x1="0" x2="${W}" y1="${y(0)}" y2="${y(0)}" stroke="#A9D4F0" stroke-dasharray="3 3"/>`;
    days.forEach((d, k) => {
      const cx = cw * k + cw / 2, w = d.wx, nw = nwOnDate(d.date);
      g += `<g><title>${nice(d.date)} at Sudbury: high ${tC(w.sudbury_tmax)} °C, low ${tC(w.sudbury_tmin)} °C${nw == null ? "" : nw ? ", NW wind (daily dominant)" : ", no NW wind"}</title>` +
           `<rect x="${cx - cw / 2 + 2}" y="0" width="${cw - 4}" height="${H}" fill="transparent"/>` +
           `<rect x="${cx - 5}" y="${y(w.sudbury_tmax)}" width="10" height="${Math.max(4, y(w.sudbury_tmin) - y(w.sudbury_tmax))}" rx="5" fill="#6d9fc9"/>` +
           `<text class="lab" x="${cx}" y="${y(w.sudbury_tmax) - 5}" text-anchor="middle">${tC(w.sudbury_tmax)}°</text>` +
           `<text x="${cx}" y="${y(w.sudbury_tmin) + 13}" text-anchor="middle">${tC(w.sudbury_tmin)}°</text>` +
           `<text class="lab" x="${cx}" y="${H - 22}" text-anchor="middle">${wkd(d.date)}</text>` +
           (nw ? `<g transform="translate(${cx - 15} ${H - 16})"><rect width="30" height="15" rx="7.5" fill="#2F4A3A"/><text x="15" y="11" text-anchor="middle" style="fill:#F7F5F0;font-weight:800;font-size:9.5px">NW</text></g>` : "") +
           `</g>`;
    });
    chart = `<svg class="fchart" viewBox="0 0 ${W} ${H}" role="img" aria-label="Sudbury daily high and low for the next ${days.length} days, with NW wind days marked">${g}</svg>`;
  }
  const a30 = n.sudbury_anom30;
  const tag = (cls, txt, tip) => `<span class="vsn ${cls}" title="${esc(tip)}">${txt}</span>`;
  const na = tag("na", "no normal on file", "No 1996–2025 average for this measure is in the app's files, so none is shown.");
  const snowRow = (name, k, cur, mean) => {
    const v = n[k];
    const txt = v == null ? "–" : v > 0 ? `${Math.round(v)} days ago` : "not yet";
    const t2 = last && cur != null ? tag(cur < mean * 0.8 ? "low" : cur > mean * 1.2 ? "high" : "", `${Math.round(cur)} cm deep vs ${Math.round(mean)} cm normal`,
      `Snow depth at ${name} on ${md(last.date)}: ${cur} cm; 1996–2025 average for that date ${mean} cm (step 18 log).`) : "";
    return `<li><b>${name}: first 5 cm of snow</b><span class="fval">${txt}</span>${na}${t2}</li>`;
  };
  const rows = [];
  rows.push(`<li><b>Sudbury, last 30 days</b><span class="fval">${a30 == null ? "–" : `${signed(a30, 1)} °C`}</span>` +
    (a30 == null ? "" : tag(a30 > 0.5 ? "warm" : a30 < -0.5 ? "cold" : "", `${a30 > 0.5 ? "warmer than" : a30 < -0.5 ? "colder than" : "near"} normal`, `Sudbury's mean temperature over the 30 days to ${md(d0.driver_date || d0.date)}, compared with normal for those dates.`)) + `</li>`);
  rows.push(snowRow("Moosonee", "snow5_days_moosonee", last && last.moos, last && last.moos_mean));
  rows.push(snowRow("Geraldton", "snow5_days_geraldton", last && last.ger, last && last.ger_mean));
  rows.push(`<li><b>Great Lakes ice</b><span class="fval">${n.ice_gl == null ? "–" : `${n.ice_gl.toFixed(n.ice_gl < 10 ? 1 : 0)}%`}</span>` +
    (last ? tag(last.ice < last.ice_mean * 0.8 ? "low" : last.ice > last.ice_mean * 1.2 ? "high" : "", `${last.ice}% vs ${last.ice_mean.toFixed(1)}% normal`,
      `Great Lakes ice cover on ${md(last.date)}: ${last.ice}%; 1996–2025 average for that date ${last.ice_mean}% (step 18 log).`) : na) + `</li>`);
  box.innerHTML = shHead(F_ICO.north, "Up north right now", "Sudbury next 5 days, snow and ice") + `<div class="shbody">` + chart +
    `<div class="fkey"><span><i class="bar" style="background:#6d9fc9"></i>Sudbury high to low</span><span><i style="background:#2F4A3A"></i>NW wind day (daily dominant)</span><span><i class="bar" style="background:#A9D4F0;height:2px"></i>0 °C</span></div>` +
    `<ul class="frows">${rows.join("")}</ul>` +
    `<p class="small muted" style="margin:8px 0 0">Snow and ice normals are 1996–2025 averages${last ? `, latest on file ${md(last.date)}` : ""}. Days since the first 5 cm of snow have no normal on file.</p></div>`;
}
// weekly radar push counts: same x axis (Oct 1 = day 0 to Dec 31 = day 91) for the history and season charts
const F_W = 320, F_PL = 4, F_PR = 4, F_DAYS = 92;
const fx = (doff) => F_PL + doff / F_DAYS * (F_W - F_PL - F_PR);
const seasonOff = (date) => (new Date(date + "T12:00:00") - new Date(date.slice(0, 4) + "-10-01T12:00:00")) / 864e5;
function histPeaks(w) {
  const n = w.map((x) => x.n), mx = Math.max(...n); if (!mx) return [];
  const grow = (i, cut, ban) => { let a = i, b = i; while (a > 0 && n[a - 1] >= cut && !ban(a - 1)) a--; while (b < n.length - 1 && n[b + 1] >= cut && !ban(b + 1)) b++; return [a, b]; };
  const i0 = n.indexOf(mx), p1 = grow(i0, mx * 0.75, () => false), out = [p1];
  const near = (k) => k >= p1[0] - 1 && k <= p1[1] + 1;
  let i2 = -1; n.forEach((v, k) => { if (!near(k) && (i2 < 0 || v > n[i2])) i2 = k; });
  if (i2 >= 0 && n[i2] >= mx * 0.6) out.push(grow(i2, n[i2] * 0.75, near));
  return out.sort((x, y) => x[0] - y[0]);
}
// birds seen as a number: None 0, Low 1, Med 2, High 3, Extremely high 4; an Other count is 4, or 5 if over 500
const SEEN_NUM = { None: 0, Low: 1, Med: 2, Medium: 2, High: 3, "Extremely high": 4 };
function seenNum(r) {
  const one = (lvl, cnt) => { const c = cnt === "" || cnt == null ? NaN : +cnt;
    if (!Number.isNaN(c) && c > 0) return c > 500 ? 5 : 4;
    return lvl in SEEN_NUM ? SEEN_NUM[lvl] : null; };
  const a = one(r.ducks, r.ducks_count), b = one(r.geese, r.geese_count);
  return a == null && b == null ? 0 : Math.max(a ?? 0, b ?? 0);
}
const FS_SW = (st) => `<i class="fsw" style="${st}"></i>`;
const FSEASON_HOWTO = `<div class="fhowto"><b>How to read this</b><p>This chart compares this season with history. ` +
  `The shaded bars ${FS_SW("background:#9CCB8A;opacity:.7;border-radius:2px")} show how often big pushes happened on each date over the past 30 years, ` +
  `and the bold line ${FS_SW("background:#2F4A3A;height:3px;width:14px;border-radius:2px")} is the smoothed average of the last 10 years. ` +
  `The dots ${FS_SW("background:#E8A05A;border-radius:50%")} ${FS_SW("background:#fff;box-shadow:0 0 0 1.5px #1f4e79;border-radius:50%")} are your own hunts and scouts, placed by how many birds you saw (higher dot = more birds). ` +
  `Gold dots ${FS_SW("background:#d4a514;box-shadow:0 0 0 1.5px #8a6a00;border-radius:50%")} are days your group limited out. ` +
  `Once a month has 4 or more logged days, a trend line ${FS_SW("background:#b86d24;height:3px;width:14px;border-radius:2px")} joins them, ` +
  `so you can see whether this season is running early, late or on track compared with the average.</p></div>`;
const TREND_MIN_DAYS = 4;   // a month's trend line needs this many logged days (hunts and scouts, one per date)
const SEEN_WORD = ["None", "Low", "Med", "High", "Extremely high", "Over 500"];
function renderHist() {
  const box = $("fhist"); if (!box) return;
  const top = (DATA.history && DATA.history.top) || [];
  const head = shHead(F_ICO.hist, "Push history", "Biggest push nights on record");
  if (!top.length) { box.innerHTML = head + `<div class="shbody"><p class="sub">No push records were found.</p></div>`; return; }
  const mx = Math.max(...top.map((t) => t.tot));
  const dt = (s) => new Date(s + "T12:00:00").toLocaleDateString("en-US", { month: "short", day: "numeric", year: "numeric" });
  box.innerHTML = head + `<div class="shbody"><ol class="ftop10">` + top.map((t, k) =>
    `<li title="${dt(t.date)}: strength ${Math.round(t.tot)} (how far above normal the night was, added up across the region)"><span class="frk">${k + 1}</span>` +
    `<span class="fdt">${dt(t.date)}</span><span class="fbar" aria-label="strength ${Math.round(t.tot / mx * 100)}% of the biggest"><i style="width:${(t.tot / mx * 100).toFixed(1)}%"></i></span></li>`).join("") +
    `</ol><p class="fcap">The biggest pushes from 30 years of records.</p></div>`;
}
function renderFSeason() {
  const box = $("fseason"); if (!box) return;
  const Hs = DATA.history, yr = DATA.days.length ? DATA.days[0].date.slice(0, 4) : String(new Date().getFullYear());
  const ents = load().filter((r) => r.date && r.date >= `${yr}-10-01` && r.date <= `${yr}-12-31`).sort((a, b) => a.date.localeCompare(b.date));
  const hunts = ents.filter((r) => !isScout(r)), scouts = ents.filter(isScout);
  const W = 360, H = 210, L = 30, R = 30, T = 28, B = H - 22, ND = 92, X = (o) => L + o / ND * (W - L - R);
  let g = "";
  // history: 30-year bars and the smoothed 10-year line, both as pushes per fall in each week (left axis)
  let peaks = [];
  if (Hs) {
    const avg = Hs.weeks.map((w) => w.n / Hs.n_seasons), w10 = (Hs.weeks10 || []).map((n) => n / (Hs.n_seasons10 || 10));
    const sm = w10.map((v, k) => { const a = w10.slice(Math.max(0, k - 1), k + 2); return a.reduce((x, y) => x + y, 0) / a.length; });
    const top = Math.max(0.1, ...avg, ...sm), step = top > 1 ? 0.5 : 0.25, ymax = Math.ceil(top / step) * step, Y = (v) => B - v / ymax * (B - T);
    for (let v = 0; v <= ymax + 1e-9; v += step) g += `<line x1="${L}" x2="${W - R}" y1="${Y(v)}" y2="${Y(v)}" stroke="#eef0ee"/><text x="${L - 4}" y="${Y(v) + 3.5}" text-anchor="end">${v.toFixed(step < 0.5 ? 2 : 1).replace(/\.?0+$/, "") || "0"}</text>`;
    avg.forEach((v, k) => {
      const d0 = 7 * k, d1 = k === 12 ? ND : d0 + 7, x0 = X(d0) + 1, bw = X(d1) - X(d0) - 2, h = B - Y(v), r = Math.min(3, h, bw / 2);
      g += `<g><title>${weekRange(Hs.weeks[k].start, Hs.weeks[k].end)}: ${v.toFixed(2)} pushes per fall (30-year average); ${w10[k].toFixed(1)} over the last 10 falls</title>` +
           `<rect x="${x0}" y="${T}" width="${bw}" height="${B - T}" fill="transparent"/>` +
           (h > 0 ? `<path d="M${x0} ${B} V${Y(v) + r} q0 -${r} ${r} -${r} H${x0 + bw - r} q${r} 0 ${r} ${r} V${B} Z" fill="#9CCB8A" opacity=".6"/>` : "") + `</g>`;
    });
    g += `<path d="${sm.map((v, k) => `${k ? "L" : "M"}${((X(7 * k) + X(k === 12 ? ND : 7 * k + 7)) / 2).toFixed(1)} ${Y(v).toFixed(1)}`).join(" ")}" fill="none" stroke="#2F4A3A" stroke-width="2" stroke-linejoin="round" stroke-linecap="round"/>`;
    g += `<text x="${L - 4}" y="${T - 12}" text-anchor="start" style="font-weight:700">Pushes per fall</text>`;
    peaks = histPeaks(Hs.weeks);
  }
  // right axis: birds seen 0-5
  const Yr = (v) => B - v / 5 * (B - T);
  [0, 1, 2, 3, 4, 5].forEach((v) => { g += `<text x="${W - R + 4}" y="${Yr(v) + 3.5}" style="fill:#b86d24">${v}</text>`; });
  g += `<text transform="translate(${W - 4} ${(T + B) / 2}) rotate(90)" text-anchor="middle" style="fill:#b86d24;font-weight:700">Birds seen (your logs)</text>`;
  g += `<line x1="${L}" x2="${W - R}" y1="${B}" y2="${B}" stroke="#c9cdca"/>`;
  [["Oct", 0], ["Nov", 31], ["Dec", 61]].forEach(([m, d]) => { g += `<line x1="${X(d)}" x2="${X(d)}" y1="${B}" y2="${B + 4}" stroke="#c9cdca"/><text x="${X(d) + 2}" y="${H - 6}">${m}</text>`; });
  const today = DATA.days.length ? DATA.days[0].date : null, to = today ? seasonOff(today) : -1;
  if (to >= 0 && to <= ND) g += `<line x1="${X(to)}" x2="${X(to)}" y1="${T}" y2="${B}" stroke="#E8A05A" stroke-width="1.5" stroke-dasharray="3 3"/>` +
    `<text x="${X(to) - 3}" y="${T + 9}" text-anchor="end" style="fill:#b86d24;font-weight:800">Today</text>`;
  // this season: daily max birds seen, 7-day rolling average, drawn only for months with 4+ logged days;
  // neighbouring qualifying months join into one line, otherwise the line breaks
  const day = {}; ents.forEach((r) => { const v = seenNum(r); day[r.date] = Math.max(day[r.date] ?? 0, v); });
  const logged = Object.keys(day).sort(), nLog = logged.length;
  const MONTHS = [["10", "Oct", "October"], ["11", "Nov", "November"], ["12", "Dec", "December"]];
  const mDays = Object.fromEntries(MONTHS.map(([m]) => [m, logged.filter((d) => d.slice(5, 7) === m).length]));
  const mOk = (m) => mDays[m] >= TREND_MIN_DAYS;
  let peak = null, anyTrend = false;
  const runs = []; MONTHS.forEach(([m], k) => { if (!mOk(m)) return; if (runs.length && runs[runs.length - 1].end === k - 1) runs[runs.length - 1].end = k; else runs.push({ start: k, end: k }); });
  for (const run of runs) {
    const ms = MONTHS.slice(run.start, run.end + 1).map(([m]) => m), inRun = (d) => ms.includes(d.slice(5, 7));
    const ld = logged.filter(inRun); if (!ld.length) continue;
    let path = "";
    for (let d = ld[0]; d <= ld[ld.length - 1]; d = addDays(d, 1)) {
      const vals = []; for (let k = -3; k <= 3; k++) { const e = addDays(d, k), v = day[e]; if (v != null && inRun(e)) vals.push(v); }
      if (!vals.length) continue;
      const v = vals.reduce((a, b) => a + b, 0) / vals.length;
      path += `${path ? "L" : "M"}${X(seasonOff(d)).toFixed(1)} ${Yr(v).toFixed(1)} `;
      if (!peak || v > peak[1]) peak = [d, v];
    }
    if (path) { anyTrend = true;
      g += `<path d="${path}" fill="none" stroke="#b86d24" stroke-width="2.5" stroke-linejoin="round" stroke-linecap="round"><title>This season: birds seen, 7-day rolling average of your daily highest (${MONTHS.slice(run.start, run.end + 1).map((x) => x[2]).join(" and ")})</title></path>`; }
  }
  const stack = {};
  for (const r of ents) {
    const v = seenNum(r), k = stack[r.date] = (stack[r.date] || 0) + 1, cx = X(seasonOff(r.date)) + (k - 1) * 4.5, cy = Yr(v);
    const sc = isScout(r), gold = !sc && limitCheck(r).on;
    g += `<circle cx="${cx}" cy="${cy}" r="${gold ? 5.5 : 4.5}" fill="${sc ? "#fff" : gold ? "#d4a514" : "#E8A05A"}" stroke="${sc ? "#1f4e79" : gold ? "#8a6a00" : "#fff"}" stroke-width="2">` +
         `<title>${nice(r.date)} · ${sc ? "scout" : "hunt"} at ${esc(spotName(r))} · birds seen ${SEEN_WORD[v]}${sc ? "" : ` · ${r.harvested === "" || r.harvested == null ? "harvest not recorded" : `${r.harvested} bird${+r.harvested === 1 ? "" : "s"}`}`}${gold ? " · limited out" : ""}</title></circle>`;
  }
  let cap = "";
  const chips = `<div class="fmchips">` + MONTHS.map(([m, ab, full]) => mOk(m)
      ? `<span class="fmchip ok"><b>${ab}</b> ✓ Trend ready (${mDays[m]} day${mDays[m] === 1 ? "" : "s"})</span>`
      : `<span class="fmchip need">Need ${TREND_MIN_DAYS - mDays[m]} more day${TREND_MIN_DAYS - mDays[m] === 1 ? "" : "s"} in ${full} to show the trend</span>`).join("") + `</div>`;
  if (anyTrend && peak && peaks.length && Hs) {
    const po = seasonOff(peak[0]), mid = ([a, b]) => (7 * a + Math.min(ND, 7 * b + 7)) / 2;
    const near = peaks.reduce((x, y) => Math.abs(mid(y) - po) < Math.abs(mid(x) - po) ? y : x), wk = Math.round((po - mid(near)) / 7);
    const rng = weekRange(Hs.weeks[near[0]].start, Hs.weeks[near[1]].end), pd = peak[0];
    cap = `<p class="fcap">Your birds-seen trend peaked around ${MON0[+pd.slice(5, 7) - 1]} ${+pd.slice(8, 10)}` +
      (wk === 0 ? `, during one of the busiest push weeks on average (${rng}).` : `, ${Math.abs(wk)} week${Math.abs(wk) === 1 ? "" : "s"} ${wk > 0 ? "after" : "before"} one of the busiest push weeks on average (${rng}).`) + `</p>`;
  }
  const sub = ents.length ? `${hunts.length} hunt${hunts.length === 1 ? "" : "s"} · ${scouts.length} scout${scouts.length === 1 ? "" : "s"} since Oct 1` : "Nothing logged this fall yet";
  box.innerHTML = shHead(F_ICO.season, "This season", sub) + `<div class="shbody">` +
    `<svg class="fchart" viewBox="0 0 ${W} ${H}" role="img" aria-label="Average pushes per fall by week, with birds seen in your logs this fall">${g}</svg>` +
    `<div class="fkey"><span><i class="bar" style="background:#9CCB8A;opacity:.7"></i>30-year average</span><span><i class="bar" style="background:#2F4A3A;height:3px;width:14px"></i>Last 10 years, smoothed</span>` +
    (anyTrend ? `<span><i class="bar" style="background:#b86d24;height:3px;width:14px"></i>This season (7-day average)</span>` : "") +
    `<span><i style="background:#E8A05A"></i>Hunt</span><span><i style="background:#d4a514;box-shadow:0 0 0 1.5px #8a6a00"></i>Limited out</span>` +
    `<span><i style="background:#fff;box-shadow:0 0 0 2px #1f4e79"></i>Scout</span></div>` + chips + FSEASON_HOWTO + cap + `</div>`;
}
function initForecastCards() { fSubtitle(); renderNorth(); renderHist(); renderFSeason(); }

function initDays() {
  if (!DATA.days.length) {
    $("dayTitle").textContent = "No forecast days in season (Oct 1 – Dec 31).";
    $("slider").style.display = "none";
    return;
  }
  const s = $("slider");
  s.max = DATA.days.length - 1;
  s.addEventListener("input", () => show(+s.value));
  renderStrip();
  initForecastCards();
  $("strip").addEventListener("click", (e) => { const btn = e.target.closest("button"); const k = btn ? btn.dataset.k : null; if (k != null) { s.value = k; show(+k); } });
  show(0);
}
// strip-button hover text: shooting hours and the species note
function stripExtra(d) {
  const s = pickedSpot(), ll = s && d.spot_name ? [+s.lat, +s.lon] : BARRIE_LL, k = shootInfo(ll[0], ll[1], d.date), sp = speciesNote(d);
  return (k ? `Shoot ${k.start} – ${k.end}, sunrise ${k.sunrise}.` : "") + (sp ? ` Expect: ${sp} (rule of thumb).` : "");
}
// day-tile pieces: morning wind arrow and a rain or snow mark (no cloud data, so no sun icon)
const TILE_RAIN = '<svg width="15" height="15" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round"><path d="M7 15a4 4 0 0 1-.6-8A5.5 5.5 0 0 1 17 7.5a3.8 3.8 0 0 1 .5 7.5z"/><path d="M8 19l-1 2M12 19l-1 2M16 19l-1 2"/></svg>';
const TILE_DRY = '<svg width="15" height="15" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round"><path d="M12 3s6 7 6 11a6 6 0 0 1-12 0c0-4 6-11 6-11z"/><path d="M4 4l16 16"/></svg>';
function tileWx(d) {
  const p = d.fullday_precip; if (p == null) return "";
  return p >= 1 ? `<span title="${p.toFixed(1)} mm of rain or snow, ${md(d.date)} 6 am–${md(addDays(d.date, 1))} 6 am, shaded-area average">${TILE_RAIN}</span>`
                : `<span title="Dry: ${p.toFixed(1)} mm of rain or snow, ${md(d.date)} 6 am–${md(addDays(d.date, 1))} 6 am, shaded-area average">${TILE_DRY}</span>`;
}
function tileWind(d) {
  const from = d.hunt_wind_from != null ? d.hunt_wind_from : (d.wx || {}).simcoe_wind_from, kmh = d.hunt_wind_from != null ? d.hunt_wind_kmh : (d.wx || {}).simcoe_wind_kmh;
  if (from == null) return "";
  return `<span title="${d.hunt_wind_from != null ? `Hunt-morning wind at ${d.spot_name || "Barrie"}, ground,` : `Wind (${DAY_WIND_LAB})`} from ${compass(from)}${kmh != null ? `, ${Math.round(kmh)} km/h` : ""}. ${WIND_TIP}"><svg width="15" height="15" viewBox="0 0 22 22" style="transform:rotate(${Math.round((from + 180) % 360)}deg)"><path d="M11 2 L17 12 H13 V20 H9 V12 H5 Z" fill="currentColor"/></svg></span>`;
}
function tileInner(d) {
  const t = new Date(d.date + "T12:00:00");
  return `<span class="twk">${t.toLocaleDateString("en-US", { weekday: "short" })}</span><span class="tdt">${MON0[t.getMonth()]} ${t.getDate()}</span>` +
    `<span class="tring ${scoreCls(d.hunt_score)}" title="Hunt score ${d.hunt_score ?? "–"}/10. ${late(d) ? LATE_NOTE_TIP : SCORE_TIP}">${d.hunt_score ?? "–"}</span>` +
    `<span class="tmeta">${tileWind(d)}${tileWx(d)}</span>` +
    (d.front_arrival ? `<span class="stn farr" title="${esc(arrivalWhy(d) + " " + ARRIVAL_NOTE)}">Front arrival</span>` : "") +
    (d.s_release ? `<span class="stn farr" title="${esc(relName(d) + ". " + relWhy(d) + " " + REL_NOTE)}">${compass(d.s_release.held_from)} wind release</span>` : "") +
    (d.chance != null && d.chance >= 0.01 ? `<span class="stn" title="Radar push chance">${pct(d.chance)}</span>` : "");
}
function renderStrip() {
  const days = DATA.days.map((d, k) => effDay(d, k));
  $("pickhead").textContent = `Pick a day · Hunt score at ${spotLabel()}`;
  $("strip").innerHTML = days.map((d, k) => late(d)
    ? `<button type="button" class="late ${setupCls(d.setup)} ${goldCls(d.hunt_score, d.setup)} ${isFar(d) ? "far" : ""}" title="${isFar(d) ? FAR_TIP + " " : ""}${isGold10(d.hunt_score, d.setup) ? GOLD_TIP + " " : ""}${esc(nice(d.date))}: ${esc(stripExtra(d))} Front ${d.setup}/10 (late season). Radar push chance: ${pct(d.chance)}. ${esc(RADAR_TIP)} Flying: ${flyBoth(d)}${d.cold_front ? ". Cold front flag" : ""}" data-k="${k}">` + tileInner(d) +
      `${d.cold_front ? `<span class="fmark">${FRONT_SVG(12)}</span>` : ""}${goldDuck(d.hunt_score, d.setup)}${heldTag(d)}</button>`
    : `<button type="button" class="${d.level} ${goldCls(d.hunt_score, d.setup)} ${isFar(d) ? "far" : ""}" title="${isFar(d) ? FAR_TIP + " " : ""}${isGold10(d.hunt_score, d.setup) ? GOLD_TIP + " " : ""}${esc(nice(d.date))}: ${esc(stripExtra(d))} push ${d.level} ${pct(d.chance)}; flying: ${flyBoth(d)}${d.cold_front ? ". Cold front flag" : ""}" data-k="${k}">${tileInner(d)}${d.cold_front ? `<span class="fmark">${FRONT_SVG(12)}</span>` : ""}${goldDuck(d.hunt_score, d.setup)}${heldTag(d)}</button>`).join("");
  $("stripscroll").style.setProperty("--ndays", DATA.days.length);
  const fl = DATA.days.findIndex(late);
  $("latebar").innerHTML = fl < 0 ? "" : DATA.days.map((d, k) => `<span class="${late(d) ? "on" : ""}">${k === fl ? `<b title="${esc(LATE_TIP())}">Late season</b>` : ""}</span>`).join("");
  $("latebar").style.display = fl < 0 ? "none" : "";
  const ff = DATA.days.findIndex(isFar);
  $("farbar").innerHTML = ff < 0 ? "" : DATA.days.map((d, k) => `<span class="${isFar(d) ? "on far" : ""}">${k === ff ? `<b title="${FAR_TIP}">Less certain</b>` : ""}</span>`).join("");
  $("farbar").style.display = ff < 0 ? "none" : "";
  $("flystrip").innerHTML = days.map((d) =>
    `<span class="${d.flying || ""} ${isFar(d) ? "far" : ""}" title="${esc(nice(d.date))}: flying: ${flyBoth(d)} (${esc(flyNight(d.date))}, then sunrise–10 am; colour shows the worse${d.spot_name ? `; morning at ${esc(d.spot_name)}` : ""})"></span>`).join("");
  document.querySelectorAll("#strip button").forEach((b, k) => b.classList.toggle("sel", k === curIdx));
  if (typeof wDayStrip === "function" && wInit) wDayStrip();
}

// ---------- per-spot hunt score: the same rule as forecast_today.hunt_score, recomputed in the browser ----------
// Front strength and the night-before flying window stay area-wide; the hunt-morning flying window (sunrise-10 am,
// ~750 m up), the morning 10 m wind and temperature (6-10 am) and the rain or snow (sunrise-10 am) come from the
// spot's own Open-Meteo forecast.
const SPOTPICK_KEY = "waterfowl_spotpick_v1", SPOTWX_KEY = "waterfowl_spotwx_v1";
const SR = DATA.score_rules || {};
const C8 = ["N", "NE", "E", "SE", "S", "SW", "W", "NW"];
const c8 = (deg) => C8[Math.round((((deg % 360) + 360) % 360) / 45) % 8];
const nn = (v) => v != null && !Number.isNaN(v);
const FLY_ORD = { Poor: 0, Fair: 1, Good: 2 };
let spotPick = "", spotCalc = {}, spotState = {};
function rateFly(tw, pr) {
  if (!nn(tw) || !nn(pr)) return "";
  if (tw <= -SR.poor_head || pr >= SR.poor_mm) return "Poor";
  if (tw >= SR.good_tail && pr < SR.dry_mm) return "Good";
  return "Fair";
}
const worseFly = (n, d) => [n, d].filter(Boolean).reduce((a, b) => (a && FLY_ORD[b] >= FLY_ORD[a] ? a : b), "");
const isGale = (kmh, to) => {   // same rule as forecast_today.is_gale
  if (!(nn(kmh) && nn(to) && kmh > SR.gale_kmh)) return false;
  const cp = c8(to + 180);
  if (SR.gale_tail_ok.includes(cp) && kmh / 3.6 * Math.cos((to - 157.5) * Math.PI / 180) >= SR.good_tail) return false;
  return SR.gale_from.includes(cp);
};
const pyRound = (v) => Math.floor(v + 0.5);
const dayLabel = (s) => { const t = new Date(s + "T12:00:00"); return `${t.toLocaleDateString("en-US", { weekday: "short" })} ${MON0[t.getMonth()]} ${t.getDate()}`; };
function scoreOne(x, date, carry, from) {
  const late = x.late, pp = x.pp;
  if (!nn(pp)) return { score: null, why: "" };
  const fp = SR.fly_points, fn = fp[x.fn] || 0, fd = fp[x.fd] || 0;
  const npoor = (x.fn === "Poor") + (x.fd === "Poor"), fly = fn + fd - SR.poor_penalty * npoor;
  let total = pp + fly;
  const why = [late ? `front strength ${x.setup}/10 → ${pp.toFixed(1)}/6` : `push ${x.level} ${pp.toFixed(1)}/6`,
               `flying ${x.fn || "–"} + ${x.fd || "–"} ${fly >= 0 ? "+" : "-"}${Math.abs(fly).toFixed(0)}/4` + (npoor ? ` (${npoor} Poor −${npoor})` : "")];
  if (carry > 0) { total += carry; why.push(`+${carry.toFixed(1)} held-up birds from ${from}`); }
  if (x.front) { total += 1; why.push("cold front +1"); }
  if (nn(x.wk)) {
    const cp = nn(x.wf) ? c8(x.wf) : "";
    if (["W", "NW", "N"].includes(cp) && x.wk >= SR.wind_kmh[0] && x.wk <= SR.wind_kmh[1] && !(nn(x.setup) && x.setup <= SR.low_front)) { total += 1; why.push(`morning wind from ${cp} ${Math.round(x.wk)} km/h +1`); }
    if (SR.bad_from.includes(cp) && x.wk >= SR.bad_kmh) { total -= 1; why.push(`strong morning wind from ${cp} ${Math.round(x.wk)} km/h −1`); }
  }
  if (nn(x.pr) && x.pr >= SR.wet_mm) { total -= 1; why.push(`${x.pr.toFixed(1)} mm rain or snow, ${dayLabel(date)} 12:01–10 am −1`); }
  let score = Math.min(10, Math.max(0, pyRound(total)));
  if (nn(x.setup)) { const c = Math.min(10, x.setup + SR.ceiling); score = Math.min(score, c); why.push(`Front ${x.setup} limits the score to ${c}`); }
  const dk = nn(x.dws) ? x.dws * 3.6 : null;
  if (isGale(dk, x.dwt)) { score = Math.min(score, SR.gale_cap); why.push(`Gale: birds unlikely to fly well (${Math.round(dk)} km/h from ${c8(x.dwt + 180)} 750 m up on the hunt day, capped at ${SR.gale_cap}/10)`); }
  return { score, why: (late ? SR.late_note + " " : "") + why.join(" · ") };
}
// ov: per-day overrides for DATA.days (null = area values). Past days (DATA.recent) stay area-wide but can carry held-up birds forward.
function computeScores(ov) {
  const rec = (DATA.recent || []).filter((d) => d.hs), D = rec.concat(DATA.days), off = rec.length, n = D.length;
  const X = D.map((d, i) => ({ ...d.hs, ...(ov && i >= off && ov[i - off] ? ov[i - off] : {}) }));
  const flying = X.map((x) => worseFly(x.fn, x.fd));
  const gale = X.map((x) => isGale(nn(x.dws) ? x.dws * 3.6 : null, x.dwt));
  // held-up birds: the same rule as forecast_today.held_up_pass (settings from output/held_up_rule.json)
  const HR = SR.held, held = Array(n).fill(false), hwhy = Array(n).fill(""), carry = Array(n).fill(0), from = Array(n).fill(null);
  const place = (ov && ov.place) || "Simcoe";
  let pending = [];
  for (let j = 0; j < n; j++) {
    const x = X[j], dry = !nn(x.mpr) || x.mpr < HR.dry_morning_mm;
    const clear = (x.fd === "Fair" || x.fd === "Good") && dry && !gale[j];
    pending = pending.filter((i) => j - i <= HR.max_days);
    if (clear && pending.length) {
      let best = 0, bi = null;
      for (const i of pending) {
        const f = j - i - 1 < HR.fade.length ? HR.fade[j - i - 1] : 0, c = HR.share * HR.snow_boost * 0.6 * X[i].setup * f;
        if (c > best) { best = c; bi = i; }
      }
      if (bi != null && best > 0) { carry[j] = best; from[j] = dayLabel(D[bi].date); }
      pending = [];
    }
    if (nn(x.setup) && x.setup >= HR.front_min) {
      const parts = [];
      if (nn(x.full) && x.full >= HR.rain_full_day_mm) parts.push(`rain ${Math.round(x.full)} mm, ${dayLabel(D[j].date)} 6 am–${dayLabel(addDays(D[j].date, 1))} 6 am`);
      if (gale[j]) parts.push(`gale from ${c8(x.dwt + 180)} ${Math.round(x.dws * 3.6)} km/h`);
      if (x.fnh === "Poor") parts.push("Poor night before" + (nn(x.nrain) && x.nrain >= SR.poor_mm ? ` (rain ${Math.round(x.nrain)} mm, ${dayLabel(addDays(D[j].date, -1))} 6 pm–${dayLabel(D[j].date)} 6 am)` : ""));
      if (parts.length) { held[j] = true; hwhy[j] = `${place}: ${parts.join(", ")}`; pending.push(j); }
    }
  }
  return D.slice(off).map((d, k) => { const i = k + off;
    return { ...scoreOne(X[i], d.date, carry[i], from[i]), held_up: held[i], held_why: hwhy[i], held_carry: carry[i] || null, held_from: from[i], flying: flying[i] }; });
}
// Spot forecast -> per-day overrides, the same windows as forecast_today (area_morning, barrie_morning).
function spotOverrides(wx) {
  const H = wx.hourly, sun = {}, byDay = {};
  wx.daily.time.forEach((t, k) => { sun[t] = wx.daily.sunrise[k]; });
  H.time.forEach((t, k) => { (byDay[t.slice(0, 10)] = byDay[t.slice(0, 10)] || []).push(k); });
  const rad = Math.PI / 180;
  return DATA.days.map((d) => {
    const ks = byDay[d.date], sr = sun[d.date];
    if (!ks || !sr) return null;
    const srT = Date.parse(sr), end = Date.parse(`${d.date}T${String(SR.morning_end_h).padStart(2, "0")}:00`);
    let pw = 0, ps = 0, pwTot = 0, n = 0, tw = 0, ue = 0, vn = 0, m = 0, ts = 0, u = 0, v = 0;
    for (const k of ks) {
      const t = Date.parse(H.time[k]), p = H.precipitation[k];
      const ovl = (Math.min(t, end) - Math.max(t - 3600e3, srT)) / 3600e3;
      if (ovl > 0) { pwTot += ovl; if (nn(p)) { ps += p * ovl; pw += ovl; } }
      const ws = H.wind_speed_925hPa[k], wd = H.wind_direction_925hPa[k];
      if (t >= srT && t <= end && nn(ws) && nn(wd)) {
        const to = (wd + 180) % 360; n++;
        tw += ws * Math.cos((to - 157.5) * rad); ue += ws * Math.sin(to * rad); vn += ws * Math.cos(to * rad);
      }
      const hr = +H.time[k].slice(11, 13), tp = H.temperature_2m[k], w10 = H.wind_speed_10m[k], d10 = H.wind_direction_10m[k];
      if (hr >= 6 && hr <= 10 && nn(tp) && nn(w10) && nn(d10) && nn(p)) { m++; ts += tp; u += -w10 * Math.sin(d10 * rad); v += -w10 * Math.cos(d10 * rad); }
    }
    const pr = pwTot > 0 && pw >= 0.99 * pwTot ? ps : null;
    // full day for the held-up check: 06:00 this date -> 06:00 the next (hourly stamps 07:00 .. 06:00)
    const t0 = Date.parse(`${d.date}T06:00`), t1 = t0 + 24 * 3600e3;
    let full = 0, fn_ = 0;
    H.time.forEach((t, k) => { const tt = Date.parse(t); if (tt > t0 && tt <= t1 && nn(H.precipitation[k])) { full += H.precipitation[k]; fn_++; } });
    // hunt-score rain penalty: midnight -> 10:00 (stamps 01:00 .. 10:00, each covering the hour before it)
    let sp = 0, sn = 0;
    for (const k of ks) { const hr = +H.time[k].slice(11, 13); if (hr >= 1 && hr <= SR.morning_end_h && nn(H.precipitation[k])) { sp += H.precipitation[k]; sn++; } }
    const o = { sunrise: sr.slice(11, 16), pr: sn >= SR.morning_end_h ? sp : null, mpr: pr, fdpr: pr, full: fn_ >= 20 ? full : null };
    if (n >= 2) { o.tail = tw / n; o.dwt = (Math.atan2(ue / n, vn / n) / rad + 360) % 360; o.dws = Math.hypot(ue / n, vn / n); }
    o.fd = rateFly(o.tail, pr);
    if (m >= 4) { o.wk = Math.hypot(u / m, v / m) * 3.6; o.wf = (Math.atan2(-u / m, -v / m) / rad + 360) % 360; o.temp = ts / m; }
    return o;
  });
}
const pickedSpot = () => spotPick && loadSpots().find((s) => s.id === spotPick);
const spotLabel = () => { const s = pickedSpot(); return s && spotCalc[s.id] ? s.name : "Simcoe average"; };
function effDay(d, i) {
  const s = pickedSpot(), c = s && spotCalc[s.id];
  if (!c) return d;
  const r = c.days[i], o = c.ov[i];
  if (!r || !o) return { ...d, spot_name: s.name };
  return { ...d, spot_name: s.name, hunt_score: r.score, hunt_score_why: r.why, held_up: r.held_up, held_why: r.held_why, held_carry: r.held_carry, held_from: r.held_from,
           fly_day: { flying: o.fd, tailwind: o.tail ?? null, precip: o.fdpr, wind_to: o.dwt ?? null, wind_speed: o.dws ?? null },
           hunt_wind_from: o.wf ?? null, hunt_wind_kmh: nn(o.wk) ? Math.round(o.wk) : null, hunt_temp: o.temp ?? null,
           hunt_precip: nn(o.pr) ? Math.round(o.pr * 10) / 10 : null, sunrise: o.sunrise };
}
function loadWxCache() { try { return JSON.parse(localStorage.getItem(SPOTWX_KEY) || "{}"); } catch (e) { return {}; } }
function saveWxCache(c) { try { localStorage.setItem(SPOTWX_KEY, JSON.stringify(c)); } catch (e) {} }
async function fetchSpotWx(spot) {
  const q = new URLSearchParams({ latitude: (+spot.lat).toFixed(4), longitude: (+spot.lon).toFixed(4),
    hourly: "wind_speed_925hPa,wind_direction_925hPa,precipitation,temperature_2m,wind_speed_10m,wind_direction_10m",
    daily: "sunrise", past_days: "2", forecast_days: "16", timezone: "America/Toronto", wind_speed_unit: "ms" });
  const res = await fetch(`https://api.open-meteo.com/v1/forecast?${q}`);
  if (!res.ok) throw new Error(`HTTP ${res.status}`);
  const j = await res.json();
  if (!j.hourly || !j.daily) throw new Error("no forecast data");
  return { lat: +spot.lat, lon: +spot.lon, at: new Date().toISOString(), hourly: j.hourly, daily: j.daily };
}
function calcFrom(spot, wx) { const ov = spotOverrides(wx); ov.place = spot.name; spotCalc[spot.id] = { ov, days: computeScores(ov), at: wx.at }; }
function spotNote() {
  const s = spotPick && loadSpots().find((x) => x.id === spotPick), el = $("spotnote");
  el.classList.remove("warn");
  if (!s) { el.textContent = "Area-wide score for the shaded forecast area."; return; }
  const st = spotState[s.id] || "loading";
  const t = spotCalc[s.id] ? new Date(spotCalc[s.id].at).toLocaleTimeString([], { hour: "numeric", minute: "2-digit" }) : "";
  if (st === "loading") el.textContent = spotCalc[s.id] ? `Updating ${s.name}'s forecast… (showing the copy from ${t})` : `Loading ${s.name}'s forecast…`;
  else if (st === "ok") el.textContent = `Spot forecast loaded ${t}: morning flying, wind, temperature and rain at ${s.name}; Front strength and the night before stay area-wide.`;
  else if (st === "cached") { el.textContent = `Couldn't refresh ${s.name}'s forecast; using the copy saved at ${t}`; el.classList.add("warn"); }
  else { el.textContent = `Couldn't load ${s.name}'s forecast, so these are the Simcoe average scores.`; el.classList.add("warn"); }
}
function refreshSpotViews() { renderStrip(); show(curIdx); spotNote(); }
function fillSpotPicker() {
  const spots = loadSpots().slice().sort((a, b) => a.name.localeCompare(b.name)), sel = $("spotpick");
  sel.innerHTML = `<option value="">Simcoe average</option>` + spots.map((s) => `<option value="${esc(s.id)}">${esc(s.name)}</option>`).join("");
  if (spotPick && !spots.some((s) => s.id === spotPick)) spotPick = "";
  sel.value = spotPick;
}
function pickSpot(id) {
  spotPick = id || ""; $("spotpick").value = spotPick;
  try { localStorage.setItem(SPOTPICK_KEY, spotPick); } catch (e) {}
  refreshSpotViews();
}
async function loadSpotForecasts() {
  const spots = loadSpots(), cache = loadWxCache();
  for (const s of spots) {
    const c = cache[s.id];
    if (c && c.lat === +s.lat && c.lon === +s.lon) { try { calcFrom(s, c); } catch (e) {} }
    else delete spotCalc[s.id];
    spotState[s.id] = "loading";
  }
  refreshSpotViews();
  await Promise.all(spots.map(async (s) => {
    try {
      const wx = await fetchSpotWx(s); calcFrom(s, wx);
      const cc = loadWxCache(); cc[s.id] = wx; saveWxCache(cc); spotState[s.id] = "ok";
    } catch (e) { spotState[s.id] = spotCalc[s.id] ? "cached" : "failed"; }
  }));
  refreshSpotViews();
}
let spotsSig = "";
function onSpotsChanged() {
  const sig = JSON.stringify(loadSpots().map((s) => [s.id, s.name, s.lat, s.lon]));
  if (sig === spotsSig) return;
  spotsSig = sig; fillSpotPicker(); loadSpotForecasts();
}
function initSpotPick() {
  try { spotPick = localStorage.getItem(SPOTPICK_KEY) || ""; } catch (e) {}
  $("spotpick").addEventListener("change", () => pickSpot($("spotpick").value));
  onSpotsChanged();
  // self-check: the browser rule must reproduce the forecast's own area scores
  const chk = computeScores(null);
  window.__hsSelfTest = DATA.days.map((d, k) => d.hunt_score === chk[k].score ? "" : `${d.date}: page ${d.hunt_score} vs browser ${chk[k].score}`).filter(Boolean);
  if (window.__hsSelfTest.length) console.warn("hunt score self-check differs:", window.__hsSelfTest);
}
// Pins for saved spots on the forecast map, each with a badge showing that spot's hunt score for the selected day.
function renderPins() {
  const svg = $("fmap"); if (!svg || !DATA.days.length) return;
  let g = document.getElementById("spotpins");
  if (!g) g = svgEl("g", { id: "spotpins" }, svg);
  svg.appendChild(g);                                              // keep on top
  g.innerHTML = "";
  const v = VIEWS[mapView], [x0] = proj(v.lon[0], v.lat[0]), [x1] = proj(v.lon[1], v.lat[1]), fs = (x1 - x0) / 55;
  for (const s of loadSpots()) {
    const [x, y] = proj(+s.lon, +s.lat), c = spotCalc[s.id], r = c && c.days[curIdx], sc = r ? r.score : null, on = s.id === spotPick;
    const pin = svgEl("g", { class: "spotpin", "data-id": s.id, tabindex: 0, role: "button" }, g);
    svgEl("title", {}, pin).textContent = `${s.name}: hunt score ${sc ?? "–"}/10 on ${nice(DATA.days[curIdx].date)}${c ? "" : " (no spot forecast yet)"}. Click to pick this spot.`;
    if (on) svgEl("circle", { cx: x, cy: y, r: fs * 0.62, fill: "none", stroke: "#2F4A3A", "stroke-width": 2.2, "vector-effect": "non-scaling-stroke" }, pin);
    svgEl("circle", { cx: x, cy: y, r: fs * 0.36, fill: "#E8A05A", stroke: "#fff", "stroke-width": 2.5, "vector-effect": "non-scaling-stroke" }, pin);
    const bw = fs * 1.5, bh = fs * 1.05, bx = x + fs * 0.35, by = y - fs * 1.35;
    const col = { red: "#c0392b", amber: "#d98c2b", green: "#3f8f4f" }[scoreCls(sc)] || "#8a8f98";
    svgEl("rect", { x: bx, y: by, width: bw, height: bh, rx: bh / 2, fill: col, stroke: "#fff", "stroke-width": 1.5, "vector-effect": "non-scaling-stroke" }, pin);
    svgEl("text", { x: bx + bw / 2, y: by + bh / 2, "font-size": fs * 0.78, fill: "#fff", "text-anchor": "middle", "dominant-baseline": "central" }, pin).textContent = sc ?? "–";
    pin.addEventListener("click", () => pickSpot(s.id));
    pin.addEventListener("keydown", (e) => { if (e.key === "Enter" || e.key === " ") { e.preventDefault(); pickSpot(s.id); } });
  }
}

// ---------- hunt log ----------
const STORE_KEY2 = "waterfowl_hunt_log_v2";
const SPOTS_KEY = "waterfowl_spots_v1";
// Online accounts: signed out, entries and spots live under the two keys above ("this device"). Signed in, they
// live in a per-account copy (waterfowl_cloud_<user id>_log / _spots) that mirrors Supabase, plus a queue of
// changes still to send, so the page opens and saves with no signal. The device copy is never deleted.
var SB = (typeof SB_CFG !== "undefined" && SB_CFG && window.supabase && window.supabase.createClient) ? SB_CFG : null;
var SB_AUTH_KEY = "ff-auth";
var CLOUD = { uid: null, email: "", client: null, busy: false, pulled: 0, err: "" };
// Data-use agreement: shown once per account; nothing is saved to the account until it is agreed.
const CONSENT_TEXT = "Your hunt and scout logs are saved to your account. To help improve the Flock Finder forecast, logs from all users may be pooled and used to test and train the model. Exact spots are never shared with other users, and pooled data only uses 10 km areas. Your logs are never shown to other users.";
const CONSENT_VERSION = "2026-12-15";
(function () {          // who is signed in, read straight from the saved session so the first render uses the right copy
  if (!SB) return;
  try { const s = JSON.parse(localStorage.getItem(SB_AUTH_KEY) || "null"); const u = s && (s.user || (s.currentSession && s.currentSession.user));
        if (u && u.id) { CLOUD.uid = u.id; CLOUD.email = u.email || ""; } } catch (e) {}
})();
function cloudOn() { return !!(SB && CLOUD.uid); }
function cKey(k) { return `waterfowl_cloud_${CLOUD.uid}_${k}`; }
const logKey = () => cloudOn() ? cKey("log") : STORE_KEY2;
const spotsKey = () => cloudOn() ? cKey("spots") : SPOTS_KEY;
// Spots map: Esri World Imagery (satellite), with Esri's place-name labels always on as a faint overlay.
const TILE_URL = "https://server.arcgisonline.com/ArcGIS/rest/services/World_Imagery/MapServer/tile/{z}/{y}/{x}";
const TILE_ATTR = 'Tiles &copy; <a href="https://www.esri.com/">Esri</a> &mdash; Source: Esri, Maxar, Earthstar Geographics, ' +
  'and the GIS User Community';
const LABEL_URL = "https://server.arcgisonline.com/ArcGIS/rest/services/Reference/World_Boundaries_and_Places/MapServer/tile/{z}/{y}/{x}";
const ENTRY_COLS = ["id", "date", "spot_id", "spot_name", "spot_lat", "spot_lon", "ducks", "ducks_count", "geese", "geese_count", "moving", "harvested", "species", "hunters", "limited_out", "note", "kind", "time_of_day", "wx_window", "logged_by", "location_type", "area_cell", "area_lat", "area_lon",
                    "fc_issued", "fc_days_ahead", "fc_level", "fc_chance", "fc_cold_front", "fc_flying", "fc_score",
                    "after_label", "after_level", "after_chance", "after_cold_front", "after_flying", "after_score",
                    "score_basis", "after_setup", "after_score_why",
                    "wx_temp", "wx_wind_dir", "wx_wind_speed", "wx_source",
                    "sunrise", "sunset", "shoot_start", "shoot_end", "shoot_place"];
const SPOT_COLS = ["id", "name", "lat", "lon", "best_wind"];
const EXPORT_COLS = ["record"].concat(ENTRY_COLS, ["name", "lat", "lon", "best_wind"]);
const BIRD_TIP = "Migrating: high, long lines or V's heading south that don't land. Local: lower, circling or dropping " +
  "into fields or water. Both: local birds working the decoys and lots of migrants passing overhead. " +
  "Also look for new birds: new species or more birds than the day before.";
// Anywhere migrating days are counted, Both counts as migrating.
const isMigrating = (v) => v === "Migrating" || v === "Both";
const movingTxt = (v) => v === "Both" ? "Both (local + migrating)" : v;
const LEVELS4 = ["None", "Low", "Medium", "High", "Extremely high"];
// An "Other" count is saved as <kind>_count and treated as Extremely high wherever a level is needed.
const cntVal = (r, k) => { const n = r[k + "_count"]; return n === "" || n == null || isNaN(+n) ? null : Math.max(0, Math.round(+n)); };
const seenTxt = (r, k) => { const n = cntVal(r, k); return n != null ? n.toLocaleString("en-US") : (r[k] || "None"); };
const seenLine = (r) => `Ducks: ${seenTxt(r, "ducks")} · Geese: ${seenTxt(r, "geese")}`;
// "Birds were" used to be Moving / Sitting: Moving becomes Not sure, Sitting becomes Local, blank becomes Not sure.
const normBirds = (v) => ({ Moving: "Not sure", Sitting: "Local", Migrating: "Migrating", Local: "Local", Both: "Both" }[v] || "Not sure");
const normCount = (v) => LEVELS4.includes(v) ? v : "None";
// Old entries keep working: no spot, None where ducks or geese are blank.
const normEntry = (r) => ({ ...r, ducks: cntVal(r, "ducks") != null ? "Extremely high" : normCount(r.ducks), geese: cntVal(r, "geese") != null ? "Extremely high" : normCount(r.geese), moving: normBirds(r.moving),
                            spot_id: r.spot_id || "", spot_name: r.spot_name || "", hunters: huntersOf(r),
                            location_type: r.location_type === "area" ? "area" : "spot",
                            area_cell: r.location_type === "area" ? (r.area_cell || "") : "",
                            area_lat: r.location_type === "area" ? (r.area_lat ?? "") : "", area_lon: r.location_type === "area" ? (r.area_lon ?? "") : "",
                            kind: r.kind === "Scout" ? "Scout" : "Hunt",
                            time_of_day: r.time_of_day === "Evening" || (r.time_of_day === "Midday" && r.kind === "Scout") ? r.time_of_day : "Morning" });
// ---- private areas: a fixed 10 km grid over the forecast box. Squares are snapped to a fixed origin (44.05 N, 81.4 W),
// never centred on a pin; an entry stores only the square's ID and centre. Columns count from the west, rows from the north.
const AREA_GRID = { lat0: 44.05, lon0: -81.4, dlat: 10 / 111.32, dlon: 10 / (111.32 * Math.cos(44.45 * Math.PI / 180)), cols: 22, rows: 9 };
const isArea = (r) => !!r && r.location_type === "area";
const pad2 = (n) => String(n).padStart(2, "0");
function areaCell(id) {
  const m = /^(\d{2})-(\d{2})$/.exec(id || ""); if (!m) return null;
  const A = AREA_GRID, c = +m[1], rw = +m[2]; if (c < 1 || c > A.cols || rw < 1 || rw > A.rows) return null;
  const n = A.lat0 + (A.rows - rw + 1) * A.dlat, s = n - A.dlat, w = A.lon0 + (c - 1) * A.dlon, e = w + A.dlon;
  return { id, col: c, row: rw, n, s, w, e, lat: +((n + s) / 2).toFixed(4), lon: +((w + e) / 2).toFixed(4) };
}
function areaTown(lat, lon) {
  let best = null, bd = 1e9;
  for (const t of (DATA.geo && DATA.geo.towns) || []) { const dx = (t[2] - lon) * Math.cos(lat * Math.PI / 180), dy = t[1] - lat, d = dx * dx + dy * dy; if (d < bd) { bd = d; best = t[0]; } }
  return best || "Simcoe";
}
const areaLabel = (id) => { const c = areaCell(id); return c ? `Area ${id} near ${areaTown(c.lat, c.lon)}` : "Area (not set)"; };
const entryLL = (r) => isArea(r) ? (r.area_lat !== "" && r.area_lat != null ? [r.area_lat, r.area_lon] : null)
                                 : (r.spot_lat !== "" && r.spot_lat != null ? [r.spot_lat, r.spot_lon] : null);
const LOC_PIN = '<svg width="13" height="13" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true"><path d="M12 21s-7-6.3-7-11.5A7 7 0 0 1 19 9.5C19 14.7 12 21 12 21z"/><circle cx="12" cy="9.5" r="2.5"/></svg>', LOC_SQ = '<svg width="13" height="13" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-dasharray="3 2.5" aria-hidden="true"><rect x="3.5" y="3.5" width="17" height="17" rx="1.5"/></svg>';
let curArea = "";
const locType = () => radio("loc") === "area" ? "area" : "spot";
// the location the form's weather, shooting hours and forecast lookup use: a saved spot, or the chosen square's centre
function formSpot() {
  if (locType() === "area") { const c = areaCell(curArea); return c ? { id: "", name: areaLabel(curArea), lat: c.lat, lon: c.lon, area: true } : null; }
  return spotById($("f_spot").value);
}
function drawAreaMap() {
  const svg = $("areamap"); if (!svg) return;
  const G = DATA.geo || {}, A = AREA_GRID; svg.innerHTML = "";
  const lat1 = A.lat0 + A.rows * A.dlat, lon1 = A.lon0 + A.cols * A.dlon;
  const [x0, y1] = proj(A.lon0 - 0.12, A.lat0 - 0.06), [x1, y0] = proj(lon1 + 0.12, lat1 + 0.06), W = x1 - x0, H = y1 - y0;
  svg.setAttribute("viewBox", `${x0} ${y0} ${W} ${H}`); svg.setAttribute("preserveAspectRatio", "xMidYMid meet"); svg.style.aspectRatio = `${W} / ${H}`;
  svgEl("rect", { x: x0 - 1, y: y0 - 1, width: W + 2, height: H + 2, fill: WATER }, svg);
  for (const f of (G.basemap ? G.basemap.features : [])) svgEl("path", { d: ringsPath(f.geometry), fill: f.properties.kind === "land" ? LAND : WATER, "fill-rule": "evenodd" }, svg);
  const area = G.push_area && G.push_area.features[0];
  if (area) svgEl("path", { d: ringsPath(area.geometry), fill: "none", stroke: "#2F4A3A", "stroke-width": 1.2, "stroke-opacity": 0.55, "stroke-dasharray": "4 3", "vector-effect": "non-scaling-stroke" }, svg);
  const used = new Set(load().filter(isArea).map((r) => r.area_cell));
  const g = svgEl("g", { id: "areacells" }, svg);
  for (let rw = 1; rw <= A.rows; rw++) for (let c = 1; c <= A.cols; c++) {
    const id = `${pad2(c)}-${pad2(rw)}`, k = areaCell(id), [ax, ay] = proj(k.w, k.n), [bx, by] = proj(k.e, k.s), on = id === curArea;
    const el = svgEl("rect", { class: "areacell" + (on ? " sel" : ""), "data-id": id, x: ax, y: ay, width: bx - ax, height: by - ay,
      fill: used.has(id) ? "#E8A05A" : "#fff", "fill-opacity": used.has(id) ? 0.22 : 0.01, stroke: "#2F4A3A", "stroke-opacity": 0.28, "stroke-width": 0.8, "vector-effect": "non-scaling-stroke" }, g);
    svgEl("title", {}, el).textContent = areaLabel(id) + (used.has(id) ? " (used before)" : "");
  }
  const fs = W / 46, placed = [];
  (G.towns || []).filter((t) => t[4] <= 2).forEach(([name, lat, lon]) => {
    const [x, y] = proj(lon, lat);
    const bx = [x + fs * 0.3, y - fs * 0.95, x + fs * 0.3 + name.length * fs * 0.46, y - fs * 0.05];   // label box, skip if it hits one already drawn
    if (placed.some((p) => bx[0] < p[2] && bx[2] > p[0] && bx[1] < p[3] && bx[3] > p[1])) return;
    placed.push(bx);
    svgEl("circle", { cx: x, cy: y, r: fs * 0.16, fill: "#333", "pointer-events": "none" }, svg);
    svgEl("text", { x: x + fs * 0.3, y: y - fs * 0.2, class: "tlabel", "font-size": fs * 0.78, "stroke-width": fs * 0.16 }, svg).textContent = name;
  });
  $("f_arealabel").innerHTML = curArea ? `${LOC_SQ}${esc(areaLabel(curArea))} <span class="sub" style="font-weight:400">· only this square and its centre are saved</span>`
                                       : "Tap a square to choose your general area.";
}
function applyLoc(quiet) {
  const a = locType() === "area";
  $("f_spotfield").style.display = a ? "none" : ""; $("f_areawrap").style.display = a ? "" : "none";
  if (a) { drawAreaMap(); $("f_spothint").textContent = ""; }
  if (quiet) return;
  drawSpots(); entryWx = null; loadWx(); showLookup();
}

// ---- Scout entries: sightings only (no harvest, hunters or limits); weather for the chosen time of day ----
const isScout = (r) => !!r && r.kind === "Scout";
const BINOC = '<svg width="16" height="16" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true"><circle cx="6.5" cy="16" r="3.5"/><circle cx="17.5" cy="16" r="3.5"/><path d="M10 16h4M4 14l2.2-8.5h3.3L10 14M20 14l-2.2-8.5h-3.3L14 14"/></svg>';
const GUN = '<svg width="16" height="16" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true"><path d="M1.5 8.5H15l7.5 2.6-1 4-6-2.3H8.5L7.5 11h-6z"/><path d="M13.5 12.8c0 1.9 1.5 2.7 2.8 1.9"/></svg>';
const SUNUP = '<svg width="14" height="14" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true"><path d="M2 18h20M5.5 18a6.5 6.5 0 0 1 13 0M12 2v5M9 4.5l3-2.5 3 2.5M4.2 11.2l1.4 1M19.8 11.2l-1.4 1"/></svg>', SUNDN = '<svg width="14" height="14" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true"><path d="M2 18h20M5.5 18a6.5 6.5 0 0 1 13 0M12 2v5M9 4.5l3 2.5 3-2.5M4.2 11.2l1.4 1M19.8 11.2l-1.4 1"/></svg>';
const HUNT_TOD_LABEL = { Morning: "sunrise–10 am", Evening: "2 pm–sunset" };
const sessOf = (r) => r.time_of_day === "Evening" ? "Evening" : r.time_of_day === "Midday" ? "Midday" : "Morning";
const BY_KEY = "waterfowl_logged_by_v1";
const byOf = (r) => String(r.logged_by || "").trim();
function renderByFilter() {                     // "By" filter appears once entries carry 2 or more names
  const sel = $("filterby"); if (!sel) return;
  const names = [...new Set(load().map(byOf))].sort((a, b) => a.localeCompare(b)), cur = sel.value;
  const named = names.filter(Boolean);
  $("filterbyw").hidden = named.length < 2 && !(named.length === 1 && names.includes(""));
  sel.innerHTML = `<option value="">Everyone</option>` + named.map((n) => `<option value="${esc(n)}">${esc(n)}</option>`).join("") +
    (names.includes("") && named.length ? `<option value="__none__">(no name)</option>` : "");
  sel.value = [...sel.options].some((o) => o.value === cur) ? cur : "";
}
const TOD_LABEL = { Morning: "sunrise–10 am", Midday: "11 am–2 pm", Evening: "3 pm–sunset" };
const torHours = (ms) => { const t = new Date(ms).toLocaleTimeString("en-GB", { hour: "2-digit", minute: "2-digit", hour12: false, timeZone: "America/Toronto" });
  return +t.slice(0, 2) + +t.slice(3, 5) / 60; };
function wxWindow(kind, tod, lat, lon, date) {     // hours (Ontario time) whose hourly values are averaged
  const t = lat !== "" && lat != null && date ? sunTimes(+lat, +lon, date) : null;
  if (kind !== "Scout") return tod === "Evening" ? { from: 14, to: t ? torHours(t.set) : 17, label: HUNT_TOD_LABEL.Evening }
                                                 : { from: t ? torHours(t.rise) : 7, to: 10, label: HUNT_TOD_LABEL.Morning };
  if (tod === "Midday") return { from: 11, to: 14, label: TOD_LABEL.Midday };
  if (tod === "Evening") return { from: 15, to: t ? torHours(t.set) : 17, label: TOD_LABEL.Evening };
  return { from: t ? torHours(t.rise) : 7, to: 10, label: TOD_LABEL.Morning };
}
const formWin = (spot, date) => wxWindow(radio("kind") || "Hunt", radio("tod") || "Morning", spot ? spot.lat : "", spot ? spot.lon : "", date);
function applyKind() {
  const sc = radio("kind") === "Scout";
  if (!sc && radio("tod") === "Midday") setRadio("tod", "Morning");
  const el = $("t_e_l"); if (el) el.title = sc ? "Weather from 3 pm to sunset" : "Weather from 2 pm to sunset";
  $("logform").classList.toggle("scout", sc);
  $("f_save").textContent = editId ? (sc ? "Update scout" : "Update entry") : (sc ? "Save scout" : "Save entry");
}
const huntersOf = (r) => { const n = Math.round(+r.hunters); return n >= 1 ? n : 1; };
let memoryLog = null, memorySpots = null, editId = null, entryWx = null, wxToken = 0;

function load() {
  try {
    let log = JSON.parse(localStorage.getItem(logKey()) || "null");
    if (!log && cloudOn()) log = [];
    if (!log) {                       // one-time move of entries from the first log format
      const old = JSON.parse(localStorage.getItem(STORE_KEY) || "[]");
      log = old.map((r) => ({ ...lookup(r.date), id: r.id, date: r.date,
        note: [r.spot, r.birds && r.birds !== "0" ? `${r.birds} birds` : "", r.score ? `score ${r.score}` : "", r.notes]
              .filter(Boolean).join("; ") }));
    }
    const norm = log.map(normEntry);
    if (JSON.stringify(norm) !== JSON.stringify(log) || !localStorage.getItem(logKey())) localStorage.setItem(logKey(), JSON.stringify(norm));
    return norm;
  } catch (e) {
    $("storewarn").textContent = "This browser blocks saving for local files; entries last until the page is closed. Export to keep them.";
    return memoryLog || [];
  }
}
function save(log) {
  const prev = cloudOn() ? cloudRead("log") : null;
  try { localStorage.setItem(logKey(), JSON.stringify(log)); } catch (e) { memoryLog = log; }
  if (prev) cloudEnqueue(cloudDiff(prev, log, entTable));
  if (typeof bkChanged === "function") bkChanged();
}
function loadSpots() {
  try { return JSON.parse(localStorage.getItem(spotsKey()) || "[]"); } catch (e) { return memorySpots || []; }
}
function saveSpots(s) {
  const prev = cloudOn() ? cloudRead("spots") : null;
  try { localStorage.setItem(spotsKey(), JSON.stringify(s)); } catch (e) { memorySpots = s; }
  if (prev) cloudEnqueue(cloudDiff(prev, s, () => "spots"));
  if (typeof onSpotsChanged === "function") setTimeout(onSpotsChanged, 0);
  if (typeof bkChanged === "function") bkChanged();
}
const newId = () => Date.now().toString(36) + Math.random().toString(36).slice(2, 6);
const spotById = (id) => loadSpots().find((s) => s.id === id);
const spotName = (r) => { if (isArea(r)) return areaLabel(r.area_cell); const s = r.spot_id && spotById(r.spot_id); return s ? s.name : (r.spot_name || "(no spot)"); };

// Forecast for a hunt date: latest archived forecast issued before it, and forecast.csv's same-day value.
function lookup(date) {
  const r = {};
  const cands = (DATA.archive || []).filter((a) => a.date === date && a.issued < date)
    .sort((a, b) => (a.issued + a.run_at).localeCompare(b.issued + b.run_at));
  const a = cands[cands.length - 1];
  if (a) Object.assign(r, { fc_issued: a.issued, fc_days_ahead: a.days_ahead, fc_level: a.level, fc_chance: a.chance,
                            fc_cold_front: a.cold_front, fc_flying: a.flying || "", fc_score: a.score == null ? "" : a.score });
  const s = DATA.season[date];
  if (s) Object.assign(r, { after_label: s.source === "hindcast" ? "after the fact" : `forecast issued ${DATA.issued}`,
                            after_level: s.level, after_chance: s.chance, after_cold_front: s.cold_front, after_flying: s.flying || "", after_score: s.score == null ? "" : s.score,
                            after_setup: s.setup == null ? "" : s.setup, after_score_why: s.score_why || "" });
  r.score_basis = isLate(date) ? "late season: weather setup" : "push chance";
  return r;
}
const yes = (v) => v === true || v === "true" || v === "True";
const numOrNull = (v) => v == null || v === "" ? null : +v;
const LATE_NOTE = "Late season: based on weather setup, not the calendar.";
const lateRec = (r) => r.score_basis ? r.score_basis.startsWith("late") : (r.date ? isLate(r.date) : false);
function fcText(r) {
  if (r.fc_level && lateRec(r)) return `hunt score ${r.fc_score !== "" && r.fc_score != null ? r.fc_score + "/10" : "–"} (${LATE_NOTE}) · radar push chance ${pct(numOrNull(r.fc_chance))}` +
    `${yes(r.fc_cold_front) ? ", cold front" : ""}, flying ${r.fc_flying || "–"} (issued ${r.fc_issued}, ${r.fc_days_ahead} day${+r.fc_days_ahead === 1 ? "" : "s"} ahead)`;
  return r.fc_level ? `push ${r.fc_level} ${pct(numOrNull(r.fc_chance))}` +
    `${yes(r.fc_cold_front) ? ", cold front" : ""}, flying ${r.fc_flying || "–"}${r.fc_score !== "" && r.fc_score != null ? `, hunt score ${r.fc_score}/10` : ""} ` +
    `(issued ${r.fc_issued}, ${r.fc_days_ahead} day${+r.fc_days_ahead === 1 ? "" : "s"} ahead)` : "no forecast";
}
function afterText(r) {
  if (r.after_level && lateRec(r)) return `Front ${r.after_setup !== "" && r.after_setup != null ? r.after_setup + "/10" : "–"}, hunt score ` +
    `${r.after_score !== "" && r.after_score != null ? r.after_score + "/10" : "–"} (${LATE_NOTE}) · radar push chance ${pct(numOrNull(r.after_chance))}` +
    `${yes(r.after_cold_front) ? ", cold front" : ""}, flying ${r.after_flying || "–"} (${r.after_label})`;
  return r.after_level ? `push ${r.after_level} ${pct(numOrNull(r.after_chance))}` +
    `${yes(r.after_cold_front) ? ", cold front" : ""}, flying ${r.after_flying || "–"}${r.after_score !== "" && r.after_score != null ? `, hunt score ${r.after_score}/10` : ""} (${r.after_label})` : "no forecast";
}
// Shooting hours for an entry: at its spot, or Barrie when no spot is chosen.
function shootRec(spot, date) {
  const ll = spot ? [+spot.lat, +spot.lon] : BARRIE_LL, k = date && shootInfo(ll[0], ll[1], date);
  return k ? { sunrise: k.sunrise, sunset: k.sunset, shoot_start: k.start, shoot_end: k.end, shoot_place: spot ? spot.name : "Barrie" } : {};
}
function showLookup() {
  const date = $("f_date").value;
  if (!date) { $("f_fc").innerHTML = '<span class="sub small">Pick a spot and date: the forecast, flying and weather for that day appear here.</span>'; return; }
  const r = lookup(date), k = shootRec(formSpot(), date);
  const fc = !!r.fc_level, lv = fc ? r.fc_level : r.after_level, sc = numOrNull(fc ? r.fc_score : r.after_score);
  const chips = [];
  if (lv) {
    chips.push(`<span class="lgchip k">${fc ? `Forecast (${r.fc_days_ahead} day${+r.fc_days_ahead === 1 ? "" : "s"} ahead)` : "After the fact"}</span>`);
    if (sc != null) chips.push(`<span class="lgchip">Hunt ${scorePill(sc)}</span>`);
    chips.push(lateRec(r) ? `<span class="lgchip">Late season${!fc && r.after_setup !== "" && r.after_setup != null ? ` · Front ${esc(r.after_setup)}/10` : ""}</span>`
                          : `<span class="lgchip ${esc(lv)}">Push ${esc(lv)} ${pct(numOrNull(fc ? r.fc_chance : r.after_chance))}</span>`);
    if (yes(fc ? r.fc_cold_front : r.after_cold_front)) chips.push(`<span class="lgchip front">❄ Cold front</span>`);
    const fl = fc ? r.fc_flying : r.after_flying; if (fl) chips.push(`<span class="lgchip">Flying ${esc(fl)}</span>`);
  } else chips.push(`<span class="lgchip">No forecast for this date</span>`);
  if (k.shoot_start) chips.push(`<span class="lgchip" id="fc_shoot" title="${esc(SHOOT_TIP())}">Shoot ${k.shoot_start} – ${k.shoot_end}</span>`);
  $("f_fc").innerHTML = `<div class="lgchips">${chips.join("")}</div>` +
    `<details class="lgdet"><summary>Details</summary><div><b>Forecast before the day:</b> <span id="fc_before">${esc(fcText(r))}</span><br>` +
    `<b>After the fact:</b> <span id="fc_after">${esc(afterText(r))}</span>` +
    (k.shoot_start ? `<br><b>Sun:</b> sunrise ${k.sunrise}, sunset ${k.sunset} (${esc(k.shoot_place)})` : "") + `</div></details>`;
}

// ---- weather at the spot, 6-10 am (Open-Meteo; forecast API for recent and coming days, archive for older) ----
const isoToday = () => { const d = new Date(); return new Date(d.getTime() - d.getTimezoneOffset() * 60000).toISOString().slice(0, 10); };
const dayDiff = (a, b) => Math.round((new Date(a + "T12:00:00") - new Date(b + "T12:00:00")) / 86400000);
async function fetchWx(lat, lon, date, win) {
  const W = win || { from: 6, to: 10, label: "6–10 am" };
  const ahead = dayDiff(date, isoToday());
  if (ahead > 15) throw new Error("too far ahead");
  const useArchive = ahead < -80;
  const base = useArchive ? "https://archive-api.open-meteo.com/v1/archive" : "https://api.open-meteo.com/v1/forecast";
  const q = new URLSearchParams({ latitude: (+lat).toFixed(4), longitude: (+lon).toFixed(4), start_date: date, end_date: date,
    hourly: "temperature_2m,wind_speed_10m,wind_direction_10m", timezone: "America/Toronto", wind_speed_unit: "kmh" });
  const res = await fetch(`${base}?${q}`);
  if (!res.ok) throw new Error(`HTTP ${res.status}`);
  const h = (await res.json()).hourly;
  let n = 0, t = 0, s = 0, u = 0, v = 0;
  h.time.forEach((tm, k) => {
    const hr = +tm.slice(11, 13);
    if (hr < Math.round(W.from) || hr > W.to || h.temperature_2m[k] == null || h.wind_speed_10m[k] == null || h.wind_direction_10m[k] == null) return;
    const sp = h.wind_speed_10m[k], dr = h.wind_direction_10m[k] * Math.PI / 180;
    n++; t += h.temperature_2m[k]; s += sp; u += -sp * Math.sin(dr); v += -sp * Math.cos(dr);
  });
  if (!n) throw new Error("no data for those hours");
  const dir = (Math.atan2(-u / n, -v / n) * 180 / Math.PI + 360) % 360;   // direction the wind comes from
  return { wx_temp: Math.round(t / n * 10) / 10, wx_wind_dir: Math.round(dir), wx_wind_speed: Math.round(s / n),
           wx_source: `Open-Meteo ${useArchive ? "archive" : "forecast"}, ${n} hours`, wx_window: W.label };
}
const wxText = (r) => r && r.wx_wind_speed !== "" && r.wx_wind_speed != null
  ? `wind from ${compass(+r.wx_wind_dir)}, ${Math.round(+r.wx_wind_speed)} km/h, ${(+r.wx_temp).toFixed(1)} °C` : "";
function renderWx(msg) {
  const spot = formSpot(), date = $("f_date").value;
  if (!spot || !date) { $("f_wx").innerHTML = ""; return; }
  const head = `<span class="lgchip k">${spot.area ? "Area centre" : "At the spot"}, ${esc(formWin(spot, date).label)}</span>`;
  if (entryWx) {
    $("f_wx").innerHTML = `<div class="lgchips" title="${esc(entryWx.wx_source || "")}">${head}<span id="wx_now" style="display:contents">` +
      `<span class="lgchip">${wArrow((+entryWx.wx_wind_dir + 180) % 360, 14, "#2F4A3A")} Wind from ${compass(+entryWx.wx_wind_dir)}, ${Math.round(+entryWx.wx_wind_speed)} km/h</span>` +
      `<span class="lgchip">🌡 ${(+entryWx.wx_temp).toFixed(1)} °C</span></span></div>`; return; }
  $("f_wx").innerHTML = `<div class="lgchips">${head}<span id="wx_now" class="lgchip">${esc(msg || "not loaded")}</span>` +
    `<button class="act ghost lgfill" type="button" id="wx_fill">Fill weather</button></div>`;
  $("wx_fill").addEventListener("click", () => loadWx(true));
}
async function loadWx(force) {
  const spot = formSpot(), date = $("f_date").value;
  if (!spot || !date) { entryWx = null; renderWx(); return; }
  if (entryWx && !force) { renderWx(); return; }
  const tok = ++wxToken; entryWx = null; renderWx("loading…");
  try {
    const w = await fetchWx(spot.lat, spot.lon, date, formWin(spot, date));
    if (tok !== wxToken) return;
    entryWx = w; renderWx();
  } catch (e) {
    if (tok !== wxToken) return;
    entryWx = null;
    renderWx(String(e.message) === "too far ahead" ? "not available yet (more than 15 days ahead)" : "couldn't load (offline?)");
  }
}

// ---- spots map ----
let spotMap = null, spotLayer = null, pendingPin = null, addForEntry = false, highlight = null;
function initSpotMap() {
  if (typeof L === "undefined") {
    $("spotmap").innerHTML = '<p class="maperr">The spots map needs an internet connection for Leaflet and the Esri map tiles. Spots you saved still work in the log.</p>';
    return;
  }
  spotMap = L.map("spotmap", { scrollWheelZoom: false }).setView([44.52, -79.85], 9);
  L.tileLayer(TILE_URL, { maxZoom: 18, attribution: TILE_ATTR }).addTo(spotMap);
  L.tileLayer(LABEL_URL, { maxZoom: 18, opacity: 0.55 }).addTo(spotMap);
  spotLayer = L.layerGroup().addTo(spotMap);
  spotMap.on("click", (e) => startNewSpot(e.latlng));
}
function startNewSpot(latlng) {
  if (!spotMap) return;
  if (pendingPin) spotMap.removeLayer(pendingPin);
  pendingPin = L.marker(latlng, { draggable: true, opacity: 0.7 }).addTo(spotMap);
  const pos = () => { const p = pendingPin.getLatLng(); $("ns_pos").textContent = `${p.lat.toFixed(4)}, ${p.lng.toFixed(4)} (drag the pin to adjust)`; };
  pendingPin.on("drag", pos); pos();
  $("newspot").style.display = ""; $("ns_msg").textContent = ""; $("ns_name").focus();
}
function endNewSpot() {
  if (pendingPin && spotMap) spotMap.removeLayer(pendingPin);
  pendingPin = null; $("newspot").style.display = "none"; $("ns_name").value = "";
}
function drawSpots() {
  if (!spotLayer) return;
  spotLayer.clearLayers();
  for (const s of loadSpots()) {
    const m = L.marker([s.lat, s.lon], { draggable: true, title: s.name }).addTo(spotLayer);
    m.bindTooltip(esc(s.name), { direction: "top", offset: [0, -32] });
    m.on("dragend", () => {
      const p = m.getLatLng();
      saveSpots(loadSpots().map((x) => x.id === s.id ? { ...x, lat: +p.lat.toFixed(5), lon: +p.lng.toFixed(5) } : x));
      renderSpots();
    });
    m.on("click", () => showSpot(s.id));
  }
  for (const id of new Set(load().filter(isArea).map((r) => r.area_cell))) {
    const c = areaCell(id); if (!c) continue;
    L.rectangle([[c.s, c.w], [c.n, c.e]], { color: "#E8A05A", weight: 2, dashArray: "6 4", fillColor: "#E8A05A", fillOpacity: 0.22, interactive: true })
      .bindTooltip(esc(areaLabel(id)) + " (general area)").addTo(spotLayer);
  }
  const fa = $("logform").style.display !== "none" && locType() === "area" ? areaCell(curArea) : null;
  const sel = fa ? null : spotById($("f_spot").value);
  if (highlight) { spotMap.removeLayer(highlight); highlight = null; }
  if (fa) highlight = L.rectangle([[fa.s, fa.w], [fa.n, fa.e]], { color: "#d93025", weight: 3, fill: false }).addTo(spotMap);
  else if (sel) highlight = L.circleMarker([sel.lat, sel.lon], { radius: 20, color: "#d93025", weight: 3, fill: false }).addTo(spotMap);
}
function showSpot(id) {
  const s = spotById(id); if (!s || !spotMap) return;
  spotMap.setView([s.lat, s.lon], Math.max(spotMap.getZoom(), 12));
}
const SP_PIN = '<svg width="14" height="14" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2.2" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true"><path d="M12 21s-7-6.3-7-11.5A7 7 0 0 1 19 9.5C19 14.7 12 21 12 21z"/><circle cx="12" cy="9.5" r="2.3"/></svg>';
const SP_EDIT = '<svg width="14" height="14" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2.2" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true"><path d="M4 20h4L19 9l-4-4L4 16z"/></svg>';
const SP_DEL = '<svg width="14" height="14" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2.2" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true"><path d="M6 6l12 12M18 6L6 18"/></svg>';
function renderSpots() {
  const spots = loadSpots().slice().sort((a, b) => a.name.localeCompare(b.name));
  $("spotlist").innerHTML = spots.length ? spots.map((s) =>
    `<li data-id="${esc(s.id)}" title="${(+s.lat).toFixed(3)}, ${(+s.lon).toFixed(3)}"><button class="spchipname" type="button" data-act="show" title="Show on the map">${SP_PIN}<span class="spotname">${esc(s.name)}</span></button>` +
    `<select class="spbw" data-id="${esc(s.id)}" aria-label="Best wind for ${esc(s.name)}" title="Best wind for this spot (used for the green glow on the Wind tab)">` +
      `<option value="">Best wind…</option>${["N", "NE", "E", "SE", "S", "SW", "W", "NW"].map((d) => `<option${s.best_wind === d ? " selected" : ""}>${d}</option>`).join("")}</select>` +
    `<span class="spotbtns"><button class="spib" type="button" data-act="rename" aria-label="Rename ${esc(s.name)}" title="Rename">${SP_EDIT}</button>` +
    `<button class="spib del" type="button" data-act="delete" aria-label="Remove ${esc(s.name)}" title="Remove">${SP_DEL}</button></span></li>`).join("")
    : '<li class="sub">No spots yet. Click the map to add one.</li>';
  // spot choices in the entry form and the table filter
  const cur = $("f_spot").value, fcur = $("filterspot").value;
  $("f_spot").innerHTML = `<option value="">Choose a spot…</option>` +
    spots.map((s) => `<option value="${esc(s.id)}">${esc(s.name)}</option>`).join("") + `<option value="__new__">Add new spot…</option>`;
  $("f_spot").value = spots.some((s) => s.id === cur) ? cur : "";
  $("filterspot").innerHTML = `<option value="">All spots</option><option value="__area__">General areas (10 km squares)</option><option value="__none__">(no spot)</option>` +
    spots.map((s) => `<option value="${esc(s.id)}">${esc(s.name)}</option>`).join("");
  $("filterspot").value = [...$("filterspot").options].some((o) => o.value === fcur) ? fcur : "";
  drawSpots(); renderLog();
}
function saveNewSpot() {
  const name = $("ns_name").value.trim();
  if (!name) { $("ns_msg").textContent = "Give the spot a name."; return; }
  if (!pendingPin) return;
  const p = pendingPin.getLatLng();
  const s = { id: newId(), name, lat: +p.lat.toFixed(5), lon: +p.lng.toFixed(5) };
  saveSpots(loadSpots().concat([s])); endNewSpot();
  if (addForEntry) { addForEntry = false; $("f_spothint").textContent = ""; }
  renderSpots();
  if ($("logform").style.display !== "none" && !$("f_spot").value) { $("f_spot").value = s.id; spotChanged(); }
  return s;
}

// ---- entry form ----
// ---- Limited out: group harvest vs the daily bag limit for that date and zone (current zone, or S3) ----
const LIMIT_TIP = "Limited out: the group took its daily bag.";
const isGooseName = (n) => GOOSE_SET.has(n) || /goose|brant/i.test(n);
function limitCheck(r) {
  if (isScout(r)) return { on: false, auto: false, manual: false, zone: "", why: "" };
  const z = getZone(), L0 = LIM(), zid = z && L0 && L0.zones[z.id] ? z.id : "S3";
  const lim = r.date ? limitsFor(zid, r.date) : null, h = huntersOf(r), sp = parseSpecies(r);
  const ducks = sp.filter(([n]) => n !== "Unspecified" && !isGooseName(n)).reduce((a, [, c]) => a + c, 0);
  const geese = sp.filter(([n]) => n === "Canada goose" || n === "Cackling goose").reduce((a, [, c]) => a + c, 0);
  const snow = sp.filter(([n]) => n === "Snow goose" || n === "Ross's goose").reduce((a, [, c]) => a + c, 0);
  const why = [];
  const dl = lim && lim.species.ducks && lim.species.ducks.now, gl = lim && lim.species.canada_geese && lim.species.canada_geese.now;
  const sl = lim && lim.species.snow_geese && lim.species.snow_geese.now;
  if (dl && dl.daily > 0 && ducks >= h * dl.daily) why.push(`ducks ${ducks} of ${h * dl.daily} (${h} × ${dl.daily})`);
  if (gl && gl.daily > 0 && geese >= h * gl.daily) why.push(`Canada and cackling geese ${geese} of ${h * gl.daily} (${h} × ${gl.daily})`);
  if (sl && sl.daily > 0 && snow >= h * sl.daily) why.push(`snow and Ross's geese ${snow} of ${h * sl.daily} (${h} × ${sl.daily})`);
  const manual = r.limited_out === "yes" || r.limited_out === true || r.limited_out === "true";
  return { on: why.length > 0 || manual, auto: why.length > 0, manual, zone: zid,
           why: why.length ? `Limited out: ${why.join("; ")}, zone ${zid} daily limits.` : manual ? "Limited out (marked by hand)." : "" };
}
const LIMIT_CROWN = '<svg width="13" height="11" viewBox="0 0 26 20" aria-hidden="true"><path d="M2 17L0 4l7 6 6-9 6 9 7-6-2 13z" fill="#8a6408"/><rect x="2" y="17.2" width="22" height="2.6" rx="1" fill="#8a6408"/></svg>';
function limitFormHint() {
  renderCaps();
  if (!$("f_limit_hint")) return;
  const r = { date: $("f_date").value, hunters: $("f_hunters").value, ...spRead(), limited_out: "" }, c = limitCheck(r);
  $("f_limit_hint").textContent = !r.date ? "Worked out from the species counts, hunters and the daily bag limit once a date is picked; tick it if the check misses."
    : c.auto ? `${c.why} It will show as a limit hunt without ticking.` : `Not at the limit by the counts (zone ${c.zone}). Tick it if the group limited out anyway.`;
}
function seenRead(k) {
  const v = radio(k) || "None", n = Math.round(+$(k + "_count").value);
  if (v === "Other" && $(k + "_count").value !== "" && n >= 0) return { [k]: "Extremely high", [k + "_count"]: String(n) };
  return { [k]: v === "Other" ? "Extremely high" : v, [k + "_count"]: "" };
}
function seenSet(k, r) {
  const n = r ? cntVal(r, k) : null;
  setRadio(k, n != null ? "Other" : (r && r[k]) || "None");
  $(k + "_count").value = n != null ? n : ""; $(k + "_countrow").hidden = n == null;
}
const radio = (name) => { const el = document.querySelector(`input[name="${name}"]:checked`); return el ? el.value : ""; };
const setRadio = (name, v) => document.querySelectorAll(`input[name="${name}"]`).forEach((el) => el.checked = el.value === v);
function openForm() {
  $("logform").style.display = ""; $("newentry").style.display = "none";
}
// ---- Species harvested ----
// Stored per entry as "species" = "Mallard:2;Wood duck:1;Other (Merganser):1"; "harvested" is always the sum.
// Old entries with only a "harvested" count show it as "Unspecified".
const SPECIES = {
  "Puddle ducks": ["Mallard", "American black duck", "Northern pintail", "Green-winged teal", "Blue-winged teal", "Wood duck", "Gadwall",
                   "American wigeon", "Northern shoveler"],
  "Diving ducks and sea ducks": ["Canvasback", "Redhead", "Ring-necked duck", "Greater scaup", "Lesser scaup", "Bufflehead", "Common goldeneye",
                   "Long-tailed duck", "Hooded merganser", "Common merganser", "Red-breasted merganser", "White-winged scoter", "Surf scoter",
                   "Black scoter", "Ruddy duck"],
  "Geese": ["Canada goose", "Cackling goose", "Snow goose", "Ross's goose", "Greater white-fronted goose", "Brant"] };
const SPECIES_ORDER = Object.values(SPECIES).flat();
// Short names used before the full list: read as the full species (stored entries are not rewritten).
// "Diver (any)" is kept as it is and isn't one of the 30 species.
const SPECIES_ALIAS = { "Black duck": "American black duck", "Pintail": "Northern pintail", "Wigeon": "American wigeon", "Shoveler": "Northern shoveler" };
const spCanon = (n) => SPECIES_ALIAS[n] || n;
// Hunter nicknames, shown under the proper name and matched by the ID search and the Hunt log species finder.
const NICK = {
  "Mallard": "greenhead (drake), susie (hen)", "American black duck": "black, blackie", "Northern pintail": "sprig",
  "Green-winged teal": "greenwing", "Blue-winged teal": "bluewing", "Wood duck": "woodie", "Gadwall": "gaddy, gray duck",
  "American wigeon": "baldpate, widgeon", "Northern shoveler": "spoonbill, spoony", "Canvasback": "can, bull can", "Redhead": "red",
  "Ring-necked duck": "ringbill, ringneck", "Greater scaup": "bluebill, big bluebill", "Lesser scaup": "bluebill, little bluebill",
  "Bufflehead": "butterball, buffie", "Common goldeneye": "whistler", "Long-tailed duck": "oldsquaw", "Hooded merganser": "hoodie",
  "Common merganser": "sawbill", "Red-breasted merganser": "sawbill, fish duck", "White-winged scoter": "whitewing",
  "Surf scoter": "skunkhead", "Black scoter": "coot, butterbill", "Ruddy duck": "ruddy, butterball", "Canada goose": "honker",
  "Cackling goose": "cackler", "Snow goose": "snow, blue goose (dark morph)", "Ross's goose": "Ross's",
  "Greater white-fronted goose": "specklebelly, speck", "Brant": "brant" };
const nickOf = (n) => NICK[n] || "";
// Plain nickname words for matching, e.g. "greenhead", "susie", "blue goose"
const nickList = (n) => nickOf(n).split(",").map((x) => x.replace(/\(.*?\)/g, "").trim().toLowerCase()).filter(Boolean);
// Best species for a typed name or nickname: exact nickname/name first, then starts-with, then contains.
function spFind(q) {
  q = String(q || "").trim().toLowerCase(); if (q.length < 2) return [];
  const score = (n) => { const names = [n.toLowerCase(), ...nickList(n), ...Object.keys(SPECIES_ALIAS).filter((a) => SPECIES_ALIAS[a] === n).map((a) => a.toLowerCase())];
    if (names.includes(q)) return 3; if (names.some((x) => x.startsWith(q) || x.split(" ").some((w) => w.startsWith(q)))) return 2; if (names.some((x) => x.includes(q))) return 1; return 0; };
  return SPECIES_ORDER.map((n) => [n, score(n)]).filter(([, v]) => v).sort((a, b) => b[1] - a[1]).map(([n]) => n);
}
const GOOSE_SET = new Set(SPECIES.Geese);
const spClean = (t) => String(t || "").replace(/[;:]/g, " ").replace(/\s+/g, " ").trim();
function parseSpecies(r) {
  const out = [];
  String(r.species || "").split(";").forEach((part) => {
    const k = part.lastIndexOf(":"); if (k < 1) return;
    const name = spCanon(part.slice(0, k).trim()), n = Math.max(0, Math.round(+part.slice(k + 1) || 0));
    if (!name || n <= 0) return;
    const hit = out.find(([x]) => x === name); if (hit) hit[1] += n; else out.push([name, n]);
  });
  if (!out.length && +r.harvested > 0) out.push(["Unspecified", Math.round(+r.harvested)]);
  return out;
}
const speciesText = (r) => { const l = parseSpecies(r); return l.length ? l.map(([n, c]) => `${n} ${c}`).join(", ") : ""; };
function harvestCell(r) {
  const tot = r.harvested === "" || r.harvested == null ? null : +r.harvested, l = speciesText(r);
  return tot == null ? "–" : tot === 0 ? "0" : `<b>${tot}</b>${l ? `<div class="small">${esc(l)}</div>` : ""}`;
}
function spRowHtml(name, n, other) {
  const legacy = name && name !== "Other" && !SPECIES_ORDER.includes(name);   // e.g. old "Diver (any)" rows keep their name
  const opts = Object.entries(SPECIES).map(([g, list]) => `<optgroup label="${esc(g)}">` +
    list.map((x) => `<option value="${esc(x)}"${x === name ? " selected" : ""}>${esc(x)}${nickOf(x) ? " · " + esc(nickOf(x)) : ""}</option>`).join("") + `</optgroup>`).join("") +
    `<option${name === "Other" ? " selected" : ""}>Other</option>` +
    (legacy ? `<optgroup label="Older entries"><option selected>${esc(name)}</option></optgroup>` : "");
  return `<div class="sprow"><input type="search" class="spfind" placeholder="Type a name or nickname" aria-label="Find species by name or nickname" autocomplete="off">` +
    `<select class="spsel" aria-label="Species">${opts}</select><span class="spfindnote small" hidden></span>` +
    `<input type="text" class="spother" maxlength="40" placeholder="Which species?" aria-label="Other species" value="${esc(other || "")}"${name === "Other" ? "" : " hidden"}>` +
    `<button class="act ghost step" type="button" data-sp="-1" aria-label="One fewer">−</button>` +
    `<input type="number" class="harv spn" min="0" step="1" value="${n}" inputmode="numeric" aria-label="How many">` +
    `<button class="act ghost step" type="button" data-sp="1" aria-label="One more">+</button>` +
    `<button class="act ghost spx" type="button" data-sp="x" aria-label="Remove this species">×</button></div>`;
}
function spTotal() {
  const t = [...document.querySelectorAll("#sp_rows .spn")].reduce((a, i) => a + Math.max(0, Math.round(+i.value || 0)), 0);
  $("sp_total").textContent = `Total: ${t}`; setTimeout(limitFormHint, 0);
  if (!$("sp_rows").children.length) $("sp_rows").innerHTML = `<span class="spempty">None yet. Tap "+ Add species" for each species you took.</span>`;
  return t;
}
function spAdd(name, n, other) {
  const e = $("sp_rows").querySelector(".spempty"); if (e) e.remove();
  $("sp_rows").insertAdjacentHTML("beforeend", spRowHtml(name || "Mallard", n == null ? 1 : n, other)); spTotal();
}
function spSet(r) {
  $("sp_rows").innerHTML = "";
  (r ? parseSpecies(r) : []).forEach(([name, n]) => {
    if (SPECIES_ORDER.includes(name) || name === "Diver (any)") spAdd(name, n);
    else if (name === "Unspecified") spAdd("Other", n, "Unspecified");
    else spAdd("Other", n, name.replace(/^Other \((.*)\)$/, "$1"));
  });
  spTotal();
}
// ---- Harvest caps: hunters × daily bag limit for the entry's date and zone (current zone, else S3) ----
// Species rules written in the limits' notes, e.g. "Not more than 3 American Black Ducks in the daily bag", become their own caps.
const CAP_NOTE_SP = { "american black duck": ["American black duck"], "black duck": ["American black duck"], "northern pintail": ["Northern pintail"], "pintail": ["Northern pintail"],
  "canvasback": ["Canvasback"], "redhead": ["Redhead"], "scaup": ["Greater scaup", "Lesser scaup"], "greater scaup": ["Greater scaup"], "lesser scaup": ["Lesser scaup"],
  "wood duck": ["Wood duck"], "hooded merganser": ["Hooded merganser"], "common merganser": ["Common merganser"], "red-breasted merganser": ["Red-breasted merganser"],
  "merganser": ["Hooded merganser", "Common merganser", "Red-breasted merganser"], "common goldeneye": ["Common goldeneye"], "bufflehead": ["Bufflehead"], "long-tailed duck": ["Long-tailed duck"] };
function noteCaps(note) {
  const out = [], re = /not more than (\d+) ([a-z' -]+?) in the daily bag/gi; let m;
  while ((m = re.exec(note || ""))) {
    const k = m[2].toLowerCase().trim().replace(/ducks$/, "duck").replace(/s$/, ""), names = CAP_NOTE_SP[k];
    if (names) out.push({ n: +m[1], names, label: m[2].trim().toLowerCase().replace(/^american /, "American ") });
  }
  return out;
}
const rowName = (row) => { const sel = row.querySelector(".spsel").value, oth = spClean(row.querySelector(".spother").value);
  return sel === "Other" ? (oth.toLowerCase() === "unspecified" ? "Unspecified" : `Other (${oth || "unnamed"})`) : sel; };
const capGroupOf = (name) => name === "Canada goose" || name === "Cackling goose" ? "canada_geese" : name === "Snow goose" || name === "Ross's goose" ? "snow_geese"
  : isGooseName(name) ? "none" : name === "Unspecified" ? "skip" : "ducks";
function harvestCaps() {
  const date = $("f_date").value, h = Math.max(1, Math.round(+$("f_hunters").value) || 1), z = getZone(), L0 = LIM();
  const zid = z && L0 && L0.zones[z.id] ? z.id : "S3", lim = date && L0 ? limitsFor(zid, date) : null;
  const rows = [...document.querySelectorAll("#sp_rows .sprow")].map((row) => ({ row, name: rowName(row), n: Math.max(0, Math.round(+row.querySelector(".spn").value || 0)) }));
  const now = (k) => lim && lim.species[k] && lim.species[k].now;
  const caps = [
    { key: "ducks", word: "ducks", test: (r) => capGroupOf(r.name) === "ducks", w: now("ducks") },
    { key: "canada_geese", word: "Canada and cackling geese", test: (r) => capGroupOf(r.name) === "canada_geese", w: now("canada_geese") },
    { key: "snow_geese", word: "snow and Ross's geese", test: (r) => capGroupOf(r.name) === "snow_geese", w: now("snow_geese") } ];
  const dw = now("ducks");
  if (dw) noteCaps(dw.note).forEach((c) => caps.push({ key: "sp:" + c.names.join("/"), word: c.label, test: (r) => c.names.includes(r.name), per: c.n, sub: true }));
  caps.forEach((c) => {
    c.count = rows.filter(c.test).reduce((a, r) => a + r.n, 0); c.has = rows.some(c.test);
    c.per = c.per != null ? c.per : c.w ? +c.w.daily : null; c.cap = date && c.per != null && (c.sub ? dw : c.w) ? c.per * h : null;
  });
  return { caps, rows, h, zid, date, other: rows.filter((r) => capGroupOf(r.name) === "none" && r.n > 0) };
}
// Lower one row so no cap it belongs to is exceeded; true if it had to snap back.
function capClamp(row) {
  if (!row || radio("kind") === "Scout") return false;
  const H = harvestCaps(), me = H.rows.find((r) => r.row === row); if (!me) return false;
  let over = 0;
  H.caps.forEach((c) => { if (c.cap != null && c.test(me) && c.count > c.cap) over = Math.max(over, c.count - c.cap); });
  if (!over) return false;
  row.querySelector(".spn").value = Math.max(0, me.n - over); return true;
}
function renderCaps(flash) {
  const el = $("sp_caps"); if (!el) return;
  if (radio("kind") === "Scout") { el.innerHTML = ""; return; }
  const H = harvestCaps(), hw = `${H.h} hunter${H.h === 1 ? "" : "s"}`, lines = [];
  if (!H.date) { el.innerHTML = `<span class="capline">Pick a date to see the legal limit.</span>`; return; }
  H.caps.forEach((c) => {
    if (c.key !== "ducks" && !c.has) return;          // ducks always shown; geese and species rules once you add them
    if (c.cap == null) { if (c.has || c.key === "ducks") lines.push(`<span class="capline none">${esc(c.word[0].toUpperCase() + c.word.slice(1))}: no limit found for ${esc(nice(H.date))} in zone ${esc(H.zid)}, check regulations</span>`); return; }
    const cls = c.count > c.cap ? "over" : c.count === c.cap ? "at" : "";
    lines.push(`<span class="capline ${cls}">Limit: ${c.cap} ${esc(c.word)} for ${hw}${c.sub ? ` (zone ${esc(H.zid)} rule)` : ""} · ${c.count} entered` +
      (c.count > c.cap ? `. That's ${c.count - c.cap} over: check the count or the number of hunters` : c.count === c.cap ? " · at the limit" : "") + `</span>`);
  });
  if (H.other.length) lines.push(`<span class="capline none">${esc([...new Set(H.other.map((r) => r.name))].join(", "))}: no limit found, check regulations</span>`);
  el.innerHTML = lines.join("") + (flash ? `<span class="capline at">That's the legal limit for ${hw}, so the count stopped there.</span>` : "") +
    `<span class="capsrc">Zone ${esc(H.zid)}${getZone() ? "" : " (no zone set, so S3)"}, daily limits from the ${esc((LIM() || {}).season || "")} federal summary.</span>`;
}
function spRead() {
  const m = new Map();
  document.querySelectorAll("#sp_rows .sprow").forEach((row) => {
    const sel = row.querySelector(".spsel").value, n = Math.max(0, Math.round(+row.querySelector(".spn").value || 0));
    const oth = spClean(row.querySelector(".spother").value);
    const name = sel === "Other" ? (oth.toLowerCase() === "unspecified" ? "Unspecified" : `Other (${oth || "unnamed"})`) : sel;
    if (n > 0) m.set(name, (m.get(name) || 0) + n);
  });
  const list = [...m.entries()];
  return { species: list.map(([k, v]) => `${k}:${v}`).join(";"), harvested: String(list.reduce((a, [, v]) => a + v, 0)) };
}
function renderStats() {
  const now = new Date(DATA.issued + "T12:00:00"), y = now.getMonth() >= 8 ? now.getFullYear() : now.getFullYear() - 1;
  const start = `${y}-09-01`, end = `${y + 1}-08-31`;
  const all = load().filter((r) => r.date >= start && r.date <= end), log = all.filter((r) => !isScout(r)), nsc = all.length - log.length;
  const sp = new Map(), spot = new Map();
  let birds = 0;
  log.forEach((r) => {
    const l = parseSpecies(r), n = l.reduce((a, [, c]) => a + c, 0); birds += n;
    l.forEach(([k, c]) => { if (k !== "Unspecified") sp.set(k, (sp.get(k) || 0) + c); });
    const nm = spotName(r), o = spot.get(nm) || { n: 0, h: 0 }; o.n += n; o.h++; spot.set(nm, o);
  });
  const top = [...sp.entries()].sort((a, b) => b[1] - a[1])[0];
  const best = [...spot.entries()].filter(([k]) => k !== "(no spot)").sort((a, b) => b[1].n - a[1].n || b[1].h - a[1].h)[0];
  const chip = (v, l, t) => `<div class="lgstat"${t ? ` title="${esc(t)}"` : ""}><b>${esc(String(v))}</b><span>${l}</span></div>`;
  if ($("hunts_sub")) $("hunts_sub").textContent = `${log.length} hunt${log.length === 1 ? "" : "s"}${nsc ? ` · ${nsc} scout${nsc === 1 ? "" : "s"}` : ""} this season`;
  $("lgstats").innerHTML = chip(log.length, `Hunts, fall ${y}`) + chip(birds, "Birds harvested") +
    chip(top ? top[0] : "–", "Top species", top ? `${top[1]} bird${top[1] === 1 ? "" : "s"}` : "") +
    chip(best ? best[0] : "–", "Best spot", best ? `${best[1].n} birds over ${best[1].h} hunt${best[1].h === 1 ? "" : "s"}` : "");
}
function renderSpeciesMonth() {
  const agg = new Map();                    // "YYYY-MM|species" -> {n, days:Set, t:[], u, v, w}
  load().forEach((r) => {
    if (!/^\d{4}-\d{2}/.test(r.date || "") || isScout(r)) return;
    const wx = r.wx_wind_speed !== "" && r.wx_wind_speed != null;
    parseSpecies(r).forEach(([name, n]) => {
      const key = r.date.slice(0, 7) + "|" + name;
      const a = agg.get(key) || { n: 0, days: new Map(), hd: new Map() }; a.n += n;
      a.hd.set(r.id, huntersOf(r));
      if (!a.days.has(r.date) && wx) a.days.set(r.date, [+r.wx_temp, +r.wx_wind_dir, +r.wx_wind_speed]);
      else if (!a.days.has(r.date)) a.days.set(r.date, null);
      agg.set(key, a);
    });
  });
  const rank = (nm) => { const i = SPECIES_ORDER.indexOf(nm); return i >= 0 ? i : nm === "Unspecified" ? 99 : 50; };
  const keys = [...agg.keys()].sort((a, b) => { const [ma, sa] = a.split("|"), [mb, sb] = b.split("|");
    return mb.localeCompare(ma) || rank(sa) - rank(sb) || sa.localeCompare(sb); });
  const tb = $("spmonth").querySelector("tbody");
  if (!keys.length) { tb.innerHTML = `<tr><td class="sub">No birds logged yet.</td></tr>`; return; }
  let last = "";
  const maxN = Math.max(...keys.map((k) => agg.get(k).n));
  tb.innerHTML = `<tr><th>Month</th><th>Species</th><th>Birds</th><th class="num" title="Birds ÷ hunters, summed over the hunts where this species was taken">Per hunter</th><th class="num">Days</th><th class="num">Avg temp</th><th>Avg wind</th></tr>` +
    keys.map((k) => {
      const [mo, sp] = k.split("|"), a = agg.get(k), w = [...a.days.values()].filter(Boolean);
      let temp = "–", wind = "–";
      if (w.length) {
        temp = (w.reduce((x, d) => x + d[0], 0) / w.length).toFixed(1) + " °C";
        const u = w.reduce((x, d) => x + d[2] * Math.sin(d[1] * Math.PI / 180), 0), v = w.reduce((x, d) => x + d[2] * Math.cos(d[1] * Math.PI / 180), 0);
        const spd = w.reduce((x, d) => x + d[2], 0) / w.length;
        wind = `from ${compass((Math.atan2(u, v) * 180 / Math.PI + 360) % 360)}, ${Math.round(spd)} km/h`;
      }
      const ml = mo !== last ? new Date(mo + "-15T12:00:00").toLocaleDateString("en-US", { month: "long", year: "numeric" }) : "";
      const cls = mo !== last && last ? ' class="mstart"' : ""; last = mo;
      return `<tr${cls}><td class="mcell">${ml}</td><td>${esc(sp)}</td><td class="spbarcell"><span class="spbar" style="width:${Math.max(4, Math.round(90 * a.n / maxN))}px"></span>${a.n}</td><td class="num">${(a.n / [...a.hd.values()].reduce((x, y) => x + y, 0)).toFixed(1)}</td><td class="num">${a.days.size}</td>` +
             `<td class="num">${temp}</td><td>${wind}${w.length && w.length < a.days.size ? ` <span class="small">(${w.length} of ${a.days.size} days)</span>` : ""}</td></tr>`;
    }).join("");
}
// Morning vs evening hunts, once each has SESS_MIN hunts
const SESS_MIN = 3;
function renderSessSplit() {
  const el = $("sesssplit"); if (!el) return;
  const hunts = load().filter((r) => !isScout(r)), g = { Morning: [], Evening: [] };
  hunts.forEach((r) => g[sessOf(r) === "Evening" ? "Evening" : "Morning"].push(r));
  if (!g.Evening.length) { el.innerHTML = ""; return; }
  if (g.Morning.length < SESS_MIN || g.Evening.length < SESS_MIN) {
    el.innerHTML = `<p class="small sub">Morning vs evening comparison appears once each has ${SESS_MIN} hunts (morning ${g.Morning.length}, evening ${g.Evening.length}).</p>`; return; }
  const row = (k) => { const L = g[k], birds = L.reduce((a, r) => a + parseSpecies(r).reduce((x, [, c]) => x + c, 0), 0),
      hd = L.reduce((a, r) => a + huntersOf(r), 0), seen = L.reduce((a, r) => a + Math.max(SEEN_IDX[r.ducks] ?? 0, SEEN_IDX[r.geese] ?? 0), 0) / L.length,
      wx = L.filter((r) => r.wx_temp !== "" && r.wx_temp != null), t = wx.length ? (wx.reduce((a, r) => a + +r.wx_temp, 0) / wx.length).toFixed(1) + " °C" : "–";
    return `<tr><td>${k === "Evening" ? SUNDN : SUNUP}${k} <span class="small">(${HUNT_TOD_LABEL[k]})</span></td><td class="num">${L.length}</td><td class="num">${birds}</td><td class="num">${hd ? (birds / hd).toFixed(1) : "–"}</td><td>${SEEN_NAMES[Math.round(seen)]}</td><td class="num">${t}</td></tr>`; };
  el.innerHTML = `<h4>Morning vs evening hunts</h4><div style="overflow-x:auto"><table><tbody><tr><th>Hunt time</th><th class="num">Hunts</th><th class="num">Birds</th><th class="num">Per hunter</th><th>Avg birds seen</th><th class="num">Avg temp</th></tr>${row("Morning")}${row("Evening")}</tbody></table></div>`;
}
function resetForm() {
  editId = null; entryWx = null; wxToken++;
  ["ducks", "geese"].forEach((n) => seenSet(n, null)); setRadio("moving", "Not sure"); setRadio("kind", "Hunt"); setRadio("tod", "Morning");
  $("f_spot").value = ""; $("f_date").value = ""; spSet(null); $("f_note").value = ""; $("f_hunters").value = 1; $("f_limited").checked = false;
  try { $("f_by").value = localStorage.getItem(BY_KEY) || ""; } catch (e) { $("f_by").value = ""; }
  setRadio("loc", "spot"); curArea = ""; applyLoc(true);
  applyKind(); $("f_msg").textContent = ""; $("f_spothint").textContent = "";
  $("logform").style.display = "none"; $("newentry").style.display = "";
  addForEntry = false; drawSpots(); showLookup(); renderWx();
}
function spotChanged() {
  if ($("f_spot").value === "__new__") {
    addForEntry = true; $("f_spot").value = "";
    $("f_spothint").textContent = "Click the map to drop a pin, name the spot and save it.";
    $("spotmap").scrollIntoView({ behavior: "smooth", block: "center" });
    return;
  }
  addForEntry = false; $("f_spothint").textContent = "";
  drawSpots(); showSpot($("f_spot").value);
  entryWx = null; loadWx(); showLookup();
}
function renderLog() {
  renderLastHunt();
  renderByFilter();
  const f = $("filterspot").value, fk = $("filterkind") ? $("filterkind").value : "", fb = $("filterby") ? $("filterby").value : "";
  const log = load().filter((r) => !f || (f === "__none__" ? !r.spot_id && !isArea(r) : f === "__area__" ? isArea(r) : r.spot_id === f)).filter((r) => !fk || (fk === "Scout") === isScout(r)).filter((r) => !fb || (fb === "__none__" ? !byOf(r) : byOf(r) === fb))
    .sort((a, b) => b.date.localeCompare(a.date));
  const sc = (v) => v !== "" && v != null ? ` · ${v}/10` : "";
  const level = (r) => lateRec(r) && (r.fc_level || r.after_level)
    ? (r.fc_level ? `Late season${sc(r.fc_score)}` : `Late season${r.after_setup !== "" && r.after_setup != null ? ` · Front ${r.after_setup}/10` : ""}${sc(r.after_score)} (after)`)
    : r.fc_level ? `${r.fc_level} ${pct(numOrNull(r.fc_chance))}${sc(r.fc_score)}`
    : r.after_level ? `${r.after_level} ${pct(numOrNull(r.after_chance))}${sc(r.after_score)} (after)` : "no forecast";
  const flag = (r) => (r.fc_level ? yes(r.fc_cold_front) : yes(r.after_cold_front)) ? "Yes" : "–";
  const EDIT_I = '<svg width="16" height="16" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true"><path d="M4 20h4L19 9l-4-4L4 16z"/><path d="M13.5 6.5l4 4"/></svg>';
  const DEL_I = '<svg width="16" height="16" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true"><path d="M4 7h16M9 7V4h6v3M6 7l1 13h10l1-13"/></svg>';
  let month = "";
  $("logtable").innerHTML = log.length ? log.map((r) => {
    const wx = r.wx_wind_speed !== "" && r.wx_wind_speed != null;
    const fc = !!r.fc_level, sc = numOrNull(fc ? r.fc_score : r.after_score);
    const mo = (r.date || "").slice(0, 7), mh = mo !== month ? `<div class="lgmonth">${esc(new Date(mo + "-15T12:00:00").toLocaleDateString("en-US", { month: "long", year: "numeric" }))}</div>` : "";
    month = mo;
    const chips = [];
    if (r.fc_level || r.after_level) chips.push(lateRec(r) ? `<span class="lgchip">Late season</span>` : `<span class="lgchip ${esc(fc ? r.fc_level : r.after_level)}">Push ${esc(fc ? r.fc_level : r.after_level)}</span>`);
    if (yes(fc ? r.fc_cold_front : r.after_cold_front)) chips.push(`<span class="lgchip front">❄ Cold front</span>`);
    if (wx) chips.push(`<span class="lgchip">${wArrow((+r.wx_wind_dir + 180) % 360, 13, "#2F4A3A")} from ${compass(+r.wx_wind_dir)}, ${Math.round(+r.wx_wind_speed)} km/h</span>`,
                       `<span class="lgchip">🌡 ${(+r.wx_temp).toFixed(1)} °C</span>`);
    const fl = fc ? r.fc_flying : r.after_flying; if (fl) chips.push(`<span class="lgchip">Flying ${esc(fl)}</span>`);
    const scout = isScout(r);
    if (!scout) { const h = huntersOf(r), tot = parseSpecies(r).reduce((a, [, c]) => a + c, 0);
      chips.push(`<span class="lgchip" title="Hunters in group">👥 ${h} hunter${h === 1 ? "" : "s"}</span>`);
      if (r.harvested !== "" && r.harvested != null) chips.push(`<span class="lgchip" title="${tot} bird${tot === 1 ? "" : "s"} ÷ ${h} hunter${h === 1 ? "" : "s"}">${(tot / h).toFixed(1)} per hunter</span>`); }
    chips.push(`<span class="lgchip">${esc(seenLine(r))}${r.moving ? ` · ${esc(movingTxt(r.moving))}` : ""}</span>`);
    const sp = parseSpecies(r);
    const tags = scout ? "" : sp.length ? sp.map(([n, c]) => `<span class="lgtag">${esc(n)} ×${c}</span>`).join("")
      : `<span class="lgtag none">${r.harvested === "" || r.harvested == null ? "Harvest not recorded" : "No birds taken"}</span>`;
    const tip = "Forecast before the day: " + fcText(r) + ". After the fact: " + afterText(r);
    const lc = limitCheck(r);
    const tod = sessOf(r), todTxt = `${tod} (${r.wx_window || (scout ? TOD_LABEL : HUNT_TOD_LABEL)[tod]})`;
    if (byOf(r)) chips.push(`<span class="lgchip" title="Logged by">👤 ${esc(byOf(r))}</span>`);
    if (!scout) chips.unshift(`<span class="lgchip sess" title="${esc(`${tod} hunt; weather ${r.wx_window || HUNT_TOD_LABEL[tod]}`)}">${tod === "Evening" ? SUNDN : SUNUP}${tod}</span>`);
    return mh + `<article class="lgentry${scout ? " scout" : ""}${lc.on ? " gold10" : ""}"${lc.on ? ` title="${esc(lc.why)}"` : ""}>` +
      (scout ? `<div class="lgbadge scout" title="${esc(`Scouting trip, ${todTxt}. ` + tip)}">${BINOC}</div>`
             : `<div class="lgbadge ${sc == null ? "" : scoreCls(sc)}" title="${esc((sc == null ? "No hunt score. " : `Hunt score ${sc}/10${fc ? " (as forecast)" : " (after the fact)"}. `) + tip)}">${sc == null ? "–" : sc}<small>/10</small></div>`) +
      `<div class="lgemain"><div class="lgetitle">${esc(nice(r.date, true))} <span>·<span class="locico${isArea(r) ? " area" : ""}" title="${isArea(r) ? "General area (10 km square): no pin saved" : "Exact spot"}">${isArea(r) ? LOC_SQ : LOC_PIN}</span>${esc(spotName(r))}</span>` +
      (scout ? `<span class="scouttag" title="Scouting trip: sightings only, not counted in harvest, birds per hunter or limits">${BINOC} Scout · ${esc(tod)}</span>`
             : `<span class="hunttag" title="Hunt">${GUN} Hunt</span>`) +
      `${lc.on ? `<span class="limitbadge" title="${esc(lc.why)}">${LIMIT_CROWN} Limit</span>` : ""}</div>` +
      `<div class="lgchips">${chips.join("")}</div><div class="lgtags">${tags}${!scout && sp.length ? `<span class="lgtag none">Total ${sp.reduce((a, [, c]) => a + c, 0)}</span>` : ""}</div>` +
      (r.note ? `<div class="lgnoteline">${esc(r.note)}</div>` : "") + `</div>` +
      `<div class="lgacts">${!wx && entryLL(r) ? `<button class="act ghost lgfill" data-fill="${esc(r.id)}" type="button">Fill weather</button>` : ""}` +
      `<button class="lgicon" data-edit="${esc(r.id)}" type="button" aria-label="Edit" title="Edit">${EDIT_I}</button>` +
      `<button class="lgicon del" data-del="${esc(r.id)}" type="button" aria-label="Delete" title="Delete">${DEL_I}</button></div></article>`;
  }).join("") : `<div class="lgempty">No entries${f ? " for this spot" : " yet"}. Tap "+ New log entry" after your next hunt or scouting trip.</div>`;
  renderStats();
  renderSpeciesMonth(); renderSessSplit();
}
async function fillRow(id) {
  const r = load().find((x) => x.id === id); if (!r) return;
  try {
    const ll = entryLL(r); if (!ll) return;
    const w = await fetchWx(ll[0], ll[1], r.date, wxWindow(r.kind, r.time_of_day, ll[0], ll[1], r.date));
    save(load().map((x) => x.id === id ? { ...x, ...w } : x)); renderLog();
  } catch (e) { $("importmsg").textContent = `Couldn't fetch weather for ${r.date} (${e.message}).`; }
}

// ---- Hunt history: what was forecast before each hunt or scout vs what was logged (a check only, never used for fitting) ----
// Predicted band from the archived hunt score: 0-3 Low, 4-6 Med, 7-10 High.
// Logged band from birds seen (the higher of ducks and geese, or the one picked): None or Low = Low, Med = Med, High or Extremely high = High.
const HH_BANDS = ["Low", "Med", "High"];
const hhPred = (sc) => sc <= 3 ? 0 : sc <= 6 ? 1 : 2;
const hhSeenIdx = (r, k) => { const v = SEEN_NUM[r[k]]; return v == null ? 0 : Math.min(v, 3); };     // 0 None, 1 Low, 2 Med, 3 High (Extremely high counts as High)
const hhLogBand = (i) => i <= 1 ? 0 : i === 2 ? 1 : 2;
const hhSeason = (d) => { const y = +d.slice(0, 4), m = +d.slice(5, 7); const s = m >= 7 ? y : y - 1; return `${s}-${String((s + 1) % 100).padStart(2, "0")}`; };
const hhPlace = (r) => isArea(r) ? "area:" + r.area_cell : r.spot_id ? "spot:" + r.spot_id : "none";
const HH_SEEN_Y = [0.6, 2, 5, 8.5];               // where None/Low/Med/High dots sit on the 0-10 hunt score scale (centre of each band)
const HH_DUCK = "#1f6fb2", HH_GOOSE = "#b8641e";
let hhF = { season: "", place: "", birds: "both" };
function hhRows() {
  return load().filter((r) => /^\d{4}-\d{2}-\d{2}$/.test(r.date || "")).map((r) => {
    const fc = lookup(r.date);
    const score = fc.fc_score === "" || fc.fc_score == null ? null : +fc.fc_score;
    const d = hhSeenIdx(r, "ducks"), g = hhSeenIdx(r, "geese");
    const seen = hhF.birds === "ducks" ? d : hhF.birds === "geese" ? g : Math.max(d, g);
    const o = { r, fc, score, d, g, seen, season: hhSeason(r.date), place: hhPlace(r) };
    if (fc.fc_level && score != null) {
      o.pb = hhPred(score); o.lb = hhLogBand(seen);
      o.result = o.pb === o.lb ? "Match" : o.pb > o.lb ? "Over" : "Under";
    }
    return o;
  }).sort((a, b) => b.r.date.localeCompare(a.r.date) || String(b.r.id).localeCompare(String(a.r.id)));
}
function hhFilterBar(all) {
  const seasons = [...new Set(all.map((o) => o.season))].sort().reverse();
  const places = new Map();
  all.forEach((o) => { if (!places.has(o.place)) places.set(o.place, o.place === "none" ? "(no spot)" : spotName(o.r)); });
  const opt = (v, t, cur) => `<option value="${esc(v)}"${v === cur ? " selected" : ""}>${esc(t)}</option>`;
  return `<div class="hhfilters">` +
    `<label>Season <select id="hh_season">${opt("", "All seasons", hhF.season)}${seasons.map((x) => opt(x, x.replace("-", "–"), hhF.season)).join("")}</select></label>` +
    `<label>Spot or area <select id="hh_place">${opt("", "All spots and areas", hhF.place)}${opt("areas", "All general areas", hhF.place)}` +
      [...places].sort((a, b) => a[1].localeCompare(b[1])).map(([v, t]) => opt(v, t, hhF.place)).join("") + `</select></label>` +
    `<label>Birds <select id="hh_birds">${opt("both", "Ducks and geese (higher)", hhF.birds)}${opt("ducks", "Ducks only", hhF.birds)}${opt("geese", "Geese only", hhF.birds)}</select></label></div>`;
}
function hhChart(rows, cw) {
  const pts = rows.filter((o) => o.result).slice().sort((a, b) => a.r.date.localeCompare(b.r.date));
  if (!pts.length) return `<p class="hhempty">Nothing to chart yet: no logged day in this view has a forecast saved before it.</p>`;
  const t = (d) => Date.parse(d + "T12:00:00");
  let t0 = t(pts[0].r.date) - 3 * 864e5, t1 = t(pts[pts.length - 1].r.date) + 3 * 864e5;
  if (t1 - t0 < 14 * 864e5) { const m = (t0 + t1) / 2; t0 = m - 7 * 864e5; t1 = m + 7 * 864e5; }
  const W = Math.max(300, Math.round(cw || 640)), H = W < 500 ? 230 : 250, L = 34, R = 46, T = 10, B = 28, pw = W - L - R, ph = H - T - B;
  const X = (d) => L + (t(d) - t0) / (t1 - t0) * pw, Y = (v) => T + (1 - v / 10) * ph;
  let s = `<svg viewBox="0 0 ${W} ${H}" role="img" aria-label="Hunt score and birds seen by date">`;
  [[0, 3.5, "#c0392b", "Low"], [3.5, 6.5, "#d98c2b", "Med"], [6.5, 10, "#3f8f4f", "High"]].forEach(([a, b, c, n]) => {
    s += `<rect x="${L}" y="${Y(b)}" width="${pw}" height="${Y(a) - Y(b)}" fill="${c}" fill-opacity=".07"/>` +
         `<text x="${L + pw + 6}" y="${(Y(a) + Y(b)) / 2 + 4}" font-size="11" fill="#5d655f">${n}</text>`;
  });
  [0, 3, 6, 10].forEach((v) => { s += `<line x1="${L}" x2="${L + pw}" y1="${Y(v)}" y2="${Y(v)}" stroke="#2F4A3A" stroke-opacity=".08"/><text x="${L - 6}" y="${Y(v) + 4}" font-size="11" fill="#5d655f" text-anchor="end">${v}</text>`; });
  const days = (t1 - t0) / 864e5, step = Math.max(days > 60 ? 14 : days > 25 ? 7 : 3, Math.ceil(days / Math.max(3, Math.floor(pw / 60))));
  for (let k = Math.ceil(t0 / 864e5); k * 864e5 <= t1; k++) {
    const dt = new Date(k * 864e5); if (Math.round((k * 864e5 - t0) / 864e5) % step) continue;
    const ds = dt.toISOString().slice(0, 10), x = X(ds);
    s += `<text x="${x}" y="${H - 8}" font-size="11" fill="#5d655f" text-anchor="middle">${MON0[dt.getUTCMonth()]} ${dt.getUTCDate()}</text>`;
  }
  s += `<path d="${pts.map((o, i) => `${i ? "L" : "M"}${X(o.r.date).toFixed(1)},${Y(o.score).toFixed(1)}`).join("")}" fill="none" stroke="#2F4A3A" stroke-width="2" stroke-linejoin="round"/>`;
  pts.forEach((o) => {
    const x = X(o.r.date), tip = `${nice(o.r.date, true)} · ${spotName(o.r)}: hunt score ${o.score}/10 forecast; ducks ${o.r.ducks || "None"}, geese ${o.r.geese || "None"}`;
    s += `<circle cx="${x}" cy="${Y(o.score)}" r="3" fill="#2F4A3A"><title>${esc(tip)}</title></circle>`;
    if (hhF.birds !== "geese") s += `<circle class="hhpt" cx="${x - 4}" cy="${Y(HH_SEEN_Y[o.d])}" r="5" fill="${HH_DUCK}" stroke="#fff" stroke-width="2"><title>${esc(tip)}</title></circle>`;
    if (hhF.birds !== "ducks") { const y = Y(HH_SEEN_Y[o.g]), gx = x + 4; s += `<path class="hhpt" d="M${gx},${y - 6}L${gx + 6},${y}L${gx},${y + 6}L${gx - 6},${y}Z" fill="${HH_GOOSE}" stroke="#fff" stroke-width="2"><title>${esc(tip)}</title></path>`; }
  });
  return s + `</svg>`;
}
function hhMatrix(rows) {
  const cmp = rows.filter((o) => o.result);
  if (!cmp.length) return `<p class="hhempty">No comparisons yet.</p>`;
  const n = [[0, 0, 0, 0], [0, 0, 0, 0], [0, 0, 0, 0]];
  cmp.forEach((o) => n[o.pb][o.seen]++);
  const mx = Math.max(1, ...n.flat());
  let h = `<table class="hhmx"><thead><tr><th></th><th colspan="4" class="axis">Logged birds seen</th></tr><tr><th></th>` +
    ["None", "Low", "Med", "High"].map((c) => `<th>${c}</th>`).join("") + `</tr></thead><tbody>`;
  [2, 1, 0].forEach((p, i) => {
    h += `<tr><th class="rh">${i === 0 ? `<span class="axis" style="display:block">Predicted</span>` : ""}${HH_BANDS[p]}</th>`;
    [0, 1, 2, 3].forEach((c) => {
      const v = n[p][c], match = hhLogBand(c) === p, lab = match ? "match" : p > hhLogBand(c) ? "over" : "under";
      h += `<td class="${match ? "match" : ""}" style="background:rgba(47,74,58,${v ? (0.1 + 0.5 * v / mx).toFixed(2) : 0.03});${v / mx > 0.6 ? "color:#fff" : ""}" title="Predicted ${HH_BANDS[p]}, logged ${["None", "Low", "Med", "High"][c]}: ${v} (${lab})">${v || "·"}<small>${lab}</small></td>`;
    });
    h += `</tr>`;
  });
  return h + `</tbody></table><p class="hhmap" style="margin-top:6px">Outlined cells are matches. Left of them in the same row: the forecast was higher than what came (Over). Right of them: birds came that weren't predicted (Under).</p>`;
}
function renderHuntHistory() {
  const all = hhRows();
  const rows = all.filter((o) => (!hhF.season || o.season === hhF.season) &&
    (!hhF.place || (hhF.place === "areas" ? o.place.startsWith("area:") : o.place === hhF.place)));
  const cmp = rows.filter((o) => o.result), nf = rows.length - cmp.length;
  const pc = (k) => cmp.length ? Math.round(100 * cmp.filter((o) => o.result === k).length / cmp.length) + "%" : "–";
  const INFO = '<svg width="16" height="16" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round"><circle cx="12" cy="12" r="9"/><path d="M12 11v6M12 7.5v.5"/></svg>';
  $("hhhead").innerHTML = shHead(HI_BACK, "Hunt history", "What was forecast before each outing vs what you logged") + `<div class="shbody">` +
    `<p class="hhnote">${INFO}<span><b>A check only.</b> These results are never used to train or tune the model.</span></p>` +
    hhFilterBar(all) +
    `<div class="hhsum"><div class="hhstat"><b>${cmp.length}</b><span>outings compared</span></div>` +
    `<div class="hhstat m"><b>${pc("Match")}</b><span>match</span></div><div class="hhstat o"><b>${pc("Over")}</b><span>over</span></div>` +
    `<div class="hhstat u"><b>${pc("Under")}</b><span>under</span></div>` +
    (nf ? `<div class="hhstat"><b>${nf}</b><span>no forecast saved</span></div>` : "") + `</div>` +
    `<p class="hhmap"><b>How they're matched:</b> the forecast is the latest one saved the day before the outing or earlier. ` +
    `Its hunt score becomes Low (0–3), Med (4–6) or High (7–10). Birds seen use the higher of ducks and geese (or the one picked above): ` +
    `None or Low = Low, Med = Med, High or Extremely high = High. <b>Match</b>: same band. <b>Over</b>: the forecast was higher than what came. ` +
    `<b>Under</b>: birds came that weren't predicted. Days with no forecast saved before them (the archive starts Dec 14, 2026) are listed but left out of the comparisons.</p></div>`;
  $("hhchartcard").innerHTML = shHead(HI_CHART, "Hunt score vs birds seen", "Forecast hunt score (line) and what you logged (dots)") + `<div class="shbody">` +
    `<div class="hhleg"><span><i style="width:16px;height:2px;background:#2F4A3A;vertical-align:3px"></i>Forecast hunt score</span>` +
    (hhF.birds !== "geese" ? `<span><i style="width:10px;height:10px;border-radius:50%;background:${HH_DUCK}"></i>Ducks seen</span>` : "") +
    (hhF.birds !== "ducks" ? `<span><i style="width:9px;height:9px;background:${HH_GOOSE};transform:rotate(45deg)"></i>Geese seen</span>` : "") + `</div>` +
    `<div id="hhchart">${hhChart(rows)}</div>` +
    `<p class="hhmap">One scale: dots sit in the band they map to (None and Low low down, Med in the middle, High at the top), so a dot in the same band as the line is a match.</p></div>`;
  $("hhchart").innerHTML = hhChart(rows, $("hhchart").clientWidth);     // redraw at the card's real width so text stays readable on a phone
  $("hhmxcard").innerHTML = shHead(HI_STAR, "Predicted vs logged", "Count of outings in each pairing") + `<div class="shbody">${hhMatrix(rows)}</div>`;
  const yesNo = (v) => yes(v);
  const body = rows.map((o) => {
    const r = o.r, f = o.fc, scout = isScout(r);
    const pred = f.fc_level ? `<span class="hhpill lv-${esc(f.fc_level)}">Push ${esc(f.fc_level)}</span>` +
        (o.score != null ? `<span class="hhpill sc ${scoreCls(o.score)}">Hunt ${o.score}/10</span>` : `<span class="hhpill">no hunt score saved</span>`) +
        (yesNo(f.fc_cold_front) ? `<span class="hhpill cf">❄ Cold front</span>` : "") +
        `<div class="sub">Front: not saved · issued ${esc(md(f.fc_issued))}, ${f.fc_days_ahead} day${+f.fc_days_ahead === 1 ? "" : "s"} ahead</div>`
      : `<span class="sub">No forecast saved</span>`;
    const harv = scout ? "–" : (r.harvested === "" || r.harvested == null ? "–" : +r.harvested);
    const badge = o.result ? `<span class="hhbadge ${o.result}">${o.result}</span>` : `<span class="hhbadge none">No forecast saved</span>`;
    return `<tr><td><b>${esc(nice(r.date, true))}</b><div class="sub">${scout ? "Scout" : "Hunt"}${r.time_of_day ? " · " + esc(r.time_of_day) : ""}</div></td>` +
      `<td>${isArea(r) ? LOC_SQ : LOC_PIN} ${esc(spotName(r))}</td><td>${pred}</td>` +
      `<td>${esc(seenLine(r))}<div class="sub">${r.moving ? esc(movingTxt(r.moving)) : "Not sure"} · harvested ${harv}</div></td><td>${badge}</td></tr>`;
  }).join("");
  $("hhtablecard").innerHTML = shHead(ICON_LOG, "Outings", `${rows.length} logged${hhF.season || hhF.place ? " in this view" : ""}, newest first`) +
    `<div class="shbody">${rows.length ? `<div class="hhtablewrap"><table class="hhtable"><thead><tr><th>Date</th><th>Spot or area</th><th>Forecast before</th><th>Logged</th><th>Result</th></tr></thead><tbody>${body}</tbody></table></div>` +
      `<p class="hhmap" style="margin-top:8px">Front strength isn't saved in the forecast archive, so it can't be shown for past forecasts.</p>`
      : `<p class="hhempty">No hunts or scouts logged${hhF.season || hhF.place ? " in this view" : " yet"}.</p>`}</div>`;
  [["hh_season", "season"], ["hh_place", "place"], ["hh_birds", "birds"]].forEach(([id, k]) =>
    $(id).addEventListener("change", (e) => { hhF[k] = e.target.value; renderHuntHistory(); }));
}

// ---- Online accounts and sync (Supabase) ----
// Tables hunts, scouts and spots (supabase/schema.sql): one row per entry or spot, keyed by the id the page already
// uses (local_id), with the entry exactly as stored here in data. Row-level security limits every row to its owner.
const entTable = (r) => isScout(r) ? "scouts" : "hunts";
function cloudRead(k) { try { return JSON.parse(localStorage.getItem(cKey(k)) || "[]"); } catch (e) { return []; } }
function cloudQueue() { return cloudOn() ? cloudRead("queue") : []; }
function cloudSetQueue(q) { try { localStorage.setItem(cKey("queue"), JSON.stringify(q)); } catch (e) {} renderCloudStatus(); }
// Changes between two versions of the log or spots list: upserts for new or edited items, deletes for removed ones.
// An entry switched between Hunt and Scout moves table: deleted from the old one, upserted into the new one.
function cloudDiff(prev, next, tableOf) {
  const pm = new Map(prev.map((r) => [String(r.id), r])), nm = new Map(next.map((r) => [String(r.id), r])), ops = [];
  next.forEach((r) => {
    const id = String(r.id), p = pm.get(id);
    if (p && tableOf(p) !== tableOf(r)) ops.push({ t: tableOf(p), op: "del", id });
    if (!p || JSON.stringify(p) !== JSON.stringify(r)) ops.push({ t: tableOf(r), op: "up", id, data: r });
  });
  prev.forEach((p) => { if (!nm.has(String(p.id))) ops.push({ t: tableOf(p), op: "del", id: String(p.id) }); });
  return ops;
}
function cloudEnqueue(ops) {
  if (!ops.length || !cloudOn()) return;
  const q = cloudQueue().filter((o) => !ops.some((n) => n.t === o.t && n.id === o.id));   // the latest change to an item replaces older ones
  cloudSetQueue(q.concat(ops)); cloudFlushSoon();
}
let cloudTimer = null;
function consentLocal() { try { return JSON.parse(localStorage.getItem(cKey("consent")) || "null"); } catch (e) { return null; } }
function consentOk() { return !!consentLocal(); }
// Agreed already (this browser, or on file in the account)? null = couldn't tell.
async function consentCheck() {
  if (consentOk()) return true;
  if (!navigator.onLine || !CLOUD.client) return false;
  const { data, error } = await CLOUD.client.from("consents").select("agreed_at").eq("kind", "data_use").maybeSingle();
  if (error) return null;
  if (data) { localStorage.setItem(cKey("consent"), JSON.stringify({ agreed_at: data.agreed_at, sent: true })); return true; }
  return false;
}
// Sends an agreement made in this browser (also one made offline) before any entries.
async function consentSend() {
  const c = consentLocal(); if (!c || c.sent) return;
  const { error } = await CLOUD.client.from("consents").insert({ kind: "data_use", version: CONSENT_VERSION, text: CONSENT_TEXT, agreed_at: c.agreed_at });
  if (error && error.code !== "23505") throw error;   // 23505: already on file from another device
  c.sent = true; localStorage.setItem(cKey("consent"), JSON.stringify(c));
}
function consentDate() { const c = consentLocal(); return c ? new Date(c.agreed_at).toLocaleDateString([], { month: "short", day: "numeric", year: "numeric" }) : ""; }
function cloudFlushSoon() { clearTimeout(cloudTimer); cloudTimer = setTimeout(cloudFlush, 400); }
function cloudRow(t, d) {
  const row = { user_id: CLOUD.uid, local_id: String(d.id), data: d };
  if (t === "spots") row.name = d.name || null;
  else { row.date = /^\d{4}-\d{2}-\d{2}$/.test(d.date || "") ? d.date : null; try { row.spot = spotName(d); } catch (e) { row.spot = d.spot_name || null; } }
  return row;
}
// Sends the queue: upserts in batches per table (matched on user_id + local_id, so nothing is ever duplicated), then deletes.
async function cloudFlush() {
  if (!cloudOn() || !CLOUD.client || CLOUD.busy || !navigator.onLine || !consentOk()) { renderCloudStatus(); return; }
  if (!cloudQueue().length && (consentLocal() || {}).sent) { renderCloudStatus(); return; }
  const q = cloudQueue();
  CLOUD.busy = true; renderCloudStatus();
  const uid = CLOUD.uid, sent = [];
  try {
    await consentSend();
    for (const t of ["spots", "hunts", "scouts"]) {
      const ups = q.filter((o) => o.t === t && o.op === "up");
      for (let i = 0; i < ups.length; i += 200) {
        const part = ups.slice(i, i + 200);
        const { error } = await CLOUD.client.from(t).upsert(part.map((o) => cloudRow(t, o.data)), { onConflict: "user_id,local_id" });
        if (error) throw error; sent.push(...part);
      }
      const dels = q.filter((o) => o.t === t && o.op === "del");
      for (let i = 0; i < dels.length; i += 200) {
        const part = dels.slice(i, i + 200);
        const { error } = await CLOUD.client.from(t).delete().in("local_id", part.map((o) => o.id));
        if (error) throw error; sent.push(...part);
      }
    }
    CLOUD.err = "";
  } catch (e) { CLOUD.err = (e && e.message) || String(e); }
  finally {
    CLOUD.busy = false;
    if (CLOUD.uid === uid) {          // drop what was sent; anything changed meanwhile stays queued
      const done = new Set(sent.map((o) => JSON.stringify(o)));
      cloudSetQueue(cloudQueue().filter((o) => !done.has(JSON.stringify(o))));
      if (!CLOUD.err && cloudQueue().length) cloudFlushSoon();
    }
    renderCloudStatus();
  }
}
// Reads the account's entries and spots, keeping any changes still waiting to be sent on top.
async function cloudPull() {
  if (!cloudOn() || !CLOUD.client || !navigator.onLine) { renderCloudStatus(); return false; }
  const uid = CLOUD.uid;
  const getAll = async (t) => {
    let all = [];
    for (let from = 0; ; from += 1000) {
      const { data, error } = await CLOUD.client.from(t).select("local_id,data").order("local_id").range(from, from + 999);
      if (error) throw error; all = all.concat(data || []); if (!data || data.length < 1000) break;
    }
    return all;
  };
  try {
    await cloudFlush();
    const [h, sc, sp] = await Promise.all([getAll("hunts"), getAll("scouts"), getAll("spots")]);
    if (CLOUD.uid !== uid) return false;
    const q = cloudQueue().slice().sort((a, b) => (a.op === "del" ? 0 : 1) - (b.op === "del" ? 0 : 1));
    const merge = (rows, tabs) => {
      const m = new Map(rows.map((r) => [String(r.local_id), r.data]));
      q.filter((o) => tabs.includes(o.t)).forEach((o) => o.op === "del" ? m.delete(o.id) : m.set(o.id, o.data));
      return [...m.values()];
    };
    localStorage.setItem(cKey("log"), JSON.stringify(merge(h.concat(sc), ["hunts", "scouts"]).map(normEntry)));
    localStorage.setItem(cKey("spots"), JSON.stringify(merge(sp, ["spots"])));
    CLOUD.pulled = Date.now(); CLOUD.err = "";
    refreshAllViews();
    return true;
  } catch (e) { CLOUD.err = (e && e.message) || String(e); renderCloudStatus(); return false; }
}
function refreshAllViews() {
  const safe = (f) => { try { f(); } catch (e) { console.error(e); } };
  [() => onSpotsChanged(), () => renderSpots(), () => drawSpots(), () => renderLog(), () => renderBackup(), () => renderLastHunt(),
   () => renderSeasonBox(), () => renderDexTeaser(), () => renderNineDay()].forEach(safe);
  if (!$("panel-hist").hidden) safe(() => renderHuntHistory());
  if (!$("panel-dex").hidden) safe(() => renderDex(false));
  renderCloudStatus();
}
// This device's own entries and spots (the signed-out copy), for the one-time upload.
function deviceLog() { try { return (JSON.parse(localStorage.getItem(STORE_KEY2) || "[]") || []).map(normEntry); } catch (e) { return []; } }
function deviceSpots() { try { return JSON.parse(localStorage.getItem(SPOTS_KEY) || "[]") || []; } catch (e) { return []; } }
function deviceNew() {
  const have = new Set(load().map((r) => String(r.id))), haveS = new Set(loadSpots().map((s) => String(s.id)));
  const log = deviceLog().filter((r) => !have.has(String(r.id))), spots = deviceSpots().filter((s) => !haveS.has(String(s.id)));
  return { log, spots, hunts: log.filter((r) => !isScout(r)).length, scouts: log.filter(isScout).length };
}
function uploadDevice() {
  const n = deviceNew();
  if (n.spots.length) saveSpots(loadSpots().concat(n.spots));
  if (n.log.length) save(load().concat(n.log));
  localStorage.setItem(cKey("upload_asked"), "done");
  refreshAllViews();
  return n;
}
const plural = (k, w) => `${k} ${w}${k === 1 ? "" : "s"}`;
function maybeUploadPrompt() {
  if (!cloudOn() || !CLOUD.pulled || !consentOk()) return;
  try { if (localStorage.getItem(cKey("upload_asked"))) return; } catch (e) { return; }
  const n = deviceNew();
  if (!n.log.length && !n.spots.length) { localStorage.setItem(cKey("upload_asked"), "nothing"); return; }
  openAcct("upload");
}

// ---- Account dialog ----
const ACCT_ICON = '<svg width="16" height="16" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" aria-hidden="true"><circle cx="12" cy="8" r="4"/><path d="M4 21c1.5-4 4.5-6 8-6s6.5 2 8 6"/></svg>';
let acctView = "", acctMsg = { text: "", cls: "" };
function cloudState() {
  if (!cloudOn()) return { cls: "", text: "" };
  const n = cloudQueue().length;
  if (!consentOk()) return { cls: "wait", text: "Not saving to your account yet: agree to how your data is used first." };
  if (CLOUD.err && navigator.onLine) return { cls: "err", text: `Couldn't sync (${CLOUD.err}). ${n ? plural(n, "change") + " waiting; " : ""}will retry.` };
  if (!navigator.onLine) return { cls: "wait", text: n ? `Offline: ${plural(n, "change")} waiting to send.` : "Offline: showing your saved copy." };
  if (CLOUD.busy || n) return { cls: "wait", text: n ? `Sending ${plural(n, "change")}…` : "Syncing…" };
  return { cls: "ok", text: "Saved to your account. All changes sent." };
}
function renderAcctBtn() {
  const b = $("acctbtn"); if (!b) return;
  if (!SB) { b.hidden = true; return; }
  b.hidden = false;
  const st = cloudState();
  b.innerHTML = cloudOn() ? `${ACCT_ICON}<span class="adot ${st.cls}"></span><span class="alab">Account</span>` : `${ACCT_ICON}<span class="alab">Sign in</span>`;
  b.title = cloudOn() ? `Signed in as ${CLOUD.email}. ${st.text}` : "Sign in to keep your hunt log, scouts and spots in your account";
  b.setAttribute("aria-label", cloudOn() ? `Account: signed in as ${CLOUD.email}` : "Sign in");
}
function renderCloudStatus() {
  renderAcctBtn(); renderCloudNote();
  const lc = $("learnconsent");
  if (lc) { lc.hidden = !(SB && cloudOn()); if (!lc.hidden) $("learnconsenttext").textContent = CONSENT_TEXT; }
  if ($("lgwhere")) $("lgwhere").textContent = cloudOn() ? "Saved to your account and this device." : "Saved in this browser.";
  const el = $("cloudstat"); if (!el) return;
  if (!SB) { el.textContent = ""; return; }
  if (!cloudOn()) { el.className = "cloudstat"; el.textContent = "Saved in this browser only. Sign in to keep your log in your account."; return; }
  const st = cloudState(); el.className = "cloudstat " + st.cls; el.textContent = st.text;
  if (acctView === "account" && !$("acctwrap").hidden) renderAcct();
}
// Hunt log note while signed in: an empty account explained, and this browser's entries that aren't in the account yet.
let cloudNoteDone = "";
function renderCloudNote() {
  const el = $("cloudnote"); if (!el) return;
  if (!cloudOn()) { el.hidden = true; cloudNoteDone = ""; return; }
  const parts = [];
  let known = !!CLOUD.pulled; try { known = known || !!localStorage.getItem(cKey("log")); } catch (e) {}
  if (known && !load().length && !loadSpots().length)
    parts.push(`<p><b>Your account has no entries yet.</b> Entries logged in another browser or in the desktop copy stay there until you sign in on that copy and upload them.</p>`);
  const n = deviceNew(), k = n.log.length + n.spots.length;
  if (k) parts.push(`<div class="row"><span>This browser has ${plural(k, "entry").replace("entrys", "entries")} that ${k === 1 ? "isn't" : "aren't"} in your account yet: ` +
    `${plural(n.hunts, "hunt")}, ${plural(n.scouts, "scout")} and ${plural(n.spots.length, "spot")}.</span>` +
    `<button type="button" class="act accent" id="cloudupload">Upload</button></div>`);
  else if (cloudNoteDone) parts.push(`<p>${esc(cloudNoteDone)}</p>`);
  el.hidden = !parts.length; el.classList.toggle("done", !k && !!cloudNoteDone && parts.length === 1);
  el.innerHTML = parts.join("");
  const b = $("cloudupload");
  if (b) b.onclick = () => {
    const r = uploadDevice();
    cloudNoteDone = `Added ${plural(r.hunts, "hunt")}, ${plural(r.scouts, "scout")} and ${plural(r.spots.length, "spot")} to your account. This browser's own copy is kept.`;
    renderCloudNote(); cloudFlush();
  };
}
function acctSay(text, cls) { acctMsg = { text, cls: cls || "" }; const m = $("acctmsg"); if (m) { m.textContent = text; m.className = "msg " + (cls || ""); } }
function openAcct(view) { acctView = view || (cloudOn() ? "account" : "signin"); acctMsg = { text: "", cls: "" }; $("acctwrap").hidden = false; renderAcct(); const f = $("acctbox").querySelector("input,button.act"); if (f) f.focus(); }
function closeAcct() { if (acctView === "consent" && cloudOn() && !consentOk()) return; $("acctwrap").hidden = true; acctView = ""; }
function renderAcct() {
  const msg = `<p class="msg ${acctMsg.cls}" id="acctmsg" role="status">${esc(acctMsg.text)}</p>`;
  const close = `<button type="button" class="act ghost" data-acct="close">Close</button>`;
  let title = "Sign in", sub = "Keep your log in your account", body = "";
  if (acctView === "signin") {
    body = `<form id="acctform" data-acct-form="signin"><div class="acctbody">` +
      `<label>Email<input type="email" id="acct_email" autocomplete="username" required value="${esc(CLOUD.lastEmail || "")}"></label>` +
      `<label>Password<input type="password" id="acct_pw" autocomplete="current-password" required></label>` +
      `<div class="row"><button class="act accent" type="submit">Sign in</button>${close}</div>` +
      `<button type="button" class="linkbtn" data-acct="forgot">Forgot password?</button>${msg}` +
      `<p class="msg">Accounts are by invitation. Signed out, everything still works and is saved in this browser.</p></div></form>`;
  } else if (acctView === "forgot") {
    title = "Reset password"; sub = "We'll email you a link";
    body = `<form id="acctform" data-acct-form="forgot"><div class="acctbody">` +
      `<label>Email<input type="email" id="acct_email" autocomplete="username" required value="${esc(CLOUD.lastEmail || "")}"></label>` +
      `<div class="row"><button class="act accent" type="submit">Send reset link</button><button type="button" class="act ghost" data-acct="signin">Back</button></div>${msg}</div></form>`;
  } else if (acctView === "setpw") {
    title = "Set your password"; sub = CLOUD.email ? `For ${CLOUD.email}` : "";
    body = `<form id="acctform" data-acct-form="setpw"><div class="acctbody">` +
      `<label>New password (8 or more characters)<input type="password" id="acct_pw" autocomplete="new-password" minlength="8" required></label>` +
      `<label>Repeat it<input type="password" id="acct_pw2" autocomplete="new-password" minlength="8" required></label>` +
      `<div class="row"><button class="act accent" type="submit">Save password</button>${close}</div>${msg}</div></form>`;
  } else if (acctView === "consent") {
    title = "How your data is used"; sub = "Please read before your log is saved to your account";
    body = `<div class="acctbody"><p class="consent">${esc(CONSENT_TEXT)}</p>` +
      `<div class="row"><button type="button" class="act accent" data-acct="agree">I agree</button></div>${msg}</div>`;
  } else if (acctView === "upload") {
    const n = deviceNew();
    title = "Upload this device's log"; sub = "One time, per browser";
    body = `<div class="acctbody"><p style="margin:0">Upload ${plural(n.hunts, "hunt")}, ${plural(n.scouts, "scout")} and ${plural(n.spots.length, "spot")} saved on this device to your account?</p>` +
      `<p class="msg">Anything already in your account is skipped, so uploading twice never makes duplicates. This device's own copy is kept.</p>` +
      `<div class="row"><button type="button" class="act accent" data-acct="doupload">Upload</button><button type="button" class="act ghost" data-acct="notnow">Not now</button></div>${msg}</div>`;
  } else {
    const st = cloudState(), q = cloudQueue().length, n = deviceNew();
    title = "Account"; sub = CLOUD.email;
    body = `<div class="acctbody"><div class="stat">${esc(st.text)}${CLOUD.pulled ? `<br><span class="msg">Last synced ${new Date(CLOUD.pulled).toLocaleTimeString([], { hour: "numeric", minute: "2-digit" })}.</span>` : ""}</div>` +
      `<div class="row"><button type="button" class="act" data-acct="sync">Sync now</button>` +
      (n.log.length || n.spots.length ? `<button type="button" class="act" data-acct="upload">Upload this device's entries (${n.log.length + n.spots.length})</button>` : "") + `</div>` +
      `<p class="msg">Your hunts, scouts and spots are saved to your account and on this device, so the log works with no signal; changes are sent when you're back online. Only you can see them.</p>` +
      `<p class="datause"><b>How your data is used:</b> ${esc(CONSENT_TEXT)} ${consentOk() ? `<br>You agreed on ${esc(consentDate())}.` : `<br><button type="button" class="linkbtn" data-acct="consent">Read and agree</button>`}</p>` +
      `<div class="row"><button type="button" class="act ghost" data-acct="signout">Sign out</button>${close}</div>${q ? `<p class="msg bad">${plural(q, "change")} not sent yet.</p>` : ""}${msg}</div>`;
  }
  $("acctbox").innerHTML = shHead(ACCT_ICON, title, sub) + body;
}
async function acctAction(a) {
  const c = CLOUD.client;
  if (a === "close") return closeAcct();
  if (a === "signin" || a === "forgot") { acctView = a; acctMsg = { text: "", cls: "" }; return renderAcct(); }
  if (a === "upload") { acctView = "upload"; acctMsg = { text: "", cls: "" }; return renderAcct(); }
  if (a === "consent") { acctView = "consent"; acctMsg = { text: "", cls: "" }; return renderAcct(); }
  if (a === "agree") {
    if (!cloudOn()) return closeAcct();
    localStorage.setItem(cKey("consent"), JSON.stringify({ agreed_at: new Date().toISOString(), sent: false }));
    acctView = "account";
    acctMsg = navigator.onLine ? { text: "Thanks. Your log now saves to your account.", cls: "good" }
                               : { text: "Thanks. Your agreement and log will be sent to your account when you're back online.", cls: "good" };
    renderAcct(); renderCloudStatus();
    if (await cloudPull()) maybeUploadPrompt();
    return;
  }
  if (a === "notnow") { try { localStorage.setItem(cKey("upload_asked"), "later"); } catch (e) {} return closeAcct(); }
  if (a === "doupload") {
    const n = uploadDevice();
    acctView = "account"; acctMsg = { text: `Added ${plural(n.hunts, "hunt")}, ${plural(n.scouts, "scout")} and ${plural(n.spots.length, "spot")} to your account. This device's copy is kept.`, cls: "good" };
    renderAcct(); return cloudFlush();
  }
  if (a === "sync") { acctSay("Syncing…"); const ok = await cloudPull(); return acctSay(ok ? "Up to date." : (navigator.onLine ? "Couldn't sync: " + (CLOUD.err || "try again") : "You're offline; changes will send when you're back online."), ok ? "good" : "bad"); }
  if (a === "signout") {
    const q = cloudQueue().length;
    if (q && !window.confirm(`${plural(q, "change")} haven't been sent to your account yet and will be lost on this device if you sign out. Sign out anyway?`)) return;
    const uid = CLOUD.uid;
    try { await c.auth.signOut({ scope: "local" }); } catch (e) {}
    ["log", "spots", "queue"].forEach((k) => { try { localStorage.removeItem(`waterfowl_cloud_${uid}_${k}`); } catch (e) {} });
    CLOUD.uid = null; CLOUD.email = ""; CLOUD.pulled = 0; CLOUD.err = "";
    closeAcct(); refreshAllViews();
  }
}
async function acctSubmit(kind) {
  const c = CLOUD.client, email = ($("acct_email") || {}).value, pw = ($("acct_pw") || {}).value;
  if (email) CLOUD.lastEmail = email.trim();
  if (!navigator.onLine) return acctSay("You're offline. Try again when you have a signal.", "bad");
  if (kind === "signin") {
    acctSay("Signing in…");
    const { error } = await c.auth.signInWithPassword({ email: email.trim(), password: pw });
    if (error) return acctSay(error.message === "Invalid login credentials" ? "That email and password don't match an account." : error.message, "bad");
    acctView = "account"; acctMsg = { text: "Signed in.", cls: "good" };
  } else if (kind === "forgot") {
    const redirectTo = /^https?:/.test(location.href) ? location.href.split("#")[0] : (SB.site_url || undefined);
    const { error } = await c.auth.resetPasswordForEmail(email.trim(), { redirectTo });
    if (error) return acctSay(error.message, "bad");
    acctSay("If that email has an account, a reset link is on its way. Open it on this device.", "good");
  } else if (kind === "setpw") {
    if (pw.length < 8) return acctSay("Use 8 or more characters.", "bad");
    if (pw !== $("acct_pw2").value) return acctSay("The two passwords don't match.", "bad");
    const { error } = await c.auth.updateUser({ password: pw });
    if (error) return acctSay(error.message, "bad");
    acctView = "account"; acctMsg = { text: "Password saved. You're signed in.", cls: "good" }; renderAcct();
    setTimeout(afterSignIn, 1500);
  }
}
async function onAuth(ev, session) {
  const u = session && session.user, uid = u ? u.id : null;
  if (u) CLOUD.email = u.email || CLOUD.email;
  if (ev === "PASSWORD_RECOVERY" || (u && ACCT_HASH.type && /invite|recovery/.test(ACCT_HASH.type) && !ACCT_HASH.done)) { ACCT_HASH.done = true; CLOUD.uid = uid; openAcct("setpw"); }
  if (uid !== CLOUD.uid) { CLOUD.uid = uid; CLOUD.pulled = 0; CLOUD.err = ""; refreshAllViews(); }
  renderCloudStatus();
  if (uid && (ev === "SIGNED_IN" || ev === "INITIAL_SESSION") && !CLOUD.pulled && acctView !== "setpw") await afterSignIn();
}
// After sign-in: the one-time data-use box first, then the account's log, then the one-time upload offer.
async function afterSignIn() {
  if (!cloudOn()) return;
  if (!(await consentCheck())) { openAcct("consent"); renderCloudStatus(); return; }
  if (acctView === "consent") closeAcct();
  if (await cloudPull()) maybeUploadPrompt();
}
const ACCT_HASH = (() => {
  const h = location.hash || "", g = (k) => { const m = h.match(new RegExp("[#&]" + k + "=([^&]*)")); return m ? decodeURIComponent(m[1].replace(/\+/g, " ")) : ""; };
  return { type: g("type"), error: g("error_description"), done: false };
})();
function initAccount() {
  renderCloudStatus();
  if (!SB) return;
  try {
    CLOUD.client = window.supabase.createClient(SB.url, SB.key, { auth: { persistSession: true, autoRefreshToken: true, detectSessionInUrl: true, storageKey: SB_AUTH_KEY, flowType: "implicit" } });
  } catch (e) { CLOUD.err = String(e); $("acctbtn").hidden = true; return; }
  CLOUD.client.auth.onAuthStateChange((ev, session) => { setTimeout(() => onAuth(ev, session), 0); });
  if (ACCT_HASH.error) { openAcct("signin"); acctSay(ACCT_HASH.error + " Ask for a new invite or use Forgot password.", "bad"); }
  if (ACCT_HASH.type || ACCT_HASH.error) setTimeout(() => { try { history.replaceState(null, "", location.pathname + location.search); } catch (e) {} }, 1500);
  $("acctbtn").addEventListener("click", () => openAcct());
  $("acctwrap").addEventListener("click", (e) => { if (e.target === $("acctwrap")) closeAcct(); const b = e.target.closest("[data-acct]"); if (b) acctAction(b.dataset.acct); });
  $("acctwrap").addEventListener("submit", (e) => { e.preventDefault(); const f = e.target.closest("[data-acct-form]"); if (f) acctSubmit(f.dataset.acctForm); });
  document.addEventListener("keydown", (e) => { if (e.key === "Escape" && !$("acctwrap").hidden) closeAcct(); });
  window.addEventListener("online", () => cloudPull());
  window.addEventListener("offline", () => renderCloudStatus());
  document.addEventListener("visibilitychange", () => { if (document.visibilityState === "visible" && cloudOn() && Date.now() - CLOUD.pulled > 60000) cloudPull(); });
  setInterval(() => { if (cloudOn() && cloudQueue().length) cloudFlush(); }, 120000);
}

// ---- CSV ----
function toCsv() {
  const q = (v) => `"${String(v ?? "").replace(/"/g, '""')}"`;
  const rows = loadSpots().map((s) => EXPORT_COLS.map((c) => q(c === "record" ? "spot" : (SPOT_COLS.includes(c) ? s[c] : ""))).join(","))
    .concat(load().map((r) => EXPORT_COLS.map((c) => q(c === "record" ? "entry" : (ENTRY_COLS.includes(c) ? r[c] : ""))).join(",")));
  return [EXPORT_COLS.join(",")].concat(rows).join("\r\n");
}
function parseCsv(text) {
  const rows = []; let row = [], f = "", q = false;
  for (let i = 0; i < text.length; i++) {
    const c = text[i];
    if (q) { if (c === '"') { if (text[i + 1] === '"') { f += '"'; i++; } else q = false; } else f += c; }
    else if (c === '"') q = true;
    else if (c === ",") { row.push(f); f = ""; }
    else if (c === "\n" || c === "\r") { if (c === "\r" && text[i + 1] === "\n") i++; row.push(f); rows.push(row); row = []; f = ""; }
    else f += c;
  }
  if (f !== "" || row.length) { row.push(f); rows.push(row); }
  return rows.filter((r) => r.some((v) => v !== ""));
}
// Reads this page's export, the earlier hunt log export (no "record" column) and the first one (no "id" column).
function importText(text) {
  const rows = parseCsv(text.replace(/^﻿/, ""));
  const head = rows.shift() || [];
  if (!head.includes("date") && !head.includes("record")) return { ok: false, msg: "That file isn't a hunt log export." };
  const log = load(), have = new Set(log.map((r) => r.id));
  const spots = loadSpots(), haveS = new Set(spots.map((s) => s.id));
  let added = 0, addedS = 0, skipped = 0;
  rows.forEach((vals, k) => {
    const r = {}; head.forEach((h, j) => r[h] = vals[j] ?? "");
    const kind = r.record || "entry";
    if (kind === "spot") {
      if (!r.id || haveS.has(r.id) || !r.name || isNaN(+r.lat) || isNaN(+r.lon) || r.lat === "" || r.lon === "") { skipped++; return; }
      spots.push({ id: r.id, name: r.name, lat: +r.lat, lon: +r.lon, ...(r.best_wind ? { best_wind: r.best_wind } : {}) }); haveS.add(r.id); addedS++; return;
    }
    if (!/^\d{4}-\d{2}-\d{2}$/.test(r.date)) { skipped++; return; }
    if (!r.id) {                      // first export format: date, spot, score, birds_seen, forecast, notes
      r.id = "imp" + r.date.replace(/-/g, "") + k;
      r.note = [r.spot, r.birds_seen && r.birds_seen !== "0" ? `${r.birds_seen} birds` : "", r.score ? `score ${r.score}` : "", r.notes]
        .filter(Boolean).join("; ");
      Object.assign(r, lookup(r.date));
    }
    if (have.has(r.id)) { skipped++; return; }
    const e = {}; ENTRY_COLS.forEach((c) => e[c] = r[c] ?? "");
    log.push(normEntry(e)); have.add(r.id); added++;
  });
  saveSpots(spots); save(log);
  return { ok: true, msg: `Imported ${addedS} spot${addedS === 1 ? "" : "s"} and ${added} entr${added === 1 ? "y" : "ies"}; ${skipped} skipped (already here or not valid).` };
}

// Activity guide under the duck and goose pickers (ranges come from COUNT_GUIDE in build_app.py)
function initCountGuide() {
  const g = DATA.count_guide || {};
  [["ducks", "Ducks"], ["geese", "Geese"]].forEach(([k, name]) => {
    const r = g[k]; if (!r) return;
    const line = Object.entries(r).filter(([lv]) => lv !== "Other").map(([lv, v]) => `${lv === "Medium" ? "Med" : lv} = ${v}`).join(", ");
    $(k + "_hint").textContent = `${name} seen: ${line}. Other: type the actual count (counted as Extremely high).`;
    document.querySelectorAll(`input[name="${k}"]`).forEach((inp) => {
      const lab = document.querySelector(`label[for="${inp.id}"]`);
      if (lab && inp.value === "Other") lab.title = `${name}: type the actual count, e.g. 500 or 2000. Counted as Extremely high.`;
      else if (lab && r[inp.value]) lab.title = `${name} ${inp.value}: ${r[inp.value]} seen in the morning`;
    });
  });
}
// ---- Backups ----
// Entries live in localStorage "waterfowl_hunt_log_v2" and spots in "waterfowl_spots_v1", in this browser only.
const BACKUP_KEY = "waterfowl_last_backup_v1", BACKUP_REMIND_DAYS = 7;
let bkJustSaved = false;
const bkLast = () => { try { return localStorage.getItem(BACKUP_KEY) || ""; } catch (e) { return ""; } };
function bkDownload(name, text, type) {
  const a = document.createElement("a");
  a.href = URL.createObjectURL(new Blob([text], { type })); a.download = name;
  document.body.appendChild(a); a.click(); a.remove();
  setTimeout(() => URL.revokeObjectURL(a.href), 2000);
}
function backupNow() {
  bkDownload("hunt_log_backup.csv", toCsv(), "text/csv");
  setTimeout(() => bkDownload("spots_backup.json", JSON.stringify({ app: "Flock Finder", kind: "spots", saved: new Date().toISOString(), spots: loadSpots() }, null, 2), "application/json"), 400);
  try { localStorage.setItem(BACKUP_KEY, new Date().toISOString()); } catch (e) {}
  bkJustSaved = false; renderBackup(true);
}
function bkChanged() { bkJustSaved = true; setTimeout(() => renderBackup(), 0); }
function renderBackup(done) {
  const el = $("bkbar"); if (!el) return;
  const n = load().length, ns = loadSpots().length, last = bkLast();
  const ICO = '<span class="bkico" aria-hidden="true"><svg width="16" height="16" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2.2" stroke-linecap="round" stroke-linejoin="round"><path d="M12 4v11M7 10l5 5 5-5M5 20h14"/></svg></span>';
  const btn = (id, t, cls) => `<button class="act ${cls || "ghost"}" type="button" id="${id}">${t}</button>`;
  el.className = "bkbar";
  if (!n && !ns) {
    el.innerHTML = ICO + `<span class="bkmsg"><b>${cloudOn() ? "Your account's log is empty." : "Your log is empty in this browser."}</b> If you have a backup (hunt_log_backup.csv, spots_backup.json or an export), restore it here.</span>` +
      `<span class="bkbtns">${btn("bk_restore", "Restore from a backup", "accent")}</span>`;
    $("bk_restore").addEventListener("click", () => $("importfile").click());
    return;
  }
  const days = last ? Math.floor((Date.now() - new Date(last).getTime()) / 86400000) : null;
  const when = last ? new Date(last).toLocaleDateString("en-US", { weekday: "short", month: "short", day: "numeric", year: "numeric" }) : "never";
  const due = days == null || days > BACKUP_REMIND_DAYS;
  let msg = `<b>Last backup: ${when}</b>${days != null && days > 0 ? ` (${days} day${days === 1 ? "" : "s"} ago)` : days === 0 ? " (today)" : ""}. `;
  if (done) { msg = `<b>Backed up ${when}.</b> Two files went to your download folder: hunt_log_backup.csv (entries with species, and spots) and spots_backup.json. Keep a copy somewhere safe, such as OneDrive.`; el.classList.add("fresh"); }
  else if (bkJustSaved) { msg += `${cloudOn() ? "Saved to your account." : "Saved in this browser."} Back up now so a browser reset can't lose it.`; el.classList.add("due"); }
  else if (due) { msg += last ? `It's been over a week; a quick backup keeps your log safe.` : `Your log hasn't been backed up yet.`; el.classList.add("due"); }
  else msg += `${n} entr${n === 1 ? "y" : "ies"} and ${ns} spot${ns === 1 ? "" : "s"} in this browser.`;
  el.innerHTML = ICO + `<span class="bkmsg">${msg}</span><span class="bkbtns">${btn("bk_now", "Back up now", due || bkJustSaved ? "accent" : "ghost")}</span>`;
  $("bk_now").addEventListener("click", backupNow);
}
// Restore spots from spots_backup.json (or a plain array of spots)
function importSpotsJson(text) {
  let d; try { d = JSON.parse(text); } catch (e) { return { ok: false, msg: "That file isn't valid JSON." }; }
  const list = Array.isArray(d) ? d : Array.isArray(d.spots) ? d.spots : null;
  if (!list) return { ok: false, msg: "That file isn't a spots backup." };
  const spots = loadSpots(), have = new Set(spots.map((s) => s.id)); let added = 0, skipped = 0;
  list.forEach((x) => {
    if (!x || !x.id || have.has(x.id) || !x.name || isNaN(+x.lat) || isNaN(+x.lon)) { skipped++; return; }
    spots.push({ id: String(x.id), name: String(x.name), lat: +x.lat, lon: +x.lon, ...(x.best_wind ? { best_wind: String(x.best_wind) } : {}) }); have.add(x.id); added++;
  });
  saveSpots(spots);
  return { ok: true, msg: `Imported ${added} spot${added === 1 ? "" : "s"}; ${skipped} skipped (already here or not valid).` };
}
function initLog() {
  initCountGuide();
  $("birdtype").title = BIRD_TIP;
  initSpotMap();
  $("ns_save").addEventListener("click", saveNewSpot);
  $("ns_cancel").addEventListener("click", () => { endNewSpot(); if (addForEntry) { addForEntry = false; $("f_spothint").textContent = ""; } });
  $("ns_name").addEventListener("keydown", (e) => { if (e.key === "Enter") { e.preventDefault(); saveNewSpot(); } });
  $("spotlist").addEventListener("change", (e) => {
    const sel = e.target.closest("select.spbw"); if (!sel) return;
    saveSpots(loadSpots().map((x) => { if (x.id !== sel.dataset.id) return x; const y = { ...x }; if (sel.value) y.best_wind = sel.value; else delete y.best_wind; return y; }));
    if (wInit) wPinArrows();
  });
  $("spotlist").addEventListener("click", (e) => {
    const b = e.target.closest("button"); if (!b) return;
    const li = b.closest("li"), id = li.dataset.id, s = spotById(id); if (!s) return;
    if (b.dataset.act === "show") showSpot(id);
    else if (b.dataset.act === "delete") {
      const n = load().filter((r) => r.spot_id === id).length;
      if (!confirm(`Delete "${s.name}"?` + (n ? ` Its ${n} log entr${n === 1 ? "y keeps" : "ies keep"} the name.` : ""))) return;
      save(load().map((r) => r.spot_id === id ? { ...r, spot_id: "", spot_name: s.name } : r));
      saveSpots(loadSpots().filter((x) => x.id !== id)); renderSpots();
    } else if (b.dataset.act === "rename") {
      li.querySelector(".spchipname").outerHTML = `<span class="spchipname">${SP_PIN}<input type="text" maxlength="60" class="rn" value="${esc(s.name)}" aria-label="New name"></span>`;
      b.innerHTML = '<svg width="14" height="14" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2.6" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true"><path d="M5 12l5 5 9-10"/></svg>';
      b.title = "Save name"; b.setAttribute("aria-label", "Save name"); b.dataset.act = "dorename";
      const rn = li.querySelector(".rn"); rn.focus();
      rn.addEventListener("keydown", (e) => { if (e.key === "Enter") { e.preventDefault(); b.click(); } else if (e.key === "Escape") renderSpots(); });
    } else if (b.dataset.act === "dorename") {
      const name = li.querySelector(".rn").value.trim(); if (!name) return;
      saveSpots(loadSpots().map((x) => x.id === id ? { ...x, name } : x));
      save(load().map((r) => r.spot_id === id ? { ...r, spot_name: name } : r)); renderSpots();
    }
  });
  $("newentry").addEventListener("click", () => { resetForm(); openForm(); $("f_spot").focus(); });
  $("f_spot").addEventListener("change", spotChanged);
  document.querySelectorAll('input[name="loc"]').forEach((el) => el.addEventListener("change", () => applyLoc()));
  $("areamap").addEventListener("click", (e) => {
    const c = e.target.closest(".areacell"); if (!c) return;
    curArea = c.dataset.id; drawAreaMap(); drawSpots(); entryWx = null; loadWx(); showLookup();
  });
  $("f_date").addEventListener("change", () => { showLookup(); entryWx = null; loadWx(); });
  const hn = (k) => { $("f_hunters").value = Math.max(1, Math.min(20, (Math.round(+$("f_hunters").value) || 1) + k)); };
  $("hn_minus").addEventListener("click", () => { hn(-1); limitFormHint(); }); $("hn_plus").addEventListener("click", () => { hn(1); limitFormHint(); });
  $("f_hunters").addEventListener("input", limitFormHint); $("f_date").addEventListener("change", limitFormHint);
  ["ducks", "geese"].forEach((k) => document.querySelectorAll(`input[name="${k}"]`).forEach((inp) => inp.addEventListener("change", () => {
    const o = radio(k) === "Other"; $(k + "_countrow").hidden = !o; if (o) { $(k + "_count").focus(); $(k + "_count").select(); }
  })));
  $("sp_add").addEventListener("click", () => { spAdd(); if (capClamp($("sp_rows").lastElementChild)) { spTotal(); renderCaps(true); } const s = $("sp_rows").lastElementChild.querySelector(".spsel"); if (s) s.focus(); });
  $("sp_rows").addEventListener("click", (e) => {
    const b = e.target.closest("button[data-sp]"); if (!b) return;
    const row = b.closest(".sprow"), inp = row.querySelector(".spn");
    if (b.dataset.sp === "x") row.remove(); else inp.value = Math.max(0, (+inp.value || 0) + +b.dataset.sp);
    const snapped = b.dataset.sp === "1" && capClamp(row);
    spTotal(); if (snapped) renderCaps(true);
  });
  $("sp_rows").addEventListener("input", (e) => {
    if (!e.target.classList.contains("spfind")) {
      const snapped = e.target.classList.contains("spn") && capClamp(e.target.closest(".sprow"));
      spTotal(); if (snapped) renderCaps(true); return;
    }
    const row = e.target.closest(".sprow"), sel = row.querySelector(".spsel"), note = row.querySelector(".spfindnote"), hits = spFind(e.target.value);
    note.hidden = !e.target.value.trim();
    if (!hits.length) { note.textContent = e.target.value.trim().length < 2 ? "" : "No match. Pick from the list or choose Other."; return; }
    sel.value = hits[0]; sel.dispatchEvent(new Event("change", { bubbles: true }));
    note.textContent = hits.length > 1 ? `Picked ${hits[0]}. Also: ${hits.slice(1, 4).join(", ")}; change it in the list if needed.` : `Picked ${hits[0]}.`;
  });
  $("sp_rows").addEventListener("change", (e) => {
    if (!e.target.classList.contains("spsel")) return;
    const o = e.target.closest(".sprow").querySelector(".spother"); o.hidden = e.target.value !== "Other"; if (!o.hidden) o.focus();
    if (capClamp(e.target.closest(".sprow"))) { spTotal(); renderCaps(true); } else spTotal();
  });
  $("f_cancel").addEventListener("click", resetForm);
  $("logform").addEventListener("submit", (e) => {
    e.preventDefault();
    const date = $("f_date").value, spotId = $("f_spot").value;
    const orig = editId ? load().find((r) => r.id === editId) : null;
    const lt = locType(), ac = lt === "area" ? areaCell(curArea) : null;
    if (lt === "area" && !ac) { $("f_msg").textContent = "Tap a 10 km square on the map first."; return; }
    if (lt === "spot" && !spotId && !(orig && !orig.spot_id && !isArea(orig))) { $("f_msg").textContent = "Pick a spot first."; return; }
    if (!date) { $("f_msg").textContent = "Pick a date."; return; }
    const s = lt === "spot" ? spotById(spotId) : null;
    const blankWx = { wx_temp: "", wx_wind_dir: "", wx_wind_speed: "", wx_source: "", wx_window: "" };
    const scout = radio("kind") === "Scout";
    const entry = { ...lookup(date), ...shootRec(formSpot(), date), ...(entryWx || blankWx), id: editId || newId(), date,
                    spot_id: s ? s.id : "", spot_name: s ? s.name : (lt === "spot" && orig && !isArea(orig) ? orig.spot_name : ""),
                    spot_lat: s ? s.lat : "", spot_lon: s ? s.lon : "",
                    location_type: lt, area_cell: ac ? ac.id : "", area_lat: ac ? ac.lat : "", area_lon: ac ? ac.lon : "",
                    ...seenRead("ducks"), ...seenRead("geese"), moving: radio("moving") || "Not sure",
                    kind: scout ? "Scout" : "Hunt", time_of_day: scout ? (radio("tod") || "Morning") : (radio("tod") === "Evening" ? "Evening" : "Morning"),
                    ...(scout ? { species: "", harvested: "", hunters: "", limited_out: "" }
                              : { ...spRead(), hunters: Math.max(1, Math.min(20, Math.round(+$("f_hunters").value) || 1)),
                                  limited_out: $("f_limited").checked ? "yes" : "" }),
                    note: $("f_note").value.trim(), logged_by: $("f_by").value.trim() };
    try { if (entry.logged_by) localStorage.setItem(BY_KEY, entry.logged_by); } catch (e) {}
    save(load().filter((r) => r.id !== entry.id).concat([entry])); resetForm(); renderLog();
  });
  $("filterspot").addEventListener("change", renderLog); $("filterby").addEventListener("change", renderLog); $("filterkind").addEventListener("change", renderLog);
  document.querySelectorAll('input[name="kind"]').forEach((el) => el.addEventListener("change", () => { applyKind(); entryWx = null; loadWx(); }));
  document.querySelectorAll('input[name="tod"]').forEach((el) => el.addEventListener("change", () => { entryWx = null; loadWx(); }));
  $("logtable").addEventListener("click", (e) => {
    const b = e.target.closest("button"); if (!b) return;
    if (b.dataset.del) {
      if (!confirm("Delete this entry?")) return;
      save(load().filter((r) => r.id !== b.dataset.del)); renderLog(); if (editId === b.dataset.del) resetForm();
    } else if (b.dataset.fill) fillRow(b.dataset.fill);
    else if (b.dataset.edit) {
      const r = load().find((x) => x.id === b.dataset.edit); if (!r) return;
      resetForm(); openForm(); editId = r.id; setRadio("kind", isScout(r) ? "Scout" : "Hunt"); setRadio("tod", r.time_of_day || "Morning");
      $("f_spot").value = spotById(r.spot_id) ? r.spot_id : ""; $("f_date").value = r.date;
      setRadio("loc", isArea(r) ? "area" : "spot"); curArea = isArea(r) ? r.area_cell : ""; applyLoc(true); showLookup();
      entryWx = r.wx_wind_speed !== "" && r.wx_wind_speed != null
        ? { wx_temp: r.wx_temp, wx_wind_dir: r.wx_wind_dir, wx_wind_speed: r.wx_wind_speed, wx_source: r.wx_source, wx_window: r.wx_window || "" } : null;
      drawSpots(); showSpot(r.spot_id); renderWx(); if (!entryWx) loadWx();
      seenSet("ducks", r); seenSet("geese", r); setRadio("moving", r.moving);
      spSet(r); $("f_note").value = r.note || ""; $("f_by").value = byOf(r); $("f_hunters").value = huntersOf(r);
      $("f_limited").checked = r.limited_out === "yes" || r.limited_out === true || r.limited_out === "true"; limitFormHint();
      applyKind();
      $("logform").scrollIntoView({ behavior: "smooth", block: "start" });
    }
  });
  $("export").addEventListener("click", () => {
    const a = document.createElement("a");
    a.href = URL.createObjectURL(new Blob([toCsv()], { type: "text/csv" }));
    a.download = `hunt_log_${DATA.issued}.csv`;
    a.click();
    try { localStorage.setItem(BACKUP_KEY, new Date().toISOString()); } catch (e) {} bkJustSaved = false; renderBackup();
    setTimeout(() => URL.revokeObjectURL(a.href), 1000);
  });
  $("importbtn").addEventListener("click", () => $("importfile").click());
  $("importfile").addEventListener("change", async (e) => {
    const file = e.target.files[0]; if (!file) return;
    const text = await file.text(), isJson = /\.json$/i.test(file.name) || /^\s*[\[{]/.test(text);
    const res = isJson ? importSpotsJson(text) : importText(text); e.target.value = "";
    $("importmsg").textContent = res.msg; bkJustSaved = false; renderSpots(); renderLog(); renderBackup();
    if (!$("importmsg").offsetParent) alert(res.msg);
  });
  spSet(null); renderSpots(); showLookup(); renderWx(); renderSpeciesMonth(); bkJustSaved = false; renderBackup();
}

// ---------- Featherdex: one card per species; unlocked by any Hunt log entry that harvests it ----------
// Birds are drawn from one simple cartoon duck (or goose) shape, coloured per species: drawn for this app, no copied artwork.
const DEX_SEEN_KEY = "waterfowl_dex_seen_v1";
const DEX_GROUP_SHORT = { "Puddle ducks": "Puddle ducks", "Diving ducks and sea ducks": "Divers", "Geese": "Geese" };
const HEN = { head: "#8b6b4a", breast: "#9b7a55", flank: "#8a6a48", back: "#6e5238", tail: "#6e5238", bill: "#c98a3a", mottle: true };
// marks: ["e", cx, cy, rx, ry, colour] ellipse, ["p", path, colour] path; upper-case "E"/"P" keep their shape in the locked silhouette.
const NECK_STRIPE = "M38 26 C36 31 37 38 42 44 L45 43 C41 37 40 31 41 26 Z";
const DEX = {
  "Mallard": { d: { head: "#2f7d4f", breast: "#6b3a2a", flank: "#c9c6bd", back: "#8d8475", tail: "#2b2b2b", bill: "#e3c13b", spec: "#3b56a8",
                    marks: [["p", "M30.5 34 C35 35.8 41 35.8 45.5 34 L46 36.4 C41 38.2 35 38.2 30.6 36.4 Z", "#ffffff"]] },
               h: { ...HEN, spec: "#3b56a8", bill: "#d9893a", marks: [["p", "M20 23 L26 22 L26 24.5 L19 25.5 Z", "#4a3a2a"]] },
               fm: { d: ["Glossy green head", "Thin white neck ring", "Chestnut breast and yellow bill"], h: ["Mottled brown all over", "Orange bill with a dark saddle", "Blue speculum edged in white"] } },
  "American black duck": { d: { head: "#7d6a52", neck: "#7d6a52", breast: "#3d3024", flank: "#3d3024", back: "#2f251c", tail: "#2f251c", bill: "#c9b53a", spec: "#5b3c8f",
                                marks: [["p", "M31 16.5 C36 16 41 17 45 19 L45 20.5 C40 19 35 18.5 31 18.5 Z", "#4a3c2e"]] },
                           h: { head: "#7d6a52", breast: "#3d3024", flank: "#3d3024", back: "#2f251c", tail: "#2f251c", bill: "#7f7a3a", spec: "#5b3c8f", mottle: true },
                           fm: { d: ["Very dark brown body, paler face", "Yellow bill", "Violet speculum with little white edging"], h: ["Like the drake, but an olive bill", "Dark body with a paler head", "White underwings in flight"] } },
  "Northern pintail": { d: { head: "#6a4a33", neck: "#6a4a33", breast: "#f2efe8", flank: "#bdbcb6", back: "#8e8f8c", tail: "#2b2b2b", tt: "long", bill: "#5d6b7a", spec: "#3a6a4e",
                             marks: [["p", NECK_STRIPE, "#ffffff"]] },
                        h: { ...HEN, tt: "point", bill: "#4d5560", head: "#9a7c5c" },
                        fm: { d: ["Chocolate head with a white neck stripe", "Long black pin tail", "Slender grey body"], h: ["Plain tan-brown face", "Long, slender neck", "Pointed tail and grey bill"] } },
  "Green-winged teal": { d: { head: "#8a3f22", breast: "#d9c6a0", flank: "#a5a8a6", back: "#8a8c88", tail: "#e0c36a", bill: "#2b2b2b", spec: "#2c8a55",
                              marks: [["p", "M30.5 16.5 C37 13.5 44 15.5 47 21 L46.5 24 C43 19.5 37 18.5 30.5 20.5 Z", "#2c7a52"], ["p", "M52 46 L54.2 46 L54.2 58 L52 58 Z", "#ffffff"]] },
                         h: { ...HEN, bill: "#3a3a3a", spec: "#2c8a55", marks: [["p", "M30 18.5 L46 21 L46 22.5 L30 20.5 Z", "#5a4430"]] },
                         fm: { d: ["Chestnut head with a green eye patch", "White vertical bar on the side", "Yellow patch under the tail"], h: ["Small and mottled brown", "Green speculum", "Dark eye line, small dark bill"] } },
  "Blue-winged teal": { d: { head: "#4e5a78", breast: "#b57d4a", flank: "#b57d4a", back: "#6e5a45", tail: "#2b2b2b", bill: "#2b2b2b", spec: "#6fa2c9", dots: "#6e4a2a",
                             marks: [["p", "M27.5 12.5 C25 17 25 23 27.8 27.5 L30 26.5 C28 22.5 28 17.5 30 13.8 Z", "#ffffff"], ["e", 100, 51, 3.2, 4.5, "#ffffff"]] },
                        h: { ...HEN, bill: "#3a3a3a", spec: "#6fa2c9", marks: [["e", 28.5, 25.5, 2.6, 2, "#eadfcf"], ["p", "M30 18.5 L46 21 L46 22.5 L30 20.5 Z", "#5a4430"]] },
                        fm: { d: ["White crescent in front of the eye", "Blue-grey head, tan spotted body", "Pale blue shoulder patch"], h: ["Pale spot at the base of the bill", "Broken white eye ring", "Pale blue shoulder in flight"] } },
  "Wood duck": { d: { head: "#2b6f5a", breast: "#7a3b2c", flank: "#d8c19a", back: "#33333f", tail: "#33333f", bill: "#d9472b", eye: "#d9342b", spec: "#3b56a8", dots: "#f2efe8",
                      marks: [["P", "M30 12 C40 7 53 11 60 21 C53 21 47 21 44 25 C42 18 36 14 30 12 Z", "#2e5a7a"], ["p", "M28 13.5 C38 10 50 12 58 19.5 L57 20.5 C50 15 40 13 29 15 Z", "#ffffff"],
                              ["p", "M27 27 C30 31 36 32 41 30 C38 33 34 35 31 36 C29 33 27 30 27 27 Z", "#ffffff"], ["p", "M54 45 C70 44.5 88 45 104 46 L104 47.5 C88 46.5 70 46 54 46.6 Z", "#ffffff"]] },
                 h: { ...HEN, head: "#7b7266", breast: "#8a7258", bill: "#4a4a4a",
                      marks: [["P", "M32 12 C40 9 49 12 53 18 C48 18 45 19 43 22 C41 17 37 14 32 12 Z", "#6e665c"], ["p", "M28.5 17 C30 15.5 33.5 15.5 35 18 C36.5 20 38 21 40 21.5 C36 22.5 32.5 22.5 30.5 21 C29 20 28.5 18.5 28.5 17 Z", "#ffffff"]] },
                 fm: { d: ["Swept-back green crest with white lines", "Red eye and red-based bill", "Maroon breast and buff sides"], h: ["White teardrop around the eye", "Grey-brown head with a small crest", "Speckled breast"] } },
  "Gadwall": { d: { head: "#8a7d6c", breast: "#7d7a74", flank: "#a19e96", back: "#8a8378", tail: "#2b2b2b", rear: "#2b2b2b", bill: "#3a3a3a", spec: "#f4f2ec", dots: "#6a6760" },
               h: { ...HEN, bill: "#d9893a", spec: "#f4f2ec", marks: [["p", "M14 23.5 C18 22.2 22 21.6 26.5 21.2 L26.5 22.8 C22 23.2 18 23.8 14.5 25 Z", "#4a3a2a"]] },
               fm: { d: ["Plain grey-brown body", "Black rear end", "White speculum"], h: ["Orange bill with a dark ridge", "White speculum, like the drake", "Steep forehead"] } },
  "American wigeon": { d: { head: "#c9c2b2", breast: "#b8866a", flank: "#b8866a", back: "#8a7060", tail: "#2b2b2b", rear: "#2b2b2b", bill: "#9fb2c7", spec: "#2c7a52",
                            marks: [["p", "M26.5 15.5 C29.5 10.5 37 9 42.5 11 C38 12 32.5 13.5 28 17.5 Z", "#ffffff"], ["p", "M31 17 C37 14.5 44 16 47 21.5 L46.5 24 C43 19.5 37 19 31 20.5 Z", "#2c7a52"],
                                    ["p", "M13 24.6 L16 23.8 L16.5 27.6 L13.5 27.2 Z", "#2b2b2b"], ["e", 96, 50, 4, 4, "#ffffff"]] },
                       h: { ...HEN, head: "#9e978b", breast: "#b07a55", flank: "#b07a55", bill: "#9fb2c7", marks: [["e", 32, 19.5, 4, 3, "#6e675e"], ["p", "M13 24.6 L16 23.8 L16.5 27.6 L13.5 27.2 Z", "#2b2b2b"]] },
                       fm: { d: ["White forehead stripe", "Green band behind the eye", "Pinkish-brown sides and blue-grey bill"], h: ["Grey head with a dark eye smudge", "Rusty sides", "Small blue-grey bill"] } },
  "Northern shoveler": { d: { head: "#2f7d4f", breast: "#f2efe8", flank: "#a8522f", back: "#4a5560", tail: "#2b2b2b", bill: "#2b2b2b", bt: "spatula", eye: "#e8c23a", spec: "#2c7a52",
                              marks: [["e", 101, 51, 3.4, 4.5, "#ffffff"]] },
                         h: { ...HEN, bt: "spatula", bill: "#d9893a" },
                         fm: { d: ["Huge spoon-shaped bill", "Green head and yellow eye", "White breast, chestnut sides"], h: ["Spoon-shaped orange bill", "Mottled brown body", "Pale blue shoulder in flight"] } },
  "Canvasback": { d: { head: "#8a3a22", breast: "#2b2b2b", flank: "#ecebe6", back: "#dcdcd6", tail: "#2b2b2b", rear: "#2b2b2b", bill: "#2b2b2b", bt: "long", eye: "#d9342b" },
                  h: { head: "#a68b6c", breast: "#6e5a45", flank: "#b9b3a8", back: "#a9a397", tail: "#6e5a45", bill: "#2b2b2b", bt: "long" },
                  fm: { d: ["Sloping forehead and long black bill", "Rusty red head", "Bright white back and sides"], h: ["The same sloping profile", "Pale brown head, grey-brown body", "Long dark bill"] } },
  "Redhead": { d: { head: "#b0401f", breast: "#2b2b2b", flank: "#9a9aa0", back: "#8e8e93", tail: "#2b2b2b", rear: "#2b2b2b", bill: "#8fa4bf", bt: "diver", eye: "#e8c23a",
                    marks: [["p", "M13 25 L16.5 24 L17 27.8 L13.5 27.4 Z", "#2b2b2b"], ["p", "M17 23.8 L18.6 23.4 L19.2 27.6 L17.4 27.8 Z", "#ffffff"]] },
               h: { head: "#a07a52", breast: "#8a6e50", flank: "#8a6e50", back: "#6e5845", tail: "#6e5845", bill: "#7d8a9a", bt: "diver", marks: [["e", 28.5, 24.5, 2.6, 2.2, "#c9b090"], ["p", "M13 25 L16.5 24 L17 27.8 L13.5 27.4 Z", "#2b2b2b"]] },
               fm: { d: ["Round rusty-red head and yellow eye", "Black breast, grey back", "Blue bill with a white ring and black tip"], h: ["Warm brown all over", "Pale face near the bill", "Grey bill with a black tip"] } },
  "Ring-necked duck": { d: { head: "#2b2b38", breast: "#2b2b2b", flank: "#b9bbc0", back: "#2b2b2b", tail: "#2b2b2b", rear: "#2b2b2b", bill: "#8a919c", bt: "diver", eye: "#e8c23a",
                             marks: [["P", "M33 11.5 C37 8.5 43 9.5 45 14 C42 13 38 12.5 33 11.5 Z", "#2b2b38"], ["p", "M17.2 23.6 L18.8 23.2 L19.4 27.6 L17.6 27.8 Z", "#ffffff"],
                                     ["p", "M54 43 C56 48 56 54 54 60 L52 60 C54 54 54 48 52 43.5 Z", "#ffffff"]] },
                        h: { head: "#8a7a68", breast: "#7a6450", flank: "#7a6450", back: "#5e4c3c", tail: "#5e4c3c", bill: "#6e7580", bt: "diver",
                             marks: [["P", "M33 11.5 C37 8.5 43 9.5 45 14 C42 13 38 12.5 33 11.5 Z", "#8a7a68"], ["e", 31.5, 19.5, 3, 3, "#e6ddd0"], ["e", 28.5, 24.5, 2.4, 2.2, "#d9cfbf"],
                                    ["p", "M17.2 23.6 L18.8 23.2 L19.4 27.6 L17.6 27.8 Z", "#ffffff"]] },
                        fm: { d: ["Peaked black head", "White ring near the bill tip", "White spur in front of the grey sides"], h: ["White eye ring and pale face", "Peaked head", "Grey bill with a white ring"] } },
  "Greater scaup": { d: { head: "#24493b", breast: "#2b2b2b", flank: "#f0efe9", back: "#b8b9b6", tail: "#2b2b2b", rear: "#2b2b2b", bill: "#8fa4bf", bt: "diver", eye: "#e8c23a", dots: "#8a8b88" },
                     h: { head: "#6a4e38", breast: "#8a6e55", flank: "#8a6e55", back: "#6e5845", tail: "#6e5845", bill: "#7d8a9a", bt: "diver", eye: "#d9b23a", marks: [["e", 27.5, 24, 3.6, 4.4, "#ffffff"]] },
                     fm: { d: ["Rounded head with a green gloss", "Pale grey back, white sides", "Blue bill with a black nail"], h: ["Large white patch at the bill base", "Dark brown head, browner body", "Rounded head"] } },
  "Lesser scaup": { d: { head: "#3a2f4a", breast: "#2b2b2b", flank: "#e8e7e1", back: "#a3a4a1", tail: "#2b2b2b", rear: "#2b2b2b", bill: "#8fa4bf", bt: "diver", eye: "#e8c23a", dots: "#7a7b78",
                         marks: [["P", "M34 11.5 C38.5 8.2 44 9.5 45.5 14.5 C42 13 38.5 12.5 34 11.5 Z", "#3a2f4a"]] },
                    h: { head: "#6a4e38", breast: "#8a6e55", flank: "#8a6e55", back: "#6e5845", tail: "#6e5845", bill: "#7d8a9a", bt: "diver", eye: "#d9b23a",
                         marks: [["P", "M34 11.5 C38.5 8.2 44 9.5 45.5 14.5 C42 13 38.5 12.5 34 11.5 Z", "#6a4e38"], ["e", 27.8, 24, 2.8, 3.6, "#ffffff"]] },
                    fm: { d: ["Peaked head with a purple gloss", "Grey back, whitish sides", "Smaller blue bill"], h: ["White patch at the bill base", "Peaked head", "Brown body"] } },
  "Bufflehead": { d: { head: "#2a3a3f", breast: "#f2efe8", flank: "#f2efe8", back: "#222222", tail: "#555555", bill: "#8a919c", bt: "stubby",
                       marks: [["p", "M35 13 C42 9 50 14 48.5 23 C44 25.5 38 21.5 35 13 Z", "#ffffff"]] },
                  h: { head: "#4a4038", breast: "#8a7d70", flank: "#8a7d70", back: "#5a4e44", tail: "#5a4e44", bill: "#6e7580", bt: "stubby", marks: [["e", 40, 21.5, 3.6, 2.4, "#ffffff"]] },
                  fm: { d: ["Big white head patch behind the eye", "Small and mostly white", "Black back"], h: ["Small white cheek oval", "Dark brown head", "Tiny grey bill"] } },
  "Common goldeneye": { d: { head: "#24493b", breast: "#f2efe8", flank: "#f2efe8", back: "#222222", tail: "#333333", bill: "#2b2b2b", bt: "stubby", eye: "#e8c23a",
                             marks: [["e", 27.2, 24, 2.6, 2.6, "#ffffff"], ["p", "M60 41 L90 40.5 L90 42 L60 42.6 Z", "#ffffff"], ["p", "M62 44 L92 43.5 L92 45 L62 45.6 Z", "#ffffff"]] },
                        h: { head: "#7a4a2c", breast: "#a19f9a", flank: "#a19f9a", back: "#7a7a78", tail: "#6a6a68", bill: "#2b2b2b", bt: "stubby", eye: "#e8c23a",
                             marks: [["p", "M30.5 34 C35 35.8 41 35.8 45.5 34 L46 36.4 C41 38.2 35 38.2 30.6 36.4 Z", "#f2efe8"], ["p", "M18 24.2 L19.8 24 L20 27.4 L18.4 27.6 Z", "#e8c23a"]] },
                        fm: { d: ["Round white spot in front of the eye", "Golden-yellow eye", "Bright white sides, black back"], h: ["Chocolate-brown head", "Grey body with a white neck collar", "Dark bill with a yellow tip"] } },
  "Long-tailed duck": { d: { head: "#f2f0ea", neck: "#f2f0ea", breast: "#4a3a33", flank: "#f0eee8", back: "#c9c6bd", tail: "#2b2b2b", tt: "long", bill: "#3a3a3a", bt: "stubby",
                             marks: [["e", 38, 26, 4.6, 5, "#5a4a42"], ["p", "M20.5 23 L23 22.5 L23.4 26.8 L21 27 Z", "#e58a9a"], ["p", "M60 40 C72 37 86 38 98 42 L96 44 C84 41 72 41 61 43 Z", "#3a3330"]] },
                        h: { head: "#ece6da", neck: "#d9cfbf", breast: "#8a7360", flank: "#c9c0b2", back: "#6e5a48", tail: "#6e5a48", bill: "#3a3a3a", bt: "stubby",
                             marks: [["p", "M25.5 16 C28 10 40 9 46 15 C40 14 32 14 26 18 Z", "#5a4a3c"], ["e", 39, 26, 3.4, 3.2, "#6e5a48"]] },
                        fm: { d: ["Very long, thin tail", "White head with a dark cheek patch", "Pink band on the dark bill"], h: ["White face with a dark crown and cheek spot", "Brown back", "Short tail"] } },
  "Hooded merganser": { d: { head: "#222222", breast: "#f2efe8", flank: "#a8643a", back: "#222222", tail: "#333333", bill: "#2b2b2b", bt: "thin", eye: "#e8c23a",
                             marks: [["P", "M30 13 C34 1 53 0 60 13 C57 21 50 27 45 31 C43 24 37 18 30 13 Z", "#222222"], ["p", "M38 10 C43 5 53 6 56 13 C53 19 49 23 46 26 C45 19 42 14 38 10 Z", "#ffffff"],
                                     ["p", "M50 38 C52 44 52 52 50 60 L48 60 C50 52 50 44 48 38.5 Z", "#222222"]] },
                        h: { head: "#6e5a45", breast: "#8a7d70", flank: "#8a7d70", back: "#5a4e44", tail: "#5a4e44", bill: "#4a4a3a", bt: "thin", eye: "#c9b07a",
                             marks: [["P", "M32 13 C37 4 52 4 57 13 C54 19 49 23 45 26 C43 20 38 16 32 13 Z", "#a8643a"]] },
                        fm: { d: ["Fan-shaped crest with a big white patch", "Rusty sides and black back", "Thin black bill"], h: ["Rusty-brown bushy crest", "Grey-brown body", "Thin bill, yellowish below"] } },
  "Common merganser": { d: { head: "#24493b", breast: "#f2efe8", flank: "#f2efe8", back: "#222222", tail: "#8a8c88", bill: "#c9342b", bt: "thin" },
                        h: { head: "#a8502c", neck: "#a8502c", breast: "#d9d6cf", flank: "#9a9ea2", back: "#80858a", tail: "#80858a", bill: "#c9342b", bt: "thin",
                             marks: [["P", "M42 13 L56 12 L51 16 L58 19 L50 20.5 L55 25 L45 24 Z", "#a8502c"], ["e", 31, 31, 3.4, 2.6, "#ffffff"]] },
                        fm: { d: ["Long white body and dark green head", "Thin red bill", "Black back"], h: ["Rusty head with a clean break to a white throat", "Grey body", "Thin red bill"] } },
  "Red-breasted merganser": { d: { head: "#24493b", breast: "#a77a55", flank: "#9a9ea2", back: "#222222", tail: "#80858a", bill: "#c9342b", bt: "thin", eye: "#d9342b", dots: "#5a3a28",
                                   marks: [["P", "M42 13 L56 11 L51 15.5 L59 18 L50 20 L55 24.5 L45 24 Z", "#24493b"],
                                           ["p", "M30.5 34 C35 35.8 41 35.8 45.5 34 L46 36.4 C41 38.2 35 38.2 30.6 36.4 Z", "#ffffff"]] },
                              h: { head: "#b06a40", neck: "#b8805a", breast: "#c9c2b6", flank: "#9a9ea2", back: "#80858a", tail: "#80858a", bill: "#c9342b", bt: "thin",
                                   marks: [["P", "M42 13 L55 12 L50 16 L57 18.5 L49 20.5 L53 24.5 L45 24 Z", "#b06a40"]] },
                              fm: { d: ["Shaggy crest and white collar", "Speckled rusty breast", "Thin red bill and red eye"], h: ["Pale rusty head that blends into the neck", "Ragged crest", "Grey body and thin red bill"] } },
  "White-winged scoter": { d: { head: "#1f1f22", breast: "#1f1f22", flank: "#26262a", back: "#1f1f22", tail: "#1f1f22", bill: "#e58a3a", bt: "diver", spec: "#ffffff", eye: "#d9d6cf",
                                marks: [["p", "M29 17.5 C31 18 34 19.5 35.5 22 C33 21.5 30.5 20 29 17.5 Z", "#ffffff"], ["p", "M24 18.5 C25.5 16.5 27.5 16.5 28 19 L26.5 21 Z", "#1f1f22"]] },
                           h: { head: "#4a3e35", breast: "#4a3e35", flank: "#4a3e35", back: "#3e342c", tail: "#3e342c", bill: "#3a3a3a", bt: "diver", spec: "#ffffff",
                                marks: [["e", 28, 24, 2.6, 2.4, "#bdb2a5"], ["e", 39, 23, 2.6, 2.4, "#bdb2a5"]] },
                           fm: { d: ["Black with a white comma under the eye", "White wing patch", "Orange bill with a black knob"], h: ["Dark brown with two pale face spots", "White wing patch", "Heavy dark bill"] } },
  "Surf scoter": { d: { head: "#1f1f22", breast: "#1f1f22", flank: "#26262a", back: "#1f1f22", tail: "#1f1f22", bill: "#e8823a", bt: "diver", eye: "#f2efe8",
                        marks: [["p", "M29 12 C31 10.5 34 10.5 35.5 12 C33.5 13.2 31 13.3 29 12 Z", "#ffffff"], ["p", "M44 18 C47 19 48 23 46.5 26 C44.5 24.5 43.5 21 44 18 Z", "#ffffff"],
                                ["e", 21.5, 25, 2.2, 1.9, "#ffffff"], ["e", 21.5, 25, 1.1, 1.1, "#1f1f22"]] },
                   h: { head: "#4a3e35", breast: "#4a3e35", flank: "#4a3e35", back: "#3e342c", tail: "#3e342c", bill: "#3a3a3a", bt: "diver",
                        marks: [["p", "M25.5 16 C28 11 38 10 44 14 C38 14 32 15 26 18 Z", "#2e2620"], ["e", 28.5, 24, 2.4, 2.4, "#bdb2a5"], ["e", 39.5, 23, 2.4, 2.6, "#bdb2a5"]] },
                   fm: { d: ["White patches on the forehead and nape", "Big orange, white and black bill", "Pale eye"], h: ["Dark brown with two pale face patches", "Dark cap", "Heavy dark bill"] } },
  "Black scoter": { d: { head: "#1c1c1f", breast: "#1c1c1f", flank: "#232326", back: "#1c1c1f", tail: "#1c1c1f", bill: "#2b2b2b", bt: "diver",
                         marks: [["p", "M22 20.5 C23 17 26.5 16.5 28 19.5 L27.5 24 L22.5 23.8 Z", "#e8b23a"]] },
                    h: { head: "#c9bfb2", breast: "#4a3e35", flank: "#4a3e35", back: "#3e342c", tail: "#3e342c", neck: "#b8ad9f", bill: "#3a3a3a", bt: "diver",
                         marks: [["p", "M25.5 19 C27 10 42 8 47 18 C41 17 33 17 26 20 Z", "#3e342c"]] },
                    fm: { d: ["All black", "Bright yellow-orange knob on the bill", "Round head"], h: ["Pale cheeks under a dark cap", "Dark brown body", "Dark bill"] } },
  "Ruddy duck": { d: { head: "#222222", breast: "#a8502c", flank: "#a8502c", back: "#8a3f22", tail: "#3a2a22", tt: "stiff", bill: "#5b8fd0", bt: "stubby",
                       marks: [["e", 34.5, 25.5, 7, 5.2, "#ffffff"]] },
                  h: { head: "#6e5a45", breast: "#7a6450", flank: "#7a6450", back: "#5e4c3c", tail: "#4a3c30", tt: "stiff", bill: "#4a4a4a", bt: "stubby",
                       marks: [["e", 34.5, 25.5, 6.4, 4.6, "#d9cfbf"], ["p", "M28 25.5 C33 24.5 38 25 42 26.5 L41.5 27.8 C37.5 26.5 33 26.2 28.3 27 Z", "#6e5a45"]] },
                  fm: { d: ["Bright white cheeks and black cap", "Stiff tail cocked up", "Sky-blue bill in spring, chestnut body"], h: ["Pale cheek crossed by a dark line", "Stiff tail", "Small, chunky brown body"] } },
  // geese: one bird (males and females look alike)
  "Canada goose": { g: { neck: "#232323", body: "#8a7a66", breast: "#c9b9a0", back: "#6e604f", rear: "#f2efe8", tail: "#232323", bill: "#232323",
                         marks: (hx, hy) => `<path d="M${hx - 2} ${hy - 1} C${hx + 3} ${hy - 2} ${hx + 7} ${hy + 2} ${hx + 6} ${hy + 6} C${hx + 2} ${hy + 6} ${hx - 2} ${hy + 3} ${hx - 2} ${hy - 1} Z" fill="#ffffff"/>` },
                    fm: ["Black neck and head", "White chinstrap", "Brown body with a pale breast"] },
  "Cackling goose": { g: { neck: "#232323", body: "#7a6a58", breast: "#8a7360", back: "#5e5243", rear: "#f2efe8", tail: "#232323", bill: "#232323", short: true, stubby: true,
                           marks: (hx, hy) => `<path d="M${hx - 2} ${hy - 1} C${hx + 3} ${hy - 2} ${hx + 7} ${hy + 2} ${hx + 6} ${hy + 6} C${hx + 2} ${hy + 6} ${hx - 2} ${hy + 3} ${hx - 2} ${hy - 1} Z" fill="#ffffff"/>` },
                      fm: ["Like a small Canada goose", "Short neck and stubby bill", "Often a darker breast"] },
  "Snow goose": { g: { neck: "#f4f3ee", body: "#f4f3ee", breast: "#f4f3ee", back: "#ecebe6", rear: "#ffffff", tail: "#ecebe6", bill: "#e58a9a", tips: "#232323",
                       marks: (hx, hy) => `<path d="M${hx - 17} ${hy + 2.2} L${hx - 7} ${hy + 1.2}" stroke="#2b2b2b" stroke-width="1.4"/>` },
                  fm: ["All white with black wingtips", "Pink bill with a dark 'grin' line", "Often in huge flocks"] },
  "Ross's goose": { g: { neck: "#f4f3ee", body: "#f4f3ee", breast: "#f4f3ee", back: "#ecebe6", rear: "#ffffff", tail: "#ecebe6", bill: "#e58a9a", tips: "#232323", short: true, stubby: true },
                    fm: ["Small all-white goose", "Short, stubby pink bill with no grin", "Rounder head than a snow goose"] },
  "Greater white-fronted goose": { g: { neck: "#7a6450", body: "#7a6450", breast: "#9a8470", back: "#5e4c3c", rear: "#f2efe8", tail: "#5e4c3c", bill: "#e8915a",
                                        marks: (hx, hy) => `<path d="M${hx - 7.5} ${hy - 4} C${hx - 5} ${hy - 6} ${hx - 3} ${hy - 6} ${hx - 2.5} ${hy - 4} L${hx - 3} ${hy + 4} C${hx - 5} ${hy + 4.5} ${hx - 6.5} ${hy + 3.5} ${hx - 7.5} ${hy + 2} Z" fill="#ffffff"/>`,
                                        bars: "#2b2b2b" },
                                   fm: ["White band around the bill base", "Pinkish-orange bill", "Black bars on the belly"] },
  "Brant": { g: { neck: "#1f1f22", body: "#4a4a4e", breast: "#1f1f22", back: "#3a3a3e", rear: "#f2efe8", tail: "#1f1f22", bill: "#1f1f22", short: true, stubby: true,
                  marks: (hx, hy) => `<path d="M${hx + 1} ${hy + 10} l2 -1 l2 1.4 l2 -1 l1.5 1.2" stroke="#ffffff" stroke-width="1.6" fill="none" stroke-linecap="round"/>` },
             fm: ["Small dark goose with a black head and neck", "White necklace on the upper neck", "Short neck and small bill"] },
};
const SIL = "#2d3a33";
const DEX_MOTTLE = ["M60 49 q3 -2 6 0", "M70 53 q3 -2 6 0", "M80 49 q3 -2 6 0", "M66 57 q3 -2 6 0", "M86 55 q3 -2 6 0", "M44 46 q2.5 -2 5 0", "M42 52 q2.5 -2 5 0", "M92 47 q3 -2 6 0"];
const DEX_DOTS = [[44, 44], [47, 49], [42, 51], [46, 55], [50, 52], [43, 58]];
function dexDuck(b, sil) {
  const f = (c) => sil ? SIL : c, o = sil ? "" : ' stroke="#2b2b2b" stroke-opacity=".35" stroke-width="1.1"';
  const tail = { long: "M98 43 L128 32 L127.4 35 L106 48 Z", point: "M98 43 L120 36 L119 39 L106 48 Z", stiff: "M98 46 L104 24 L109.5 25 L108 47 Z" }[b.tt] || "M98 42 L114 36 L110 48 Z";
  const bill = { spatula: "M26.5 20.5 C20 20.5 13 19.5 10 21.5 C8 25 9 29.5 13 29 L27.5 26.5 Z", thin: "M26.5 22 L9.5 24.4 C9 25.6 9.6 26.4 10.8 26.2 L27 25.6 Z",
                 stubby: "M26.5 21.5 L19 23.4 L19.4 26.8 L27.5 26.5 Z", long: "M27.4 19.2 L11 25.2 L12 27.6 L28 25.6 Z", diver: "M26.5 21 C21 21.5 15 23 13 25 C13.5 27.5 16 28 19 27.5 L27.5 26.5 Z" }[b.bt]
    || "M26.5 21 C22 21.5 16 22.5 13 24.5 C13 27 15 28 18 27.5 L27.5 26.5 Z";
  const mk = (b.marks || []).map((m) =>
    m[0].toLowerCase() === "e" ? `<ellipse cx="${m[1]}" cy="${m[2]}" rx="${m[3]}" ry="${m[4]}" fill="${f(m[5])}"/>` : `<path d="${m[1]}" fill="${f(m[2])}"/>`);
  const crestFirst = mk.filter((s, i) => (b.marks || [])[i][0] === "P");
  const rest = mk.filter((s) => !crestFirst.includes(s));
  return `<ellipse cx="72" cy="61" rx="46" ry="5.5" fill="${sil ? "rgba(45,58,51,.18)" : "#A9D4F0"}" opacity=".85"/>` +
    `<path d="${tail}" fill="${f(b.tail)}"${o}/>` +
    `<path d="M34 50 C34 38 52 34 74 35 C94 36 106 41 110 48 C106 58 90 62 66 62 C46 62 34 58 34 50 Z" fill="${f(b.flank)}"${o}/>` +
    `<path d="M34 50 C34 40 44 35.5 54 35.5 C50 42 50 54 54 61.5 C42 60.5 34 57 34 50 Z" fill="${f(b.breast)}"/>` +
    (b.rear ? `<path d="M100 44 C106 45 110 48 108 53 C104 56 99 54 97.5 50 Z" fill="${f(b.rear)}"/>` : "") +
    `<path d="M52 38 C66 33 92 35 106 43 C96 47 74 47 56 45 Z" fill="${f(b.back)}"${o}/>` +
    (b.spec && !sil ? `<path d="M80 41.6 L94 42.6 L93.2 45 L80 44.6 Z" fill="${b.spec}"/>` : "") +
    (b.mottle && !sil ? DEX_MOTTLE.map((d) => `<path d="${d}" fill="none" stroke="#4a3626" stroke-opacity=".55" stroke-width="1.2" stroke-linecap="round"/>`).join("") : "") +
    (b.dots && !sil ? DEX_DOTS.map(([x, y]) => `<circle cx="${x}" cy="${y}" r=".9" fill="${b.dots}"/>`).join("") : "") +
    crestFirst.join("") +
    `<path d="M30 44 C28 36 29 30 32 26 L43 27 C41 33 42 39 47 43 Z" fill="${f(b.neck || b.head)}"/>` +
    `<circle cx="36" cy="22" r="11" fill="${f(b.head)}"${o}/>` +
    `<path d="${bill}" fill="${f(b.bill)}"${o}/>` + rest.join("") +
    (sil ? "" : `<circle cx="31.5" cy="19.5" r="1.8" fill="${b.eye || "#1e1e1e"}"/><circle cx="31" cy="19" r=".6" fill="#ffffff"/>` +
      (b.eye ? `<circle cx="31.5" cy="19.5" r=".8" fill="#1e1e1e"/>` : "")) +
    `<path d="M24 64 C34 66 44 62 54 65 M84 65 C94 62 104 66 114 63" fill="none" stroke="${sil ? "rgba(45,58,51,.25)" : "#7fb6dc"}" stroke-width="1.3" stroke-linecap="round"/>`;
}
function dexGoose(g, sil) {
  const f = (c) => sil ? SIL : c, o = sil ? "" : ' stroke="#2b2b2b" stroke-opacity=".35" stroke-width="1.1"';
  const hx = g.short ? 44 : 40, hy = g.short ? 24 : 13, bl = g.stubby ? 11 : 17;
  return `<ellipse cx="78" cy="69" rx="44" ry="5.5" fill="${sil ? "rgba(45,58,51,.18)" : "#A9D4F0"}" opacity=".85"/>` +
    `<path d="M110 50 L121 46.5 L119 55 Z" fill="${f(g.tail)}"${o}/>` +
    `<path d="M40 58 C40 44 60 38 84 40 C102 41 114 48 116 56 C112 66 96 70 74 70 C54 70 40 66 40 58 Z" fill="${f(g.body)}"${o}/>` +
    `<path d="M40 58 C40 48 48 42 58 41 C54 50 54 62 58 69.5 C46 68 40 64 40 58 Z" fill="${f(g.breast)}"/>` +
    (g.bars && !sil ? [[56, 62], [64, 64], [72, 65]].map(([x, y]) => `<path d="M${x} ${y} l6 -1" stroke="${g.bars}" stroke-width="1.6" stroke-linecap="round"/>`).join("") : "") +
    `<path d="M104 52 C112 52 118 56 116 61 C112 64 106 63 103 58 Z" fill="${f(g.rear)}"/>` +
    `<path d="M58 44 C74 38 100 40 114 50 C100 54 78 53 60 50 Z" fill="${f(g.back)}"${o}/>` +
    (g.tips && !sil ? `<path d="M100 47 C106 48 112 50 115 52 C109 53 104 52 100 50.5 Z" fill="${g.tips}"/>` : "") +
    `<path d="M49 52 C${hx - 1} ${hy + 30} ${hx - 3} ${hy + 14} ${hx} ${hy}" fill="none" stroke="${f(g.neck)}" stroke-width="9" stroke-linecap="round"/>` +
    `<ellipse cx="${hx}" cy="${hy}" rx="8.5" ry="6.8" fill="${f(g.neck)}"${o}/>` +
    `<path d="M${hx - 6} ${hy - 1.5} L${hx - bl} ${hy + 0.8} L${hx - bl + 1} ${hy + 3.6} L${hx - 5.5} ${hy + 3} Z" fill="${f(g.bill)}"${o}/>` +
    (!sil && g.marks ? g.marks(hx, hy) : "") +
    (sil ? "" : `<circle cx="${hx - 3}" cy="${hy - 1.5}" r="1.5" fill="#1e1e1e"/><circle cx="${hx - 3.4}" cy="${hy - 1.9}" r=".5" fill="#ffffff"/>`) +
    `<path d="M30 72 C40 74 50 70 60 73 M90 73 C100 70 110 74 120 71" fill="none" stroke="${sil ? "rgba(45,58,51,.25)" : "#7fb6dc"}" stroke-width="1.3" stroke-linecap="round"/>`;
}
// Card art: drake and hen side by side (geese: one bird). Locked cards show the drake's silhouette.
// Frames from the measured bounds of all 30 drawings (union, plus 8% padding on every side); every card uses the same frame shape.
const DEX_VB_DUCK = "-9.2 -1.4 264.2 73", DEX_VB_GOOSE = "15.1 0.7 114.8 79.2";
function dexArt(name, locked, big) {
  const s = DEX[name], cls = big ? "dexart big" : "dexart", lab = esc(locked ? "Locked species" : s.g ? name : `${name}: drake and hen`);
  const open = (vb) => `<svg class="${cls}" viewBox="${vb}" preserveAspectRatio="xMidYMid meet" role="img" aria-label="${lab}">`;
  if (s.g) return open(DEX_VB_GOOSE) + `<g class="dexbird">${dexGoose(s.g, locked)}</g></svg>`;
  // drake and hen share a baseline and face the same way; locked cards show both as silhouettes with the same outlines
  return open(DEX_VB_DUCK) + `<g><g class="dexbird">${dexDuck(s.d, locked)}</g></g>` +
    `<g transform="translate(124 4) scale(.94)"><g class="dexbird hen">${dexDuck(s.h, locked)}</g></g></svg>`;
}
// Harvest stats per species, from the Hunt log (hunts only; old short names count as the full species)
function dexStats() {
  const st = {};
  load().filter((r) => !isScout(r)).sort((a, b) => (a.date || "").localeCompare(b.date || "")).forEach((r) => {
    parseSpecies(r).forEach(([name, n]) => {
      if (!DEX[name]) return;
      const o = st[name] || (st[name] = { n: 0, hunts: [], first: null, months: {}, winds: {} });
      o.n += n; o.hunts.push(r); if (!o.first) o.first = r;
      const mo = +(r.date || "").slice(5, 7); if (mo) o.months[mo] = (o.months[mo] || 0) + n;
      if (r.wx_wind_dir !== "" && r.wx_wind_dir != null && !isNaN(+r.wx_wind_dir)) { const c = compass(+r.wx_wind_dir); o.winds[c] = (o.winds[c] || 0) + 1; }
    });
  });
  return st;
}
const MONTHS = ["January", "February", "March", "April", "May", "June", "July", "August", "September", "October", "November", "December"];
function dexSeen() { try { return new Set(JSON.parse(localStorage.getItem(DEX_SEEN_KEY) || "[]")); } catch (e) { return new Set(); } }
function renderDex(markFresh) {
  const st = dexStats(), seen = dexSeen(), names = Object.keys(DEX), got = names.filter((n) => st[n]);
  const fresh = markFresh ? new Set(got.filter((n) => !seen.has(n))) : new Set();
  const groups = Object.entries(SPECIES);
  $("dexprog").innerHTML = `<div class="dexprogtop"><b>Featherdex ${got.length} / ${names.length} unlocked</b></div>` +
    `<div class="dexbar" role="progressbar" aria-valuemin="0" aria-valuemax="${names.length}" aria-valuenow="${got.length}"><i style="width:${got.length / names.length * 100}%"></i></div>` +
    `<div class="dexchips">` + groups.map(([g, list]) => `<span class="dexchip">${esc(DEX_GROUP_SHORT[g])} ${list.filter((n) => st[n]).length} / ${list.length}</span>`).join("") + `</div>`;
  let k = 0;
  $("dexgrid").innerHTML = groups.map(([g, list]) => `<div class="dexsec"><h3>${esc(g)}</h3><span class="dexcount">${esc(DEX_GROUP_SHORT[g])} ${list.filter((n) => st[n]).length} / ${list.length}</span></div>` +
    `<div class="dexcards">` + list.map((name) => {
      const num = "#" + String(++k).padStart(3, "0"), on = !!st[name];
      return on
        ? `<button type="button" class="dexcard on${fresh.has(name) ? " fresh" : ""}" data-dex="${esc(name)}" aria-label="${esc(`${num} ${name}: ${st[name].n} harvested. Open details`)}">` +
          `<span class="dexnum">${num}</span>${dexArt(name, false)}<span class="dexname">${esc(name)}${nickOf(name) ? `<span class="nick">“${esc(nickOf(name))}”</span>` : ""}</span><span class="dexn">${st[name].n} harvested</span></button>`
        : `<div class="dexcard locked" aria-label="${num} locked"><span class="dexnum">${num}</span>${dexArt(name, true)}<span class="dexname">???</span><span class="dexn">Harvest one to unlock</span></div>`;
    }).join("") + `</div>`).join("");
  if (markFresh) try { localStorage.setItem(DEX_SEEN_KEY, JSON.stringify([...new Set([...seen, ...got])])); } catch (e) {}
}
function dexOpen(name) {
  const st = dexStats()[name], s = DEX[name]; if (!st) return;
  const num = "#" + String(SPECIES_ORDER.indexOf(name) + 1).padStart(3, "0");
  const bm = Object.entries(st.months).sort((a, b) => b[1] - a[1])[0];
  const wind = Object.entries(st.winds).sort((a, b) => b[1] - a[1])[0], nw = Object.values(st.winds).reduce((a, b) => a + b, 0);
  const marks = s.g ? `<div><h4>Field marks <span class="small">(males and females look alike)</span></h4><ul>${s.fm.map((m) => `<li>${esc(m)}</li>`).join("")}</ul></div>`
    : `<div><h4>Drake</h4><ul>${s.fm.d.map((m) => `<li>${esc(m)}</li>`).join("")}</ul></div><div><h4>Hen</h4><ul>${s.fm.h.map((m) => `<li>${esc(m)}</li>`).join("")}</ul></div>`;
  $("dexdetail").innerHTML = `<div class="dexsheet" role="dialog" aria-modal="true" aria-labelledby="dexdh">` +
    `<button type="button" class="dexclose" aria-label="Close">×</button>` +
    `<div class="dexdhead"><span class="dexnum">${num}</span><h3 id="dexdh">${esc(name)}${nickOf(name) ? `<span class="nick">Hunters call it: ${esc(nickOf(name))}</span>` : ""}</h3><span class="small">${esc(Object.keys(SPECIES).find((g) => SPECIES[g].includes(name)))}</span></div>` +
    dexArt(name, false, true) +
    `<dl class="dexstats"><dt>Total harvested</dt><dd>${st.n} bird${st.n === 1 ? "" : "s"} over ${st.hunts.length} hunt${st.hunts.length === 1 ? "" : "s"}</dd>` +
    `<dt>First harvest</dt><dd>${esc(nice(st.first.date, true))} at ${esc(spotName(st.first))}</dd>` +
    `<dt>Best month</dt><dd>${bm ? `${MONTHS[+bm[0] - 1]} (${bm[1]} bird${bm[1] === 1 ? "" : "s"})` : "–"}</dd>` +
    `<dt>Most common wind</dt><dd>${wind ? `from ${wind[0]} (${wind[1]} of ${nw} hunt${nw === 1 ? "" : "s"} with weather)` : "no weather logged on those hunts"}</dd></dl>` +
    `<div class="dexmarks">${marks}</div></div>`;
  $("dexdetail").hidden = false; document.body.classList.add("dexmodal");
  $("dexdetail").querySelector(".dexclose").focus();
}
function dexClose() { $("dexdetail").hidden = true; $("dexdetail").innerHTML = ""; document.body.classList.remove("dexmodal"); }
function dexShown(on) { if (on) renderDex(true); else if (!$("dexdetail").hidden) dexClose(); }
function initDex() {
  $("dexgrid").addEventListener("click", (e) => { const c = e.target.closest("[data-dex]"); if (c) dexOpen(c.dataset.dex); });
  $("dexdetail").addEventListener("click", (e) => { if (e.target === $("dexdetail") || e.target.closest(".dexclose")) dexClose(); });
  document.addEventListener("keydown", (e) => { if (e.key === "Escape" && !$("dexdetail").hidden) dexClose(); });
  document.addEventListener("visibilitychange", () => document.body.classList.toggle("dexpaused", document.hidden));
}

// ---------- ID tab: bird finder for the same 30 species (rule of thumb, not a field guide) ----------
// Clues: sz size, wing white wing patch, spec speculum colour, belly white belly, dark dark overall, head shape(s), tail, beat wingbeat,
// flock shape, call(s). marks = key field marks, vs = look-alikes, hab = habits around Simcoe (general, not survey data).
const IDD = {
  "Mallard": { sz: "large", spec: "blue", belly: 1, head: ["round"], tail: "short", beat: "medium", flock: "loose", call: ["quack"],
    marks: ["Drake: green head, white neck ring, chestnut breast", "Hen: mottled brown, orange bill with a dark saddle", "Blue speculum with white borders on both edges", "In flight: white underwings, pale belly"],
    vs: [["American black duck", "much darker body, speculum with little or no white edging"], ["Gadwall", "the hen has a white speculum and a thinner bill"]],
    hab: "Common all fall on marshes, farm ponds and the Lake Simcoe shore; flies out to corn stubble at dawn and dusk." },
  "American black duck": { sz: "large", spec: "blue", dark: 1, head: ["round"], tail: "short", beat: "medium", flock: "loose", call: ["quack"],
    marks: ["Very dark brown body, paler buffy head", "Violet-blue speculum with little or no white edging", "Flashing white underwings against the dark body", "Drake's bill yellow, hen's olive"],
    vs: [["Mallard", "the hen is paler and mottled, with a white-bordered blue speculum and an orange-and-black bill"]],
    hab: "Fewer than mallards and warier; likes sheltered marsh, beaver ponds and rivers, and often joins mallards late in the season." },
  "Northern pintail": { sz: "medium", spec: "green", belly: 1, head: ["round"], tail: "long", beat: "medium", flock: "loose", call: ["whistle", "quack"], neck: "long",
    marks: ["Long slim neck and long pointed tail", "Drake: chocolate head, white neck stripe and breast", "Hen: plain tan face and grey bill", "In flight: slender, long narrow wings, white trailing edge"],
    vs: [["Gadwall", "chunkier, white speculum and a short tail"], ["Mallard", "the hen has a heavier orange bill and a blue speculum"]],
    hab: "An uncommon migrant, mostly in October, on flooded fields and shallow marsh." },
  "Green-winged teal": { sz: "small", spec: "green", belly: 1, head: ["round"], tail: "short", beat: "fast", flock: "bunch", call: ["whistle"],
    marks: ["Tiny, in fast twisting flocks", "Drake: chestnut head with a green eye patch, white side bar", "Green speculum and no blue on the forewing", "Hen: dark eye line and small dark bill"],
    vs: [["Blue-winged teal", "shows a big pale blue forewing patch in flight"]],
    hab: "An early migrant, September to October, on shallow mudflats and marsh edges." },
  "Blue-winged teal": { sz: "small", spec: "green", head: ["round"], tail: "short", beat: "fast", flock: "bunch", call: ["whistle", "quack"], fore: "#9cc6e4",
    marks: ["Big pale blue forewing patch in flight", "Drake: white crescent in front of the eye", "Hen: pale spot at the bill base, broken eye ring", "Leaves early: mostly gone by early October"],
    vs: [["Green-winged teal", "no blue on the forewing and a darker face"], ["Northern shoveler", "the same blue forewing but a huge spoon bill"]],
    hab: "One of the first ducks to leave; mostly seen in September on shallow marsh." },
  "Wood duck": { sz: "medium", spec: "blue", belly: 1, head: ["crested"], tail: "short", beat: "fast", flock: "small", call: ["whistle"],
    marks: ["Drake: green swept-back crest with white lines, red eye", "Hen: white teardrop around the eye", "In flight: long squarish tail, head held up", "Fast and agile through trees"],
    vs: [["Hooded merganser", "a thin bill, and flies with fast, shallow beats low over water"]],
    hab: "Common early in the season on wooded creeks, beaver ponds and swamps; most have left by early November." },
  "Gadwall": { sz: "medium", wing: 1, spec: "white", belly: 1, head: ["round"], tail: "short", beat: "medium", flock: "loose", call: ["quack", "grunt"],
    marks: ["White speculum, the only dabbler with one", "Drake: plain grey with a black rear end", "Hen: orange-sided bill with a dark ridge", "In flight: white belly and white inner trailing edge"],
    vs: [["Mallard", "the hen has a blue speculum"], ["American wigeon", "the drake's white is on the forewing, and it has a short blue bill"]],
    hab: "Uncommon; marshes with plenty of underwater weed, often with wigeon." },
  "American wigeon": { sz: "medium", wing: 1, spec: "green", belly: 1, head: ["round"], tail: "short", beat: "fast", flock: "bunch", call: ["whistle"],
    marks: ["Drake: white forehead stripe and green band behind the eye", "Big white forewing patch on the drake in flight", "Short blue-grey bill with a black tip", "Drake's whistled 'whee-whee-whew'"],
    vs: [["Gadwall", "its white is on the trailing edge (the speculum)"]],
    hab: "A migrant from September to November; grazes in shallow bays and sometimes fields, and steals weed from diving ducks." },
  "Northern shoveler": { sz: "medium", spec: "green", head: ["spoon"], tail: "short", beat: "fast", flock: "small", call: ["grunt", "quack"], fore: "#9cc6e4",
    marks: ["Huge spoon-shaped bill", "Drake: green head, white breast, chestnut sides", "Pale blue forewing patch like the teals", "Sits low at the front, bill angled down"],
    vs: [["Mallard", "the drake has a chestnut breast and grey sides, the reverse of a shoveler"], ["Blue-winged teal", "smaller, with a small bill"]],
    hab: "An uncommon migrant on shallow, muddy marsh and lagoons." },
  "Canvasback": { sz: "large", belly: 1, head: ["sloped"], tail: "short", beat: "fast", flock: "lines", call: ["grunt"],
    marks: ["Long sloping forehead and long black bill", "Drake: rusty head, black breast, very white back", "Fast flier in lines or Vs", "Big, long-bodied diver"],
    vs: [["Redhead", "a round head, grey back, and a blue bill with a black tip"]],
    hab: "A late-fall migrant on big open water such as Lake Simcoe and Georgian Bay, often in rafts well offshore." },
  "Redhead": { sz: "medium", belly: 1, head: ["round"], tail: "short", beat: "fast", flock: "bunch", call: ["grunt"], stripe: "#c9cbcf",
    marks: ["Drake: round rusty head and yellow eye", "Grey back and black breast", "Blue bill with a white ring and black tip", "Grey stripe on the trailing edge in flight"],
    vs: [["Canvasback", "a sloping forehead, long black bill and white back"], ["Greater scaup", "dark-headed drakes with white sides"]],
    hab: "A late-fall migrant on big water, often rafting with scaup." },
  "Ring-necked duck": { sz: "medium", belly: 1, head: ["peaked"], tail: "short", beat: "fast", flock: "bunch", call: ["grunt"], stripe: "#c9cbcf",
    marks: ["Peaked head", "White ring near the bill tip (both sexes)", "Drake: black back, grey sides with a white spur", "Grey, not white, wing stripe in flight"],
    vs: [["Lesser scaup", "a grey back and a white wing stripe"]],
    hab: "Common in October and November on inland lakes, marshes and ponds, in small groups." },
  "Greater scaup": { sz: "medium", wing: 1, belly: 1, head: ["round"], tail: "short", beat: "fast", flock: "bunch", call: ["grunt"], stripe: "#ffffff", long: 1,
    marks: ["Rounded head with a green gloss", "Long white wing stripe reaching into the outer wing", "Pale grey back and white sides", "Hen: large white patch at the bill base"],
    vs: [["Lesser scaup", "a peaked head with purple gloss, and the white stripe stops on the inner wing"]],
    hab: "Late fall on Georgian Bay and Lake Simcoe, in large rafts on open water." },
  "Lesser scaup": { sz: "medium", wing: 1, belly: 1, head: ["peaked"], tail: "short", beat: "fast", flock: "bunch", call: ["grunt"], stripe: "#ffffff",
    marks: ["Peaked head with a purple gloss", "White wing stripe on the inner wing only", "Grey back and whitish sides", "Hen: white patch at the bill base"],
    vs: [["Greater scaup", "a rounder head and a longer white wing stripe"], ["Ring-necked duck", "a black back and a grey wing stripe"]],
    hab: "Common in late fall on Lake Simcoe and its bays, often in big rafts." },
  "Bufflehead": { sz: "small", wing: 1, belly: 1, head: ["round"], tail: "short", beat: "fast", flock: "small", call: ["silent"],
    marks: ["Very small and big-headed", "Drake: big white patch on the back of the head", "Hen: small white oval on the cheek", "Large white wing patches; fast, low flight"],
    vs: [["Hooded merganser", "a thin bill, and its white fan is edged in black"], ["Common goldeneye", "bigger, with a round white spot in front of the eye"]],
    hab: "From late October to freeze-up on lakes and bays, in small groups that dive constantly." },
  "Common goldeneye": { sz: "medium", wing: 1, belly: 1, head: ["peaked"], tail: "short", beat: "fast", flock: "small", call: ["whistle"],
    marks: ["Round white spot in front of the yellow eye", "Big, triangular head", "Large white inner-wing patch", "Wings whistle loudly in flight"],
    vs: [["Bufflehead", "much smaller, with the white patch behind the eye"]],
    hab: "Arrives late and stays on open water until freeze-up, into winter on Georgian Bay." },
  "Long-tailed duck": { sz: "medium", belly: 1, head: ["round"], tail: "long", beat: "fast", flock: "bunch", call: ["whistle"],
    marks: ["Drake: very long, thin tail", "In winter, a white head with a dark cheek patch", "All-dark wings and a white belly in flight", "Low, fast, swerving flight"],
    vs: [["Northern pintail", "a dabbler with a brown head, rarely out on big open water"]],
    hab: "Mostly far out on Georgian Bay and Lake Huron; scarce on smaller lakes." },
  "Hooded merganser": { sz: "small", wing: 1, belly: 1, head: ["crested"], tail: "short", beat: "fast", flock: "small", call: ["grunt"], neck: "long",
    marks: ["Drake: big white fan crest edged in black", "Hen: rusty, bushy crest", "Thin, saw-edged bill", "Fast, low, direct flight with head and tail in line"],
    vs: [["Bufflehead", "a stubby bill, and its white head patch isn't edged in black"], ["Wood duck", "a short bill, and it flies with its head held up"]],
    hab: "Common on beaver ponds, creeks and small lakes until freeze-up." },
  "Common merganser": { sz: "large", wing: 1, belly: 1, head: ["round", "crested"], tail: "short", beat: "fast", flock: "lines", call: ["silent"], neck: "long",
    marks: ["Long, low body and a thin red bill", "Drake: dark green head, white body", "Hen: rusty head with a sharp line to a white chin", "Flies low in lines, with a white inner wing"],
    vs: [["Red-breasted merganser", "a shaggy crest on both sexes; the hen's rusty head blends into the neck"]],
    hab: "Big lakes and rivers until the ice comes; large flocks late in the fall on Lake Simcoe." },
  "Red-breasted merganser": { sz: "medium", wing: 1, belly: 1, head: ["crested"], tail: "short", beat: "fast", flock: "lines", call: ["silent"], neck: "long",
    marks: ["Shaggy crest on both sexes", "Drake: white collar and speckled rusty breast", "Hen: rusty head that blends into the neck", "Thin red bill"],
    vs: [["Common merganser", "the hen has a clean line between rusty head and white chin; the drake is cleaner white"]],
    hab: "A migrant on big water such as Georgian Bay and Lake Simcoe, mostly October and November." },
  "White-winged scoter": { sz: "large", wing: 1, spec: "white", dark: 1, head: ["sloped"], tail: "short", beat: "medium", flock: "lines", call: ["silent"],
    marks: ["Black (drake) or dark brown (hen) with a white wing patch", "Drake: white comma under the eye", "Big and heavy, flying in lines low over the water", "The largest scoter"],
    vs: [["Surf scoter", "no white in the wing"], ["Black scoter", "no white in the wing and a round head"]],
    hab: "Mostly passes over Georgian Bay and Lake Huron in October; a few stop on Lake Simcoe." },
  "Surf scoter": { sz: "medium", dark: 1, head: ["sloped"], tail: "short", beat: "fast", flock: "lines", call: ["silent"],
    marks: ["Drake: white patches on the forehead and nape", "Drake: big orange, white and black bill", "All-dark wings in flight", "Hen: two pale face patches under a dark cap"],
    vs: [["White-winged scoter", "a white wing patch"], ["Black scoter", "the hen has whole pale cheeks rather than two spots"]],
    hab: "A passage migrant over the big lakes in October; occasional on Lake Simcoe." },
  "Black scoter": { sz: "medium", dark: 1, head: ["round"], tail: "short", beat: "fast", flock: "lines", call: ["whistle"],
    marks: ["Drake: all black with a yellow-orange knob on the bill", "Hen: pale cheeks under a dark cap", "Silvery flight feathers below in flight", "The drake gives a mournful whistle"],
    vs: [["Surf scoter", "the hen shows two pale spots, not a whole pale cheek"], ["Ruddy duck", "the hen is tiny, with a stiff tail and a dark cheek line"]],
    hab: "A passage migrant over Georgian Bay and Lake Huron in late fall; rare inland." },
  "Ruddy duck": { sz: "small", head: ["round"], tail: "stiff", beat: "fast", flock: "small", call: ["silent"],
    marks: ["Small and chunky, with a stiff tail often cocked up", "Drake: white cheeks and black cap", "Hen: pale cheek crossed by one dark line", "Whirring wings; dives rather than flies"],
    vs: [["Bufflehead", "the hen has a white oval behind the eye, not a cheek line"], ["Black scoter", "much bigger, with no stiff tail"]],
    hab: "An uncommon migrant on lagoons and sheltered ponds." },
  "Canada goose": { sz: "large", head: ["round"], tail: "short", beat: "slow", flock: "lines", call: ["honk"],
    marks: ["Black head and neck with a white chinstrap", "Brown body, pale breast, white undertail", "Big Vs and deep, slow wingbeats", "Deep 'ah-honk'"],
    vs: [["Cackling goose", "much smaller, with a stubby bill, short neck and squeaky yelps"]],
    hab: "Abundant: local birds plus migrants; feeds in fields and roosts on lakes until freeze-up." },
  "Cackling goose": { sz: "medium", head: ["round"], tail: "short", beat: "medium", flock: "lines", call: ["honk"],
    marks: ["A small goose with the Canada goose pattern", "Short neck, stubby bill, round head", "High, squeaky yelping calls", "Often mixed in Canada goose flocks"],
    vs: [["Canada goose", "bigger, with a longer neck and bill and a deep honk"], ["Brant", "no white chinstrap; a white necklace instead"]],
    hab: "Uncommon; look for small, short-necked birds in Canada goose flocks in fields." },
  "Snow goose": { sz: "large", belly: 1, head: ["round"], tail: "short", beat: "slow", flock: "lines", call: ["honk"], white: 1,
    marks: ["White with black wingtips", "Pink bill with a dark 'grin' line", "High, wavy lines and huge flocks", "Noisy, high barking calls"],
    vs: [["Ross's goose", "smaller, with a short stubby bill and no grin"]],
    hab: "Mostly flies over in fall; a few stop in fields with Canada geese." },
  "Ross's goose": { sz: "medium", belly: 1, head: ["round"], tail: "short", beat: "medium", flock: "lines", call: ["honk"], white: 1,
    marks: ["Small white goose with black wingtips", "Short, stubby pink bill with no grin", "Round head and short neck", "Higher, grunting calls"],
    vs: [["Snow goose", "bigger, with a longer bill showing a dark grin"]],
    hab: "Rare; check groups of snow geese." },
  "Greater white-fronted goose": { sz: "large", head: ["round"], tail: "short", beat: "slow", flock: "lines", call: ["honk"],
    marks: ["White band at the base of a pink-orange bill", "Brown body with black bars on the belly", "Orange legs", "Laughing 'kah-lah-a-luck' call"],
    vs: [["Canada goose", "a black neck and a white chinstrap"]],
    hab: "Rare; usually singles or small groups with Canada geese in fields." },
  "Brant": { sz: "medium", dark: 1, head: ["round"], tail: "short", beat: "medium", flock: "lines", call: ["grunt"],
    marks: ["Small, dark goose with a black head and neck", "White necklace on the upper neck", "White rear against a dark body", "Low, fast flight in long wavy lines"],
    vs: [["Canada goose", "a white chinstrap and a brown body"], ["Cackling goose", "a white chinstrap, not a necklace"]],
    hab: "Mostly passes over in late fall, often low over the big lakes; rarely stops." },
};
const ID_FILTERS = [
  ["group", "Group", [["puddle", "Puddle"], ["diver", "Diver"], ["goose", "Goose"]]],
  ["sz", "Size", [["small", "Small"], ["medium", "Medium"], ["large", "Large"]]],
  ["wing", "Wing", [[1, "White wing patch"]]],
  ["spec", "Speculum", [["blue", "Blue / purple"], ["green", "Green"], ["white", "White"], ["none", "None"]]],
  ["body", "Body", [["belly", "White belly"], ["dark", "Dark overall"]]],
  ["head", "Head", [["round", "Round"], ["peaked", "Peaked"], ["crested", "Crested"], ["sloped", "Sloped"], ["spoon", "Spoon bill"]]],
  ["tail", "Tail", [["long", "Long / pointed"], ["stiff", "Stiff"], ["short", "Short"]]],
  ["beat", "Wingbeats", [["fast", "Fast"], ["medium", "Medium"], ["slow", "Slow"]]],
  ["flock", "Flock", [["lines", "V or lines"], ["bunch", "Tight bunches"], ["loose", "Loose groups"], ["small", "Pairs, small groups"]]],
  ["call", "Call", [["quack", "Quack"], ["whistle", "Whistle"], ["grunt", "Grunt"], ["honk", "Honk"], ["silent", "Mostly silent"]]],
];
const idState = {};
const idGroup = (n) => SPECIES["Geese"].includes(n) ? "goose" : SPECIES["Puddle ducks"].includes(n) ? "puddle" : "diver";
function idMatch(n) {
  const d = IDD[n];
  for (const [k, v] of Object.entries(idState)) {
    if (v == null) continue;
    if (k === "group" && idGroup(n) !== v) return false;
    if (k === "sz" && d.sz !== v) return false;
    if (k === "wing" && !d.wing) return false;
    if (k === "spec" && (d.spec || "none") !== v) return false;
    if (k === "body" && !d[v]) return false;
    if (k === "head" && !d.head.includes(v)) return false;
    if (k === "tail" && d.tail !== v) return false;
    if (k === "beat" && d.beat !== v) return false;
    if (k === "flock" && d.flock !== v) return false;
    if (k === "call" && !d.call.includes(v)) return false;
  }
  const q = ($("idq").value || "").trim().toLowerCase();
  if (!q) return true;
  const alias = Object.entries(SPECIES_ALIAS).filter(([, full]) => full === n).map(([s]) => s).join(" ");
  return (n + " " + alias + " " + nickOf(n) + " " + d.marks.join(" ") + " " + d.hab).toLowerCase().includes(q);
}
// Simple in-flight silhouette, seen from above, flying left
const ID_SPEC = { blue: "#3b56a8", green: "#2c8a55", white: "#ffffff" };
function idFlight(n) {
  const d = IDD[n], g = idGroup(n), dk = d.white ? "#f4f3ee" : "#2F4A3A", ol = d.white ? ' stroke="#8a8f98" stroke-width=".8"' : "";
  const tip = g === "goose" ? [22, 1] : g === "puddle" ? [30, 4] : [36, 8];
  const wing = `M44 28 C42 20 ${tip[0] + 2} ${tip[1] + 8} ${tip[0]} ${tip[1]} C${tip[0] + 12} ${tip[1] + 4} 56 17 60 28 Z`;
  const extra = (d.fore ? `<path d="M45 27 C44 23 42 20 40 18 L46 18 C48 21 49 24 50 27 Z" fill="${d.fore}"/>` : "") +
    (d.spec && d.spec !== "none" ? `<path d="M53 27.5 L59 27.8 C58 24 57 21.5 55.5 20 L51 21 Z" fill="${ID_SPEC[d.spec]}"/>` : "") +
    (d.wing && !d.spec ? `<path d="M50 27.5 L59 27.8 C58 24 56.5 21.5 55 19.5 L48 21 Z" fill="#ffffff"/>` : "") +
    (d.stripe ? `<path d="M52 27.6 L59.6 27.9 C${d.long ? 54 : 57} ${d.long ? 14 : 22} ${d.long ? 46 : 55} ${d.long ? 8 : 18} ${d.long ? 40 : 54} ${d.long ? 6 : 17} L${d.long ? 42 : 52} ${d.long ? 10 : 19} Z" fill="${d.stripe}"/>` : "") +
    (d.white ? `<path d="M${tip[0]} ${tip[1]} C${tip[0] + 4} ${tip[1] + 2} ${tip[0] + 9} ${tip[1] + 4} ${tip[0] + 12} ${tip[1] + 6} C${tip[0] + 7} ${tip[1] + 6} ${tip[0] + 3} ${tip[1] + 5} ${tip[0]} ${tip[1]} Z" fill="#232323"/>` : "");
  const longNeck = g === "goose" || d.neck === "long", hx = longNeck ? 17 : 26;
  const tail = d.tail === "long" ? `<path d="M68 29 L90 30 L68 31 Z" fill="${dk}"${ol}/>` : d.tail === "stiff"
    ? `<path d="M68 27 L80 25 L78 30 L80 35 L68 33 Z" fill="${dk}"${ol}/>` : `<path d="M68 27 L76 28.5 L76 31.5 L68 33 Z" fill="${dk}"${ol}/>`;
  return `<svg class="idfly" viewBox="8 0 86 60" role="img" aria-label="${esc(n)} in flight"><g>` +
    `<path d="${wing}" fill="${dk}"${ol}/><g transform="translate(0 60) scale(1 -1)"><path d="${wing}" fill="${dk}"${ol}/>${extra}</g>${extra}` +
    tail + `<ellipse cx="54" cy="30" rx="${g === "goose" ? 17 : 15}" ry="${g === "goose" ? 5.5 : 4.6}" fill="${dk}"${ol}/>` +
    `<path d="M40 30 L${hx} 30" stroke="${dk}" stroke-width="${g === "goose" ? 4.5 : 4}" stroke-linecap="round"/>` +
    `<circle cx="${hx}" cy="30" r="${g === "goose" ? 3.6 : 3.4}" fill="${dk}"${ol}/>` +
    `<path d="M${hx - 3} 29 L${hx - (d.head.includes("spoon") ? 9 : g === "goose" ? 7 : 6.5)} ${d.head.includes("spoon") ? 28 : 29.4} L${hx - (d.head.includes("spoon") ? 9 : g === "goose" ? 7 : 6.5)} ${d.head.includes("spoon") ? 32 : 30.6} L${hx - 3} 31 Z" fill="${d.white ? "#e58a9a" : dk}"/></g></svg>`;
}
// Hunting notes, read only from bag_limits_2026.json (current zone, or S3)
const ID_LIMKEY = { "Canada goose": "canada_geese", "Cackling goose": "canada_geese", "Snow goose": "snow_geese", "Ross's goose": "snow_geese" };
function idZone() { const L0 = LIM(), z = getZone(); return z && L0 && L0.zones[z.id] ? z.id : "S3"; }
function idRules(n) {
  const L0 = LIM(); if (!L0) return `<p class="idrule none">No limits file in this build. Check current regulations.</p>`;
  const zid = idZone(), key = idGroup(n) === "goose" ? (ID_LIMKEY[n] || null) : "ducks", low = n.toLowerCase(), zs = []; let rule = "";
  if (key) Object.entries(L0.zones).forEach(([id, z]) => ((z.species || {})[key] || []).forEach((w) => {
    const s = String(w.note || "").split(/(?<=\.)\s+/).find((x) => x.toLowerCase().includes(low));
    if (s) { if (!zs.includes(id)) zs.push(id); rule = s; } }));
  const out = [];
  if (zs.length) {
    const where = zs.map((id) => `${id}${L0.zones[id].wmus ? ` (WMU ${L0.zones[id].wmus})` : ""}`).join(", ");
    out.push(zs.includes(zid)
      ? `<p class="idrule special"><b>Special rule in your zone ${esc(zid)}:</b> ${esc(rule)}</p>`
      : `<p class="idrule special"><b>Special rule in zones ${esc(where)}:</b> ${esc(rule)} It doesn't apply in zone ${esc(zid)}.</p>`);
  } else out.push(`<p class="idrule none">No special rule for this species in the ${esc(String(L0.season || "").split(" ")[0])} summary. Check current regulations.</p>`);
  if (key) {
    const l = limitsFor(zid, DATA.issued), s = l && l.species[key];
    if (s && s.now) out.push(`<p class="idrule gen">Counts toward the ${esc(s.label)} limit in zone ${esc(zid)}: ${s.now.daily} a day, ${s.now.possession == null ? "no possession limit" : `${s.now.possession} in possession`} (until ${esc(nice(s.now.end))}).</p>`);
    else if (s && s.next) out.push(`<p class="idrule gen">Out of season in zone ${esc(zid)} today; the next season opens ${esc(nice(s.next.start))}.</p>`);
    else out.push(`<p class="idrule gen">No open season listed for zone ${esc(zid)} today.</p>`);
  } else out.push(`<p class="idrule gen">Not covered by the duck or goose limits in the summary.</p>`);
  return out.join("");
}
const ID_CLUE = { puddle: "Puddle duck", diver: "Diving duck", goose: "Goose" };
function renderIdChips() {
  $("idchips").innerHTML = ID_FILTERS.map(([k, label, opts]) => `<div class="idrow"><span class="idlab">${label}</span>` +
    opts.map(([v, t]) => `<button type="button" class="idchip${idState[k] === v ? " on" : ""}" data-k="${k}" data-v="${v}" aria-pressed="${idState[k] === v}">${esc(t)}</button>`).join("") + `</div>`).join("");
}
function renderId() {
  const L0 = LIM(), list = SPECIES_ORDER.filter(idMatch), active = Object.values(idState).some((v) => v != null) || $("idq").value.trim();
  $("idcount").textContent = `${list.length} of ${SPECIES_ORDER.length} species`;
  $("idclear").hidden = !active;
  $("idlimnote").textContent = L0 ? `Hunting notes use the ${L0.season} federal summary (checked ${L0.checked}) for zone ${idZone()}; set your zone with Check zone on the Forecast tab.` : "";
  let k = 0;
  $("idlist").innerHTML = Object.entries(SPECIES).map(([g, names]) => {
    const shown = names.filter((n) => list.includes(n)); if (!shown.length) return "";
    return `<h3 class="idsec">${esc(g)} <span class="dexcount">${shown.length} / ${names.length}</span></h3><div class="idcards">` + shown.map((n) => {
      const d = IDD[n], num = "#" + String(SPECIES_ORDER.indexOf(n) + 1).padStart(3, "0");
      return `<article class="idcard"><div class="idhead"><span class="dexnum">${num}</span><h4>${esc(n)}${nickOf(n) ? `<span class="nick">“${esc(nickOf(n))}”</span>` : ""}</h4><span class="idtag">${ID_CLUE[idGroup(n)]} · ${d.sz}</span></div>` +
        `<div class="idart">${dexArt(n, false)}${idFlight(n)}</div>` +
        `<ul class="idmarks">${d.marks.map((m) => `<li>${esc(m)}</li>`).join("")}</ul>` +
        `<div class="idvs">${d.vs.map(([o, t]) => `<p><b>vs ${esc(o)}:</b> ${esc(t)}.</p>`).join("")}</div>` +
        `<p class="idhab"><b>Around Simcoe:</b> ${esc(d.hab)}</p>` + idRules(n) + `</article>`;
    }).join("") + `</div>`;
  }).join("") || `<p class="sub">No species match those clues. Clear a filter or two.</p>`;
}
function initId() {
  renderIdChips();
  if (window.matchMedia && matchMedia("(max-width: 600px)").matches) document.querySelector(".idfilters").open = false;   // phones: clues folded away
  $("idchips").addEventListener("click", (e) => {
    const b = e.target.closest(".idchip"); if (!b) return;
    const k = b.dataset.k, v = k === "wing" ? 1 : b.dataset.v;
    idState[k] = idState[k] === v ? null : v; renderIdChips(); renderId();
  });
  $("idq").addEventListener("input", renderId);
  $("idclear").addEventListener("click", () => { Object.keys(idState).forEach((k) => idState[k] = null); $("idq").value = ""; renderIdChips(); renderId(); });
}
function idShown(on) { if (on) renderId(); }

initId(); initDex(); initWind(); initTabs(); initMap(); initDays(); initLog(); initSpotPick(); initHome(); renderHeadline(); renderLimits(); renderLastHunt(); initAccount();
</script>
</body>
</html>
"""


SITE_HTML = os.path.join("site", "index.html")   # --site: also write the page here for Netlify

# Online accounts (Supabase). The URL and publishable key live in assets/supabase_config.json; supabase-js is
# inlined from assets/vendor so the page doesn't rely on a CDN. make_share_pack.py strips this block, so the
# offline zip has no sign-in. Without the config file the page simply has no sign-in.
SB_CONFIG_JSON = os.path.join(ASSETS_DIR, "supabase_config.json")
SB_LIB_JS = os.path.join(ASSETS_DIR, "vendor", "supabase-js-2.120.1", "supabase.js")
SB_START, SB_END = "<!--FF-SUPABASE-START-->", "<!--FF-SUPABASE-END-->"

def supabase_block():
    if not (os.path.exists(SB_CONFIG_JSON) and os.path.exists(SB_LIB_JS)):
        return ""
    c = json.load(open(SB_CONFIG_JSON, encoding="utf-8"))
    cfg = {"url": c["url"], "key": c["publishable_key"], "site_url": c.get("site_url", "")}
    lib = open(SB_LIB_JS, encoding="utf-8").read()
    assert "</script" not in lib.lower()
    return (f"{SB_START}\n<script>/* supabase-js 2.120.1 (MIT licence, assets/vendor/supabase-js-2.120.1/LICENSE) */\n{lib}\n</script>\n"
            f"<script>const SB_CFG = {json.dumps(cfg)};</script>\n{SB_END}")

if __name__ == "__main__":
    import sys
    data = build_data()
    os.makedirs(OUT_DIR, exist_ok=True)
    payload = json.dumps(data).replace("</", "<\\/")
    html = PAGE.replace("__FAVICON__", favicon_uri()).replace("__LOGO_FULL__", logo_full()).replace("__LOGO_WELCOME__", logo_full("ffclip-w")).replace("__DATA__", payload)
    html = html.replace("__SUPABASE__", supabase_block())
    with open(HTML_PATH, "w", encoding="utf-8") as f:
        f.write(html)
    if "--site" in sys.argv:
        os.makedirs(os.path.dirname(SITE_HTML), exist_ok=True)
        with open(SITE_HTML, "w", encoding="utf-8", newline="\n") as f:
            f.write(html)
        print(f"Wrote {SITE_HTML}")
    print(f"Forecast issued {data['issued']}: {len(data['days'])} forecast days, "
          f"{len(data['season'])} dated levels this season.")
    for d in data["days"]:
        mv = d["flying"] or "-"
        print(f"  {d['date']}  Simcoe flying {mv:<5} push {d['level']:<6} {d['chance']:.0%}  ({d['multiple']}x normal)"
              + ("  waterfowl hint" if d["waterfowl_hint"] else ""))
    print(f"Wrote {os.path.abspath(HTML_PATH)}")
