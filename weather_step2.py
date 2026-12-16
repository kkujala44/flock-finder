# weather_step2.py - Step 2: weather, airspeed, final pushes and regional events
#
# Part A (surface): daily ERA5 surface weather at four northern Ontario sites,
#   Sept 1 to Jan 15 of each fall season 1995-2025, from the Open-Meteo historical API.
#   Saved once to data/weather_surface.csv (missing earlier falls are added once).
#
# Part B (winds aloft): 850 and 925 hPa wind at each radar, Oct 1 to Dec 31 of 1995-2025, from
#   NOAA's North American Regional Reanalysis (narr_winds.py: every 3 hours, interpolated to
#   hourly, used as stored because PSL's NARR winds are already east/north). ERA5 was not
#   practical (see narr_winds.py). wind_compare.py checks NARR against the JMA winds used
#   before (Open-Meteo Historical Forecast API, 2016-2025 only; WIND_SOURCE = "jma" still
#   selects them). Sunrise and sunset times are saved once to data/sun_times.csv;
#   data/weather_winds.csv holds the wind averages over each night (sunset to next sunrise)
#   and day (sunrise to sunset), rebuilt every run.
#
# Part C (airspeed and pushes): for each period, airspeed = radar ground velocity (u, v)
#   minus the wind vector, at 850 and 925 hPa. A period is "drifting" when airspeed is
#   under DRIFT_MAX at both levels; drifting periods are never pushes. A period is also
#   "possible drifting snow" (snow_flag; narrow rule adopted in step 16) only in Nov-Dec, only when
#   fraction_rain > SNOW_RAIN, and only when it is drifting: 925 hPa airspeed under SNOW_AIRSPEED,
#   or moving within SNOW_DIR_GAP of the 925 hPa wind direction at airspeed under
#   SNOW_DIR_AIRSPEED. With SNOW_FILTER = True (the default since step 16) flagged periods are
#   never pushes either. The broader rule tested earlier (any month, no rain test) was rejected:
#   see output/snowtest_*_log.txt.
#   Final pushes and
#   regional events are built here from radar_step1.py's candidates (every season with winds),
#   for the periods listed in radar_step1.PERIODS (currently night only).
import os, json, time, urllib.request, urllib.parse
import numpy as np
import pandas as pd
from radar_step1 import PERIODS, radar_csv, regional_events, events_table, kapx_lags

DATA_DIR, OUT_DIR = "data", "output"
SURFACE_CSV = os.path.join(DATA_DIR, "weather_surface.csv")
WINDS_HOURLY_CSV = os.path.join(DATA_DIR, "winds_hourly.csv")
SUN_CSV = os.path.join(DATA_DIR, "sun_times.csv")
WINDS_CSV = os.path.join(DATA_DIR, "weather_winds.csv")
ARCHIVE_URL = "https://archive-api.open-meteo.com/v1/archive"
HIST_FORECAST_URL = "https://historical-forecast-api.open-meteo.com/v1/forecast"
WIND_FIRST_YEAR, WIND_LAST_YEAR = 2016, 2025   # JMA option only: Historical Forecast API starts 2016-01-01
WIND_MODEL = "jma_seamless"                    # JMA option only: pressure-level winds back to 2016
DRIFT_MAX, SONGBIRD_MAX = 4.0, 13.0            # airspeed groups, m/s
SNOW_MONTHS = (11, 12)                         # narrow snow rule: Nov-Dec only ...
SNOW_RAIN = 0.3                                # ... fraction_rain above this ...
SNOW_AIRSPEED = 6.0                            # ... and 925 hPa airspeed below this, or ...
SNOW_DIR_GAP = 15.0                            # ... moving within this of the 925 hPa wind direction (toward)
SNOW_DIR_AIRSPEED = 8.0                        #     at airspeed below this
SNOW_FILTER = True                             # snow-flagged nights cannot be pushes (step 16)
# Winds aloft source: "narr" = NOAA North American Regional Reanalysis for every fall 1995-2025
# (narr_winds.py; checked against JMA in wind_compare.py), "jma" = Open-Meteo JMA, 2016-2025 only.
WIND_SOURCE = "narr"

# Radar coordinates from the Dark Ecology dataset's nexrad-stations.csv
RADARS = {
    "KAPX": (44.90635, -84.719533),
    "KBUF": (42.948789, -78.736781),
    "KCLE": (41.413217, -81.859867),
    "KDTX": (42.7, -83.471667),
    "KTYX": (43.755694, -75.679861),
}
LEVELS = ["850hPa", "925hPa"]
FIRST_SEASON, LAST_SEASON = 1995, 2025   # surface weather (extended back from 2015 in step 11)

SURFACE_SITES = {
    "Simcoe County": (44.5, -79.7),
    "Moosonee": (51.3, -80.6),
    "Geraldton": (49.7, -86.9),
    "Sudbury": (46.5, -81.0),
}
DAILY_VARS = [
    "temperature_2m_mean", "temperature_2m_min", "temperature_2m_max",
    "pressure_msl_mean", "pressure_msl_min", "pressure_msl_max",
    "wind_speed_10m_mean", "wind_speed_10m_max", "wind_gusts_10m_max", "wind_direction_10m_dominant",
    "precipitation_sum", "snowfall_sum",
]
GROUPS = ["drifting (likely precipitation)", "songbird speed", "waterfowl speed", "no data"]


def fetch_json(url, params, tries=4):
    full = url + "?" + urllib.parse.urlencode(params)
    for attempt in range(tries):
        try:
            with urllib.request.urlopen(full, timeout=120) as r:
                return json.load(r)
        except Exception as e:
            if attempt == tries - 1:
                raise
            print(f"  retrying after error: {e}")
            time.sleep(10 * (attempt + 1))


# ---------------- Part A: surface weather ----------------

def download_surface(first=FIRST_SEASON, last=LAST_SEASON, save=True):
    frames = []
    for name, (lat, lon) in SURFACE_SITES.items():
        print(f"downloading daily surface weather for {name}, falls {first}-{last}")
        j = fetch_json(ARCHIVE_URL, {
            "latitude": lat, "longitude": lon,
            "start_date": f"{first}-09-01", "end_date": f"{last + 1}-01-15",
            "daily": ",".join(DAILY_VARS), "timezone": "America/Toronto",
            "wind_speed_unit": "ms", "models": "era5",
        })
        d = pd.DataFrame(j["daily"]).rename(columns={"time": "date"})
        d.insert(0, "site", name)
        d.insert(1, "latitude", lat)
        d.insert(2, "longitude", lon)
        frames.append(d)
    df = pd.concat(frames, ignore_index=True)
    df["date"] = pd.to_datetime(df["date"])
    # keep Sept 1 - Jan 15 of each season (season = year the fall starts)
    m, dd = df.date.dt.month, df.date.dt.day
    df = df[(m >= 9) | ((m == 1) & (dd <= 15))].copy()
    df.insert(4, "season", df.date.dt.year.where(m >= 9, df.date.dt.year - 1))
    if save:
        df.to_csv(SURFACE_CSV, index=False)
    return df


def ensure_surface():
    """Load data/weather_surface.csv, downloading any missing earlier falls once and adding them."""
    if not os.path.exists(SURFACE_CSV):
        return download_surface()
    surface = pd.read_csv(SURFACE_CSV, parse_dates=["date"])
    have = int(surface.season.min())
    if have > FIRST_SEASON:
        early = download_surface(FIRST_SEASON, have - 1, save=False)
        surface = pd.concat([early, surface], ignore_index=True).sort_values(["site", "date"])
        surface.to_csv(SURFACE_CSV, index=False)
    return surface


# ---------------- Part B: winds aloft ----------------

def ensure_sun(first=FIRST_SEASON):
    """Sunrise and sunset (UTC) at each radar for Oct 1 - Jan 1 of every fall from `first`, downloaded
    once from the Open-Meteo archive and added to data/sun_times.csv (which began in 2016)."""
    sun = pd.read_csv(SUN_CSV) if os.path.exists(SUN_CSV) else pd.DataFrame(columns=["station", "date"])
    have = pd.to_datetime(sun.date).min() if len(sun) else pd.Timestamp("2100-01-01")
    if have > pd.Timestamp(f"{first}-10-01"):
        end = min(have - pd.Timedelta(days=1), pd.Timestamp(f"{LAST_SEASON + 1}-01-01"))
        frames = []
        for st, (lat, lon) in RADARS.items():
            print(f"downloading sunrise and sunset for {st}, {first} to {end:%Y-%m-%d}")
            j = fetch_json(ARCHIVE_URL, {"latitude": lat, "longitude": lon, "start_date": f"{first}-10-01",
                                         "end_date": f"{end:%Y-%m-%d}", "daily": "sunrise,sunset",
                                         "timezone": "GMT"})
            d = pd.DataFrame(j["daily"]).rename(columns={"time": "date"})
            d.insert(0, "station", st)
            frames.append(d)
            time.sleep(2)
        early = pd.concat(frames, ignore_index=True)
        dt = pd.to_datetime(early.date)
        early = early[dt.dt.month.isin([10, 11, 12]) | ((dt.dt.month == 1) & (dt.dt.day == 1))]
        sun = pd.concat([early, sun], ignore_index=True).sort_values(["station", "date"])
        sun.to_csv(SUN_CSV, index=False)
    return sun

def wind_vector(speed, direction_from):
    """Meteorological wind (speed, direction it blows FROM) -> (u, v) it blows TOWARD."""
    r = np.deg2rad(direction_from)
    return -speed * np.sin(r), -speed * np.cos(r)


def download_winds_hourly():
    hourly_vars = [f"wind_{q}_{lev}" for lev in LEVELS for q in ("speed", "direction")]
    hourly, sun = [], []
    for st, (lat, lon) in RADARS.items():
        for year in range(WIND_FIRST_YEAR, WIND_LAST_YEAR + 1):
            print(f"downloading {st} hourly winds aloft for fall {year}")
            j = fetch_json(HIST_FORECAST_URL, {
                "latitude": lat, "longitude": lon,
                "start_date": f"{year}-10-01", "end_date": f"{year + 1}-01-01",  # Jan 1 closes Dec 31's night
                "hourly": ",".join(hourly_vars), "daily": "sunrise,sunset",
                "timezone": "GMT", "wind_speed_unit": "ms", "models": WIND_MODEL,
            })
            h = pd.DataFrame(j["hourly"])
            h.insert(0, "station", st)
            hourly.append(h)
            s = pd.DataFrame(j["daily"]).rename(columns={"time": "date"})
            s.insert(0, "station", st)
            sun.append(s)
            time.sleep(2)  # stay well under the API's rate limit
    hourly, sun = pd.concat(hourly, ignore_index=True), pd.concat(sun, ignore_index=True)
    hourly.to_csv(WINDS_HOURLY_CSV, index=False)
    sun.to_csv(SUN_CSV, index=False)
    return hourly, sun


def aggregate_winds(hourly, sun):
    """Vector-average the hourly winds over each night and each day (times in UTC).
    Night of date D = sunset D to sunrise D+1; day D = sunrise D to sunset D."""
    h = hourly.copy()
    h["time"] = pd.to_datetime(h["time"])
    for lev in LEVELS:
        sp = pd.to_numeric(h[f"wind_speed_{lev}"])
        dr = pd.to_numeric(h[f"wind_direction_{lev}"])
        h[f"u_{lev}"], h[f"v_{lev}"] = wind_vector(sp, dr)
    sun = sun.copy()
    for c in ("date", "sunrise", "sunset"):
        sun[c] = pd.to_datetime(sun[c])

    rows = []
    for st, hs in h.groupby("station"):
        hs = hs.set_index("time").sort_index()
        ss = sun[sun.station == st].sort_values("date").reset_index(drop=True)
        for i, r in ss.iterrows():
            if r.date.month not in (10, 11, 12):
                continue
            windows = {"day": (r.sunrise, r.sunset)}
            if i + 1 < len(ss) and ss.date[i + 1] - r.date == pd.Timedelta(days=1):
                windows["night"] = (r.sunset, ss.sunrise[i + 1])
            for period, (t0, t1) in windows.items():
                seg = hs.loc[t0:t1]
                row = {"station": st, "date": r.date, "period": period,
                       "start_utc": t0, "end_utc": t1, "hours": len(seg)}
                for lev in LEVELS:
                    u, v = seg[f"u_{lev}"].mean(), seg[f"v_{lev}"].mean()
                    row[f"wind_u_{lev}"], row[f"wind_v_{lev}"] = u, v
                    row[f"wind_speed_{lev}"] = np.hypot(u, v)
                    row[f"wind_from_{lev}"] = (np.degrees(np.arctan2(-u, -v)) % 360
                                               if pd.notna(u) else np.nan)
                rows.append(row)
    return pd.DataFrame(rows)


# ---------------- Part C: airspeed, pushes, regional events ----------------

def add_airspeed(radar, winds):
    df = radar.merge(winds, on=["station", "date"], how="inner")   # radar nights that have winds
    for lev, tag in (("850hPa", "_850"), ("925hPa", "_925")):
        au, av = df.u - df[f"wind_u_{lev}"], df.v - df[f"wind_v_{lev}"]
        df[f"airspeed{tag}"] = np.hypot(au, av)
        df[f"air_heading{tag}"] = np.degrees(np.arctan2(au, av)) % 360
    df["drifting"] = (df.airspeed_850 < DRIFT_MAX) & (df.airspeed_925 < DRIFT_MAX)
    df["airspeed_group"] = np.select(
        [df.airspeed_850.isna() | df.airspeed_925.isna(), df.drifting, df.airspeed_850 > SONGBIRD_MAX],
        [GROUPS[3], GROUPS[0], GROUPS[2]], default=GROUPS[1])
    wind_to = (df.wind_from_925hPa + 180) % 360
    df["heading_vs_wind_925"] = ((df.direction - wind_to + 180) % 360 - 180).abs()
    df["snow_flag"] = (df.date.dt.month.isin(SNOW_MONTHS) & (df.fraction_rain > SNOW_RAIN)
                       & ((df.airspeed_925 < SNOW_AIRSPEED)
                          | ((df.heading_vs_wind_925 <= SNOW_DIR_GAP) & (df.airspeed_925 < SNOW_DIR_AIRSPEED))))
    df["drift_dropped"] = (df.level == "push") & df.drifting     # candidate push removed
    df["snow_dropped"] = (df.level == "push") & ~df.drifting & df.snow_flag & SNOW_FILTER
    df["push"] = (df.level == "push") & ~df.drifting & ~df.snow_dropped
    df.loc[df.drift_dropped, "level"] = "drifting"
    df.loc[df.snow_dropped, "level"] = "snow"
    return df.sort_values(["station", "date"])


if __name__ == "__main__":
    os.makedirs(DATA_DIR, exist_ok=True)
    os.makedirs(OUT_DIR, exist_ok=True)

    # Part A
    surface = ensure_surface()
    print(f"Surface weather: {len(surface)} rows, "
          f"{surface.date.min():%Y-%m-%d} to {surface.date.max():%Y-%m-%d}")

    # Part B
    if WIND_SOURCE == "narr":
        import narr_winds
        sun = ensure_sun()
        raw = narr_winds.load()
        hourly = narr_winds.hourly(raw[raw.point != "Sudbury"])
        print(f"Winds aloft from NARR: {hourly.time.min()} to {hourly.time.max()}")
    elif os.path.exists(WINDS_HOURLY_CSV) and os.path.exists(SUN_CSV):
        print(f"{WINDS_HOURLY_CSV} already exists; not downloading again.")
        hourly, sun = pd.read_csv(WINDS_HOURLY_CSV), pd.read_csv(SUN_CSV)
    else:
        hourly, sun = download_winds_hourly()
    winds = aggregate_winds(hourly, sun)
    winds.to_csv(WINDS_CSV, index=False)
    print(f"Winds aloft: {len(winds)} station-periods, "
          f"{winds.wind_speed_850hPa.isna().sum()} missing at 850 hPa")

    # Part C
    for period in PERIODS:
        if not os.path.exists(radar_csv(period)):
            raise SystemExit(f"{radar_csv(period)} not found; run radar_step1.py first.")
        radar = pd.read_csv(radar_csv(period), parse_dates=["date"])
        w = winds[winds.period == period].drop(columns="period")
        air = add_airspeed(radar, w)
        air.to_csv(os.path.join(OUT_DIR, f"airspeed_{period}.csv"), index=False)
        pushes = air[air.push].sort_values(["season", "date", "station"])
        pushes.to_csv(os.path.join(OUT_DIR, f"push_{period}.csv"), index=False)
        events = regional_events(air)
        events.to_csv(os.path.join(OUT_DIR, f"regional_events_{period}.csv"), index=False)
        if period == "night":
            kapx_lags(pushes).to_csv(os.path.join(OUT_DIR, "kapx_lags.csv"), index=False)

        print(f"\n===== {period.upper()} =====")
        air["month"] = pd.Categorical(air.date.dt.strftime("%b"), ["Oct", "Nov", "Dec"])
        t = pd.crosstab([air.station, air.month], air.airspeed_group).reindex(columns=GROUPS, fill_value=0)
        print(f"{period.capitalize()}s per airspeed group, {air.season.min()}-{air.season.max()}, Oct 1 - Dec 31:")
        print(t.loc[:, (t.sum() > 0)].to_string())
        print(f"\nCandidate pushes {int((air.level.isin(['push', 'drifting', 'snow'])).sum())}, "
              f"dropped as drifting {int(air.drift_dropped.sum())}, dropped as possible drifting snow "
              f"{int(air.snow_dropped.sum())}, final pushes {len(pushes)}")
        print(f"\n{period.capitalize()} regional push events per season (by start month):")
        print(events_table(events, sorted(air.season.unique())).to_string())

    print(f"\nSaved weather_winds.csv to {DATA_DIR}; airspeed_*, push_*, regional_events_* "
          f"and kapx_lags.csv to {OUT_DIR}.")
