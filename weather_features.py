# weather_features.py - model inputs built from daily weather, shared by training
# (ERA5 in data/weather_surface.csv) and live use (Open-Meteo archive + forecast).
#
# Daily weather per site: temp (mean, C), tmax (C), pres (mean sea-level, hPa),
# wdir (dominant wind direction, deg from). Inputs for day D:
#   pressure_change   Sudbury P(D-1) - P(D-3)
#   temp_change       Sudbury T(D+2) - T(D)
#   nw_next_day       Sudbury wind on D+1 from 270-360 deg (1/0)
#   temp_change_moosonee, temp_change_geraldton, nw_next_day_moosonee, nw_next_day_geraldton
#                     the same two measures at Moosonee and Geraldton
#   temp_change_mg, nw_next_day_mg  their average over Moosonee and Geraldton (NW: 0, 0.5 or 1)
#   sudbury_anom, moosonee_anom   mean temperature on D minus the normal for the date
#   sudbury_anom30    30-day mean of Sudbury's anomaly, through D
#   cold_moosonee, cold_geraldton   degrees below 0 C in daily mean temperature, summed from Sept 1 to D
#   frost_moosonee, frost_geraldton days with a maximum below 0 C, Sept 1 to D
#   day_of_season     days since Oct 1
#   days_since_front  days since the last strong cold front completed (on or before D-1), capped at 30;
#                     front = Sudbury mean temperature down >= front_drop C from E-2 to E, NW wind on E-1
import numpy as np
import pandas as pd
from weather_step2 import fetch_json, SURFACE_SITES

NW_MIN, NW_MAX = 270, 360
FRONT_CAP = 30
ANOM_WINDOW, ANOM_MIN_DAYS = 30, 20
SITES = ["Sudbury", "Moosonee", "Geraldton"]
TZ = "America/Toronto"
ARCHIVE_URL = "https://archive-api.open-meteo.com/v1/archive"
FORECAST_URL = "https://api.open-meteo.com/v1/forecast"
SURFACE_COLS = {"temperature_2m_mean": "temp", "temperature_2m_max": "tmax",
                "pressure_msl_mean": "pres", "wind_direction_10m_dominant": "wdir"}
MIN_HOURS = 20


# ---------------- helpers ----------------

def season_of(dates):
    dates = pd.DatetimeIndex(dates)
    return np.where(dates.month >= 9, dates.year, dates.year - 1)


def season_doy(dates):
    """Days since Sep 1 of the season."""
    dates = pd.DatetimeIndex(dates)
    return np.asarray((dates - pd.to_datetime([f"{y}-09-01" for y in season_of(dates)])).days)


def at(s, k):
    """Value k days after each date (k < 0 = before)."""
    return s.shift(-k, freq="D").reindex(s.index)


def front_dates(sud, drop):
    d = at(sud.temp, -2) - sud.temp
    nw = at(sud.wdir, -1)
    return sud.index[((d >= drop) & (nw >= NW_MIN) & (nw <= NW_MAX)).values]


def days_since_front(dates, fronts, cap=FRONT_CAP):
    fronts = np.sort(pd.DatetimeIndex(fronts).values)
    out = []
    for d in pd.DatetimeIndex(dates):
        i = np.searchsorted(fronts, np.datetime64(d), side="left") - 1
        out.append(min(cap, (d - pd.Timestamp(fronts[i])).days) if i >= 0 else cap)
    return np.array(out, dtype=float)


def compute_features(daily, normals, front_drop):
    """daily: {site: DataFrame(temp, tmax, pres, wdir) indexed by consecutive dates};
    normals: {site: Series of normal mean temperature indexed by days since Sep 1}."""
    sud, moo, ger = daily["Sudbury"], daily["Moosonee"], daily["Geraldton"]
    idx = sud.index
    f = pd.DataFrame(index=idx)
    f["pressure_change"] = at(sud.pres, -1) - at(sud.pres, -3)
    f["temp_change"] = at(sud.temp, 2) - sud.temp
    nw = at(sud.wdir, 1)
    f["nw_next_day"] = np.where(nw.isna(), np.nan, ((nw >= NW_MIN) & (nw <= NW_MAX)).astype(float))
    for site, df in (("Moosonee", moo), ("Geraldton", ger)):
        key = site.lower()
        f[f"temp_change_{key}"] = (at(df.temp, 2) - df.temp).reindex(idx)
        nw_s = at(df.wdir, 1).reindex(idx)
        f[f"nw_next_day_{key}"] = np.where(nw_s.isna(), np.nan,
                                           ((nw_s >= NW_MIN) & (nw_s <= NW_MAX)).astype(float))
    f["temp_change_mg"] = (f.temp_change_moosonee + f.temp_change_geraldton) / 2
    f["nw_next_day_mg"] = (f.nw_next_day_moosonee + f.nw_next_day_geraldton) / 2
    for site, df in (("Sudbury", sud), ("Moosonee", moo)):
        anom = df.temp - normals[site].reindex(season_doy(df.index)).values
        f[f"{site.lower()}_anom"] = anom.reindex(idx)
    f["sudbury_anom30"] = (f.sudbury_anom.groupby(season_of(idx))
                            .transform(lambda s: s.rolling(ANOM_WINDOW, min_periods=ANOM_MIN_DAYS).mean()))
    for site, df in (("Moosonee", moo), ("Geraldton", ger)):
        seas = season_of(df.index)
        f[f"cold_{site.lower()}"] = (-df.temp).clip(lower=0).groupby(seas).cumsum().reindex(idx)
        f[f"frost_{site.lower()}"] = (df.tmax < 0).astype(float).groupby(seas).cumsum().reindex(idx)
    f["day_of_season"] = (idx - pd.to_datetime([f"{y}-10-01" for y in idx.year])).days
    f["days_since_front"] = days_since_front(idx, front_dates(sud, front_drop))
    return f


# ---------------- data sources ----------------

def surface_daily(surface):
    """ERA5 surface table (weather_surface.csv) -> {site: daily DataFrame}."""
    return {site: g.set_index("date")[list(SURFACE_COLS)].rename(columns=SURFACE_COLS).sort_index()
            for site, g in surface.groupby("site") if site in SITES}


def archive_daily(site, start, end):
    lat, lon = SURFACE_SITES[site]
    j = fetch_json(ARCHIVE_URL, {
        "latitude": lat, "longitude": lon, "start_date": f"{start:%Y-%m-%d}", "end_date": f"{end:%Y-%m-%d}",
        "daily": ",".join(SURFACE_COLS), "timezone": TZ, "wind_speed_unit": "ms", "models": "era5",
    })
    d = pd.DataFrame(j["daily"]).rename(columns={"time": "date", **SURFACE_COLS})
    d["date"] = pd.to_datetime(d.date)
    return d.set_index("date").dropna(subset=["temp", "pres"])


def forecast_daily(site, past_days=92, forecast_days=16):
    """Open-Meteo forecast API (best-match model), hourly values averaged into days."""
    lat, lon = SURFACE_SITES[site]
    j = fetch_json(FORECAST_URL, {
        "latitude": lat, "longitude": lon,
        "hourly": "temperature_2m,pressure_msl,wind_speed_10m,wind_direction_10m",
        "past_days": past_days, "forecast_days": forecast_days, "timezone": TZ, "wind_speed_unit": "ms",
    })
    h = pd.DataFrame(j["hourly"])
    h["date"] = pd.to_datetime(h.time).dt.normalize()
    r = np.deg2rad(h.wind_direction_10m)
    h["wu"], h["wv"] = -h.wind_speed_10m * np.sin(r), -h.wind_speed_10m * np.cos(r)
    g = h.groupby("date")
    d = pd.DataFrame({"temp": g.temperature_2m.mean(), "tmax": g.temperature_2m.max(),
                      "pres": g.pressure_msl.mean(),
                      "wdir": np.degrees(np.arctan2(-g.wu.mean(), -g.wv.mean())) % 360})
    complete = g[["temperature_2m", "pressure_msl", "wind_direction_10m"]].count().min(axis=1) >= MIN_HOURS
    return d[complete]


def live_daily(today):
    """Sept 1 of the current season to the end of the forecast: ERA5 where available,
    the forecast API's recent and future days after that. Returns ({site: df}, info)."""
    season = today.year if today.month >= 9 else today.year - 1
    start = pd.Timestamp(f"{season}-09-01")
    out, info = {}, {}
    for site in SITES:
        era5 = archive_daily(site, start, today) if today > start else pd.DataFrame()
        past = min(92, max(1, (today - start).days + 1))
        fc = forecast_daily(site, past_days=past)
        last_era5 = era5.index.max() if len(era5) else start - pd.Timedelta(days=1)
        d = pd.concat([era5, fc[fc.index > last_era5]]).sort_index()
        d = d[d.index >= start]
        full = pd.date_range(start, d.index.max())
        out[site] = d.reindex(full)
        info[site] = {"era5_to": last_era5, "data_to": d.index.max(),
                      "missing_days": int(out[site].temp.isna().sum())}
    return out, info


# ---------------- night weather at Sudbury (movement model) ----------------
# Night of date D = 18:00 on D to 06:00 on D+1, local time.
#   tailwind_925  mean 925 hPa wind component blowing toward 157.5 deg (south-southeast), m/s;
#                 positive = tailwind for birds heading SSE, negative = headwind
#   precip_night  rain or snow (water equivalent) over the night, mm
# History (models): 925 hPa wind from NARR (narr_winds.py) and precipitation from ERA5, every fall
# 1995-2025, via night_history_narr(). night_history() is the older JMA version (2016-2025), kept for
# the archived step 9-10 scripts. Live: Open-Meteo forecast API.
import os as _os

TAILWIND_TOWARD = 157.5
NIGHT_START_H, NIGHT_END_H = 18, 6
NIGHT_MIN_HOURS = 10
NIGHT_HISTORY_CSV = _os.path.join("data", "sudbury_night_hourly.csv")
HIST_FORECAST_URL = "https://historical-forecast-api.open-meteo.com/v1/forecast"


def night_features(hourly):
    """hourly: time (local), wind_speed_925hPa, wind_direction_925hPa (from), precipitation."""
    h = hourly.copy()
    h["time"] = pd.to_datetime(h.time)
    hr = h.time.dt.hour
    h["night"] = np.where(hr >= NIGHT_START_H, h.time.dt.normalize(),
                          np.where(hr < NIGHT_END_H, h.time.dt.normalize() - pd.Timedelta(days=1), pd.NaT))
    h = h.dropna(subset=["night"])
    toward = np.deg2rad((h.wind_direction_925hPa + 180) % 360 - TAILWIND_TOWARD)
    h["tw"] = h.wind_speed_925hPa * np.cos(toward)
    to_rad = np.deg2rad((h.wind_direction_925hPa + 180) % 360)
    h["ue"], h["vn"] = h.wind_speed_925hPa * np.sin(to_rad), h.wind_speed_925hPa * np.cos(to_rad)
    g = h.groupby("night")
    out = pd.DataFrame({"tailwind_925": g.tw.mean(), "precip_night": g.precipitation.sum(min_count=1)})
    # night-mean wind vector: direction the wind blows TOWARD (deg) and its speed (m/s)
    ue, vn = g.ue.mean(), g.vn.mean()
    out["wind_to_925"] = (np.rad2deg(np.arctan2(ue, vn)) + 360) % 360
    out["wind_speed_925"] = np.hypot(ue, vn)
    out.loc[g.tw.count() < NIGHT_MIN_HOURS, ["tailwind_925", "wind_to_925", "wind_speed_925"]] = np.nan
    out.loc[g.precipitation.count() < NIGHT_MIN_HOURS, "precip_night"] = np.nan
    out.index = pd.DatetimeIndex(out.index, name="date")
    return out


def night_history(seasons):
    """OLD (archived steps 9-10): hourly 925 hPa wind (JMA) and ERA5 precipitation at Sudbury, Oct 1 - Jan 1 of each season 2016-2025,
    downloaded once to data/sudbury_night_hourly.csv."""
    if _os.path.exists(NIGHT_HISTORY_CSV):
        return pd.read_csv(NIGHT_HISTORY_CSV)
    lat, lon = SURFACE_SITES["Sudbury"]
    frames = []
    for y in seasons:
        print(f"downloading Sudbury night weather for fall {y}")
        span = {"latitude": lat, "longitude": lon, "start_date": f"{y}-10-01", "end_date": f"{y + 1}-01-01",
                "timezone": TZ}
        w = fetch_json(HIST_FORECAST_URL, {**span, "hourly": "wind_speed_925hPa,wind_direction_925hPa",
                                           "models": "jma_seamless", "wind_speed_unit": "ms"})
        p = fetch_json(ARCHIVE_URL, {**span, "hourly": "precipitation", "models": "era5"})
        d = pd.DataFrame(w["hourly"]).merge(pd.DataFrame(p["hourly"]), on="time")
        frames.append(d)
    hist = pd.concat(frames, ignore_index=True)
    hist.to_csv(NIGHT_HISTORY_CSV, index=False)
    return hist


PRECIP_HOURLY_CSV = _os.path.join("data", "sudbury_precip_hourly.csv")
NARR_NIGHT_CSV = _os.path.join("data", "sudbury_night_hourly_narr.csv")


def sudbury_precip(seasons):
    """Hourly ERA5 precipitation at Sudbury (local time), Oct 1 - Jan 1 of each season. Reuses the
    2016-2025 values in data/sudbury_night_hourly.csv and downloads the other falls once."""
    if _os.path.exists(PRECIP_HOURLY_CSV):
        have = pd.read_csv(PRECIP_HOURLY_CSV)
    else:
        old = pd.read_csv(NIGHT_HISTORY_CSV)[["time", "precipitation"]] if _os.path.exists(NIGHT_HISTORY_CSV) else None
        have = old if old is not None else pd.DataFrame(columns=["time", "precipitation"])
    got = set(pd.to_datetime(have.time).dt.year) if len(have) else set()
    lat, lon = SURFACE_SITES["Sudbury"]
    frames = [have]
    for y in seasons:
        if y in got and (y + 1) in got | {max(got, default=0) + 1}:
            continue
        print(f"downloading Sudbury hourly precipitation for fall {y}")
        j = fetch_json(ARCHIVE_URL, {"latitude": lat, "longitude": lon, "start_date": f"{y}-10-01",
                                     "end_date": f"{y + 1}-01-01", "timezone": TZ,
                                     "hourly": "precipitation", "models": "era5"})
        frames.append(pd.DataFrame(j["hourly"]))
    out = pd.concat(frames, ignore_index=True).drop_duplicates("time").sort_values("time")
    out.to_csv(PRECIP_HOURLY_CSV, index=False)
    return out


def night_history_narr(seasons):
    """Sudbury night weather from one source for every fall: 925 hPa wind from NARR (rotated to
    east/north, interpolated to hourly, converted to local time) and ERA5 precipitation.
    Cached in data/sudbury_night_hourly_narr.csv."""
    if _os.path.exists(NARR_NIGHT_CSV):
        return pd.read_csv(NARR_NIGHT_CSV)
    import narr_winds
    w = narr_winds.hourly(narr_winds.load())
    w = w[w.station == "Sudbury"]
    t = pd.to_datetime(w.time).dt.tz_localize("UTC").dt.tz_convert(TZ).dt.tz_localize(None)
    w = pd.DataFrame({"time": t.dt.strftime("%Y-%m-%dT%H:%M"), "wind_speed_925hPa": w.wind_speed_925hPa.values,
                      "wind_direction_925hPa": w.wind_direction_925hPa.values}).drop_duplicates("time")
    p = sudbury_precip(seasons)
    hist = w.merge(p, on="time", how="left")
    hist.to_csv(NARR_NIGHT_CSV, index=False)
    return hist


def live_night(past_days=92, forecast_days=16):
    """Night weather at Sudbury from the forecast API (recent days and forecast)."""
    lat, lon = SURFACE_SITES["Sudbury"]
    j = fetch_json(FORECAST_URL, {
        "latitude": lat, "longitude": lon,
        "hourly": "wind_speed_925hPa,wind_direction_925hPa,precipitation",
        "past_days": past_days, "forecast_days": forecast_days, "timezone": TZ, "wind_speed_unit": "ms"})
    return night_features(pd.DataFrame(j["hourly"]))
