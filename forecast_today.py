# forecast_today.py - the live forecast: chance that a regional push event starts on each day
#
# Builds daily weather for Sudbury, Moosonee and Geraldton from Sept 1 of this season to the
# end of the Open-Meteo forecast (ERA5 where available, then Open-Meteo's recent analysis and
# best-match forecast), computes the model inputs with weather_features.py for every day D
# from Oct 1 of this season to the last day whose D+2 is covered (days before today use observed
# weather), and runs the models in output/final_models.json, written only by all_years_step11.py
# (trained on 1996-2025 with NARR winds): the "combined" model for October days and the "nov_dec"
# model for November-December days. The live winds aloft come from Open-Meteo's forecast API.
#   Level: Likely (probability at or above the Likely cut-off), Watch (at least X times the normal
#   chance for that date, a 15-day centred average, and at least the Watch minimum), otherwise Low.
#   The cut-offs are separate for October ("combined") and November-December ("nov_dec") and are
#   chosen by step12_scoring.py; a Likely cut-off of null means that model never reaches Likely.
#   Simcoe County: the chance for day D is the regional chance for D+1 (the radars sit south of
#   Simcoe and see birds after they pass), so its last day is one earlier.
#   Days outside Oct 1 - Dec 31 are out of season.
#   Movement: expected regional movement as a multiple of normal for the date,
#   Light (< 0.75x), Steady (0.75-2x) or Heavy (> 2x); Simcoe uses the same one-day shift.
#   It barely beats always guessing Steady, so the app shows Flying conditions instead, from the
#   night's 925 hPa tailwind toward SSE and rain or snow on the night. The page's Simcoe "flying"
#   uses the night BEFORE the hunt day over the shaded area (see area_night); Sudbury's is kept for movement:
#   Poor (headwind >= 3 m/s or >= 2 mm), Good (tailwind >= 3 m/s and under 0.2 mm), else Fair.
#   Waterfowl hint: chance of a fast night at least 2x normal (shown as a hint only).
# Writes ONE file, output/forecast.csv (all scored days this season, with issue date and weather
# coverage in every row). build_app.py runs this and builds the page from that file; the desktop
# shortcut runs build_app.py.
import os, json
import numpy as np
import pandas as pd
from weather_features import compute_features, live_daily, live_night, night_features, FORECAST_URL, TZ
from weather_step2 import fetch_json, SURFACE_SITES
from models_file import read_models

OUT_DIR = "output"
FORECAST_CSV = os.path.join(OUT_DIR, "forecast.csv")
SETUP_JSON = os.path.join(OUT_DIR, "setup_model.json")
BIRDS_JSON = os.path.join(OUT_DIR, "birds_around.json")


GOOD_TAILWIND, POOR_HEADWIND = 3.0, 3.0   # m/s at 925 hPa
# Cold front flag (shown on the page; not part of any model): Sudbury mean temperature drops 5 C or
# more from D to D+2 and the dominant wind on D+1 is from the NW (270-360). Simcoe day D gets the
# flag of regional day D+1, so for Simcoe it is the drop from D+1 to D+3 with NW wind on D+2.
FRONT_FLAG_DROP = 5.0
DRY_MM, POOR_PRECIP_MM = 0.2, 2.0          # under 0.2 mm counts as no rain or snow


def flying_conditions(tailwind, precip):
    if pd.isna(tailwind) or pd.isna(precip):
        return ""
    if tailwind <= -POOR_HEADWIND or precip >= POOR_PRECIP_MM:
        return "Poor"
    if tailwind >= GOOD_TAILWIND and precip < DRY_MM:
        return "Good"
    return "Fair"


# Hunt-day flying conditions (page only; not a model input). For Simcoe hunt day S they use the night
# BEFORE it (18:00 on S-1 to 06:00 on S), from the 925 hPa wind (about 750 m up) and rain or snow,
# averaged over points spread across the shaded forecast area. The hunt morning is Barrie, 06:00-10:00.
AREA_POINTS = [(44.39, -79.69), (44.60, -79.42), (44.15, -79.87), (44.40, -80.30),
               (44.57, -80.94), (44.08, -80.20), (44.35, -78.85)]
BARRIE = (44.39, -79.69)


def _hourly(lat, lon, fields):
    j = fetch_json(FORECAST_URL, {"latitude": lat, "longitude": lon, "hourly": fields, "past_days": 92,
                                  "forecast_days": 16, "timezone": TZ, "wind_speed_unit": "ms"})
    h = pd.DataFrame(j["hourly"]); h["time"] = pd.to_datetime(h.time)
    return h.set_index("time")


# "Front arrival" note (page only, never scored): launch rule from the Dec 16, 2026 timing test. In 1996-2025 it was no
# better than luck at picking radar push events, so it is shown only to be checked against hunt logs.
LAUNCH_COOL, LAUNCH_TAIL_MS = 2.0, 3.0      # C cooler at 18:00 than a day earlier; m/s of N/NW wind at 925 hPa, 18:00-21:00


def launch_evenings():
    """Evenings E when birds could leave the Sudbury area behind a front: in the 24 h before 18:00 the 6-hour mean ground
    wind swings to N/NW (292.5-22.5 deg), it is LAUNCH_COOL or more colder than a day earlier, and the wind at 925 hPa from
    18:00 to 21:00 is from N/NW at LAUNCH_TAIL_MS or more. They could reach Simcoe on the morning of E + 1."""
    h = _hourly(*SURFACE_SITES["Sudbury"], "temperature_2m,wind_speed_10m,wind_direction_10m,wind_speed_925hPa,wind_direction_925hPa").asfreq("h")
    uv = lambda ws, wd: (-ws * np.sin(np.deg2rad(wd)), -ws * np.cos(np.deg2rad(wd)))
    north = lambda u, v: (lambda d: (d >= 292.5) | (d <= 22.5))((np.rad2deg(np.arctan2(-u, -v)) + 360) % 360)
    u, v = uv(h.wind_speed_10m, h.wind_direction_10m)
    bu, bv = u.rolling(6).mean().shift(1), v.rolling(6).mean().shift(1)        # the 6 hours before
    au, av = u.rolling(6).mean().shift(-5), v.rolling(6).mean().shift(-5)      # this hour and the next 5
    swing = (north(au, av) & ~north(bu, bv) & au.notna() & bu.notna()).astype(float)
    dusk = h.index[h.index.hour == 18]
    front = swing.rolling(24).max().reindex(dusk).values == 1
    cool = h.temperature_2m.reindex(dusk).values - h.temperature_2m.reindex(dusk - pd.Timedelta(days=1)).values <= -LAUNCH_COOL
    e = h[(h.index.hour >= 18) & (h.index.hour <= 21)]
    u9, v9 = uv(e.wind_speed_925hPa, e.wind_direction_925hPa)
    g = pd.DataFrame({"u": u9, "v": v9}).groupby(e.index.normalize()).mean()
    tail = (north(g.u, g.v) & (np.hypot(g.u, g.v) >= LAUNCH_TAIL_MS)).reindex(dusk.normalize()).fillna(False).values.astype(bool)
    return pd.Series(front & cool & tail, index=dusk.normalize())


def area_hourly():
    """Hourly 925 hPa wind (vector mean) and rain or snow (mean) over the shaded area."""
    us, vs, pr = [], [], []
    for lat, lon in AREA_POINTS:
        h = _hourly(lat, lon, "wind_speed_925hPa,wind_direction_925hPa,precipitation")
        r = np.deg2rad(h.wind_direction_925hPa)                  # direction the wind comes FROM
        us.append(-h.wind_speed_925hPa * np.sin(r)); vs.append(-h.wind_speed_925hPa * np.cos(r))
        pr.append(h.precipitation)
    u, v = pd.concat(us, axis=1).mean(axis=1, skipna=False), pd.concat(vs, axis=1).mean(axis=1, skipna=False)
    hr = pd.DataFrame({"time": u.index, "wind_speed_925hPa": np.hypot(u, v).values,
                       "wind_direction_925hPa": ((np.rad2deg(np.arctan2(-u, -v)) + 360) % 360).values,
                       "precipitation": pd.concat(pr, axis=1).mean(axis=1, skipna=False).values})
    return hr


# "Held by S wind, released" note (page only, never scored): a headwind evening (16:00-24:00, RELEASE_MS or more against SSE),
# then an evening with a tailwind of RELEASE_MS or more and under POOR_PRECIP_MM of rain or snow. In the Dec 16, 2026 test on
# 1996-2025 radar such evenings had about 1.3x the movement of similar tailwind evenings (90% range 1.1-1.5, all birds), but
# scoring it did not pick out push events better than chance.
RELEASE_MS = 3.0


def wind_release(hr):
    """Simcoe hunt days S after a release: evening S-2 a headwind, evening S-1 a tailwind. Indexed by S.
    Also the evening of S itself (evening_*), shown on the page as an unscored look ahead to S + 1."""
    h = hr.copy(); t = pd.to_datetime(h.time)
    to = np.deg2rad((h.wind_direction_925hPa + 180) % 360)
    h = pd.DataFrame({"ue": (h.wind_speed_925hPa * np.sin(to)).values, "vn": (h.wind_speed_925hPa * np.cos(to)).values,
                      "pr": h.precipitation.values}, index=pd.DatetimeIndex(t))
    h["day"] = (h.index - pd.Timedelta(hours=1)).normalize()              # midnight belongs to the evening before
    hour = (h.index - pd.Timedelta(hours=1)).hour                          # 15 = the 16:00 stamp, 23 = midnight
    h.loc[hour == 15, "pr"] = 0.0                                          # rain at 16:00 fell before the window
    w = h[hour >= 15]
    g = w.groupby("day"); e = g[["ue", "vn"]].mean(); e["pr"] = g.pr.sum(min_count=9)
    e.loc[g.ue.count() < 9, ["ue", "vn"]] = np.nan
    ax = np.deg2rad(157.5); tail = e.ue * np.sin(ax) + e.vn * np.cos(ax)
    e["from"] = (np.rad2deg(np.arctan2(-e.ue, -e.vn)) + 360) % 360; e["kmh"] = np.hypot(e.ue, e.vn) * 3.6
    p = e.shift(1, freq="D").reindex(e.index); ptail = tail.shift(1, freq="D").reindex(e.index)
    out = pd.DataFrame({"s_release": (ptail <= -RELEASE_MS) & (tail >= RELEASE_MS) & (e.pr < POOR_PRECIP_MM),
                        "s_release_held_from": p["from"], "s_release_held_kmh": p.kmh,
                        "s_release_eve_from": e["from"], "s_release_eve_kmh": e.kmh})
    out.index = pd.DatetimeIndex(out.index + pd.Timedelta(days=1), name="date")
    own = pd.DataFrame({"evening_from": e["from"], "evening_kmh": e.kmh, "evening_tailwind": tail})
    return out.join(own, how="outer")


def area_night(hr=None):
    """Night (18:00 -> 06:00) over the shaded area, indexed by the night's start date."""
    return night_features(area_hourly() if hr is None else hr)


def area_day(hr=None):
    """Daytime (06:00 -> 18:00) over the shaded area, indexed by that date: the same aggregation as a
    night, with the clock moved 12 hours so 06:00-18:00 falls in the 18:00-06:00 window."""
    hr = (area_hourly() if hr is None else hr).copy()
    hr["time"] = pd.to_datetime(hr.time) + pd.Timedelta(hours=12)
    return night_features(hr)


def area_fullday(hr):
    """Rain or snow over the shaded area from 06:00 on each date to 06:00 the next day (mm), indexed by date."""
    h = hr.copy(); t = pd.to_datetime(h.time)
    day = (t - pd.Timedelta(hours=6, minutes=1)).dt.normalize()          # stamps 07:00 .. 06:00 next day
    s = pd.Series(np.asarray(h.precipitation, dtype=float), index=t.values).groupby(day.values).sum(min_count=20)
    s.index = pd.DatetimeIndex(s.index, name="date")
    return s


MORNING_END_H = 10        # hunt-day window runs from sunrise at Barrie to 10:00


def rain_from_midnight(times, precip, end_h):
    """Rain or snow from 00:00 to end_h on each date (mm), indexed by date; blank unless every hour is there.
    An hourly amount stamped t fell in the hour before t, so these are the stamps 01:00 .. end_h."""
    t = pd.DatetimeIndex(pd.to_datetime(times)); k = (t.hour >= 1) & (t.hour <= end_h)
    s = pd.Series(np.asarray(precip, dtype=float)[k], index=t[k].normalize()).groupby(level=0).sum(min_count=end_h)
    s.index.name = "date"
    return s


def barrie_sunrise():
    """Sunrise at Barrie for every date in the forecast range (local time), indexed by date."""
    j = fetch_json(FORECAST_URL, {"latitude": BARRIE[0], "longitude": BARRIE[1], "daily": "sunrise",
                                  "past_days": 92, "forecast_days": 16, "timezone": TZ})
    s = pd.to_datetime(pd.Series(j["daily"]["sunrise"], index=pd.to_datetime(j["daily"]["time"])))
    return s


def _morning_weights(times, sunrise):
    """Weights for hourly rows in the window sunrise -> 10:00 on each date.
    Precipitation at stamp t covers (t-1h, t]: weight = share of that hour inside the window.
    Instantaneous values (wind, temperature) at stamp t count when sunrise <= t <= 10:00."""
    t = pd.to_datetime(pd.Series(times))
    day = t.dt.normalize()
    sr = day.map(sunrise)
    end = day + pd.Timedelta(hours=MORNING_END_H)
    start_h = t - pd.Timedelta(hours=1)
    ov = (np.minimum(t, end) - np.maximum(start_h, sr)).dt.total_seconds().clip(lower=0) / 3600
    inst = ((t >= sr) & (t <= end)).astype(float)
    return day, ov.fillna(0).values, inst.fillna(0).values


def area_morning(hr, sunrise):
    """Hunt-day flying window: sunrise -> 10:00 over the shaded area, same outputs as night_features."""
    h = hr.copy(); h["time"] = pd.to_datetime(h.time)
    day, wp, wi = _morning_weights(h.time.values, sunrise)
    to = np.deg2rad((h.wind_direction_925hPa + 180) % 360)
    h = h.assign(day=day.values, wp=wp, wi=wi,
                 tw=h.wind_speed_925hPa * np.cos(np.deg2rad((h.wind_direction_925hPa + 180) % 360 - 157.5)),
                 ue=h.wind_speed_925hPa * np.sin(to), vn=h.wind_speed_925hPa * np.cos(to))
    h = h[(h.wp > 0) | (h.wi > 0)]
    g = h.groupby("day")
    wsum = g.apply(lambda x: (x.wi * x.tw.notna()).sum())
    mean = lambda c: g.apply(lambda x: np.nansum(x[c] * x.wi) / max((x.wi * x[c].notna()).sum(), 1e-9))
    out = pd.DataFrame({"tailwind_925": mean("tw"),
                        "precip_night": g.apply(lambda x: np.nansum(x.precipitation * x.wp)
                                                if (x.wp * x.precipitation.notna()).sum() >= 0.99 * x.wp.sum() else np.nan)})
    ue, vn = mean("ue"), mean("vn")
    out["wind_to_925"] = (np.rad2deg(np.arctan2(ue, vn)) + 360) % 360
    out["wind_speed_925"] = np.hypot(ue, vn)
    out.loc[wsum < 2, ["tailwind_925", "wind_to_925", "wind_speed_925"]] = np.nan
    out.index = pd.DatetimeIndex(out.index, name="date")
    return out


FLY_ORDER = {"Poor": 0, "Fair": 1, "Good": 2}


def barrie_morning():
    """Barrie 06:00-10:00: mean temperature, vector-mean 10 m wind (from, km/h), indexed by date."""
    h = _hourly(*BARRIE, "temperature_2m,wind_speed_10m,wind_direction_10m,precipitation")
    try:
        sr = barrie_sunrise()
        day, wp, _ = _morning_weights(h.index.values, sr)
        rain = pd.Series(np.asarray(h.precipitation.values, dtype=float) * wp, index=h.index).groupby(day.values).sum(min_count=1)
        rain.index = pd.DatetimeIndex(rain.index)
        rise = sr.dt.strftime("%H:%M")
    except Exception as e:
        print(f"  Sunrise unavailable, rain counted 06:00-10:00: {e}")
        rain = rise = None
    score_rain = rain_from_midnight(h.index, h.precipitation, MORNING_END_H)      # the hunt score's rain penalty
    h = h[(h.index.hour >= 6) & (h.index.hour <= 10)].dropna()
    r = np.deg2rad(h.wind_direction_10m)
    h = h.assign(u=-h.wind_speed_10m * np.sin(r), v=-h.wind_speed_10m * np.cos(r))
    g = h.groupby(h.index.normalize())
    out = pd.DataFrame({"hunt_temp": g.temperature_2m.mean(),
                        "hunt_wind_from": (np.rad2deg(np.arctan2(-g.u.mean(), -g.v.mean())) + 360) % 360,
                        "hunt_wind_kmh": np.hypot(g.u.mean(), g.v.mean()) * 3.6,
                        "hunt_precip": g.precipitation.sum()})
    out = out[g.size() >= 4]
    out["score_precip"] = score_rain.reindex(out.index).values
    if rain is not None:                     # sunrise -> 10:00: the held-up rule's dry-morning check
        out["hunt_precip"] = rain.reindex(out.index).values
        out["sunrise"] = rise.reindex(out.index).values
    return out


# ---------------- hunt score (page only; a rule of thumb, not a model, not yet tested against hunts) ----------------
# 0-6  push chance, scaled within the period's cut-offs: Low 0-2 (chance / Watch line), Watch 3-5 (between the
#      Watch line and the Likely cut-off; 3-6 up to 3x the Watch line when the period has no Likely), Likely 6
# 0-2  flying: night before + hunt day, each Good 1, Fair 0.5, Poor 0
# +1   cold front flag on
# +1   hunt-morning ground wind (6-10 am) from W, NW or N at 10-30 km/h, only when Front strength is above 3
# -1   2 mm or more of rain or snow at Barrie from midnight to 10 am on the hunt day (the night-before flying rating
#      also counts rain only from midnight; rain the evening before never costs points)
# -1   strong hunt-morning ground wind from a bad direction: S, SE or E at 30 km/h or more (light or calm wind never costs points)
# Total rounded and clipped to 0-10.
FLY_POINTS = {"Good": 2.0, "Fair": 1.0, "Poor": 0.0}   # per window (night before, hunt day)
FLY_POOR_PENALTY = 1.0                                   # subtracted for each Poor window
GALE_KMH, GALE_CAP = 50, 3                               # hunt-day wind 750 m up over 50 km/h caps the score at 3/10 ...
HUNT_CEILING_OVER_FRONT = 2                               # hunt score can be at most Front strength + 2
GALE_CAP_FROM = ("S", "SE", "SW", "E", "W")               # ... only when it blows from these (head- or crosswind); N/NW/NE gales are tailwinds
GALE_TAIL_OK = ("W",)                                     # ... and these are let off when they give birds a GOOD_TAILWIND or more toward SSE
# Held-up birds (local Simcoe weather). Settings come from output/held_up_rule.json, tuned by held_up_tune.py
# from 1996-2025 radar; these defaults are used only if that file is missing.
HELD_RULE_JSON = os.path.join(OUT_DIR, "held_up_rule.json")
HELD_DEFAULT = {"share": 0.5, "fade": [1.0, 0.7, 0.4, 0.0], "max_days": 4, "front_min": 6,
                "rain_full_day_mm": 5.0, "dry_morning_mm": 2.0, "snow_boost": 1.0}


def held_rule():
    try:
        r = json.load(open(HELD_RULE_JSON)); return {**HELD_DEFAULT, **r}
    except Exception:
        return dict(HELD_DEFAULT)


def _day_label(ts):
    return pd.Timestamp(ts).strftime("%a %b %#d" if os.name == "nt" else "%a %b %-d")


def held_up_pass(dates, front, full_pr, gale, gale_txt, fly_night, fly_day, morning_pr, rule=None, place="Simcoe", night_pr=None):
    """Blocked day: Front strength >= front_min but bad weather at Simcoe (full-day rain or snow >= rain_full_day_mm,
    06:00 -> 06:00; a head/crosswind gale in the hunt morning; or a Poor night-before window). Its backlog
    (share x 0.6 x front, faded by days waited) lands on the first clear day (Fair/Good hunt-morning flying, a dry
    hunt morning, no gale) within max_days. fly_night and night_pr here cover the whole night, 18:00 -> 06:00. A run of blocked days is one backlog: only the largest lands, once."""
    R = rule or held_rule()
    n = len(dates)
    held, why = [False] * n, [""] * n
    carry, cfrom = [0.0] * n, [None] * n
    pending = []
    nx = lambda j, k: pd.Timestamp(dates[j]) + pd.Timedelta(days=k)
    for j in range(n):
        dry = pd.isna(morning_pr[j]) or morning_pr[j] < R["dry_morning_mm"]
        clear = fly_day[j] in ("Fair", "Good") and dry and not gale[j]
        pending = [i for i in pending if j - i <= R["max_days"]]
        if clear and pending:
            best, bi = 0.0, None
            for i in pending:
                f = R["fade"][j - i - 1] if j - i - 1 < len(R["fade"]) else 0.0
                c = R["share"] * R["snow_boost"] * 0.6 * float(front[i]) * f
                if c > best: best, bi = c, i
            if bi is not None and best > 0:
                carry[j], cfrom[j] = best, _day_label(dates[bi])
            pending = []
        fs = front[j]
        if pd.notna(fs) and fs >= R["front_min"]:
            parts = []
            if pd.notna(full_pr[j]) and full_pr[j] >= R["rain_full_day_mm"]: parts.append(f"rain {full_pr[j]:.0f} mm, {_day_label(dates[j])} 6 am–{_day_label(nx(j, 1))} 6 am")
            if gale[j]: parts.append(gale_txt[j] or "gale")
            if fly_night[j] == "Poor":
                wet = night_pr is not None and pd.notna(night_pr[j]) and night_pr[j] >= POOR_PRECIP_MM
                parts.append("Poor night before" + (f" (rain {night_pr[j]:.0f} mm, {_day_label(nx(j, -1))} 6 pm–{_day_label(dates[j])} 6 am)" if wet else ""))
            if parts:
                held[j], why[j] = True, f"{place}: " + ", ".join(parts)
                pending.append(j)
    return held, why, carry, cfrom
SCORE_WIND_KMH = (10, 30)
SCORE_WET_MM = 2.0
SCORE_BAD_FROM, SCORE_BAD_KMH = ("S", "SE", "E"), 30     # local wind costs a point only when it is this strong, from these
SCORE_LOW_FRONT = 3                                       # at this Front strength or lower, local wind can't add points


def push_points(p, normal, level, lv):
    if pd.isna(p) or not isinstance(level, str) or not level:
        return np.nan
    wmin, X, lk = lv.get("watch_min"), lv.get("watch_multiple"), lv.get("likely")
    wt = max(wmin or 0, (X or 0) * (normal if pd.notna(normal) else 0)) or (wmin or 0.1)
    if level == "Likely":
        return 6.0
    if level == "Watch":
        top, hi = (lk, 5.0) if lk else (3 * wt, 6.0)
        return float(min(hi, 3 + (hi - 3) * max(0.0, p - wt) / max(top - wt, 1e-9)))
    return float(min(2.0, 2 * p / wt))


# SETTINGS: late-season mode starts on this (month, day). From then on the page headlines Setup strength instead of
# the radar push chance, and the hunt score uses setup strength for its push part. Change it here only.
LATE_SEASON_START = (12, 8)
_MON = ["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"]
LATE_SEASON_LABEL = f"{_MON[LATE_SEASON_START[0] - 1]} {LATE_SEASON_START[1]}"


LATE_SCORE_NOTE = "Late season: based on weather setup, not the calendar."


def is_late_season(date):
    return date is not None and (date.month, date.day) >= LATE_SEASON_START and date.month >= LATE_SEASON_START[0]


def compass8(deg):
    return ["N", "NE", "E", "SE", "S", "SW", "W", "NW"][int(round((deg % 360) / 45)) % 8]


def is_gale(day_wind_kmh, day_wind_to):
    """Head- or crosswind gale on the hunt day (750 m up, sunrise-10 am): over GALE_KMH from S, SE, SW, E or W.
    A W gale doesn't count when its tailwind toward SSE is GOOD_TAILWIND (3 m/s, 11 km/h) or more."""
    if pd.isna(day_wind_kmh) or day_wind_kmh <= GALE_KMH or pd.isna(day_wind_to):
        return False
    cp = compass8(day_wind_to + 180)
    if cp in GALE_TAIL_OK and day_wind_kmh / 3.6 * np.cos(np.deg2rad(day_wind_to - 157.5)) >= GOOD_TAILWIND:
        return False
    return cp in GALE_CAP_FROM


def hunt_score(p, normal, level, lv, fly_night, fly_day, front, wind_from, wind_kmh, precip, date=None, setup=np.nan,
               day_wind_kmh=np.nan, day_wind_to=np.nan, carry=0.0, carry_from=None):
    """Returns (score 0-10 or NaN, one-line reason)."""
    late = pd.notna(setup) and is_late_season(date)
    if late:
        pp = 0.6 * float(setup)
        first = f"front strength {setup:.0f}/10 → {pp:.1f}/6"
    else:
        pp = push_points(p, normal, level, lv)
        first = f"push {level} {pp:.1f}/6"
    if pd.isna(pp):
        return np.nan, ""
    fn, fd = FLY_POINTS.get(fly_night or "", 0.0), FLY_POINTS.get(fly_day or "", 0.0)
    npoor = int(fly_night == "Poor") + int(fly_day == "Poor")
    fly = fn + fd - FLY_POOR_PENALTY * npoor
    total, why = pp + fly, [first, f"flying {fly_night or '–'} + {fly_day or '–'} {fly:+.0f}/4" + (f" ({npoor} Poor −{npoor})" if npoor else "")]
    if carry and carry > 0:
        total += carry; why.append(f"+{carry:.1f} held-up birds from {carry_from}")
    if front:
        total += 1; why.append("cold front +1")
    if pd.notna(wind_kmh):
        cp = ["N", "NE", "E", "SE", "S", "SW", "W", "NW"][int(round((wind_from % 360) / 45)) % 8] if pd.notna(wind_from) else ""
        if cp in ("W", "NW", "N") and SCORE_WIND_KMH[0] <= wind_kmh <= SCORE_WIND_KMH[1] and not (pd.notna(setup) and setup <= SCORE_LOW_FRONT):
            total += 1; why.append(f"morning wind from {cp} {wind_kmh:.0f} km/h +1")
        if cp in SCORE_BAD_FROM and wind_kmh >= SCORE_BAD_KMH:
            total -= 1; why.append(f"strong morning wind from {cp} {wind_kmh:.0f} km/h −1")
    if pd.notna(precip) and precip >= SCORE_WET_MM:
        total -= 1; why.append(f"{precip:.1f} mm rain or snow, {_day_label(date)} 12:01–10 am −1")
    score = float(int(np.clip(np.floor(total + 0.5), 0, 10)))
    if pd.notna(setup):
        ceil_ = min(10.0, float(setup) + HUNT_CEILING_OVER_FRONT)
        score = min(score, ceil_)
        why.append(f"Front {setup:.0f} limits the score to {ceil_:.0f}")
    if is_gale(day_wind_kmh, day_wind_to):
        score = min(score, float(GALE_CAP))
        why.append(f"Gale: birds unlikely to fly well ({day_wind_kmh:.0f} km/h from {compass8(day_wind_to + 180)} 750 m up on the hunt day, "
                   f"capped at {GALE_CAP}/10)")
    # Late season (from LATE_SEASON_START): weather only - setup strength, flying, cold front flag, hunt-morning wind; no calendar or push chance.
    return score, (LATE_SCORE_NOTE + " " if late else "") + " · ".join(why)


def day_weather():
    """Page only: daily high/low and day-mean 10 m wind (from, km/h) at Barrie (Simcoe), and Sudbury's
    high/low, from the forecast API (past 92 days and 16-day forecast), indexed by date."""
    b = _hourly(*BARRIE, "temperature_2m,wind_speed_10m,wind_direction_10m").dropna()
    r = np.deg2rad(b.wind_direction_10m)
    b = b.assign(u=-b.wind_speed_10m * np.sin(r), v=-b.wind_speed_10m * np.cos(r))
    g = b.groupby(b.index.normalize())
    out = pd.DataFrame({"simcoe_tmax": g.temperature_2m.max(), "simcoe_tmin": g.temperature_2m.min(),
                        "simcoe_wind_from": (np.rad2deg(np.arctan2(-g.u.mean(), -g.v.mean())) + 360) % 360,
                        "simcoe_wind_kmh": g.wind_speed_10m.mean() * 3.6})[g.size() >= 20]
    lat, lon = SURFACE_SITES["Sudbury"]
    s = _hourly(lat, lon, "temperature_2m").dropna()
    gs = s.groupby(s.index.normalize())
    out = out.join(pd.DataFrame({"sudbury_tmax": gs.temperature_2m.max(), "sudbury_tmin": gs.temperature_2m.min()})[gs.size() >= 20])
    return out


def level_settings(cfg):
    """Cut-offs per model: {"combined": {...}, "nov_dec": {...}} (older files had one shared set)."""
    lv = cfg["levels"]
    if "combined" in lv:
        return lv
    return {"combined": lv, "nov_dec": lv}


def level_for(p, mult, lv):
    if pd.isna(p):
        return ""
    if lv.get("likely") is not None and p >= lv["likely"]:
        return "Likely"
    if lv.get("watch_multiple") is not None and p >= lv.get("watch_min", 0.0) and mult >= lv["watch_multiple"]:
        return "Watch"
    return "Low"


def model_prob(m, x):
    if x[m["features"]].isna().any():
        return np.nan
    z = (x[m["features"]].values.astype(float) - np.array(m["mean"])) / np.array(m["std"])
    w = np.array(m["weights"])
    return 1 / (1 + np.exp(-(w[0] + z @ w[1:])))


def run_forecast(start=None):
    """Score every day from `start` (default today) to the last day whose D+2 the forecast covers.
    Returns (table, cfg, today, info, last_day). Days before today use observed weather."""
    cfg = read_models()
    shift = cfg.get("simcoe_shift_days", 1)
    levels = level_settings(cfg)
    clim = cfg["normal_event_chance_by_day_of_season"]
    normals = {st: pd.Series({int(k): v for k, v in d.items()}) for st, d in cfg["temp_normal_by_doy"].items()}

    today = pd.Timestamp.now(tz=TZ).normalize().tz_localize(None)
    start = today if start is None else max(pd.Timestamp(start), pd.Timestamp(f"{today.year if today.month >= 9 else today.year - 1}-09-01"))
    daily, info = live_daily(today)
    feats = {m["front_drop"]: compute_features(daily, normals, m["front_drop"]) for m in cfg["models"].values()}
    # Snow and Great Lakes ice inputs (step 18), only if a saved model uses them
    need = {c for m in cfg["models"].values() for c in m["features"]
            if c.startswith(("snow", "ice_"))}
    if need:
        from snow_ice import live_inputs
        idx = next(iter(feats.values())).index
        extra, _snow_info = live_inputs(today, idx)
        feats = {k: f.drop(columns=list(need), errors="ignore").join(extra[sorted(need)]) for k, f in feats.items()}
    mv = cfg.get("movement")
    if mv:
        night = live_night()
        mfeats = compute_features(daily, normals, mv["front_drop"]).join(night)
        lv = mv["levels"]
        mlevel = lambda x: ("" if pd.isna(x) else "Light" if x < lv["light_max"]
                            else "Heavy" if x > lv["heavy_min"] else "Steady")
    last_day = min(i["data_to"] for i in info.values())

    rows = []
    for d in pd.date_range(start, last_day - pd.Timedelta(days=2)):
        row = {"date": d.date(), "issued": today.date(), "days_ahead": (d - today).days}
        if d.month not in (10, 11, 12):
            rows.append({**row, "level": "out of season"})
            continue
        key = "combined" if d.month == 10 else "nov_dec"
        m = cfg["models"][key]
        x = feats[m["front_drop"]].loc[d]
        p = model_prob(m, x)
        normal = clim[(d - pd.Timestamp(f"{d.year}-10-01")).days]
        mult = p / normal if normal > 0 else np.nan
        mov = {}
        if mv and d in mfeats.index:
            xm = mfeats.loc[d, mv["features"]]
            if not xm.isna().any():
                z = (xm.values.astype(float) - np.array(mv["mean"])) / np.array(mv["std"])
                mult_m = float(np.exp(mv["intercept"] + z @ np.array(mv["weights"])))
                mov = {"movement_multiple": mult_m, "movement_level": mlevel(mult_m)}
            mov.update(tailwind_925=mfeats.loc[d, "tailwind_925"], precip_night=mfeats.loc[d, "precip_night"])
            mov["flying"] = flying_conditions(mov["tailwind_925"], mov["precip_night"])
            mov.update(wind_to_925=mfeats.loc[d, "wind_to_925"], wind_speed_925=mfeats.loc[d, "wind_speed_925"])
        fm = cfg.get("fast_night")
        if fm and mv and d in mfeats.index:
            xf = mfeats.loc[d, fm["features"]]
            if not xf.isna().any():
                z = (xf.values.astype(float) - np.array(fm["mean"])) / np.array(fm["std"])
                w = np.array(fm["weights"])
                pf = float(1 / (1 + np.exp(-(w[0] + z @ w[1:]))))
                nf = fm["normal_by_day_of_season"][(d - pd.Timestamp(f"{d.year}-10-01")).days]
                mov.update(fast_chance=pf, fast_normal=nf, fast_hint=bool(pf >= fm["hint_multiple"] * nf))
        mov["nw_wind_from"] = daily["Sudbury"].wdir.get(d + pd.Timedelta(days=1), np.nan)   # page wording: the wind behind nw_next_day
        tc, nw = x.get("temp_change", np.nan), x.get("nw_next_day", np.nan)
        mov["front_flag"] = bool(pd.notna(tc) and pd.notna(nw) and tc <= -FRONT_FLAG_DROP and nw == 1)
        rows.append({**row, "model": key, "inputs": m["variant"], "probability": p, "normal_chance": normal,
                     "multiple_of_normal": mult, "level": level_for(p, mult, levels[key]),
                     **x[m["features"]].to_dict(), **mov})
    out = pd.DataFrame(rows)
    if "probability" in out:
        # Simcoe County: regional chance for D+shift
        out["simcoe_probability"] = out.probability.shift(-shift)
        out["simcoe_multiple"] = out.multiple_of_normal.shift(-shift)
        out["simcoe_level"] = out.level.where(out.probability.notna()).shift(-shift)   # same as D+1's level
    if "movement_multiple" in out:
        out["simcoe_movement_multiple"] = out.movement_multiple.shift(-shift)
        out["simcoe_movement_level"] = [mlevel(v) for v in out.simcoe_movement_multiple]
    # Hunt-day flying: the night before the Simcoe hunt day, over the shaded area (not shifted like the push)
    dates = pd.to_datetime(out.date)
    try:
        hr = area_hourly()
        an = area_night(hr); an.index = an.index + pd.Timedelta(days=1)   # night S-1 -> hunt day S
        try:
            ad = area_morning(hr, barrie_sunrise())                        # sunrise -> 10:00 on hunt day S
        except Exception as e:
            print(f"  Sunrise window unavailable, using 06:00-18:00: {e}")
            ad = area_day(hr)
        out["simcoe_fullday_precip"] = area_fullday(hr).reindex(dates).values
        # the held-up rule keeps the whole night's rain (18:00 -> 06:00); the rating and score count it from midnight only
        ah = an.reindex(dates)
        out["simcoe_held_fly_night"] = [flying_conditions(t, p) for t, p in zip(ah.tailwind_925, ah.precip_night)]
        out["simcoe_held_night_precip"] = ah.precip_night.values
        an["precip_night"] = rain_from_midnight(hr.time, hr.precipitation, 6).reindex(an.index).values
        for tag, a in (("night", an), ("day", ad)):
            a = a.reindex(dates)
            out[f"simcoe_fly_{tag}"] = [flying_conditions(t, p) for t, p in zip(a.tailwind_925, a.precip_night)]
            out[f"simcoe_fly_{tag}_tailwind"] = a.tailwind_925.values
            out[f"simcoe_fly_{tag}_precip"] = a.precip_night.values
            out[f"simcoe_fly_{tag}_wind_to"] = a.wind_to_925.values
            out[f"simcoe_fly_{tag}_wind_speed"] = a.wind_speed_925.values
        # headline (badge, strip, Home, archive): the worse of the two; ties go to the night before
        worse = []
        for n, d in zip(out.simcoe_fly_night, out.simcoe_fly_day):
            cand = [x for x in (n, d) if x]
            worse.append(min(cand, key=lambda x: FLY_ORDER[x]) if cand else "")
        out["simcoe_flying"] = worse
        out["simcoe_fly_worse_of"] = ["day" if w and w != n and w == d else ("night" if w else "")
                                      for w, n, d in zip(worse, out.simcoe_fly_night, out.simcoe_fly_day)]
    except Exception as e:
        print(f"  Hunt-day flying conditions unavailable: {e}")
        out["simcoe_flying"] = ""
    try:
        rel = wind_release(hr).reindex(dates)
        for c in rel.columns:
            out[f"simcoe_{c}"] = (rel[c] == True).values if c == "s_release" else rel[c].values
    except Exception as e:
        print(f"  Held-by-wind note unavailable: {e}")
        out["simcoe_s_release"] = False
    try:
        bm = barrie_morning().reindex(dates)
        for c in bm.columns:
            out[f"simcoe_{c}"] = bm[c].values
    except Exception as e:
        print(f"  Barrie hunt-morning weather unavailable: {e}")
    try:
        dw = day_weather().reindex(dates)
        for c in dw.columns:
            out[f"day_{c}"] = dw[c].values
    except Exception as e:
        print(f"  Daily Simcoe/Sudbury weather unavailable: {e}")
    if "front_flag" in out:
        out["simcoe_front_flag"] = out.front_flag.shift(-shift).map(lambda v: bool(v) if pd.notna(v) else False)
    try:
        go = launch_evenings()
        out["simcoe_front_arrival"] = [bool(go.get(d - pd.Timedelta(days=1), False)) for d in pd.to_datetime(out.date)]
    except Exception as e:
        print(f"  Front arrival note unavailable: {e}")
        out["simcoe_front_arrival"] = False
    # Setup strength (page only; weather-only, ignores the calendar; output/setup_model.json from setup_strength.py)
    try:
        sm = json.load(open(SETUP_JSON))
        f3 = feats[sm["front_drop"]].reindex(pd.to_datetime(out.date))
        f3 = f3.assign(cold_front_flag=np.where(f3.temp_change.isna() | f3.nw_next_day.isna(), np.nan,
                       ((f3.temp_change <= -sm["flag_drop"]) & (f3.nw_next_day == 1)).astype(float)))
        X = f3[sm["features"]].values.astype(float)
        lin = sm["weights"][0] + ((X - np.array(sm["mean"])) / np.array(sm["std"])) @ np.array(sm["weights"][1:])
        cuts = np.array(sm["percentile_cuts"])
        st = np.round(10 * np.searchsorted(cuts, lin, side="right") / len(cuts))
        out["setup_strength"] = np.where(np.isnan(lin), np.nan, st)
        out["simcoe_setup_strength"] = out.setup_strength.shift(-shift)
    except FileNotFoundError:
        out["simcoe_setup_strength"] = np.nan
    # Birds-around factor and push outlook (page only; output/birds_around.json from birds_around.py).
    # Outlook = setup strength x factor. Held-out tests did not beat the current push chance, so it is shown, not used.
    try:
        ba = json.load(open(BIRDS_JSON))
        dts = pd.to_datetime(out.date)
        doy = np.array([(d - pd.Timestamp(f"{d.year if d.month >= 9 else d.year - 1}-10-01")).days for d in dts], dtype=float)
        I = np.full(len(dts), np.nan)
        try:
            from snow_ice import live_snow, live_ice
            ls = live_snow(today)
            sp = ls.pivot_table(index="date", columns="site", values="snow_depth_cm")
            ice, _, _ = live_ice(today)
            cur = {"snow_moosonee": sp["Moosonee"].reindex(dts).values, "snow_geraldton": sp["Geraldton"].reindex(dts).values,
                   "ice_gl": ice.reindex(dts).values}
            k = np.clip(doy, 0, 91).astype(int)
            z = np.column_stack([(cur[c] - np.array(ba["normals"][c]["mean"])[k]) / np.array(ba["normals"][c]["sd"])[k] for c in cur])
            with np.errstate(all="ignore"):
                I = np.nanmean(z, axis=1)
        except Exception as e:
            print(f"  Birds-around stretch unavailable (no snow/ice): {e}")
        shift_d = 7 * np.clip(-np.nan_to_num(I, nan=0.0), 0, ba["max_shift_days"] / 7)
        fac = np.maximum(ba["floor"], np.interp(doy - shift_d, ba["week_centre_day"], ba["factor_raw"]))
        out["birds_around"] = np.round(fac, 2)
        out["birds_shift_days"] = np.round(shift_d, 1)
        out["northern_index"] = np.round(I, 2)
        st = out.get("setup_strength", pd.Series(np.nan, index=out.index))
        out["push_outlook"] = np.round(st * fac)
        for c in ["birds_around", "birds_shift_days", "northern_index", "push_outlook"]:
            out[f"simcoe_{c}"] = out[c].shift(-shift)
    except FileNotFoundError:
        pass
    if "simcoe_probability" in out:
        lvs = level_settings(cfg)
        mk, nm = out.get("model", pd.Series(np.nan, index=out.index)).shift(-shift), out.normal_chance.shift(-shift)
        g = lambda c: out[c] if c in out else pd.Series(np.nan, index=out.index)
        rows = list(zip(out.simcoe_probability, nm, out.simcoe_level, mk, g("simcoe_fly_night"), g("simcoe_fly_day"),
                        g("simcoe_front_flag"), g("simcoe_hunt_wind_from"), g("simcoe_hunt_wind_kmh"), g("simcoe_hunt_precip"),
                        out.date, out.simcoe_setup_strength, g("simcoe_fly_day_wind_speed"), g("simcoe_fly_day_wind_to"), g("simcoe_score_precip")))
        n = len(rows)
        gale = [is_gale(r[12] * 3.6 if pd.notna(r[12]) else np.nan, r[13]) for r in rows]
        # Held-up birds from local Simcoe weather (rule and settings: held_up_pass / output/held_up_rule.json)
        gtxt = [f"gale from {compass8(r[13] + 180)} {r[12] * 3.6:.0f} km/h" if gale[i] else "" for i, r in enumerate(rows)]
        held, held_why, carry, carry_from = held_up_pass(
            [r[10] for r in rows], [r[11] for r in rows], list(g("simcoe_fullday_precip")), gale, gtxt,
            list(g("simcoe_held_fly_night")), [r[5] for r in rows], [r[9] for r in rows], night_pr=list(g("simcoe_held_night_precip")))
        sc = [hunt_score(p, n_, l, lvs.get(k, {}) if isinstance(k, str) else {}, fn, fd, bool(fr) if pd.notna(fr) else False, wf, wk, spr,
                         pd.Timestamp(dt), su, dw * 3.6 if pd.notna(dw) else np.nan, dto, carry[i], carry_from[i])
              for i, (p, n_, l, k, fn, fd, fr, wf, wk, _, dt, su, dw, dto, spr) in enumerate(rows)]
        # raw inputs for the page's per-spot hunt score (it recomputes the same rule in the browser)
        out["simcoe_hs_pp"] = [0.6 * float(su) if pd.notna(su) and is_late_season(pd.Timestamp(dt))
                               else push_points(p, n_, l, lvs.get(k, {}) if isinstance(k, str) else {})
                               for (p, n_, l, k, fn, fd, fr, wf, wk, pr, dt, su, dw, dto, _) in rows]
        out["simcoe_hs_late"] = [bool(pd.notna(su) and is_late_season(pd.Timestamp(dt))) for (*_a, dt, su, dw, dto, _) in rows]
        out["simcoe_held_up"] = held
        out["simcoe_held_why"] = held_why
        out["simcoe_held_carry"] = np.round(carry, 1)
        out["simcoe_held_from"] = carry_from
        out["simcoe_hunt_score"] = [a for a, _ in sc]
        out["simcoe_hunt_score_why"] = [b for _, b in sc]
    if "fast_chance" in out:
        out["simcoe_fast_chance"] = out.fast_chance.shift(-shift)
        out["simcoe_fast_hint"] = out.fast_hint.shift(-shift).map(lambda v: bool(v) if pd.notna(v) else False)
    return out, cfg, today, info, last_day


def season_start(today):
    return pd.Timestamp(f"{today.year if today.month >= 9 else today.year - 1}-10-01")


def write_forecast():
    """Run the forecast for the whole season so far plus the outlook and write output/forecast.csv."""
    today = pd.Timestamp.now(tz=TZ).normalize().tz_localize(None)
    out, cfg, today, info, last_day = run_forecast(start=season_start(today))
    out["weather_to"] = f"{last_day:%Y-%m-%d}"
    out["era5_to"] = f"{info['Sudbury']['era5_to']:%Y-%m-%d}"
    os.makedirs(OUT_DIR, exist_ok=True)
    out.to_csv(FORECAST_CSV, index=False, float_format="%.4f")
    return out, cfg, today, info, last_day


if __name__ == "__main__":
    out, cfg, today, info, last_day = write_forecast()
    shift = cfg.get("simcoe_shift_days", 1)
    lvs = level_settings(cfg)
    out = out[pd.to_datetime(out.date) >= today]

    print(f"Regional push forecast issued {today:%Y-%m-%d}; weather to {last_day:%Y-%m-%d} "
          f"(ERA5 to {info['Sudbury']['era5_to']:%Y-%m-%d}, then Open-Meteo), so days to "
          f"{last_day - pd.Timedelta(days=2):%Y-%m-%d} can be scored.")
    for key, m in cfg["models"].items():
        print(f"  {key} model: {m['variant']}")
    if out.empty or "probability" not in out:
        print(out.to_string(index=False) if len(out) else "No days could be scored.")
    else:
        show = out.copy()
        fmt = lambda f: (lambda v: "" if pd.isna(v) else f(v))
        show["probability"] = show.probability.map(fmt(lambda v: f"{v:.0%}"))
        show["normal"] = show.normal_chance.map(fmt(lambda v: f"{v:.1%}"))
        show["x normal"] = show.multiple_of_normal.map(fmt(lambda v: f"{v:.1f}x"))
        show["pressure D-3..D-1"] = show.pressure_change.map(fmt(lambda v: f"{v:+.1f} hPa"))
        show["temp D..D+2"] = show.temp_change.map(fmt(lambda v: f"{v:+.1f} C"))
        show["NW wind D+1"] = show.nw_next_day.map(fmt(lambda v: "yes" if v else "no"))
        show["Simcoe"] = show.simcoe_probability.map(fmt(lambda v: f"{v:.0%}"))
        show["Simcoe level"] = show.simcoe_level
        cols = ["date", "days_ahead", "model", "probability", "normal", "x normal", "level", "Simcoe",
                "Simcoe level"]
        if "simcoe_movement_multiple" in show:
            show["Simcoe movement"] = [("" if pd.isna(v) else f"{lv} {v:.2f}x")
                                       for lv, v in zip(show.simcoe_movement_level, show.simcoe_movement_multiple)]
            show["tailwind"] = show.tailwind_925.map(fmt(lambda v: f"{v:+.1f} m/s"))
            show["rain night"] = show.precip_night.map(fmt(lambda v: f"{v:.1f} mm"))
            cols += ["Simcoe movement", "tailwind", "rain night"]
        if "simcoe_flying" in show:
            show["Simcoe flying"] = show.simcoe_flying
            cols += ["Simcoe flying"]
        if "simcoe_fast_hint" in show:
            show["waterfowl hint"] = show.simcoe_fast_hint.map(lambda v: "yes" if v else "")
            cols += ["waterfowl hint"]
        cols += ["pressure D-3..D-1", "temp D..D+2", "NW wind D+1"]
        print(show[cols].to_string(index=False))
        for k, lv in lvs.items():
            lk = "never" if lv.get("likely") is None else f">= {lv['likely']:.0%}"
            print(f"Levels ({k}): Likely {lk}; Watch >= {lv['watch_multiple']:g}x normal and >= {lv['watch_min']:.0%}.")
        print(f"Simcoe = regional chance {shift} day later.")
    print(f"\nSaved {FORECAST_CSV} (whole season to date plus the outlook; the page is built from it).")
