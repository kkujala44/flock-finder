# snow_ice.py - snow depth and Great Lakes ice inputs for the Nov-Dec model (added in step 18).
#
# Used by step18_snow_ice.py (training) and forecast_today.py (live outlook), so both build the
# inputs the same way:
#   snow5_days_<site>  days since snow depth first reached >= 5 cm this season (0 before), Moosonee
#                      and Geraldton, from ERA5 snow_depth_mean (Open-Meteo archive, forecast for
#                      the days the archive doesn't cover yet)
#   snow_<site>, snow_chg_<site>  depth on D and the D-3 to D change (tested in step 18, not used)
#   ice_gl             NOAA GLERL Great Lakes total ice cover (%) on day D; 0 before the first chart
#                      of the winter, linear inside gaps, last value carried into the outlook
import json, time, urllib.request, urllib.parse
import numpy as np
import pandas as pd
from weather_step2 import SURFACE_SITES

ARCHIVE = "https://archive-api.open-meteo.com/v1/archive"
FORECAST = "https://api.open-meteo.com/v1/forecast"
GLERL_LIVE = "https://apps.glerl.noaa.gov/coastwatch/webdata/statistic/ice/dat/g{a}_{b}_ice.dat"
SNOW_SITES = ("Moosonee", "Geraldton")
TZ = "America/Toronto"


def get_json(url, params, tries=5):
    for k in range(tries):
        try:
            with urllib.request.urlopen(url + "?" + urllib.parse.urlencode(params), timeout=300) as r:
                return json.loads(r.read().decode())
        except Exception:
            if k == tries - 1:
                raise
            time.sleep(10 * (k + 1))


def snow_features(snow, index):
    f = pd.DataFrame(index=index)
    for site in SNOW_SITES:
        s = snow[snow.site == site].set_index("date").snow_depth_cm.sort_index()
        s = s[~s.index.duplicated()]
        key = site.lower()
        f[f"snow_{key}"] = s.reindex(index).values
        f[f"snow_chg_{key}"] = (s - s.shift(3, freq="D").reindex(s.index)).reindex(index).values
        days = pd.Series(np.nan, index=s.index)
        for y in sorted(set(s.index.year)):
            seas = s[(s.index >= f"{y}-09-01") & (s.index <= f"{y + 1}-01-15")]
            if not len(seas):
                continue
            hit = seas[seas >= 5]
            d = (seas.index - hit.index[0]).days + 1 if len(hit) else np.zeros(len(seas))
            days[seas.index] = np.clip(d, 0, None)
        f[f"snow5_days_{key}"] = days.reindex(index).values
    return f


def live_snow(today):
    rows = []
    for site in SNOW_SITES:
        la, lo = SURFACE_SITES[site]
        a = get_json(ARCHIVE, {"latitude": la, "longitude": lo, "start_date": f"{today.year if today.month >= 9 else today.year - 1}-09-01",
                               "end_date": (today - pd.Timedelta(days=1)).date().isoformat(), "daily": "snow_depth_mean", "timezone": TZ})
        f = get_json(FORECAST, {"latitude": la, "longitude": lo, "daily": "snow_depth_mean", "past_days": 1,
                                "forecast_days": 16, "timezone": TZ})
        A = pd.Series(np.array(a["daily"]["snow_depth_mean"], dtype=float) * 100, index=pd.to_datetime(a["daily"]["time"]))
        Fc = pd.Series(np.array(f["daily"]["snow_depth_mean"], dtype=float) * 100, index=pd.to_datetime(f["daily"]["time"]))
        s = A.dropna().combine_first(Fc)
        rows.append(pd.DataFrame({"site": site, "date": s.index, "snow_depth_cm": s.values,
                                  "source": ["archive" if d in A.dropna().index else "forecast" for d in s.index]}))
    return pd.concat(rows)


def live_ice(today):
    y = today.year if today.month >= 9 else today.year - 1
    with urllib.request.urlopen(GLERL_LIVE.format(a=y, b=y + 1), timeout=120) as r:
        t = r.read().decode().splitlines()
    vals = {}
    for ln in t:
        f = ln.split()
        if len(f) == 9 and f[0].isdigit():
            d = pd.Timestamp(f"{f[0]}-01-01") + pd.Timedelta(days=int(f[1]) - 1)
            vals[d] = float(f[8])
    s = pd.Series(vals).sort_index()
    idx = pd.date_range(f"{y}-10-01", today + pd.Timedelta(days=20))
    x = s.reindex(idx)
    first = x.first_valid_index()
    if first is None:
        x[:] = 0.0
    else:
        x[:first] = x[:first].fillna(0.0)
        x = x.interpolate(limit_area="inside").ffill()
    return x, (s.index.min() if len(s) else None), (s.index.max() if len(s) else None)


def live_inputs(today, index):
    """Snow and ice inputs for every date in `index` (this fall, observed to yesterday, then forecast).
    Returns (frame, info)."""
    ls = live_snow(today)
    f = snow_features(ls[["site", "date", "snow_depth_cm"]], index)
    ice, first, last = live_ice(today)
    f["ice_gl"] = ice.reindex(index).values
    info = {"snow_archive_to": ls[ls.source == "archive"].date.max(), "snow_to": ls.date.max(),
            "ice_first": first, "ice_last": last}
    return f, info
