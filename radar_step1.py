# radar_step1.py - Step 1: nightly bird movement from Great Lakes radars
#
# Finds candidate pushes from the radar data alone and writes output/radar_night.csv.
# Each night is measured against the normal for its own season (that season plus the
# one before and after), so step changes in radar sensitivity between years don't skew it.
# weather_step2.py then drops pushes whose airspeed shows the echoes drifting with the
# wind, and builds the regional push events. Its helper functions live here.
import glob, os
import numpy as np
import pandas as pd

STATIONS = ["KBUF", "KDTX", "KCLE", "KTYX", "KAPX"]  # Buffalo, Detroit, Cleveland, Fort Drum, Gaylord
DATA_DIR, OUT_DIR = "data", "output"
PERIODS = ["night"]                   # daytime dropped for now; add "day" to bring it back
SEASON_SPAN = 1                       # normals use seasons s-1 .. s+1
WINDOW_START = (10, 1)                # radar window: Oct 1 to Dec 31
PUSH_RATIO, STEADY_RATIO = 5.0, 0.75  # tunable: multiples of the normal level for that date
HEADING_MIN, HEADING_MAX = 90, 270    # degrees counted as heading south
BIG_QUANTILE = 0.90                   # "big" = top 10% of the station's reflectivity_hours
RAIN_MAX = 0.8                        # possible precipitation: fraction_rain above this
REGIONAL_MIN, REGIONAL_WINDOW = 3, 1  # regional push: 3+ stations pushing within 1 day of a date
LEAD_STATION, MAX_LAG = "KAPX", 3     # follow-on pushes at other stations within 0-3 days
USABLE_MIN = 0.70                     # a station-season needs 70%+ usable nights (Oct 1 - Dec 31)
SEASON_NIGHTS = 92
USABLE_CSV = os.path.join(OUT_DIR, "station_season_usable.csv")

COLS = ["station", "date", "period", "reflectivity_hours", "reflectivity_hours_unfiltered",
        "fraction_missing", "fraction_rain", "u", "v", "direction", "speed"]
EVENT_COLS = ["season", "start", "end", "days", "month", "n_stations", "stations",
              "push_count", "mean_speed", "mean_direction"]


def radar_csv(period):
    return os.path.join(OUT_DIR, f"radar_{period}.csv")


def read_daily_files():
    files = sorted(glob.glob(os.path.join(DATA_DIR, "*-daily.csv")))
    if not files:
        raise SystemExit("No *-daily.csv files found in the data folder.")
    frames = []
    for f in files:
        d = pd.read_csv(f, usecols=COLS)
        frames.append(d[d.station.isin(STATIONS) & d.period.isin(PERIODS)])
        print("read", os.path.basename(f))
    df = pd.concat(frames, ignore_index=True)
    df["date"] = pd.to_datetime(df["date"])
    m, dd = df.date.dt.month, df.date.dt.day
    df = df[((m == WINDOW_START[0]) & (dd >= WINDOW_START[1])) | (m > WINDOW_START[0])]  # Oct 1 - Dec 31
    df = df[df.fraction_missing.fillna(1) < 0.5].copy()          # drop periods with poor coverage
    df["season"] = df.date.dt.year.where(df.date.dt.month >= 9, df.date.dt.year - 1)
    # leave out station-seasons with under USABLE_MIN usable nights
    share = (df[df.period == "night"].groupby(["season", "station"]).date.nunique() / SEASON_NIGHTS)
    share = share.unstack().reindex(columns=STATIONS).fillna(0)
    os.makedirs(OUT_DIR, exist_ok=True)
    share.round(3).to_csv(USABLE_CSV)
    keep = share.stack()
    keep = set(keep[keep >= USABLE_MIN].index)
    df = df[[(s, st) in keep for s, st in zip(df.season, df.station)]].copy()
    df["day_of_season"] = (df.date - pd.to_datetime(df.season.astype(str) + "-09-01")).dt.days
    return df


def usable_seasons(min_stations=REGIONAL_MIN):
    """Seasons with at least min_stations station-seasons kept (needed for regional events)."""
    share = pd.read_csv(USABLE_CSV, index_col=0)
    n = (share >= USABLE_MIN).sum(axis=1)
    return [int(s) for s in n.index[n >= min_stations]]


def classify(df):
    """Candidate pushes for one period (night or day) from radar data alone."""
    df = df.copy()
    # Possible precipitation: rain fraction above RAIN_MAX. Unfiltered/filtered is information only.
    df["possible_precip"] = df.fraction_rain.fillna(0) > RAIN_MAX
    df["unfiltered_ratio"] = df.reflectivity_hours_unfiltered / df.reflectivity_hours
    clean = df[~df.possible_precip]

    # Reference values for each season from unflagged nights in seasons s-1 .. s+1:
    #   baseline       normal level for each station and date (median, smoothed over a week)
    #   station_median the station's median level, big_threshold its top-10% cutoff
    parts = []
    for season in sorted(df.season.unique()):
        win = clean[clean.season.between(season - SEASON_SPAN, season + SEASON_SPAN)]
        base = (win.groupby(["station", "day_of_season"])["reflectivity_hours"].median()
                   .groupby(level=0, group_keys=False)
                   .apply(lambda s: s.rolling(7, center=True, min_periods=1).median())
                   .rename("baseline").reset_index())
        ref = win.groupby("station")["reflectivity_hours"].agg(
            station_median="median", big_threshold=lambda s: s.quantile(BIG_QUANTILE)).reset_index()
        parts.append(base.merge(ref, on="station").assign(season=season))
    df = df.merge(pd.concat(parts), on=["season", "station", "day_of_season"], how="left")
    df["ratio"] = df.reflectivity_hours / df.baseline
    df["heading_south"] = df.direction.between(HEADING_MIN, HEADING_MAX)
    df["big"] = df.reflectivity_hours >= df.big_threshold

    meets_push = (df.heading_south
                  & (df.reflectivity_hours >= df.station_median)
                  & ((df.ratio >= PUSH_RATIO) | df.big))
    df["precip_dropped"] = meets_push & df.possible_precip    # would have been a push
    df["level"] = "light"
    df.loc[df.ratio >= STEADY_RATIO, "level"] = "steady"
    df.loc[meets_push & ~df.possible_precip, "level"] = "push"
    df["flag"] = np.where(df.possible_precip, "possible precipitation", "")
    return df.sort_values(["station", "date"])


def circ_mean(deg):
    r = np.deg2rad(pd.Series(deg).dropna())
    return np.rad2deg(np.arctan2(np.sin(r).mean(), np.cos(r).mean())) % 360 if len(r) else np.nan


def regional_events(df, min_stations=REGIONAL_MIN):
    """Regional push events from one period's rows, using its boolean 'push' column.
    A regional date has min_stations+ stations pushing within REGIONAL_WINDOW days of it;
    back-to-back regional dates merge into one event."""
    pushes = df[df.push]
    win = pd.Timedelta(days=REGIONAL_WINDOW)
    events = []
    for season, season_dates in df.groupby("season").date:
        sp = pushes[pushes.season == season]
        regional = [d for d in sorted(season_dates.unique())
                    if sp[(sp.date >= d - win) & (sp.date <= d + win)].station.nunique() >= min_stations]
        runs = []
        for d in regional:
            if runs and d - runs[-1][-1] == pd.Timedelta(days=1):
                runs[-1].append(d)
            else:
                runs.append([d])
        for run in runs:
            start, end = pd.Timestamp(run[0]), pd.Timestamp(run[-1])
            hits = sp[(sp.date >= start - win) & (sp.date <= end + win)]
            events.append({"season": season, "start": start.date(), "end": end.date(),
                           "days": len(run), "month": start.strftime("%b"),
                           "n_stations": hits.station.nunique(),
                           "stations": ",".join(sorted(hits.station.unique())),
                           "push_count": len(hits), "mean_speed": hits.speed.mean(),
                           "mean_direction": circ_mean(hits.direction)})
    return pd.DataFrame(events, columns=EVENT_COLS)


def events_table(events, seasons):
    """Count of regional events per season, split by start month."""
    if len(events):
        tab = events.pivot_table(index="season", columns="month", values="start",
                                 aggfunc="count", fill_value=0)
    else:
        tab = pd.DataFrame()
    tab = tab.reindex(index=list(seasons), columns=["Oct", "Nov", "Dec"], fill_value=0)
    tab["total"] = tab.sum(axis=1)
    return tab


def kapx_lags(pushes):
    """For each LEAD_STATION push, the first push at each other station 0 to MAX_LAG days later."""
    push_dates = {st: set(g.date) for st, g in pushes.groupby("station")}
    rows = []
    for d in sorted(push_dates.get(LEAD_STATION, ())):
        row = {"kapx_date": d.date(), "season": d.year}
        for st in [s for s in STATIONS if s != LEAD_STATION]:
            lag = next((k for k in range(MAX_LAG + 1)
                        if d + pd.Timedelta(days=k) in push_dates.get(st, ())), None)
            row[f"{st}_push"] = lag is not None
            row[f"{st}_lag_days"] = lag
        rows.append(row)
    return pd.DataFrame(rows)


if __name__ == "__main__":
    os.makedirs(OUT_DIR, exist_ok=True)
    raw = read_daily_files()
    for period in PERIODS:
        df = classify(raw[raw.period == period])
        df.to_csv(radar_csv(period), index=False)
        cand = df[df.level == "push"]
        print(f"\nCandidate {period} pushes per season and station "
              f"(before the airspeed check in weather_step2.py):")
        print(cand.pivot_table(index="season", columns="station", values="date",
                               aggfunc="count", fill_value=0))

        if period == "night":
            import matplotlib.pyplot as plt   # only for this chart, so the daily forecast doesn't need matplotlib
            latest = df.season.max()
            fig, ax = plt.subplots(figsize=(12, 5))
            for st, g in df[df.season == latest].groupby("station"):
                ax.plot(g.date, g.ratio, label=st)
            ax.axhline(PUSH_RATIO, color="red", ls="--", label="push threshold")
            ax.set_yscale("log"); ax.set_ylabel("movement vs normal for date"); ax.legend()
            ax.set_title(f"Fall {latest} nightly bird movement, Great Lakes radars")
            fig.tight_layout(); fig.savefig(os.path.join(OUT_DIR, f"season_{latest}.png"), dpi=120)
    print(f"\nSaved radar_night.csv and the chart to the {OUT_DIR} folder. "
          f"Run weather_step2.py next.")
