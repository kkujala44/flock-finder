"""Does the published forecast need a refresh? Prints go=true or go=false for the workflow.

Looks at when site/index.html was built, not at what time this run was supposed to start, so a run that
GitHub starts hours late still goes ahead, and a run that finds the work already done stops.
"""
import re
import sys
from datetime import datetime, timedelta
from zoneinfo import ZoneInfo

SLOTS = (4, 11, 17)   # Toronto hours: a forecast built since the latest of these is fresh enough


def latest_slot(now):
    today = [now.replace(hour=h, minute=0, second=0, microsecond=0) for h in SLOTS]
    past = [t for t in today if t <= now]
    return past[-1] if past else today[-1] - timedelta(days=1)


def due(now, built):
    return built is None or built < latest_slot(now)


def built_time(path):
    try:
        m = re.search(r'"built_at": "(\d{4}-\d\d-\d\dT\d\d:\d\d)"', open(path, encoding="utf-8").read())
        return datetime.fromisoformat(m.group(1)) if m else None
    except OSError:
        return None


if __name__ == "__main__":
    now = datetime.now(ZoneInfo("America/Toronto")).replace(tzinfo=None)
    built = built_time("site/index.html")
    go = "--force" in sys.argv or due(now, built)
    print(f"Toronto now {now:%a %b %d %H:%M}; page built {built}; due since {latest_slot(now):%a %b %d %H:%M}", file=sys.stderr)
    print(f"go={'true' if go else 'false'}")
