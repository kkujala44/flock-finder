# export_site_data.py - run on the PC after training (steps 11, 12, 16, 18) or after remaking the maps.
#
# Writes the small files the daily online build reads, so the repo doesn't need data/ or the big training outputs:
#   output/push_top10.json     the 10 biggest push nights, from output/push_night.csv (730 KB, not in the repo)
#   output/north_normals.json  weekly snow and ice normals, from the step 18 log (output/step18_log.txt)
#   assets/                    copies of the map layers and bag limits from data/
# Changes no model, score or threshold. Commit the changed files afterwards.
import json, os, shutil
import pandas as pd
from build_app import OUT_DIR, ASSETS_DIR, GEO_FILES, push_top10_from, north_normals_from_log

ASSET_FILES = list(GEO_FILES.values()) + ["bag_limits_2026.json"]

if __name__ == "__main__":
    pn = pd.read_csv(os.path.join(OUT_DIR, "push_night.csv"), parse_dates=["date"], usecols=["station", "date", "season", "ratio", "push"])
    top = push_top10_from(pn)
    with open(os.path.join(OUT_DIR, "push_top10.json"), "w", encoding="utf-8", newline="\n") as f:
        json.dump(top, f, indent=1)
    print(f"Wrote output/push_top10.json ({len(top)} nights)")
    nn = north_normals_from_log()
    with open(os.path.join(OUT_DIR, "north_normals.json"), "w", encoding="utf-8", newline="\n") as f:
        json.dump(nn, f, indent=1)
    print(f"Wrote output/north_normals.json ({len(nn)} weeks)")
    os.makedirs(ASSETS_DIR, exist_ok=True)
    for name in ASSET_FILES:
        shutil.copyfile(os.path.join("data", name), os.path.join(ASSETS_DIR, name))
        print(f"Copied data/{name} to {ASSETS_DIR}/")
