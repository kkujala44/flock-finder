# models_file.py - the one gate for reading and writing output/final_models.json.
#
# Only all_years_step11.py, step12_*.py, step16_*.py and step18_*.py (run in that order) may write the file.
# The archived step 4-10 scripts call write_models() too, and are refused.
import json, os

MODELS_JSON = os.path.join("output", "final_models.json")
ALLOWED_WRITERS = ("all_years_step11",)
ALLOWED_PREFIXES = ("step12", "step16", "step18")


def read_models():
    if not os.path.exists(MODELS_JSON):
        raise SystemExit(f"{MODELS_JSON} not found; run all_years_step11.py first.")
    with open(MODELS_JSON) as f:
        return json.load(f)


def write_models(cfg, writer):
    """Write final_models.json. `writer` is the calling script's name without .py."""
    if writer not in ALLOWED_WRITERS and not writer.startswith(ALLOWED_PREFIXES):
        raise SystemExit(f"{writer} may not write {MODELS_JSON}: only all_years_step11.py "
                         f"(then step12, step16 and step18 scripts) write the models the app uses.")
    tmp = MODELS_JSON + ".tmp"
    with open(tmp, "w") as f:
        json.dump(cfg, f, indent=1, default=float)
    os.replace(tmp, MODELS_JSON)


def refuse_archived(name):
    """Called at the start of an archived script's main block."""
    raise SystemExit(f"{name}.py is archived (2016-2025, JMA winds). Its functions are still used by "
                     f"all_years_step11.py, but it no longer runs on its own or writes {MODELS_JSON}. "
                     f"Run all_years_step11.py instead.")
