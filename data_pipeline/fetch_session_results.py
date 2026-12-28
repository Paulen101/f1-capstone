"""Save grid, qualifying times and official results of one circuit from the public Jolpica F1 API.

    fetch_session_results.py --circuit monza --track Monza --years 2022 2023 2024 2025

The 2025 workbook has no grid positions, statuses or race times (all empty), and no workbook has qualifying
times. Output: notes/evidence/session_results/<Track>_<year>.json. Any Python 3.8+, no packages.
"""
import argparse
import json
from pathlib import Path
from urllib.request import urlopen

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "notes/evidence/session_results"
API = "https://api.jolpi.ca/ergast/f1/%d/circuits/%s/%s.json?limit=100"


def seconds(text):
    """'1:18.792' -> 78.792; None stays None."""
    if not text:
        return None
    minutes, rest = text.split(":") if ":" in text else ("0", text)
    return round(int(minutes) * 60 + float(rest), 3)


def tidy(results: list, qualifying: list) -> list:
    """One row per driver. `grid` 0 means a pit-lane start in the older records."""
    laps = {q["Driver"]["code"]: [seconds(q.get(k)) for k in ("Q1", "Q2", "Q3")] for q in qualifying}
    return [{"driver": r["Driver"]["code"], "name": "%s %s" % (r["Driver"]["givenName"], r["Driver"]["familyName"]),
             "number": int(r["number"]), "position": int(r["position"]), "grid": int(r["grid"]),
             "laps": int(r["laps"]), "status": r["status"],
             "time_s": round(int(r["Time"]["millis"]) / 1000, 3) if "millis" in r.get("Time", {}) else None,
             "qualifying_s": laps.get(r["Driver"]["code"], [None] * 3)} for r in results]


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--circuit", default="monza", help="Jolpica circuit id")
    parser.add_argument("--track", default="Monza", help="TUM track name, used in the output file name")
    parser.add_argument("--years", type=int, nargs="+", default=[2022, 2023, 2024, 2025])
    args = parser.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    for year in args.years:
        races = []
        for kind in ("results", "qualifying"):
            with urlopen(API % (year, args.circuit, kind), timeout=30) as reply:
                races.append(json.load(reply)["MRData"]["RaceTable"]["Races"][0])
        rows = tidy(races[0]["Results"], races[1]["QualifyingResults"])
        out = OUT / ("%s_%d.json" % (args.track, year))
        out.write_text(json.dumps({"source": API % (year, args.circuit, "results"), "race": races[0]["raceName"],
                                   "round": int(races[0]["round"]), "date": races[0]["date"], "drivers": rows},
                                  indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
        print("Wrote %s: %d drivers" % (out, len(rows)))


if __name__ == "__main__":
    main()
