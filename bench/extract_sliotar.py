"""Extract the high-speed workbook from Kiernan (2025), doi:10.5281/zenodo.17192316.

Original measurements by Ian Kiernan, CC BY 4.0 (https://creativecommons.org/licenses/by/4.0/).
Changes: selected fields, ISO date and numeric units, derived rebound speed, saved as CSV.
Download the file below, then run with Python 3.9+ using only the standard library.
https://zenodo.org/records/17192316/files/High%20Speed%20CoR%20Data.xlsx?download=1
python extract_sliotar.py "High Speed CoR Data.xlsx" sliotar.csv
"""

import argparse
from collections import Counter
import csv
from datetime import date, timedelta
from decimal import Decimal
import hashlib
from io import BytesIO
import math
from pathlib import Path
from xml.etree import ElementTree as ET
from zipfile import ZipFile

SOURCE_SHA256 = "21c594780dc035bb872742ea61ff9bf46e4c1fc86576c8bbf82381a2c739dd0b"
HEADERS = {
    "A": "Ball No.",
    "B": "Impact Speed (m/s)",
    "D": "COR",
    "P": "Date Tested",
    "Q": "Type",
    "R": "Speed",
}
FIELDS = (
    "source_row",
    "ball",
    "condition",
    "nominal_mps",
    "date",
    "impact_mps",
    "cor",
    "rebound_mps",
)


def require(condition, message):
    if not condition:
        raise ValueError(message)


def number(value):

    x = float(value)
    require(math.isfinite(x) and x > 0 and x == round(x, 3), "Unexpected numeric cell")
    return Decimal(format(x, ".3f"))


def extract(path):
    blob = Path(path).read_bytes()
    require(
        hashlib.sha256(blob).hexdigest() == SOURCE_SHA256,
        "Workbook differs from the Zenodo v1 high-speed file",
    )
    with ZipFile(BytesIO(blob)) as z:
        book = ET.fromstring(z.read("xl/workbook.xml"))
        require(
            book.find("{*}workbookPr").get("date1904", "0") in ("0", "false"),
            "Unexpected Excel epoch",
        )
        strings = [
            "".join(si.itertext())
            for si in ET.fromstring(z.read("xl/sharedStrings.xml"))
        ]
        sheet = ET.fromstring(z.read("xl/worksheets/sheet1.xml"))
    records = []
    for row in sheet.findall("./{*}sheetData/{*}row"):
        n = int(row.get("r"))
        values = {}
        for c in row.findall("{*}c"):
            key = c.get("r").rstrip("0123456789")
            if key in HEADERS:
                v = c.findtext("{*}v")
                values[key] = strings[int(v)] if c.get("t") == "s" else v
        if n == 1:
            require(values == HEADERS, "Unexpected column headings")
            continue
        require(values["R"].endswith(" m/s"), "Unexpected speed units")
        nominal = int(values["R"].split()[0])

        day = date(1899, 12, 30) + timedelta(days=int(values["P"]))
        speed, cor = number(values["B"]), number(values["D"])
        records.append(
            dict(
                zip(
                    FIELDS,
                    (
                        n,
                        values["A"],
                        values["Q"],
                        nominal,
                        day.isoformat(),
                        speed,
                        cor,
                        speed * cor,
                    ),
                )
            )
        )
    audit(records)
    return records


def audit(rows):
    require(
        [r["source_row"] for r in rows] == list(range(2, 266)), "Source row sequence"
    )
    require(
        len({tuple(r[k] for k in FIELDS[1:-1]) for r in rows}) == 264, "Duplicate data"
    )
    balls = [str(n) + "_1" for n in range(401, 410)]
    expected = {(b, "Full", v): 5 for b in balls for v in (5, 10, 15, 20, 25)}
    expected.update({(b, "Core", 15): 5 for b in balls})
    expected.update(
        {
            ("402_1", "Full", 25): 2,
            ("403_1", "Full", 25): 4,
            ("405_1", "Full", 15): 4,
            ("408_1", "Full", 15): 4,
        }
    )
    counts = Counter((r["ball"], r["condition"], r["nominal_mps"]) for r in rows)
    require(counts == expected, "Unexpected ball/condition/speed nesting")
    for b in balls:
        full = [r for r in rows if r["condition"] == "Full" and r["ball"] == b]
        last5 = max(r["date"] for r in full if r["nominal_mps"] == 5)
        first20 = min(r["date"] for r in full if r["nominal_mps"] == 20)
        require(last5 < first20, "Ambiguous chronology for " + b)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "workbook", type=Path, nargs="?", default=Path("High Speed CoR Data.xlsx")
    )
    p.add_argument("output", type=Path, nargs="?", default=Path("sliotar.csv"))
    args = p.parse_args()
    require(args.output.suffix.lower() == ".csv", "Specify a .csv output")
    rows = extract(args.workbook)
    with args.output.open("w", encoding="utf-8", newline="") as out:
        writer = csv.DictWriter(out, fieldnames=FIELDS, lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    print("Verified 264 trials, 9 balls, 219 Full and 45 Core.")
    print(
        "Within each ball all five Full 5 m/s trials predate its five Full 20 m/s trials."
    )


if __name__ == "__main__":
    main()
