"""Deterministically generate the synthetic datasets used by the benchmark.

Run from the project root:  python benchmark/make_data.py
The generated CSVs are committed with the project; this script documents how
they were made and lets you regenerate identical data.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
DATA = HERE / "data"


def build_retail() -> None:
    rng = np.random.default_rng(20260101)
    regions = ["North", "South", "East", "West"]
    products = ["Widget", "Gadget", "Doohickey"]
    prices = {
        "Widget": {"Online": 25, "Store": 24},
        "Gadget": {"Online": 40, "Store": 38},
        "Doohickey": {"Online": 15, "Store": 14},
    }
    rows = []
    start = pd.Timestamp("2025-01-03")
    for index in range(36):
        region = regions[index % 4]
        product = products[(index * 2 + index // 4) % 3]
        channel = "Online" if index % 2 == 0 else "Store"
        units = int(rng.integers(2, 26))
        price = prices[product][channel]
        rows.append(
            {
                "order_id": 1001 + index,
                "order_date": (start + pd.Timedelta(days=index * 5 + int(rng.integers(0, 3)))).strftime("%Y-%m-%d"),
                "region": region,
                "product": product,
                "channel": channel,
                "units": units,
                "unit_price": price,
                "revenue": units * price,
            }
        )
    # Make one region/product pattern deterministic and easy to verify by hand.
    frame = pd.DataFrame(rows)
    frame.to_csv(DATA / "retail.csv", index=False)

    totals = frame.groupby("region")["revenue"].sum()
    targets = {
        "North": int(round(totals["North"] / 500) * 500 + 500),
        "South": int(round(totals["South"] / 500) * 500),
        "East": int(round(totals["East"] / 500) * 500 - 500),
        "West": int(round(totals["West"] / 500) * 500),
    }
    regions_frame = pd.DataFrame(
        {
            "region": regions,
            "manager": ["Asha", "Ben", "Chitra", "Dev"],
            "target_revenue": [targets[region] for region in regions],
        }
    )
    regions_frame.to_csv(DATA / "regions.csv", index=False)


def build_students() -> None:
    rng = np.random.default_rng(20260202)
    programs = ["CS", "Math", "Physics", "Biology"]
    rows = []
    for index in range(24):
        program = programs[index % 4]
        year = index % 4 + 1
        attendance = int(rng.integers(68, 99))
        study_hours = round(float(rng.uniform(2, 20)), 1)
        noise = float(rng.normal(0, 4.0))
        score = 28 + 1.9 * study_hours + 0.38 * attendance + noise
        score = round(max(0.0, min(100.0, score)), 1)
        rows.append(
            {
                "student_id": f"S{index + 1:03d}",
                "program": program,
                "year": year,
                "attendance_rate": attendance,
                "study_hours": study_hours,
                "exam_score": score,
            }
        )
    pd.DataFrame(rows).to_csv(DATA / "students.csv", index=False)


def build_sensors() -> None:
    rows = [
        ("T01", "Lab A", "2025-03-01 08:00", 21.5, 45, "ok"),
        ("T02", "Lab A", "2025-03-01 09:00", 22.0, 46, "ok"),
        ("T03", "Lab B", "2025-03-01 09:00", 19.5, 52, "ok"),
        ("T04", "Rooftop", "2025-03-01 09:00", 12.0, 70, "ok"),
        ("T05", "Lab A", "2025-03-01 10:00", 22.5, None, "ok"),
        ("T06", "Lab B", "2025-03-01 10:00", 20.0, 50, "ok"),
        ("T07", "Rooftop", "2025-03-01 10:00", 13.5, 65, "ok"),
        ("T08", "Lab A", "2025-03-01 11:00", 23.0, 44, "ok"),
        ("T09", "Lab B", "2025-03-01 11:00", 20.5, 49, "ok"),
        ("T10", "Rooftop", "2025-03-01 11:00", 15.0, 60, "ok"),
        ("T11", "Lab A", "2025-03-01 12:00", None, 47, "ok"),
        ("T12", "Lab B", "2025-03-01 12:00", 21.0, 51, "ok"),
        ("T13", "Rooftop", "2025-03-01 12:00", 16.5, 58, "ok"),
        ("T14", "Lab A", "2025-03-01 13:00", 24.0, 43, "ok"),
        ("T15", "Lab B", "2025-03-01 13:00", 21.5, 48, "ok"),
        ("T16", "Rooftop", "2025-03-01 13:00", 18.0, 55, "ok"),
        ("T17", "Lab B", "2025-03-01 14:00", 22.0, 47, "ok"),
        ("T18", "Rooftop", "2025-03-01 14:00", 19.0, 54, "ok"),
        ("T19", "Lab A", "2025-03-01 14:00", 24.5, 42, "fault"),
        ("T19", "Lab A", "2025-03-01 14:00", 24.5, 42, "fault"),
    ]
    frame = pd.DataFrame(
        rows,
        columns=[
            "sensor_id",
            "location",
            "timestamp",
            "temperature_c",
            "humidity_pct",
            "status",
        ],
    )
    frame.to_csv(DATA / "sensors.csv", index=False)


def main() -> None:
    DATA.mkdir(parents=True, exist_ok=True)
    build_retail()
    build_students()
    build_sensors()
    print("Wrote benchmark CSVs to", DATA)


if __name__ == "__main__":
    main()
