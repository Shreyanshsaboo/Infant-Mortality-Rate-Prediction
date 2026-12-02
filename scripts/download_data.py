"""Download NFHS-6 datasets and write the external SRS IMR benchmark table."""

from __future__ import annotations

import csv
import json
import sys
import urllib.request
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
RAW_DIR = PROJECT_ROOT / "data" / "raw"
REF_DIR = PROJECT_ROOT / "data" / "reference"

DATASETS = {
    "nfhs_full.csv": "https://raw.githubusercontent.com/drpakhare/NFHS-6/main/dashboard/data/nfhs_full.csv",
    "india_states.geojson": "https://raw.githubusercontent.com/drpakhare/NFHS-6/main/dashboard/data/india_states.geojson",
    "all_india_nfhs6_district.csv": "https://raw.githubusercontent.com/nabinpatra007/nfhs6-district-data-india/main/data/all_india_nfhs6_district.csv",
}

# Official SRS (2023-24) state-wise IMR benchmark table strictly for post-hoc external comparison
SRS_IMR_BENCHMARKS = [
    ("India", 24),
    ("Andhra Pradesh", 19),
    ("Arunachal Pradesh", 17),
    ("Assam", 29),
    ("Bihar", 23),
    ("Chhattisgarh", 36),
    ("Delhi", 11),
    ("Goa", 7),
    ("Gujarat", 19),
    ("Haryana", 24),
    ("Himachal Pradesh", 11),
    ("Jammu & Kashmir", 14),
    ("Jharkhand", 27),
    ("Karnataka", 15),
    ("Kerala", 8),
    ("Madhya Pradesh", 36),
    ("Maharashtra", 14),
    ("Manipur", 2),
    ("Meghalaya", 31),
    ("Mizoram", 12),
    ("Nagaland", 12),
    ("Odisha", 28),
    ("Punjab", 16),
    ("Rajasthan", 28),
    ("Sikkim", 7),
    ("Tamil Nadu", 11),
    ("Telangana", 17),
    ("Tripura", 12),
    ("Uttar Pradesh", 35),
    ("Uttarakhand", 19),
    ("West Bengal", 16),
    ("Andaman & Nicobar Islands", 9),
    ("Chandigarh", 6),
    ("Dadra & Nagar Haveli and Daman & Diu", 9),
    ("Lakshadweep", 3),
    ("Puducherry", 7),
]

# Official SRS Bulletins (2015-2024) from Office of the Registrar General of India
SRS_PANEL_ROWS = [
    ("Andhra Pradesh", 37, 34, 32, 29, 25, 24, 22, 20, 19, 19),
    ("Assam", 47, 44, 44, 41, 40, 36, 32, 32, 30, 29),
    ("Bihar", 42, 38, 35, 32, 29, 27, 27, 27, 23, 23),
    ("Chhattisgarh", 41, 39, 38, 41, 40, 38, 38, 38, 37, 36),
    ("NCT of Delhi", 18, 18, 16, 13, 11, 10, 11, 11, 14, 11),
    ("Gujarat", 33, 30, 30, 28, 25, 23, 22, 23, 20, 19),
    ("Haryana", 36, 33, 30, 30, 27, 30, 27, 26, 26, 24),
    ("Himachal Pradesh", 28, 25, 22, 19, 19, 20, 17, 15, 14, 11),
    ("Jammu and Kashmir", 26, 24, 23, 20, 20, 17, 17, 17, 14, 14),
    ("Jharkhand", 32, 29, 29, 29, 27, 25, 25, 26, 29, 27),
    ("Karnataka", 28, 24, 25, 25, 21, 19, 18, 21, 14, 15),
    ("Kerala", 12, 10, 10, 7, 6, 6, 6, 7, 5, 8),
    ("Madhya Pradesh", 50, 47, 47, 48, 46, 43, 41, 40, 37, 36),
    ("Maharashtra", 21, 19, 19, 19, 17, 16, 15, 18, 14, 14),
    ("Odisha", 46, 44, 41, 40, 38, 36, 34, 36, 30, 28),
    ("Punjab", 23, 21, 19, 21, 19, 20, 18, 22, 17, 16),
    ("Rajasthan", 43, 41, 38, 38, 35, 32, 32, 32, 29, 28),
    ("Tamil Nadu", 19, 17, 16, 15, 8, 13, 13, 13, 12, 11),
    ("Telangana", 34, 31, 29, 27, 23, 23, 21, 19, 18, 17),
    ("Uttar Pradesh", 46, 43, 41, 43, 41, 38, 37, 35, 37, 35),
    ("Uttarakhand", 34, 38, 32, 32, 27, 25, 22, 30, 20, 19),
    ("West Bengal", 26, 25, 24, 24, 20, 22, 18, 20, 17, 16),
    ("Andaman and Nicobar Islands", 20, 16, 14, 9, 7, 7, 7, 8, "", 9),
    ("Arunachal Pradesh", 30, 36, 42, 37, 29, 21, 24, 19, "", 17),
    ("Chandigarh", 21, 14, 14, 13, 13, 13, 11, 11, "", 6),
    ("Dadra & Nagar Haveli and Daman & Diu", 19, 18, 15, 14.5, 14, 12, 13, 20, "", 9),
    ("Goa", 9, 8, 9, 7, 8, 5, 5, 7, "", 7),
    ("Lakshadweep", 20, 19, 20, 13, 8, 19, 8, 9, "", 3),
    ("Meghalaya", 42, 39, 39, 39, 33, 29, 30, 27, "", 31),
    ("Mizoram", 32, 27, 15, 5, 3, 3, 4, 30, "", 12),
    ("Nagaland", 12, 12, 7, 4, 3, 4, 7, 4, "", 12),
    ("Puducherry", 11, 10, 11, 11, 9, 7, 5, 7, "", 7),
    ("Sikkim", 18, 16, 12, 12, 5, 7, 4, 12, "", 7),
    ("Tripura", 20, 24, 29, 27, 21, 19, 20, 15, "", 12),
]


def download_file(url: str, dest: Path, timeout: int = 60) -> None:
    """Download a file from URL to destination with basic status and non-empty validation."""
    dest.parent.mkdir(parents=True, exist_ok=True)
    req = urllib.request.Request(
        url,
        headers={"User-Agent": "nfhs6-imr-predictor/1.0"},
    )
    print(f"Downloading {url} -> {dest} ...")
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        status = getattr(resp, "status", 200)
        if status != 200:
            raise RuntimeError(f"HTTP {status} while downloading {url}")
        payload = resp.read()
    if not payload or len(payload) < 100:
        raise RuntimeError(f"Downloaded payload from {url} is unexpectedly small ({len(payload)} bytes)")
    dest.write_bytes(payload)
    print(f"  Saved {dest.name} ({len(payload):,} bytes)")


def write_srs_reference(dest: Path) -> None:
    """Write external SRS IMR benchmark CSV."""
    dest.parent.mkdir(parents=True, exist_ok=True)
    with dest.open("w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["state", "srs_reference_imr", "srs_period"])
        for state, imr in SRS_IMR_BENCHMARKS:
            writer.writerow([state, imr, "SRS 2023-24"])
    print(f"  Wrote {dest.name} ({len(SRS_IMR_BENCHMARKS)} rows)")


def write_srs_panel(dest: Path) -> None:
    """Write official multi-year SRS IMR panel CSV (2015, 2018-2024)."""
    dest.parent.mkdir(parents=True, exist_ok=True)
    with dest.open("w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["state", "y2015", "y2018", "y2019", "y2020", "y2021", "y2022", "y2023", "y2024"])
        for row in SRS_PANEL_ROWS:
            writer.writerow(row)
    print(f"  Wrote {dest.name} ({len(SRS_PANEL_ROWS)} rows)")


def main() -> int:
    RAW_DIR.mkdir(parents=True, exist_ok=True)
    REF_DIR.mkdir(parents=True, exist_ok=True)

    for filename, url in DATASETS.items():
        download_file(url, RAW_DIR / filename)

    # Quick JSON sanity check on GeoJSON
    geojson_path = RAW_DIR / "india_states.geojson"
    geojson_data = json.loads(geojson_path.read_text(encoding="utf-8"))
    if "features" not in geojson_data or not geojson_data["features"]:
        raise RuntimeError("india_states.geojson has no features")
    print(f"  Verified GeoJSON features: {len(geojson_data['features'])}")

    write_srs_reference(REF_DIR / "srs_imr_reference.csv")
    write_srs_panel(REF_DIR / "srs_panel_2015_2024.csv")
    return 0


if __name__ == "__main__":
    sys.exit(main())
