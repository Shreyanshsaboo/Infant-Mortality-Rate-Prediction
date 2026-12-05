"""Download raw/reference datasets, build curated reference tables, and verify SHA-256 checksums."""

from __future__ import annotations

import argparse
import csv
import json
import sys
import urllib.request
from pathlib import Path

import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = PROJECT_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from imr_predictor.config import (  # noqa: E402
    ALL_INDIA_STATES_36,
    DATA_CHECKSUMS_PATH,
    DATA_RAW_DIR,
    DATA_REF_DIR,
    MODEL_VERSION,
    SRS_CBR_REFERENCE_CSV,
    STATE_POP_GROWTH_2024,
    STATE_POP_MILLIONS,
    STATE_SRS_CBR_2023,
)
from imr_predictor.schemas import (  # noqa: E402
    compute_sha256,
    validate_srs_historical,
    validate_srs_panel,
    verify_checksums,
)

# Pinned external data sources with explicit provenance
RAW_DATASETS: dict[str, str] = {
    "nfhs_full.csv": "https://raw.githubusercontent.com/drpakhare/NFHS-6/main/dashboard/data/nfhs_full.csv",
    "india_states.geojson": "https://raw.githubusercontent.com/drpakhare/NFHS-6/main/dashboard/data/india_states.geojson",
    "india_districts.geojson": "https://geo.bharatviz.org/geojsons/districts/India_LGD_districts.geojson",
    "all_india_nfhs6_district.csv": "https://raw.githubusercontent.com/nabinpatra007/nfhs6-district-data-india/main/data/all_india_nfhs6_district.csv",
}

REF_DATASETS: dict[str, str] = {
    "owid_un_igme_imr.csv": "https://ourworldindata.org/grapher/infant-mortality.csv?v=1&csvType=full&useColumnShortNames=false",
    "owid_un_igme_nmr.csv": "https://ourworldindata.org/grapher/neonatal-mortality-rate-sdgs.csv?v=1&csvType=full&useColumnShortNames=true",
    "owid_un_igme_u5mr.csv": "https://ourworldindata.org/grapher/child-mortality-igme.csv?v=1&csvType=full&useColumnShortNames=true",
    "ahs_2012_13_district_raw.csv": "https://raw.githubusercontent.com/s60122201066/indicators-of-annual-health-survey/master/Key_indicator_districtwise.csv",
    "census_2011_districts.csv": "https://raw.githubusercontent.com/nishusharma1608/India-Census-2011-Analysis/master/india-districts-census-2011.csv",
}

# Official SRS (2023-24) state-wise IMR benchmark table strictly for external validation
SRS_IMR_BENCHMARKS: list[tuple[str, int]] = [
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

# Official SRS Bulletins (2015-2024, 10 annual columns: y2015..y2024) from ORGI
SRS_PANEL_HEADERS: list[str] = ["state"] + [f"y{yr}" for yr in range(2015, 2025)]
SRS_PANEL_ROWS: list[tuple[object, ...]] = [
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
        headers={"User-Agent": f"nfhs6-imr-predictor/{MODEL_VERSION}"},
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
    """Write official multi-year SRS IMR panel CSV (11 columns: state + y2015..y2024) and validate."""
    dest.parent.mkdir(parents=True, exist_ok=True)
    for row in SRS_PANEL_ROWS:
        if len(row) != len(SRS_PANEL_HEADERS):
            raise ValueError(
                f"Row length mismatch for {row[0]}: expected {len(SRS_PANEL_HEADERS)}, got {len(row)}"
            )
    with dest.open("w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(SRS_PANEL_HEADERS)
        for row in SRS_PANEL_ROWS:
            writer.writerow(row)
    validate_srs_panel(pd.read_csv(dest))
    print(f"  Wrote and validated {dest.name} ({len(SRS_PANEL_ROWS)} rows x {len(SRS_PANEL_HEADERS)} cols)")


def write_srs_cbr_reference(dest: Path = SRS_CBR_REFERENCE_CSV) -> None:
    """Write official RGI SRS 2023 state CBR and demographic population projection reference table."""
    dest.parent.mkdir(parents=True, exist_ok=True)
    rows = []
    for st in ALL_INDIA_STATES_36:
        rows.append(
            {
                "state": st,
                "pop_2024_millions": STATE_POP_MILLIONS[st],
                "srs_cbr_2023_per_1000": STATE_SRS_CBR_2023[st],
                "annual_pop_growth_2024": STATE_POP_GROWTH_2024.get(st, 0.0065),
                "source": "ORGI SRS 2023 & MoHFW NCP Projections",
            }
        )
    pd.DataFrame(rows).to_csv(dest, index=False)
    print(f"  Wrote {dest.name} ({len(rows)} states)")


def write_checksums(checksums_path: Path = DATA_CHECKSUMS_PATH) -> dict[str, str]:
    """Generate SHA-256 manifest for all raw and reference datasets under data/."""
    tracked_files = sorted(
        list(DATA_RAW_DIR.glob("*")) + list(DATA_REF_DIR.glob("*.csv"))
    )
    lines = [
        f"# SHA-256 Data Provenance Checksums (Unified Child Mortality Platform v{MODEL_VERSION})",
        "# Verify with: PYTHONPATH=src python3 scripts/download_data.py --verify-only",
    ]
    manifest: dict[str, str] = {}
    for p in tracked_files:
        if not p.is_file() or p.name.startswith("."):
            continue
        rel = p.relative_to(PROJECT_ROOT).as_posix()
        digest = compute_sha256(p)
        manifest[rel] = digest
        lines.append(f"{digest}  {rel}")
    checksums_path.parent.mkdir(parents=True, exist_ok=True)
    checksums_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"  Wrote {checksums_path.name} ({len(manifest)} files)")
    return manifest


def main() -> int:
    parser = argparse.ArgumentParser(description="Download, validate, and checksum datasets for imr_predictor.")
    parser.add_argument("--verify-only", action="store_true", help="Verify existing data files and checksums without downloading.")
    parser.add_argument("--write-reference-only", action="store_true", help="Regenerate curated SRS CSVs and checksums from local files.")
    args = parser.parse_args()

    if args.verify_only:
        res = verify_checksums(DATA_CHECKSUMS_PATH, PROJECT_ROOT)
        failed = [k for k, ok in res.items() if not ok]
        if failed:
            print(f"Checksum verification FAILED for: {failed}", file=sys.stderr)
            return 1
        validate_srs_panel(pd.read_csv(DATA_REF_DIR / "srs_panel_2015_2024.csv"))
        validate_srs_historical(pd.read_csv(DATA_REF_DIR / "srs_historical_1971_2024.csv"))
        print(f"Verified {len(res)} data files and schemas successfully.")
        return 0

    DATA_RAW_DIR.mkdir(parents=True, exist_ok=True)
    DATA_REF_DIR.mkdir(parents=True, exist_ok=True)

    if not args.write_reference_only:
        for filename, url in RAW_DATASETS.items():
            download_file(url, DATA_RAW_DIR / filename)
        for filename, url in REF_DATASETS.items():
            download_file(url, DATA_REF_DIR / filename)

    for geo_name in ("india_states.geojson", "india_districts.geojson"):
        geo_path = DATA_RAW_DIR / geo_name
        if geo_path.exists():
            geo_data = json.loads(geo_path.read_text(encoding="utf-8"))
            if "features" not in geo_data or not geo_data["features"]:
                raise RuntimeError(f"{geo_name} has no features")
            print(f"  Verified {geo_name} features: {len(geo_data['features'])}")

    write_srs_reference(DATA_REF_DIR / "srs_imr_reference.csv")
    write_srs_panel(DATA_REF_DIR / "srs_panel_2015_2024.csv")
    write_srs_cbr_reference(SRS_CBR_REFERENCE_CSV)
    if (DATA_REF_DIR / "srs_historical_1971_2024.csv").exists():
        validate_srs_historical(pd.read_csv(DATA_REF_DIR / "srs_historical_1971_2024.csv"))
    write_checksums(DATA_CHECKSUMS_PATH)
    return 0


if __name__ == "__main__":
    sys.exit(main())
