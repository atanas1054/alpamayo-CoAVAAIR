#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Build an OpenStreetMap navigation route file from a rosbag's GPS track.

Reads the first and last ``sensor_msgs/NavSatFix`` from a rosbag, queries the
OpenRouteService directions API for a driving route between them, and writes a
compact route JSON that ``alpamayo_node`` can load (``osm_route_path``) to
condition the model on dynamic turn-by-turn navigation instructions.

The first fix is stored as the route's ENU origin so that maneuver positions
land in the same local frame as the node's odometry (the GNSS bridge uses the
same first fix as its origin).

Prerequisites:
    source scripts/setup_alpamayo_ros_env.bash
    export ORS_API_KEY=<your OpenRouteService key>

Usage:
    python3 scripts/build_osm_route.py \
        --bag rosbags/rosbag2_2026_05_12-14_44_09_0 \
        --out route.json
"""

from __future__ import annotations

import argparse
import math
import os
import sys
from pathlib import Path
from typing import List, Optional, Tuple

# Make `alpamayo1_5` importable when running the script directly.
_SRC = Path(__file__).resolve().parent.parent / "src"
if str(_SRC) not in sys.path:
    sys.path.insert(0, str(_SRC))

from alpamayo1_5 import osm_nav  # noqa: E402


def _read_fixes(bag_path: str, fix_topic: str) -> List[Tuple[float, float]]:
    """Return all finite (lat, lon) NavSatFix samples on ``fix_topic``, in order."""
    import rosbag2_py
    from rclpy.serialization import deserialize_message
    from sensor_msgs.msg import NavSatFix

    storage_options = rosbag2_py.StorageOptions(uri=bag_path, storage_id="sqlite3")
    converter_options = rosbag2_py.ConverterOptions(
        input_serialization_format="cdr", output_serialization_format="cdr"
    )
    reader = rosbag2_py.SequentialReader()
    reader.open(storage_options, converter_options)
    reader.set_filter(rosbag2_py.StorageFilter(topics=[fix_topic]))

    fixes: List[Tuple[float, float]] = []
    while reader.has_next():
        topic, data, _stamp = reader.read_next()
        if topic != fix_topic:
            continue
        msg = deserialize_message(data, NavSatFix)
        if math.isfinite(msg.latitude) and math.isfinite(msg.longitude):
            fixes.append((float(msg.latitude), float(msg.longitude)))

    if not fixes:
        raise RuntimeError(
            f"No finite NavSatFix found on '{fix_topic}' in bag '{bag_path}'."
        )
    print(f"Read {len(fixes)} fixes from '{fix_topic}'.")
    return fixes


def _haversine_m(a: Tuple[float, float], b: Tuple[float, float]) -> float:
    """Great-circle distance in metres between two (lat, lon) points."""
    lat1, lon1 = math.radians(a[0]), math.radians(a[1])
    lat2, lon2 = math.radians(b[0]), math.radians(b[1])
    dlat, dlon = lat2 - lat1, lon2 - lon1
    h = math.sin(dlat / 2) ** 2 + math.cos(lat1) * math.cos(lat2) * math.sin(dlon / 2) ** 2
    return 2 * 6378137.0 * math.asin(math.sqrt(h))


def _parse_latlon(text: Optional[str]) -> Optional[Tuple[float, float]]:
    if not text:
        return None
    parts = text.replace(",", " ").split()
    if len(parts) != 2:
        raise argparse.ArgumentTypeError("Expected 'lat lon' or 'lat,lon'.")
    return (float(parts[0]), float(parts[1]))


def main(argv: Optional[List[str]] = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bag", required=True, help="Path to the rosbag directory.")
    parser.add_argument("--out", default="route.json", help="Output route JSON path.")
    parser.add_argument(
        "--fix-topic",
        default="/sensing/gnss/nav_sat_fix",
        help="NavSatFix topic to read start/end from.",
    )
    parser.add_argument(
        "--profile", default="driving-car", help="OpenRouteService routing profile."
    )
    parser.add_argument(
        "--end-mode",
        choices=("last", "farthest", "loop"),
        default="last",
        help=(
            "How to pick the end coordinate from the bag: 'last' = final fix; "
            "'farthest' = fix with the greatest great-circle distance from the "
            "start (one-way outbound route); 'loop' = route start -> farthest "
            "-> last fix, so an out-and-back drive is covered on both legs "
            "(recommended when the drive returns near its origin). Ignored if "
            "--end-latlon is given."
        ),
    )
    parser.add_argument(
        "--start-latlon",
        type=_parse_latlon,
        default=None,
        help="Override start coordinate ('lat lon'). Default: first bag fix.",
    )
    parser.add_argument(
        "--end-latlon",
        type=_parse_latlon,
        default=None,
        help="Override end coordinate ('lat lon'). Default: last bag fix.",
    )
    parser.add_argument(
        "--api-key",
        default=os.environ.get("ORS_API_KEY", ""),
        help="OpenRouteService API key (defaults to ORS_API_KEY env var).",
    )
    args = parser.parse_args(argv)

    if not args.api_key:
        parser.error("OpenRouteService API key required: set ORS_API_KEY or pass --api-key.")

    # Determine start/end coordinates (and optional via waypoint for 'loop').
    via: List[Tuple[float, float]] = []
    if args.start_latlon is not None and args.end_latlon is not None:
        start, end = args.start_latlon, args.end_latlon
    else:
        fixes = _read_fixes(args.bag, args.fix_topic)
        start = args.start_latlon or fixes[0]
        if args.end_latlon is not None:
            end = args.end_latlon
        elif args.end_mode == "farthest":
            end = max(fixes, key=lambda f: _haversine_m(start, f))
        elif args.end_mode == "loop":
            # Out-and-back: route start -> farthest -> last fix so both legs
            # are described. Origin stays the first fix (the ENU origin).
            via = [max(fixes, key=lambda f: _haversine_m(start, f))]
            end = fixes[-1]
        else:
            end = fixes[-1]

    print(f"Start (lat, lon): {start[0]:.7f}, {start[1]:.7f}")
    if via:
        print(f"Via   (lat, lon): {via[0][0]:.7f}, {via[0][1]:.7f}")
    print(f"End   (lat, lon): {end[0]:.7f}, {end[1]:.7f}")

    straight_m = _haversine_m(start, end)
    print(f"Straight-line start->end distance: {straight_m:.1f} m")
    if straight_m < 50.0 and not via:
        print(
            "WARNING: start and end are very close — the recorded drive likely "
            "returns near its origin, so start->end routing will produce few or "
            "no maneuvers. Use --end-mode loop, or pass --start-latlon / "
            "--end-latlon to pick endpoints that span the actual driven path."
        )

    print("Querying OpenRouteService...")
    ors_json = osm_nav.fetch_ors_route(
        start, end, api_key=args.api_key, profile=args.profile, via_latlon=via or None
    )
    # ENU origin = the bag's first fix (matches the GNSS bridge origin).
    route = osm_nav.parse_ors_route(ors_json, origin_latlon=start)

    turns = [m for m in route.maneuvers if m.modifier in ("left", "right", "uturn", "roundabout")]
    print(f"Route has {len(route.polyline_latlon)} polyline points, "
          f"{len(route.maneuvers)} maneuvers ({len(turns)} turns).")
    for m in turns:
        onto = f" onto {m.name}" if m.name else ""
        print(f"  - Turn {m.modifier}{onto}  ({m.instruction})")

    out_path = Path(args.out)
    out_path.write_text(route.to_json(), encoding="utf-8")
    print(f"Wrote route to {out_path.resolve()}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
