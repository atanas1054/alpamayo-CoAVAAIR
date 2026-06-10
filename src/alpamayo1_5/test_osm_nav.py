# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Unit tests for osm_nav (no ROS, no network, no GPU).

Run with::

    python3 -m pytest src/alpamayo1_5/test_osm_nav.py
    # or simply:
    python3 src/alpamayo1_5/test_osm_nav.py
"""

from __future__ import annotations

import math

from alpamayo1_5 import osm_nav

_R = 6378137.0


def _east_meters_to_lon(east_m: float, origin_lat_deg: float = 0.0) -> float:
    """Inverse of the equirectangular projection at the origin latitude."""
    dlon_rad = east_m / (_R * math.cos(math.radians(origin_lat_deg)))
    return math.degrees(dlon_rad)


def _make_ors_json(turn_index: int, turn_type: int, street: str, n_points: int = 21):
    """Synthetic ORS GeoJSON: a straight eastward route, 10 m point spacing.

    A single turn maneuver is placed at ``turn_index`` along the polyline,
    framed by a depart (start) and arrive (end) step.
    """
    # Polyline as [lon, lat] (ORS order), origin lat = 0, lon spacing = 10 m.
    coords = [[_east_meters_to_lon(i * 10.0), 0.0] for i in range(n_points)]
    last = n_points - 1
    steps = [
        {"type": 11, "instruction": "Head east", "name": "Start Rd",
         "distance": turn_index * 10.0, "way_points": [0, turn_index]},
        {"type": turn_type, "instruction": f"Turn onto {street}", "name": street,
         "distance": (last - turn_index) * 10.0, "way_points": [turn_index, last]},
        {"type": 10, "instruction": "Arrive", "name": "-",
         "distance": 0.0, "way_points": [last, last]},
    ]
    return {
        "features": [
            {
                "geometry": {"type": "LineString", "coordinates": coords},
                "properties": {"segments": [{"steps": steps}]},
            }
        ]
    }


def test_parse_and_follow_left_turn():
    ors = _make_ors_json(turn_index=10, turn_type=0, street="Main St")  # type 0 = left
    route = osm_nav.parse_ors_route(ors, origin_latlon=(0.0, 0.0))

    # Round-trip through JSON to exercise (de)serialization.
    route = osm_nav.RoutePlan.from_json(route.to_json())
    assert route.origin_lat == 0.0 and route.origin_lon == 0.0
    assert len(route.polyline_latlon) == 21
    turns = [m for m in route.maneuvers if m.modifier in ("left", "right")]
    assert len(turns) == 1 and turns[0].modifier == "left" and turns[0].name == "Main St"

    follower = osm_nav.OsmRouteFollower(route, lookahead_m=200.0)

    # Ego at start: ~100 m to the turn.
    txt0 = follower.nav_text_for((0.0, 0.0))
    assert txt0 == "Turn left onto Main St in 100m", txt0

    # Distance counts down as the ego advances east.
    txt1 = follower.nav_text_for((60.0, 0.0))
    assert txt1 == "Turn left onto Main St in 40m", txt1
    txt2 = follower.nav_text_for((90.0, 0.0))
    assert txt2 == "Turn left onto Main St in 10m", txt2

    # Past the turn: no more turns -> Continue straight.
    txt3 = follower.nav_text_for((150.0, 0.0))
    assert txt3 == "Continue straight", txt3


def test_right_turn_and_lookahead_window():
    ors = _make_ors_json(turn_index=18, turn_type=1, street="Oak Ave")  # type 1 = right
    route = osm_nav.parse_ors_route(ors, origin_latlon=(0.0, 0.0))
    follower = osm_nav.OsmRouteFollower(route, lookahead_m=100.0)

    # Turn is 180 m ahead, beyond the 100 m lookahead -> Continue straight.
    assert follower.nav_text_for((0.0, 0.0)) == "Continue straight"
    # Within the window now (80 m away).
    assert follower.nav_text_for((100.0, 0.0)) == "Turn right onto Oak Ave in 80m"


def test_out_and_back_monotonic_match():
    """A self-overlapping (out-and-back) route must not flip to the return leg.

    Build a straight eastward route that goes out to x=200 m and back to x=0
    (the same road traversed twice), with a left turn at the far end. While the
    ego is outbound near x=80, the stateful matcher must report the *outbound*
    distance to the turn, not mismatch the spatially-identical return segment.
    """
    n_out = 21  # 0..200 m, 10 m spacing
    out = [[_east_meters_to_lon(i * 10.0), 0.0] for i in range(n_out)]
    back = [[_east_meters_to_lon((n_out - 2 - i) * 10.0), 0.0] for i in range(n_out - 1)]
    coords = out + back
    far = n_out - 1  # index of the turnaround (x=200)
    last = len(coords) - 1
    steps = [
        {"type": 11, "instruction": "Head east", "name": "Main St",
         "distance": 200.0, "way_points": [0, far]},
        {"type": 0, "instruction": "Turn left", "name": "Main St",
         "distance": 200.0, "way_points": [far, last]},
        {"type": 10, "instruction": "Arrive", "name": "-",
         "distance": 0.0, "way_points": [last, last]},
    ]
    ors = {
        "features": [
            {
                "geometry": {"type": "LineString", "coordinates": coords},
                "properties": {"segments": [{"steps": steps}]},
            }
        ]
    }
    route = osm_nav.parse_ors_route(ors, origin_latlon=(0.0, 0.0))
    follower = osm_nav.OsmRouteFollower(route, lookahead_m=250.0)

    # Walk outbound: at x=80 the turn (at 200) is ~120 m ahead along the route.
    follower.nav_text_for((0.0, 0.0))
    txt = follower.nav_text_for((80.0, 0.0))
    assert txt == "Turn left onto Main St in 120m", txt
    # Continue outbound: distance keeps shrinking, never jumps to the return leg.
    assert follower.nav_text_for((150.0, 0.0)) == "Turn left onto Main St in 50m"


def test_type_to_modifier_mapping():
    # Slight/sharp variants collapse to the coarse left/right modifier.
    assert osm_nav._ORS_TYPE_TO_MODIFIER[4] == "left"   # slight left
    assert osm_nav._ORS_TYPE_TO_MODIFIER[3] == "right"  # sharp right
    assert osm_nav._ORS_TYPE_TO_MODIFIER[6] == "straight"


if __name__ == "__main__":
    test_parse_and_follow_left_turn()
    test_right_turn_and_lookahead_window()
    test_out_and_back_monotonic_match()
    test_type_to_modifier_mapping()
    print("All osm_nav tests passed.")
