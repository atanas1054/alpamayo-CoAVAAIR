# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
# http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""OpenStreetMap navigation commands from a start/end GPS pair.

This module turns a recorded drive's first and last GPS fix into a
sequence of turn-by-turn navigation instructions that the Alpamayo model
can be conditioned on (the same ``nav_text`` strings produced by the
lanelet2-map path in ``alpamayo_node``, e.g. ``"Turn left onto Main St in 40m"``).

Pipeline:

- :func:`fetch_ors_route` -- query the OpenRouteService directions API for
  a driving route between two ``(lat, lon)`` points.
- :func:`parse_ors_route` -- extract a compact, frame-independent
  :class:`RoutePlan` (route polyline + maneuvers) from the ORS response.
- :class:`OsmRouteFollower` -- given the local ENU origin (the bag's first
  GPS fix, identical to ``gnss_odometry_bridge``'s origin), project the route
  into the node's ENU frame and emit a dynamic next-turn instruction from the
  current ego position via :meth:`OsmRouteFollower.nav_text_for`.

The module is self-contained (only ``numpy`` and, for fetching, ``requests``)
and has no ROS or training dependencies so it can be unit-tested directly.
"""

from __future__ import annotations

import json
import math
from dataclasses import asdict, dataclass, field
from typing import List, Optional, Sequence, Tuple

import numpy as np

# Earth radius used for the equirectangular projection. Matches
# ``gnss_odometry_bridge._to_local_xy`` so OSM maneuvers land in the same
# local ENU frame as the node's odometry positions.
_EARTH_RADIUS_M = 6378137.0

ORS_DIRECTIONS_URL = "https://api.openrouteservice.org/v2/directions/{profile}/geojson"

# OpenRouteService instruction "type" codes -> coarse maneuver modifier.
# See https://giscience.github.io/openrouteservice/api-reference/ (instruction types).
_ORS_TYPE_TO_MODIFIER = {
    0: "left",        # Turn left
    1: "right",       # Turn right
    2: "left",        # Sharp left
    3: "right",       # Sharp right
    4: "left",        # Slight left
    5: "right",       # Slight right
    6: "straight",    # Straight / continue
    7: "roundabout",  # Enter roundabout
    8: "roundabout",  # Exit roundabout
    9: "uturn",       # U-turn
    10: "arrive",     # Goal / arrival
    11: "depart",     # Depart / head out
    12: "left",       # Keep left
    13: "right",      # Keep right
}

# Modifiers that represent an actual decision point the model should be told
# about ahead of time. ``straight``/``depart``/``arrive`` are not "turns".
_TURN_MODIFIERS = ("left", "right", "uturn", "roundabout")


def fetch_ors_route(
    start_latlon: Tuple[float, float],
    end_latlon: Tuple[float, float],
    api_key: str,
    profile: str = "driving-car",
    timeout_sec: float = 30.0,
    via_latlon: Optional[Sequence[Tuple[float, float]]] = None,
) -> dict:
    """Query OpenRouteService for a route between two ``(lat, lon)`` points.

    Args:
        start_latlon: Start ``(latitude, longitude)`` in degrees.
        end_latlon: End ``(latitude, longitude)`` in degrees.
        api_key: OpenRouteService API key (free tier works). Passed in the
            ``Authorization`` header.
        profile: ORS routing profile, e.g. ``"driving-car"``.
        timeout_sec: HTTP timeout.
        via_latlon: Optional intermediate ``(lat, lon)`` waypoints the route
            must pass through (in order). Use this to describe out-and-back
            drives, e.g. ``via_latlon=[farthest]`` for a start->farthest->end
            loop so the route covers both legs.

    Returns:
        The parsed GeoJSON response as a dict.

    Raises:
        ValueError: If ``api_key`` is empty.
        requests.HTTPError: If the ORS API returns a non-2xx status.
    """
    if not api_key:
        raise ValueError(
            "OpenRouteService API key is required (set ORS_API_KEY or pass api_key)."
        )

    # Imported lazily so the module can be imported (and unit-tested with a
    # cached response) in environments without `requests`.
    import requests

    url = ORS_DIRECTIONS_URL.format(profile=profile)
    # ORS expects coordinates as [lon, lat].
    waypoints = [start_latlon, *(via_latlon or []), end_latlon]
    body = {
        "coordinates": [[float(lon), float(lat)] for lat, lon in waypoints],
        "instructions": True,
    }
    headers = {
        "Authorization": api_key,
        "Content-Type": "application/json",
        "Accept": "application/geo+json",
    }
    resp = requests.post(url, json=body, headers=headers, timeout=timeout_sec)
    resp.raise_for_status()
    return resp.json()


def _project_local_xy(
    lat_deg: float, lon_deg: float, origin_lat_rad: float, origin_lon_rad: float
) -> Tuple[float, float]:
    """Equirectangular lat/lon -> local ENU (east, north) metres.

    Identical projection to ``gnss_odometry_bridge._to_local_xy`` so the
    result shares the node's odometry frame.
    """
    lat_rad = math.radians(lat_deg)
    lon_rad = math.radians(lon_deg)
    x = (lon_rad - origin_lon_rad) * math.cos(origin_lat_rad) * _EARTH_RADIUS_M
    y = (lat_rad - origin_lat_rad) * _EARTH_RADIUS_M
    return x, y


@dataclass
class Maneuver:
    """A single turn-by-turn maneuver along the route."""

    lat: float
    lon: float
    modifier: str  # one of _ORS_TYPE_TO_MODIFIER values
    name: str  # street name ("" if unknown)
    instruction: str  # raw ORS instruction text (fallback)
    way_point: int  # index of this maneuver in the route polyline


@dataclass
class RoutePlan:
    """A frame-independent driving route: polyline + maneuvers.

    ``polyline_latlon`` is a list of ``[lat, lon]`` points; ``maneuvers`` are
    decision points referencing indices into that polyline. ``origin`` is the
    ``(lat, lon)`` to be used as the ENU origin (the bag's first GPS fix).
    """

    origin_lat: float
    origin_lon: float
    polyline_latlon: List[List[float]]
    maneuvers: List[Maneuver] = field(default_factory=list)

    def to_json(self) -> str:
        return json.dumps(
            {
                "origin_lat": self.origin_lat,
                "origin_lon": self.origin_lon,
                "polyline_latlon": self.polyline_latlon,
                "maneuvers": [asdict(m) for m in self.maneuvers],
            },
            indent=2,
        )

    @classmethod
    def from_json(cls, text: str) -> "RoutePlan":
        obj = json.loads(text)
        return cls(
            origin_lat=float(obj["origin_lat"]),
            origin_lon=float(obj["origin_lon"]),
            polyline_latlon=[[float(a), float(b)] for a, b in obj["polyline_latlon"]],
            maneuvers=[Maneuver(**m) for m in obj["maneuvers"]],
        )


def parse_ors_route(
    ors_json: dict,
    origin_latlon: Tuple[float, float],
) -> RoutePlan:
    """Extract a :class:`RoutePlan` from an ORS GeoJSON directions response.

    Args:
        ors_json: Response from :func:`fetch_ors_route`.
        origin_latlon: ``(lat, lon)`` to record as the ENU origin (typically
            the bag's first GPS fix).

    Returns:
        A :class:`RoutePlan` with the route polyline and maneuvers.

    Raises:
        ValueError: If the response contains no route feature.
    """
    features = ors_json.get("features") or []
    if not features:
        raise ValueError("ORS response contains no route features.")
    feature = features[0]

    # geometry coordinates are [lon, lat]; store as [lat, lon].
    coords = feature["geometry"]["coordinates"]
    polyline_latlon = [[float(lat), float(lon)] for lon, lat in coords]

    maneuvers: List[Maneuver] = []
    segments = feature.get("properties", {}).get("segments", []) or []
    for segment in segments:
        for step in segment.get("steps", []) or []:
            step_type = int(step.get("type", -1))
            modifier = _ORS_TYPE_TO_MODIFIER.get(step_type, "straight")
            name = step.get("name", "") or ""
            if name == "-":  # ORS placeholder for "no street name"
                name = ""
            way_points = step.get("way_points", [0, 0])
            wp = int(way_points[0])
            wp = max(0, min(wp, len(polyline_latlon) - 1))
            lat, lon = polyline_latlon[wp]
            maneuvers.append(
                Maneuver(
                    lat=lat,
                    lon=lon,
                    modifier=modifier,
                    name=name,
                    instruction=str(step.get("instruction", "")),
                    way_point=wp,
                )
            )

    return RoutePlan(
        origin_lat=float(origin_latlon[0]),
        origin_lon=float(origin_latlon[1]),
        polyline_latlon=polyline_latlon,
        maneuvers=maneuvers,
    )


class OsmRouteFollower:
    """Emit a dynamic next-turn instruction from the current ego position.

    The route polyline and maneuvers are projected into the node's local ENU
    frame (origin = the route's stored origin, i.e. the bag's first GPS fix).
    Given an ego position in that same frame, :meth:`nav_text_for` finds the
    next upcoming turn and reports the remaining distance, producing strings
    in the model's training format (``"Turn left onto Main St in 40m"``).

    The follower is **stateful**: it tracks the ego's progress (arc length)
    along the route across successive :meth:`nav_text_for` calls and only
    matches within a forward window of the last position. This disambiguates
    self-overlapping routes (e.g. an out-and-back drive that retraces the same
    roads), where a plain nearest-point projection would flip between the
    outbound and return copies of a road. Call :meth:`reset` to re-localize.

    Args:
        route: The :class:`RoutePlan` to follow.
        lookahead_m: Only announce turns within this distance ahead; beyond it
            the instruction is ``"Continue straight"``.
        arrive_margin_m: When the next turn is closer than this, treat it as
            already passed and look to the following maneuver.
        fwd_window_m: Forward search window for the monotonic matcher — the ego
            may advance up to this far between calls.
        back_window_m: Backward tolerance for GPS jitter around the tracked
            position.
        relocalize_m: If the best in-window match is farther than this from the
            route (ego went off-route or jumped), re-localize with a global
            nearest-point search.
    """

    def __init__(
        self,
        route: RoutePlan,
        lookahead_m: float = 200.0,
        arrive_margin_m: float = 5.0,
        fwd_window_m: float = 150.0,
        back_window_m: float = 30.0,
        relocalize_m: float = 50.0,
    ) -> None:
        self._route = route
        self._lookahead_m = float(lookahead_m)
        self._arrive_margin_m = float(arrive_margin_m)
        self._fwd_window_m = float(fwd_window_m)
        self._back_window_m = float(back_window_m)
        self._relocalize_m = float(relocalize_m)
        # Tracked arc-length progress along the route (None until first match).
        self._s_state: Optional[float] = None

        origin_lat_rad = math.radians(route.origin_lat)
        origin_lon_rad = math.radians(route.origin_lon)

        # Project polyline -> ENU [N, 2] and precompute cumulative arc length.
        pts = np.array(
            [
                _project_local_xy(lat, lon, origin_lat_rad, origin_lon_rad)
                for lat, lon in route.polyline_latlon
            ],
            dtype=np.float64,
        )
        if pts.shape[0] < 2:
            raise ValueError("Route polyline must contain at least 2 points.")
        self._poly_xy = pts  # [N, 2]
        seg = np.diff(pts, axis=0)  # [N-1, 2]
        seg_len = np.linalg.norm(seg, axis=1)  # [N-1]
        self._seg_vec = seg
        self._seg_len = seg_len
        self._seg_len_sq = np.maximum(seg_len ** 2, 1e-12)
        # Cumulative distance to the *start* of each segment (and final vertex).
        self._cumdist = np.concatenate([[0.0], np.cumsum(seg_len)])  # [N]

        # Route distance (metres along the polyline) of each maneuver.
        self._maneuver_dist = np.array(
            [self._cumdist[m.way_point] for m in route.maneuvers], dtype=np.float64
        )

    @property
    def route(self) -> RoutePlan:
        return self._route

    def reset(self) -> None:
        """Forget tracked progress so the next call re-localizes globally."""
        self._s_state = None

    def _project_ego(self, ego_xy: Sequence[float]) -> float:
        """Return the ego's cumulative distance along the route polyline (m).

        Uses a monotonic forward window around the tracked progress to avoid
        mismatching self-overlapping routes; re-localizes globally on the first
        call or when the ego is far off the windowed segment.
        """
        e = np.asarray(ego_xy, dtype=np.float64)[:2]
        # Vectorized point-to-segment projection over all segments.
        rel = e[None, :] - self._poly_xy[:-1]  # [N-1, 2]
        t = np.einsum("ij,ij->i", rel, self._seg_vec) / self._seg_len_sq
        t = np.clip(t, 0.0, 1.0)
        proj = self._poly_xy[:-1] + t[:, None] * self._seg_vec  # [N-1, 2]
        d = np.linalg.norm(e[None, :] - proj, axis=1)  # [N-1]
        # Candidate arc length for each segment's projected point.
        s_cand = self._cumdist[:-1] + t * self._seg_len  # [N-1]

        i: int
        if self._s_state is None:
            i = int(np.argmin(d))
        else:
            lo = self._s_state - self._back_window_m
            hi = self._s_state + self._fwd_window_m
            in_window = (s_cand >= lo) & (s_cand <= hi)
            if in_window.any():
                masked = np.where(in_window, d, np.inf)
                i = int(np.argmin(masked))
                # If the windowed match is far off-route, re-localize globally.
                if d[i] > self._relocalize_m:
                    i = int(np.argmin(d))
            else:
                i = int(np.argmin(d))

        s = float(s_cand[i])
        self._s_state = s
        return s

    def nav_text_for(self, ego_xy: Sequence[float]) -> Optional[str]:
        """Compute the navigation instruction for the current ego position.

        Args:
            ego_xy: Ego ``(east, north)`` position in the route's ENU frame
                (the node's ``ego_pos_map[:2]``).

        Returns:
            An instruction string, ``"Continue straight"`` when no turn is
            within the lookahead window, or ``None`` if the route has no
            usable maneuvers.
        """
        if not self._route.maneuvers:
            return None

        s_ego = self._project_ego(ego_xy)

        # First turning maneuver strictly ahead of the ego.
        best: Optional[Tuple[float, Maneuver]] = None
        for dist_along, m in zip(self._maneuver_dist, self._route.maneuvers):
            if m.modifier not in _TURN_MODIFIERS:
                continue
            remaining = dist_along - s_ego
            if remaining <= self._arrive_margin_m:
                continue  # already at/past this turn
            best = (remaining, m)
            break

        if best is None:
            return "Continue straight"

        remaining, m = best
        if remaining > self._lookahead_m:
            return "Continue straight"

        if m.modifier == "roundabout":
            # Roundabouts don't fit the "Turn left" template; use ORS text.
            base = m.instruction or "Enter the roundabout"
            return f"{base} in {int(round(remaining))}m"

        if m.modifier == "uturn":
            verb = "Make a U-turn"
        else:
            verb = f"Turn {m.modifier}"

        onto = f" onto {m.name}" if m.name else ""
        return f"{verb}{onto} in {int(round(remaining))}m"


def load_route_follower(path: str, **kwargs) -> OsmRouteFollower:
    """Load a :class:`RoutePlan` JSON file and wrap it in an :class:`OsmRouteFollower`."""
    with open(path, "r", encoding="utf-8") as f:
        route = RoutePlan.from_json(f.read())
    return OsmRouteFollower(route, **kwargs)
