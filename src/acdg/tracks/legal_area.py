"""
Builds a track's legal driving area from the game's own track files, so the drivable class does not depend on
meshes drawn by hand.

Assetto Corsa describes the track surface in two places in each layout:
- The physics meshes in the layout's kn5 files are named after the surface they belong to (a number, then the
  surface key from the layout's ``data/surfaces.ini``, as in ``03MONZA-ASPH`` or ``02PEN-ASPH-A``). A track's main asphalt
  surfaces leave out pit lanes, cut zones and any run-off with its own key, but they include every road at the
  venue that shares the key, such as other layouts and service roads.
- The layout's AI spline, ``ai/fast_lane.ai``, stores at each point the distance to the left and right edges
  of the track, which lie on the outer edge of the white lines.

The legal area is the main asphalt clipped to that corridor, inset by the width of a white line. It is not
added to the scene: road hits inside it are labelled drivable, see acdg.workers.ray_caster.legal_area.

``fast_lane.ai`` (version 7) holds a header of four int32 (version, point count, lap time, sample count), then
per point x, y, z, distance along the spline (float32) and an int32 id, then an int32 count and per point 18
float32 values, of which the 6th and 7th are the distances to the left and right edges. Its frame is the
track's: y is up, and a point's left edge lies along (forward z, -forward x).
"""

from configparser import ConfigParser
from dataclasses import dataclass
from pathlib import Path
import re
import struct
from typing import List, Tuple

from acdg.dynamic_objects.kn5 import load_kn5
from acdg.tracks.data import LegalArea
from loguru import logger
import numpy as np
from scipy.spatial import cKDTree

LEGAL_AREA_MATERIAL = "acdg_legal_area"
LEGAL_AREA_FILE = "legal_area.obj"
AI_SPLINE_FILE = Path("ai") / "fast_lane.ai"
SURFACES_FILE = Path("data") / "surfaces.ini"
MAX_HEIGHT_FROM_SPLINE_M = 2.0
OUTSIDE = -1e3


@dataclass
class AISpline:
    positions: np.ndarray
    left_normals: np.ndarray
    side_left: np.ndarray
    side_right: np.ndarray


def write_legal_area_mesh(track_path: Path, legal_area: LegalArea, path: Path):
    """
    Builds the legal area of a track layout and saves it as an obj with a single material,
        ``LEGAL_AREA_MATERIAL``, so it can be inspected in Blender like the track mesh.

    :param track_path: The game's folder for the track, holding its kn5 files and layout folders.
    :type track_path: Path
    :param legal_area: The layout and surfaces that make up the track's legal area.
    :type legal_area: LegalArea
    :param path: Where to write the obj.
    :type path: Path
    """
    triangles = build_legal_area(track_path, legal_area)
    vertices = triangles.reshape(-1, 3)
    faces = np.arange(len(vertices)).reshape(-1, 3) + 1
    with path.open("w") as file:
        file.write(f"o {LEGAL_AREA_MATERIAL}\nusemtl {LEGAL_AREA_MATERIAL}\n")
        np.savetxt(file, vertices, fmt="v %.4f %.4f %.4f")
        np.savetxt(file, faces, fmt="f %d %d %d")
    logger.info(f"Legal area: {len(triangles)} triangles written to {path}")


def build_legal_area(track_path: Path, legal_area: LegalArea) -> np.ndarray:
    """
    Triangles (n, 3, 3) of the layout's main asphalt that lie inside its inset AI corridor.

    :param track_path: The game's folder for the track.
    :type track_path: Path
    :param legal_area: The layout and surfaces that make up the track's legal area.
    :type legal_area: LegalArea
    :return: The legal area's triangles.
    :rtype: np.ndarray
    """
    layout_path = track_path / legal_area.layout
    keys = read_surface_keys(layout_path / SURFACES_FILE) | set(legal_area.surfaces)
    triangles = load_surface_triangles(
        layout_kn5_paths(track_path, legal_area.layout), keys, legal_area.surfaces
    )
    spline = read_ai_spline(layout_path / AI_SPLINE_FILE)
    return clip_to_corridor(triangles, spline, legal_area.edge_inset_m)


def read_surface_keys(path: Path) -> set:
    """
    Surface keys defined in a layout's surfaces.ini.
    """
    parser = ConfigParser(strict=False, interpolation=None)
    parser.read_string(path.read_text(errors="replace"))
    return {
        parser[section].get("KEY", "").strip()
        for section in parser.sections()
        if section.startswith("SURFACE_")
    }


def layout_kn5_paths(track_path: Path, layout: str) -> List[Path]:
    """
    The kn5 files a layout loads: those listed in ``models_<layout>.ini`` (or ``models.ini`` for a track with a
        single layout), or the track's own kn5 when there is no list.
    """
    models = track_path / (f"models_{layout}.ini" if layout else "models.ini")
    if not models.exists():
        return [track_path / f"{track_path.name}.kn5"]
    names = re.findall(
        r"^\s*FILE\s*=\s*(\S+)", models.read_text(errors="replace"), re.M
    )
    return [track_path / name for name in names if (track_path / name).exists()]


def load_surface_triangles(
    kn5_paths: List[Path], keys: set, surfaces: List[str]
) -> np.ndarray:
    """
    Triangles (n, 3, 3) of the physics meshes belonging to the given surfaces. A mesh belongs to the longest
        surface key its name starts with after its leading number, as keys can share a prefix.
    """
    by_length = sorted(keys, key=len, reverse=True)
    triangles = []
    for path in kn5_paths:
        for mesh in load_kn5(path).meshes:
            if surface_of(mesh.name, by_length) in surfaces:
                triangles.append(mesh.vertices[mesh.faces])
    return np.concatenate(triangles)


def surface_of(mesh_name: str, keys_by_length: List[str]) -> str:
    """
    The surface key of a physics mesh name, or an empty string if it is not a physics mesh.
    """
    match = re.match(r"^\d+(.*)$", mesh_name)
    if match is None:
        return ""
    name = match.group(1).upper()
    return next((key for key in keys_by_length if name.startswith(key.upper())), "")


def read_ai_spline(path: Path) -> AISpline:
    """
    Reads an AI spline's points and edge distances, taking each point's direction from its neighbours.
    """
    data = path.read_bytes()
    _, count, _, _ = struct.unpack_from("<4i", data, 0)
    points = np.frombuffer(data, np.float32, count * 5, 16).reshape(count, 5)
    extra_offset = 16 + 20 * count + 4
    extra = np.frombuffer(data, np.float32, count * 18, extra_offset).reshape(count, 18)
    positions = points[:, :3].astype(np.float64)
    forward = np.roll(positions, -1, axis=0) - np.roll(positions, 1, axis=0)
    left = np.stack([forward[:, 2], np.zeros(count), -forward[:, 0]], axis=1)
    left /= np.linalg.norm(left, axis=1, keepdims=True)
    return AISpline(
        positions, left, extra[:, 5].astype(np.float64), extra[:, 6].astype(np.float64)
    )


def clip_to_corridor(
    triangles: np.ndarray, spline: AISpline, inset_m: float
) -> np.ndarray:
    """
    Clips triangles to the AI corridor, inset by ``inset_m`` on both sides. Each vertex is measured against its
        nearest spline point; vertices more than ``MAX_HEIGHT_FROM_SPLINE_M`` above or below it, such as a road
        passing under the track, count as outside.
    """
    margins = corridor_margins(triangles.reshape(-1, 3), spline, inset_m).reshape(
        -1, 3, 2
    )
    is_inside = (margins >= 0).all(axis=(1, 2))
    is_outside = (margins < 0).all(axis=1).any(axis=1)
    on_edge = ~is_inside & ~is_outside
    clipped = [
        clip_triangle(triangle, margin)
        for triangle, margin in zip(triangles[on_edge], margins[on_edge])
    ]
    return np.concatenate([triangles[is_inside], *[c for c in clipped if len(c)]])


def corridor_margins(
    vertices: np.ndarray, spline: AISpline, inset_m: float
) -> np.ndarray:
    """
    Signed distances (n, 2) from each vertex to the inset left and right corridor edges, positive inside.
    """
    _, nearest = cKDTree(spline.positions).query(vertices)
    offsets = vertices - spline.positions[nearest]
    lateral = np.einsum("nd,nd->n", offsets, spline.left_normals[nearest])
    margins = np.stack(
        [
            spline.side_left[nearest] - inset_m - lateral,
            spline.side_right[nearest] - inset_m + lateral,
        ],
        axis=1,
    )
    margins[np.abs(offsets[:, 1]) > MAX_HEIGHT_FROM_SPLINE_M] = OUTSIDE
    return margins


def clip_triangle(triangle: np.ndarray, margins: np.ndarray) -> np.ndarray:
    """
    Clips a triangle to where both of its interpolated margins are non-negative and fans the remaining polygon
        back into triangles.
    """
    polygon = np.hstack([triangle, margins])
    for column in (3, 4):
        polygon = clip_polygon(polygon, column)
        if len(polygon) < 3:
            return np.zeros((0, 3, 3))
    points = polygon[:, :3]
    return np.stack(
        [[points[0], points[i], points[i + 1]] for i in range(1, len(points) - 1)]
    )


def clip_polygon(polygon: np.ndarray, column: int) -> np.ndarray:
    """
    Sutherland-Hodgman clip of a polygon's rows to where ``column`` is non-negative, interpolating every column
        at crossings.
    """
    kept = []
    for current, following in zip(polygon, np.roll(polygon, -1, axis=0)):
        if current[column] >= 0:
            kept.append(current)
        if (current[column] >= 0) != (following[column] >= 0):
            t = current[column] / (current[column] - following[column])
            kept.append(current + t * (following - current))
    return np.array(kept)
