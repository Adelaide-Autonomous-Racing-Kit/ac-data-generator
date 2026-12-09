"""
Finds which camera rays hit the road inside a track's legal area (see acdg.tracks.legal_area), so their pixels can
be labelled drivable.

The legal area is not placed in the scene. To win the ray cast against the road it lies on, a mesh would have to
be raised above it, and from a camera about a metre up, a surface raised by a few centimetres appears closer by
roughly distance x height / camera height, around half a metre at 20 m, which misplaces its edges. Instead the
scene is cast as it is, and each hit on a road triangle is tested against the legal area's footprint with a short
vertical ray through the hit point. Other classes, such as white lines, kerbs and grass, are never relabelled.
"""

from pathlib import Path
from typing import Optional

import numpy as np
import trimesh

PROBE_HEIGHT_M = 0.5
"""How far above and below a hit the legal area is searched for. It keeps a road on a bridge over the track, or
under it, from matching the legal area at a different level."""


class LegalAreaFootprint:
    """
    Tests ray hits on the track against a legal area mesh.

    :param legal_area_mesh: Path to the legal area mesh written by acdg.tracks.legal_area.
    :type legal_area_mesh: Path
    :param track: The track's collision mesh, whose triangle indices the ray caster returns.
    :type track: trimesh.Trimesh
    :param triangle_is_road: Whether each track triangle belongs to the road class.
    :type triangle_is_road: np.ndarray
    """

    def __init__(
        self,
        legal_area_mesh: Path,
        track: trimesh.Trimesh,
        triangle_is_road: np.ndarray,
    ):
        mesh = trimesh.load(legal_area_mesh, force="mesh", process=False)
        self._intersector = trimesh.ray.ray_pyembree.RayMeshIntersector(mesh)
        self._corners = track.vertices[track.faces[:, 0]]
        self._normals = track.face_normals
        self._is_road = triangle_is_road

    def contains(
        self,
        triangles: np.ndarray,
        origins: Optional[np.ndarray],
        directions: Optional[np.ndarray],
        locations: Optional[np.ndarray] = None,
    ) -> np.ndarray:
        """
        Whether each hit is on a road triangle inside the legal area.

        :param triangles: Triangle index of each hit, -1 for a miss; indices past the track's belong to dynamic
            objects.
        :type triangles: np.ndarray
        :param origins: Origin of each hit's ray, used when locations are not given.
        :type origins: Optional[np.ndarray]
        :param directions: Direction of each hit's ray, used when locations are not given.
        :type directions: Optional[np.ndarray]
        :param locations: Each hit's location, when the ray caster returned them.
        :type locations: Optional[np.ndarray]
        :return: A boolean per hit.
        :rtype: np.ndarray
        """
        is_track = (triangles >= 0) & (triangles < len(self._is_road))
        on_road = np.zeros(len(triangles), dtype=bool)
        on_road[is_track] = self._is_road[triangles[is_track]]
        hits = np.nonzero(on_road)[0]
        if locations is None:
            points = self._hit_points(triangles[hits], origins[hits], directions[hits])
        else:
            points = locations[hits]
        inside = np.zeros(len(triangles), dtype=bool)
        inside[hits[self._is_inside(points)]] = True
        return inside

    def _hit_points(
        self, triangles: np.ndarray, origins: np.ndarray, directions: np.ndarray
    ) -> np.ndarray:
        """
        Where each ray meets the plane of the triangle it hit.
        """
        normals = self._normals[triangles]
        to_plane = np.einsum("nd,nd->n", self._corners[triangles] - origins, normals)
        distance = to_plane / np.einsum("nd,nd->n", directions, normals)
        return origins + distance[:, None] * directions

    def _is_inside(self, points: np.ndarray) -> np.ndarray:
        """
        Whether the legal area lies within PROBE_HEIGHT_M above or below each point.
        """
        inside = np.zeros(len(points), dtype=bool)
        if not len(points):
            return inside
        starts = points + np.array([0.0, PROBE_HEIGHT_M, 0.0])
        down = np.tile([0.0, -1.0, 0.0], (len(points), 1))
        found, rays, _ = self._intersector.intersects_location(
            starts, down, multiple_hits=False
        )
        is_near = np.abs(found[:, 1] - points[rays, 1]) <= PROBE_HEIGHT_M
        inside[rays[is_near]] = True
        return inside
