"""
First hit ray casting on an NVIDIA GPU with Warp, as an alternative to trimesh's Embree intersector.

Each ray returns the index of the first track triangle it hits, or -1 for a miss, matching what
`RayMeshIntersector.intersects_first` returns. Camera ray directions in the camera frame depend only on the
resolution and field of view, so they are uploaded once, and each frame only the camera pose is sent and the
rays are rotated on the GPU.
"""

import numpy as np
import warp as wp

MAX_RAY_DISTANCE = wp.constant(1.0e6)


@wp.kernel
def _cast_first_hits(
    track: wp.uint64,
    directions: wp.array(dtype=wp.vec3),
    camera_rotation: wp.mat33,
    camera_origin: wp.vec3,
    hits: wp.array(dtype=wp.int64),
):
    i = wp.tid()
    direction = camera_rotation * directions[i]
    hit = wp.int64(-1)
    query = wp.mesh_query_ray(track, camera_origin, direction, MAX_RAY_DISTANCE)
    if query.result:
        hit = wp.int64(query.face)
    hits[i] = hit


def _mesh(vertices: np.ndarray, faces: np.ndarray, device: str) -> wp.Mesh:
    return wp.Mesh(
        points=wp.array(vertices.astype(np.float32), dtype=wp.vec3, device=device),
        indices=wp.array(
            faces.astype(np.int32).flatten(), dtype=wp.int32, device=device
        ),
    )


class WarpRayCaster:
    def __init__(
        self,
        track_vertices: np.ndarray,
        track_faces: np.ndarray,
        camera_directions: np.ndarray,
        device: str = "cuda:0",
    ):
        wp.init()
        self._device = device
        self._track = _mesh(track_vertices, track_faces, device)
        self._directions = wp.array(
            camera_directions.astype(np.float32), dtype=wp.vec3, device=device
        )
        self._hits = wp.zeros(len(camera_directions), dtype=wp.int64, device=device)

    def cast(self, world_from_camera: np.ndarray) -> np.ndarray:
        """
        Triangle index of each camera ray's nearest hit, or -1 for a miss.
        """
        wp.launch(
            _cast_first_hits,
            dim=self._hits.shape[0],
            device=self._device,
            inputs=[
                self._track.id,
                self._directions,
                wp.mat33(world_from_camera[:3, :3].astype(np.float32)),
                wp.vec3(*world_from_camera[:3, 3].astype(np.float32)),
                self._hits,
            ],
        )
        return self._hits.numpy()
