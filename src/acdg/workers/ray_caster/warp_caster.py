"""
First hit ray casting on an NVIDIA GPU with Warp, as an alternative to trimesh's Embree intersector.

The track is a static mesh. Dynamic object models (`acdg.dynamic_objects`) are separate meshes in their own
frames, each built once, and every instance of a model is placed per frame by testing each ray against the model
in that instance's frame, so any number of cars share one copy of each car model. A ray returns the triangle
index of its nearest hit across the track and all instances, with model triangles indexed after the track's,
or -1 for a miss, matching what `RayMeshIntersector.intersects_first` returns for the track alone; it also
returns the instance id of the car it hit, or 0.

Camera ray directions in the camera frame depend only on the resolution and field of view, so they are uploaded
once, and each frame only the camera pose and instance poses are sent and the rays are rotated on the GPU.
"""

from typing import List

import numpy as np
import warp as wp

MAX_RAY_DISTANCE = wp.constant(1.0e6)


@wp.kernel
def _cast_first_hits(
    track: wp.uint64,
    directions: wp.array(dtype=wp.vec3),
    camera_rotation: wp.mat33,
    camera_origin: wp.vec3,
    instance_meshes: wp.array(dtype=wp.uint64),
    object_from_world_rotation: wp.array(dtype=wp.mat33),
    object_from_world_translation: wp.array(dtype=wp.vec3),
    instance_index_offset: wp.array(dtype=wp.int64),
    instance_ids: wp.array(dtype=wp.int32),
    hits: wp.array(dtype=wp.int64),
    hit_instances: wp.array(dtype=wp.int32),
):
    i = wp.tid()
    direction = camera_rotation * directions[i]
    nearest = MAX_RAY_DISTANCE
    hit = wp.int64(-1)
    hit_instance = wp.int32(0)
    query = wp.mesh_query_ray(track, camera_origin, direction, nearest)
    if query.result:
        nearest = query.t
        hit = wp.int64(query.face)
    for k in range(instance_meshes.shape[0]):
        rotation = object_from_world_rotation[k]
        origin = rotation * camera_origin + object_from_world_translation[k]
        instance_query = wp.mesh_query_ray(
            instance_meshes[k], origin, rotation * direction, nearest
        )
        if instance_query.result and instance_query.t < nearest:
            nearest = instance_query.t
            hit = instance_index_offset[k] + wp.int64(instance_query.face)
            hit_instance = instance_ids[k]
    hits[i] = hit
    hit_instances[i] = hit_instance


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
        models: List[tuple],
        device: str = "cuda:0",
    ):
        wp.init()
        self._device = device
        self._track = _mesh(track_vertices, track_faces, device)
        self._models = [_mesh(vertices, faces, device) for vertices, faces in models]
        self._model_offsets = np.cumsum(
            [len(track_faces)] + [len(faces) for _, faces in models]
        )[:-1]
        self._directions = wp.array(
            camera_directions.astype(np.float32), dtype=wp.vec3, device=device
        )
        self._hits = wp.zeros(len(camera_directions), dtype=wp.int64, device=device)
        self._hit_instances = wp.zeros(
            len(camera_directions), dtype=wp.int32, device=device
        )

    def cast(self, world_from_camera: np.ndarray, instances: List) -> tuple:
        """
        Triangle index of each camera ray's nearest hit (-1 for a miss) and the instance id of the object it hit
            (0 for the track or a miss), for `acdg.dynamic_objects.Instance` poses.
        """
        object_from_world = [
            np.linalg.inv(instance.world_from_object) for instance in instances
        ]
        rotations = np.array(
            [t[:3, :3] for t in object_from_world], dtype=np.float32
        ).reshape(-1, 3, 3)
        translations = np.array(
            [t[:3, 3] for t in object_from_world], dtype=np.float32
        ).reshape(-1, 3)
        device = self._device
        wp.launch(
            _cast_first_hits,
            dim=self._hits.shape[0],
            device=device,
            inputs=[
                self._track.id,
                self._directions,
                wp.mat33(world_from_camera[:3, :3].astype(np.float32)),
                wp.vec3(*world_from_camera[:3, 3].astype(np.float32)),
                wp.array(
                    [self._models[i.model].id for i in instances],
                    dtype=wp.uint64,
                    device=device,
                ),
                wp.array(rotations, dtype=wp.mat33, device=device),
                wp.array(translations, dtype=wp.vec3, device=device),
                wp.array(
                    [self._model_offsets[i.model] for i in instances],
                    dtype=wp.int64,
                    device=device,
                ),
                wp.array(
                    [i.instance_id for i in instances], dtype=wp.int32, device=device
                ),
                self._hits,
                self._hit_instances,
            ],
        )
        return self._hits.numpy(), self._hit_instances.numpy()
