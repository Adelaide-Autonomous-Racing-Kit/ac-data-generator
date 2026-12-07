"""
Reads the triangle geometry of an Assetto Corsa kn5 model, in the model's own frame.

A kn5 file holds textures, then materials, then a node tree. Dummy nodes carry a 4x4 transform stored row major
with the translation in the last row, so points transform as row vectors, and a node's world transform is its
own transform followed by its parents'. Mesh nodes have no transform of their own; their vertices are in the
frame of their parent chain. Skinned meshes (class 3) are read in their bind pose.
"""

from __future__ import annotations

from dataclasses import dataclass, field
import struct

import numpy as np

VERTEX_BYTES = 44
SKINNED_EXTRA_BYTES = 32


@dataclass
class Kn5Mesh:
    name: str
    material: str
    vertices: np.ndarray
    faces: np.ndarray
    is_visible: bool
    is_renderable: bool


@dataclass
class Kn5Model:
    meshes: list[Kn5Mesh] = field(default_factory=list)

    def concatenated(self, exclude=lambda mesh: False) -> tuple[np.ndarray, np.ndarray]:
        vertices, faces, offset = [], [], 0
        for mesh in self.meshes:
            if exclude(mesh):
                continue
            vertices.append(mesh.vertices)
            faces.append(mesh.faces + offset)
            offset += len(mesh.vertices)
        return np.concatenate(vertices), np.concatenate(faces)


class _Reader:
    def __init__(self, data: bytes):
        self.data, self.pos = data, 0

    def take(self, fmt: str):
        values = struct.unpack_from(fmt, self.data, self.pos)
        self.pos += struct.calcsize(fmt)
        return values

    def int(self) -> int:
        return self.take("<i")[0]

    def byte(self) -> int:
        return self.take("<B")[0]

    def string(self) -> str:
        length = self.int()
        text = self.data[self.pos : self.pos + length].decode("utf-8", "replace")
        self.pos += length
        return text

    def array(self, dtype, count: int) -> np.ndarray:
        out = np.frombuffer(self.data, dtype=dtype, count=count, offset=self.pos)
        self.pos += out.nbytes
        return out


def load_kn5(path) -> Kn5Model:
    reader = _Reader(open(path, "rb").read())
    if reader.data[:6] != b"sc6969":
        raise ValueError(f"{path} is not a kn5 file")
    reader.pos = 6
    if reader.int() > 5:
        reader.int()
    _skip_textures(reader)
    materials = _read_material_names(reader)
    model = Kn5Model()
    _read_node(reader, np.eye(4), materials, model)
    if reader.pos != len(reader.data):
        raise ValueError(f"parsed {reader.pos} of {len(reader.data)} bytes")
    return model


def _skip_textures(reader: _Reader):
    for _ in range(reader.int()):
        reader.int()
        reader.string()
        size = reader.int()
        reader.pos += size


def _read_material_names(reader: _Reader) -> list:
    names = []
    for _ in range(reader.int()):
        names.append(reader.string())
        reader.string()
        reader.pos += 1 + 1 + 4
        for _ in range(reader.int()):
            reader.string()
            reader.pos += 40
        for _ in range(reader.int()):
            reader.string()
            reader.int()
            reader.string()
    return names


def _read_mesh_body(
    reader: _Reader, vertex_bytes: int, name: str, transform: np.ndarray, materials
) -> tuple:
    vertex_count = reader.int()
    raw = reader.array(np.uint8, vertex_count * vertex_bytes).reshape(
        vertex_count, vertex_bytes
    )
    positions = (
        raw[:, :12].copy().view(np.float32).reshape(vertex_count, 3).astype(np.float64)
    )
    faces = reader.array(np.uint16, reader.int()).astype(np.int64).reshape(-1, 3)
    material = materials[reader.int()]
    homogeneous = np.hstack([positions, np.ones((vertex_count, 1))])
    return material, (homogeneous @ transform)[:, :3], faces


def _read_node(reader: _Reader, parent: np.ndarray, materials, model: Kn5Model):
    node_class = reader.int()
    name = reader.string()
    children = reader.int()
    reader.byte()
    transform = parent
    if node_class == 1:
        local = np.array(reader.take("<16f"), dtype=np.float64).reshape(4, 4)
        transform = local @ parent
    elif node_class == 2:
        _, is_visible, _ = reader.take("<3B")
        material, vertices, faces = _read_mesh_body(
            reader, VERTEX_BYTES, name, parent, materials
        )
        reader.pos += 4 + 4 + 4 + 16
        is_renderable = reader.byte()
        model.meshes.append(
            Kn5Mesh(
                name, material, vertices, faces, bool(is_visible), bool(is_renderable)
            )
        )
    elif node_class == 3:
        _, is_visible, _ = reader.take("<3B")
        for _ in range(reader.int()):
            reader.string()
            reader.pos += 64
        material, vertices, faces = _read_mesh_body(
            reader, VERTEX_BYTES + SKINNED_EXTRA_BYTES, name, parent, materials
        )
        reader.pos += 4 + 4 + 8
        model.meshes.append(
            Kn5Mesh(name, material, vertices, faces, bool(is_visible), True)
        )
    else:
        raise ValueError(f"unsupported node class {node_class} ({name})")
    for _ in range(children):
        _read_node(reader, transform, materials, model)
