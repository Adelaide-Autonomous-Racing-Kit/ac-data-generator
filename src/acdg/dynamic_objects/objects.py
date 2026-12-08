"""
Objects that move between frames, added to the scene at their recorded pose before rays are cast.

Sources, listed in the config under `dynamic_objects`:

- `ego_vehicle`: the recording car's own 3D model, from `car_model_path` (the car's main kn5), offset from the
  car's recorded position by its `GRAPHICS_OFFSET` from car.ini and posed from the recorded state, labelled
  `ego_vehicle` so it can be told apart from, or ignored separately to, other cars.
- `vehicles`: every other car in the session, labelled `vehicle`. Their poses and types come from the car table
  that ACI records after the state in each `.bin` when Custom Shaders Patch runs the AARKCars app; each car is
  posed with its recorded model transform, and its model is read from `car_models_path/<car id>/<model file>`.
  Recordings without a car table (made without Custom Shaders Patch) cannot use this source.

Damage meshes (`DAMAGE_*`) are left out of every car: the game only shows them once a car is damaged.

Models are loaded once and instanced each frame. Ray casters index a hit on a model's triangle after all of the
track's triangles, models in the order of `models`, so the generators extend their triangle to class map with
`triangle_ids`. A car's instance id is its index in the session plus one, so the player's car (index 0) is 1,
and 0 marks pixels with no car.
"""

from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List

from acdg.cars import CAR_DATA
from acdg.cars.pose import get_car_transform
from acdg.dynamic_objects.kn5 import load_kn5
from acdg.tracks.constants import SEMANTIC_NAME_TO_ID
from acdg.utils.load import load_car_table
from acdg.utils.records import get_sample_list
import numpy as np

SOURCES = ("ego_vehicle", "vehicles")
HIDDEN_MESH_PREFIXES = ("DAMAGE_",)


@dataclass
class ObjectModel:
    name: str
    vertices: np.ndarray
    faces: np.ndarray
    train_id: int


@dataclass
class Instance:
    model: int
    world_from_object: np.ndarray
    instance_id: int


def load_vehicle_model(model_path: Path, offset=(0.0, 0.0, 0.0)):
    model = load_kn5(model_path)
    vertices, faces = model.concatenated(
        exclude=lambda mesh: mesh.name.startswith(HIDDEN_MESH_PREFIXES)
    )
    return vertices + np.asarray(offset), faces


class DynamicObjects:
    def __init__(self, config: Dict, recording_path: Path):
        sources = config.get("dynamic_objects", [])
        unknown = set(sources) - set(SOURCES)
        if unknown:
            raise ValueError(
                f"unknown dynamic_objects {sorted(unknown)}, choose from {SOURCES}"
            )
        self.models: List[ObjectModel] = []
        self._ego_model = None
        self._vehicle_models = {}
        if "ego_vehicle" in sources:
            self._ego_model = self._add_ego_model(config)
        if "vehicles" in sources:
            self._add_vehicle_models(config, recording_path)

    @property
    def needs_car_table(self) -> bool:
        return bool(self._vehicle_models)

    def triangle_ids(self) -> np.ndarray:
        """Semantic id of every model triangle, in the order ray casters index them."""
        ids = [np.full(len(m.faces), m.train_id, dtype=np.uint8) for m in self.models]
        return np.concatenate(ids) if ids else np.zeros(0, dtype=np.uint8)

    def instances(self, state: Dict, car_table: np.ndarray) -> List[Instance]:
        instances = []
        if self._ego_model is not None:
            instances.append(Instance(self._ego_model, get_car_transform(state), 1))
        if self._vehicle_models:
            for car in car_table[car_table["index"] > 0]:
                model = self._vehicle_models[
                    (car["id"].decode(), car["model"].decode())
                ]
                world_from_object = np.asarray(car["transform"], dtype=np.float64).T
                instances.append(
                    Instance(model, world_from_object, int(car["index"]) + 1)
                )
        return instances

    def _add_model(
        self, name: str, vertices: np.ndarray, faces: np.ndarray, class_name: str
    ) -> int:
        self.models.append(
            ObjectModel(name, vertices, faces, SEMANTIC_NAME_TO_ID[class_name])
        )
        return len(self.models) - 1

    def _add_ego_model(self, config: Dict) -> int:
        car = CAR_DATA[config["car_name"]]
        vertices, faces = load_vehicle_model(
            Path(config["car_model_path"]), car.graphics_offset_xyz
        )
        return self._add_model("ego_vehicle", vertices, faces, "ego_vehicle")

    def _add_vehicle_models(self, config: Dict, recording_path: Path):
        """
        The cars in a session do not change, so their types are read from the first record's car table.
        """
        first = recording_path / f"{get_sample_list(recording_path)[0]}.bin"
        table = load_car_table(first)
        if len(table) == 0:
            raise ValueError(
                f"{first} has no car table: dynamic object `vehicles` needs a recording made with Custom Shaders "
                "Patch running the AARKCars app"
            )
        models_root = Path(config["car_models_path"])
        others = table[table["index"] > 0]
        for car_id, model_file in sorted(
            {(c["id"].decode(), c["model"].decode()) for c in others}
        ):
            vertices, faces = load_vehicle_model(models_root / car_id / model_file)
            self._vehicle_models[(car_id, model_file)] = self._add_model(
                car_id, vertices, faces, "vehicle"
            )
