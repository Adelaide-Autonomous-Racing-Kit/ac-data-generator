from dataclasses import dataclass
from typing import Tuple

import numpy as np

VOID_TRAIN_ID = 255
"""Train id of the void class, the ignore index in the uint8 label maps."""


@dataclass
class ClassInformation:
    name: str
    train_id: int
    colour: Tuple[int]


SEMANTIC_CLASSES = [
    ClassInformation("drivable", 0, (0, 255, 249)),
    ClassInformation("road", 1, (84, 84, 84)),
    ClassInformation("curb", 2, (255, 119, 51)),
    ClassInformation("track_limit", 3, (255, 255, 255)),
    ClassInformation("sand", 4, (255, 255, 0)),
    ClassInformation("grass", 5, (170, 255, 128)),
    ClassInformation("vehicle", 6, (255, 42, 0)),
    ClassInformation("structure", 7, (153, 153, 255)),
    ClassInformation("people", 8, (255, 179, 204)),
    ClassInformation("vegetation", 9, (0, 255, 238)),
    ClassInformation("carpet", 10, (0, 102, 17)),
    ClassInformation("water", 11, (0, 0, 255)),
    ClassInformation("ego_vehicle", 12, (255, 0, 255)),
    ClassInformation("void", VOID_TRAIN_ID, (0, 0, 0)),
]

SEMANTIC_NAME_TO_COLOUR = {info.name: info.colour for info in SEMANTIC_CLASSES}
SEMANTIC_NAME_TO_ID = {info.name: info.train_id for info in SEMANTIC_CLASSES}

COLOUR_LIST = np.asarray(
    [info.colour for info in sorted(SEMANTIC_CLASSES, key=lambda x: x.train_id)],
    dtype=np.uint8,
)

TRAIN_ID_LIST = np.asarray(
    [info.train_id for info in sorted(SEMANTIC_CLASSES, key=lambda x: x.train_id)],
    dtype=np.uint8,
)
