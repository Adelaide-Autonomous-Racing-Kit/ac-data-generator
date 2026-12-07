from pathlib import Path
from typing import Dict, Union

from acdg.utils.decode import (
    CAR_TABLE_CAR_DTYPE,
    CAR_TABLE_HEADER_DTYPE,
    CAR_TABLE_VERSION,
    STATE_DTYPES,
)
import cv2
import numpy as np
import yaml

STRING_KEYS = [
    "tyre_compound",
    "last_time",
    "best_time",
    "split",
    "current_time",
]


def load_yaml(filepath: str) -> Dict:
    """
    Loads a yaml file as a dictionary
    """
    with open(filepath) as file:
        yaml_dict = yaml.load(file, Loader=yaml.FullLoader)
    return yaml_dict


def load_game_state(filepath: str) -> Dict:
    """
    Loads recorded game state np.arrays as a dictionary of observations
        see acdg.game_capture.state.shared_memory.ac for a list of keys
    """
    with open(filepath, "rb") as file:
        data = file.read()
    return state_bytes_to_dict(data)


def state_bytes_to_dict(data: bytes) -> Dict:
    """
    Converts a game state np.arrays to a dictionary of observations
        see acdg.game_capture.state.shared_memory for a list of keys
    """
    state_array = np.frombuffer(data, STATE_DTYPES, count=1)
    state_dict = {key[0]: value for key, value in zip(STATE_DTYPES, state_array[0])}
    for string_key in STRING_KEYS:
        state_dict[string_key] = (
            state_dict[string_key].tobytes().decode("utf-16").rstrip("\x00")
        )
    return state_dict


def load_car_table(filepath: Union[Path, str]) -> np.ndarray:
    """
    Loads the car table recorded after the game state in a `.bin` file, see acdg.utils.decode. Recordings made
        without Custom Shaders Patch, or before the table existed, give an empty table.

    :param filepath: Path to the `.bin` file.
    :type filepath: Union[Path, str]
    :return: Structured array with fields index, transform (4x4, row vector convention), id and model.
    :rtype: np.ndarray
    """
    with open(filepath, "rb") as file:
        table = file.read()[np.dtype(STATE_DTYPES).itemsize :]
    car_dtype = np.dtype(CAR_TABLE_CAR_DTYPE)
    header_dtype = np.dtype(CAR_TABLE_HEADER_DTYPE)
    if len(table) < header_dtype.itemsize:
        return np.zeros(0, car_dtype)
    header = np.frombuffer(table, header_dtype, count=1)[0]
    if header["version"] != CAR_TABLE_VERSION:
        return np.zeros(0, car_dtype)
    return np.frombuffer(
        table, car_dtype, count=int(header["count"]), offset=header_dtype.itemsize
    )


def load_image(filepath: Union[Path, str]) -> np.array:
    """
    Loads an image from file.
    :param filepath: Path to image file to be loaded.
    :type filepath: Union[Path,str]
    :return: Image loaded as a numpy array.
    :rtype: np.array
    """
    if isinstance(filepath, Path):
        filepath = str(filepath)
    return cv2.imread(filepath)
