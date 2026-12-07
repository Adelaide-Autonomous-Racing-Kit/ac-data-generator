"""
Car poses from a game capture state, in the world frame the track mesh and camera use.
"""

import math
from typing import Dict

import numpy as np
from scipy.spatial.transform import Rotation


def get_car_rotation(state: Dict) -> Rotation:
    """
    Returns a scipy.spatial.transform.Rotation object representing the rotation
        of the car in the given game state dictionary. The world coordinate
        frame uses a -z forward convention that is accounted for by adding an
        additional pi radians to the captured heading.

    :param state: The game capture state dictionary.
    :type state: Dict
    :return: A scipy.spatial.transform.Rotation object representing the car's
        rotation.
    :rtype: scipy.spatial.transform.Rotation
    """
    r_x = Rotation.from_euler("X", state["pitch"], degrees=False)
    r_y = Rotation.from_euler("Y", -state["heading"] + math.pi, degrees=False)
    r_z = Rotation.from_euler("Z", state["roll"], degrees=False)
    return r_y * r_x * r_z


def get_car_transform(state: Dict) -> np.ndarray:
    """
    Returns the 4x4 transform from car coordinates to world coordinates for a game capture state, using the
        same rotation and -z forward correction as the camera offset in get_camera_location.

    :param state: The game capture state dictionary.
    :type state: Dict
    :return: Homogeneous world from car transform.
    :rtype: np.ndarray
    """
    z_flip = Rotation.from_euler("Y", math.pi, degrees=False)
    transform = np.eye(4)
    transform[:3, :3] = (get_car_rotation(state) * z_flip).as_matrix()
    transform[:3, 3] = [
        state["ego_location_x"],
        state["ego_location_y"],
        state["ego_location_z"],
    ]
    return transform
