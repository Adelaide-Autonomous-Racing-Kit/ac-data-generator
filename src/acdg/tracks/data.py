from dataclasses import dataclass
from typing import Dict, List, Optional

from acdg.tracks.constants import SEMANTIC_NAME_TO_ID


@dataclass
class LegalArea:
    """
    Where a track's legal driving area comes from in the game's track files, see acdg.tracks.legal_area.

    :param layout: The layout folder inside the game's track folder, or an empty string for a track with a
        single layout.
    :type layout: str
    :param surfaces: Surface keys from the layout's surfaces.ini that make up the track's main asphalt.
    :type surfaces: List[str]
    :param replaces_materials: Hand-made drivable materials the legal area replaces, removed from the scene
        when it is used.
    :type replaces_materials: List[str]
    :param edge_inset_m: How far inside the AI spline's edges the area stops. The edges lie on the outer edge
        of the white lines, so the default of a line's width ends the area at the lines' inner edge, which keeps
        road past a line from being labelled drivable on bends where the edges run wide.
    :type edge_inset_m: float
    """

    layout: str
    surfaces: List[str]
    replaces_materials: List[str]
    edge_inset_m: float = 0.3


@dataclass
class TrackData:
    """
    A data class to store track specific data.

    :param geometries_to_remove: A list of geometries to remove.
    :type geometries_to_remove: List[str]
    :param vertex_groups_to_modify: A list of vertex groups to modify.
    :type vertex_groups_to_modify: List[str]
    :param material_to_semantics: A dictionary mapping material names to
        semantic names.
    :type material_to_semantics: Dict[str, str]
    :param legal_area: Where to build the track's drivable area from in the
        game's track files, if supported.
    :type legal_area: Optional[LegalArea]
    """

    geometries_to_remove: List[str]
    vertex_groups_to_modify: List[str]
    material_to_semantics: Dict[str, str]
    legal_area: Optional[LegalArea] = None

    def __post_init__(self):
        """
        Creates a mapping between material names and semantic ids
        """
        self.material_to_id = {
            material: SEMANTIC_NAME_TO_ID[semantic_name]
            for material, semantic_name in self.material_to_semantics.items()
        }
