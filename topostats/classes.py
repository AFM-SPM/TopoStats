"""Define custom classes for TopoStats."""

from __future__ import annotations

import logging
import re
from copy import deepcopy
from pathlib import Path
from typing import Any, Literal

import matplotlib.pyplot as plt
import numpy as np
import numpy.typing as npt
from matplotlib.ticker import FuncFormatter
from pydantic import BaseModel, ConfigDict, Field, computed_field, field_validator
from pydantic.dataclasses import dataclass

from topostats.logs.logs import LOGGER_NAME
from topostats.statistics import image_statistics
from topostats.utils import update_background_class

LOGGER = logging.getLogger(LOGGER_NAME)

# pylint: disable=too-many-instance-attributes
# pylint: disable=too-many-arguments
# pylint: disable=too-many-positional-arguments
# pylint: disable=too-many-instance-attributes
# pylint: disable=too-many-lines
# F811 - redefined-while-unused : we disable this as we want to have getter/setter methods for each attribute
# ruff: noqa: F811


class TopoStatsBaseModel(BaseModel):
    """Base class for TopoStats classes."""

    # Allow numpy arrays to be used as fields
    model_config = ConfigDict(
        arbitrary_types_allowed=True,
    )


class Defect(TopoStatsBaseModel):
    """
    A class to represent a defect in a trace.

    Attributes
    ----------
    start_index : int
        The index of the first point of the defect.
    end_index : int
        The index of the last point of the defect.
    length_nm : float
        The length of the defect in nanometres.
    position_along_trace_nm : float
        The position of the defect along the trace in nanometres.
    total_turn_radians : tuple[float, float]
        The total turn of the defect in radians, as a tuple of (total_left_turn, total_right_turn).
    """

    start_index: int
    end_index: int
    length_nm: float
    position_along_trace_nm: float
    total_turn_radians: tuple[float, float]
    depth_nm: float
    volume_nm3: float


class Gap(TopoStatsBaseModel):
    """
    A class to represent a gap between defects in a trace.

    Attributes
    ----------
    start_index : int
        The index of the first point of the gap.
    end_index : int
        The index of the last point of the gap.
    length_nm : float
        The length of the gap in nanometres.
    position_along_trace_nm : float
        The position of the gap along the trace in nanometres.
    total_turn_radians : tuple[float, float]
        The total turn of the gap in radians, as a tuple of (total_left_turn, total_right_turn).
    """

    start_index: int
    end_index: int
    length_nm: float
    position_along_trace_nm: float
    total_turn_radians: tuple[float, float]
    depth_nm: float
    volume_nm3: float


class OrderedDefectGapList(TopoStatsBaseModel):
    """A class to represent an ordered list of defects and gaps in a trace."""

    defect_gap_list: list[Defect | Gap] = Field(default_factory=list)

    def sort_defect_gap_list(self) -> None:
        """Sort the defect_gap_list by start_index."""
        self.defect_gap_list.sort(key=lambda x: x.start_index)

    def model_post_init(self, __context: Any) -> None:
        """Ensure that the defect_gap_list is ordered by start_index."""
        self.sort_defect_gap_list()

    @field_validator("defect_gap_list", mode="before")
    def _copy_defect_gap_list(cls, v: list[Defect | Gap]) -> list[Defect | Gap]:
        """Make a deep copy of the defect_gap_list to ensure the original isn't edited."""
        return deepcopy(v)

    def add_item(self, item: Defect | Gap) -> None:
        """Add a defect or gap to the defect_gap_list and sort it."""
        self.defect_gap_list.append(item)
        self.sort_defect_gap_list()

    def __eq__(self, other: object) -> bool:
        """Check if two OrderedDefectGapList instances are equal, with floating point tolerance."""
        if not isinstance(other, OrderedDefectGapList):
            return False

        if len(self.defect_gap_list) != len(other.defect_gap_list):
            return False

        # compare each item with floating point tolerance
        for self_item, other_item in zip(self.defect_gap_list, other.defect_gap_list):
            if not isinstance(self_item, type(other_item)):
                return False

            # Check if start and end indices are equal
            if self_item.start_index != other_item.start_index or self_item.end_index != other_item.end_index:
                return False

            # Lengths approximately equal
            if not np.isclose(self_item.length_nm, other_item.length_nm, atol=1e-6):
                return False

            # position along trace
            if not np.isclose(self_item.position_along_trace_nm, other_item.position_along_trace_nm, atol=1e-6):
                return False

            # total turn radians
            if not (
                np.isclose(self_item.total_turn_radians[0], other_item.total_turn_radians[0], atol=1e-6)
                and np.isclose(self_item.total_turn_radians[1], other_item.total_turn_radians[1], atol=1e-6)
            ):
                return False

        return True


class MoleculeDefectData(TopoStatsBaseModel):
    """Data object to hold defect and gap data for a molecule."""

    ordered_defects_and_gaps: OrderedDefectGapList

    @computed_field
    @property
    def num_defects(self) -> int:
        """Calculate the number of defects."""
        return sum(isinstance(item, Defect) for item in self.ordered_defects_and_gaps.defect_gap_list)

    @computed_field
    @property
    def num_gaps(self) -> int:
        """Calculate the number of gaps."""
        return sum(isinstance(item, Gap) for item in self.ordered_defects_and_gaps.defect_gap_list)

    @computed_field
    @property
    def defect_lengths_nm(self) -> list[float]:
        """Get a list of the lengths of the defects in nanometres."""
        return [
            defect_or_gap.length_nm
            for defect_or_gap in self.ordered_defects_and_gaps.defect_gap_list
            if isinstance(defect_or_gap, Defect)
        ]


class MoleculeData(TopoStatsBaseModel):
    """Data obbject to hold data and statistics pertaining to molecules."""

    molecule_number: int
    ordered_coords_heights: npt.NDArray[np.float64]
    spline_coords_heights: npt.NDArray[np.float64]
    spline_coords_px: npt.NDArray[np.float64]
    ordered_coords_px: npt.NDArray[np.float64]
    curvature_data: MoleculeCurvatureStats | None = None
    pixel_to_nm_scaling: float
    unique_grain_id: str
    curvature_defect_data: MoleculeDefectData | None = None
    height_defect_data: MoleculeDefectData | None = None
    smoothed_spline_coords_heights: npt.NDArray[np.float64] | None = None
    circular: bool

    @computed_field
    @property
    def spline_coords_nm(self) -> npt.NDArray[np.float64]:
        """Get the spline coordinates in nanometres."""
        return self.spline_coords_px * self.pixel_to_nm_scaling

    @computed_field
    @property
    def distances_between_points_nm(self) -> npt.NDArray[np.float64]:
        """Get the distances between points in nanometres."""
        distances_nm: list[float] = []
        for index in range(len(self.spline_coords_nm)):
            if index == 0:
                if not self.circular:
                    distances_nm.append(0.0)
                    continue
            point = self.spline_coords_nm[index]
            previous_point = self.spline_coords_nm[index - 1]
            distance_nm = float(np.linalg.norm(point - previous_point))
            distances_nm.append(distance_nm)
        return np.array(distances_nm)

    @computed_field
    @property
    def cumulative_distances_between_points_nm(self) -> npt.NDArray[np.float64]:
        """Get the cumulative distances between points in nanometres."""
        return np.cumsum(self.distances_between_points_nm)


@dataclass
class GrainQAResult:
    """
    Dataclass for storing the results of grain QA.

    Attributes
    ----------
    status : Literal["pass", "fail", "not_run"]
        The status of the grain QA.
    reason : str
        The reason for the grain QA result.
    """

    status: Literal["pass", "fail", "not_run"] = "not_run"
    reason: str = ""


class GrainCrop:
    """
    Class for storing the crops of grains.

    Parameters
    ----------
    image : npt.NDArray[np.float32]
        2-D Numpy array of the cropped image.
    mask : npt.NDArray[np.bool_]
        3-D Numpy tensor of the cropped mask.
    padding : tuple[int, int, int, int]
        The padding (blank area) surrounding the grain in the crop, in the order (min_row, min_col, max_row, max_col).
    bbox : tuple[int, int, int, int]
        Bounding box of the crop including padding.
    pixel_to_nm_scaling : float
        Pixel to nanometre scaling factor for the crop.
    thresholds : list[float]
        Thresholds used to find the grain.
    filename : str
        Filename of the image from which the crop was taken.
    threshold_idx : int
        Index of the threshold used.
    skeleton : npt.NDArray[np.bool_]
        3-D Numpy tensor of the skeletonised mask.
    convolved_skeleton : npt.NDArray[np.int32] | None = None
        2-D Numpy array of the convolved skeleton.
    stats : dict[int, dict[int, Any]] | None
        Dictionary of grain statistics.
    disordered_trace : DisorderedTrace
        A disordered trace for the grain.
    nodes : dict[str, Node]
        Dictionary of grain nodes.
    ordered_trace : OrderedTrace
        An ordered trace for the grain.
    threshold_method : str
        Threshold method used to find grains.
    """

    def __init__(  # pylint: disable=too-many-locals
        self,
        image: npt.NDArray[np.float32],
        mask: npt.NDArray[np.bool_],
        padding: tuple[int, int, int, int],
        bbox: tuple[int, int, int, int],
        pixel_to_nm_scaling: float,
        grain_position_x_nm: float,
        grain_position_y_nm: float,
        thresholds: list[float],
        filename: str,
        threshold_idx: int,
        skeleton: npt.NDArray[np.bool_] | None = None,
        convolved_skeleton: npt.NDArray[np.int32] | None = None,
        stats: dict[int, dict[int, Any]] | None = None,
        disordered_trace: DisorderedTrace | None = None,
        nodes: dict[str, Node] | None = None,
        ordered_trace: OrderedTrace | None = None,
        threshold_method: str | None = None,
        molecules: dict[int, MoleculeData] | None = None,
    ):
        """
        Initialise the class.

        Parameters
        ----------
        image : npt.NDArray[np.float32]
            2-D Numpy array of the cropped image.
        mask : npt.NDArray[np.bool_]
            3-D Numpy tensor of the cropped mask.
        padding : tuple[int, int, int, int]
            The padding (blank area) surrounding the grain in the crop, in the order (min_row, min_col, max_row, max_col).
        bbox : tuple[int, int, int, int]
            Bounding box of the crop including padding.
        pixel_to_nm_scaling : float
            Pixel to nanometre scaling factor for the crop.
        grain_position_x_nm : float
            The x-coordinate of the grain's position in nanometres.
        grain_position_y_nm : float
            The y-coordinate of the grian's position in nanometres.
        thresholds : list[float]
            A list of thresholds used to identify the grain.
        filename : str
            Filename of the image from which the crop was taken.
        threshold_idx : int
            Index of the threshold used (from the thresholds list).
        skeleton : npt.NDArray[np.bool_]
            3-D Numpy tensor of the skeletonised mask.
        convolved_skeleton : npt.NDArray[np.int32] | None = None
            2-D Numpy array of the convolved skeleton.
        stats : dict[str, int | float] | None
            Dictionary of grain statistics.
        disordered_trace : DisorderedTrace
            A disordered trace for the current grain.
        nodes : dict[int, Node] | None
            Grain nodes.
        ordered_trace : OrderedTrace | None
            An ordered trace for the grain.
        threshold_method : str
            Threshold method used to find grains.
        molecules : dict[int, Molecule] | None
            A collection of Molecule objects for this grain.
        """
        self.grain_position_x_nm = grain_position_x_nm
        self.grain_position_y_nm = grain_position_y_nm
        centroid_rounded_to_nearest_5nm = (round(grain_position_x_nm / 5) * 5, round(grain_position_y_nm / 5) * 5)
        self.unique_grain_id = (
            f"{filename}_{int(centroid_rounded_to_nearest_5nm[0])}_x_{int(centroid_rounded_to_nearest_5nm[1])}_y"
        )
        self.padding = padding
        self.image = image
        # This part of the constructor must go after padding since the setter
        # for mask requires the padding.
        self.mask = mask
        self.bbox = bbox
        self.pixel_to_nm_scaling = pixel_to_nm_scaling
        self.thresholds = thresholds
        self.filename = filename
        self.threshold_idx = threshold_idx
        self.stats: dict[str, Any] | None = {} if stats is None else stats
        self.skeleton: npt.NDArray[np.bool_] | None = skeleton
        self.convolved_skeleton: npt.NDArray[np.int32] | None = convolved_skeleton
        self.disordered_trace: DisorderedTrace | None = disordered_trace
        if nodes is None:
            self.nodes = {}
        else:
            self.nodes: dict[str, Node] = nodes
        self.ordered_trace: OrderedTrace | None = ordered_trace
        self.threshold_method: str | None = threshold_method
        self.molecules = {} if molecules is None else molecules
        self.grain_qa_result: GrainQAResult = GrainQAResult()

    def __eq__(self, other: object) -> bool:
        """
        Check if two GrainCrop objects are equal.

        Parameters
        ----------
        other : object
            Object to compare to.

        Returns
        -------
        bool
            True if the objects are equal, False otherwise.
        """
        if not isinstance(other, GrainCrop):
            return False
        return (
            np.array_equal(self.image, other.image)
            and np.array_equal(self.mask, other.mask)
            and self.padding == other.padding
            and self.bbox == other.bbox
            and self.pixel_to_nm_scaling == other.pixel_to_nm_scaling
            and self.thresholds == other.thresholds
            and self.filename == other.filename
            and self.threshold_idx == other.threshold_idx
            and self.stats == other.stats
            and np.array_equal(self.skeleton, other.skeleton)
            and self.convolved_skeleton == other.convolved_skeleton
            and self.disordered_trace == other.disordered_trace
            and self.nodes == other.nodes
            and self.ordered_trace == other.ordered_trace
            and self.threshold_method == other.threshold_method
        )

    def __str__(self) -> str:
        """
        Representation function for useful statistics for the class.

        Returns
        -------
        str
            Set of formatted statistics on matched branches.
        """
        skeleton_shape = None if self.skeleton is None else self.skeleton.shape
        n_nodes = None if self.nodes is None else len(self.nodes)
        return (
            f"filename : {self.filename}\n"
            f"image shape : {self.image.shape}\n"
            f"skeleton shape : {skeleton_shape}\n"
            f"mask shape : {self.mask.shape}\n"
            f"padding : {self.padding}\n"
            f"thresholds : {self.thresholds}\n"
            f"threshold method : {self.threshold_method}\n"
            f"threshold index : {self.threshold_idx}\n"
            f"bounding box coords : {self.bbox}\n"
            f"pixel to nm scaling : {self.pixel_to_nm_scaling}\n"
            f"number of nodes : {n_nodes}"
        )

    @property
    def image(self) -> npt.NDArray[np.floating]:
        """
        Getter for the ``image`` attribute.

        Returns
        -------
        npt.NDArray
            Numpy array of the image.
        """
        return self._image

    @image.setter
    def image(self, value: npt.NDArray[np.floating]):
        """
        Setter for the ``image`` attribute.

        Parameters
        ----------
        value : npt.NDArray
            Numpy array of the image.

        Raises
        ------
        ValueError
            If the image is not square.
        """
        if value.shape[0] != value.shape[1]:
            raise ValueError(f"Image is not square: {value.shape}")
        self._image = value

    @property
    def mask(self) -> npt.NDArray[np.bool_]:
        """
        Getter for the ``mask`` attribute.

        Returns
        -------
        npt.NDArray[np.bool_]
            Numpy array of the mask.
        """
        return self._mask

    @mask.setter
    def mask(self, value: npt.NDArray[np.bool_]) -> None:
        """
        Setter for the ``mask`` attribute.

        Parameters
        ----------
        value : npt.NDArray
            Numpy array of the ``mask`` attribute.

        Raises
        ------
        ValueError
            If the mask dimensions do not match the image.
        """
        if value.shape[0] != self.image.shape[0] or value.shape[1] != self.image.shape[1]:
            raise ValueError(f"Mask dimensions do not match image: {value.shape} vs {self.image.shape}")
        # Ensure that the padding region is blank, set it to be blank if not
        try:
            for class_index in range(1, value.shape[2]):
                class_mask = value[:, :, class_index]

                padded_region_top = class_mask[: self.padding[0], :]
                padded_region_bottom = class_mask[-self.padding[2] :, :]
                padded_region_left = class_mask[:, : self.padding[1]]
                padded_region_right = class_mask[:, -self.padding[3] :]
                if (
                    np.any(padded_region_top)
                    or np.any(padded_region_bottom)
                    or np.any(padded_region_left)
                    or np.any(padded_region_right)
                ):
                    LOGGER.warning("Padding region is not blank, setting to blank")
                    value[: self.padding[0], :, class_index] = 0
                    value[-self.padding[2] :, :, class_index] = 0
                    value[:, : self.padding[1], class_index] = 0
                    value[:, -self.padding[3] :, class_index] = 0
        except IndexError as e:
            LOGGER.error(f"[{self.filename}] : Error mask is missing layers.", exc_info=e)

        # Update background class in case the mask has been edited
        value = update_background_class(value)
        self._mask: npt.NDArray[np.bool_] = value

    @property
    def padding(self) -> tuple[int, int, int, int]:
        """
        Getter for the ``padding`` attribute.

        Returns
        -------
        tuple[int, int, int, int]
            The padding amount.
        """
        return self._padding

    @padding.setter
    def padding(self, value: tuple[int, int, int, int]) -> None:
        """
        Setter for the ``padding`` attribute.

        Parameters
        ----------
        value : tuple[int, int, int, int]
            Padding amount.

        Raises
        ------
        ValueError
            If the padding is not an integer or is less than 1.
        """
        if not isinstance(value, tuple) or not all(isinstance(i, int) for i in value) or len(value) != 4:
            raise ValueError(f"Padding must be a tuple of 4 integers, but is: {value}")
        self._padding = value

    @property
    def bbox(self) -> tuple[int, int, int, int]:
        """
        Getter for the bounding box attribute.

        Returns
        -------
        tuple
            Bounding box of the crop.

        Raises
        ------
        ValueError
            If the bounding box is not square.
        """
        return self._bbox

    @bbox.setter
    def bbox(self, value: tuple[int, int, int, int]) -> None:
        """
        Setter for the bounding box attribute.

        Parameters
        ----------
        value : tuple[int, int, int, int]
            Bounding box of the crop.
        """
        if len(value) != 4:
            raise ValueError(f"Bounding box must have 4 elements, but has {len(value)}")
        if value[2] - value[0] != value[3] - value[1]:
            raise ValueError(
                f"Bounding box is not square: {value}, size: {value[2] - value[0]} x {value[3] - value[1]}"
            )
        self._bbox = value

    @property
    def pixel_to_nm_scaling(self) -> float:
        """
        Getter for the pixel to nanometre scaling factor attribute.

        Returns
        -------
        float
            Pixel to nanometre scaling factor.
        """
        return self._pixel_to_nm_scaling

    @pixel_to_nm_scaling.setter
    def pixel_to_nm_scaling(self, value: float) -> None:
        """
        Setter for the pixel to nanometre scaling factor attribute.

        Parameters
        ----------
        value : float
            Pixel to nanometre scaling factor.
        """
        self._pixel_to_nm_scaling = value

    @property
    def thresholds(self) -> list[float]:
        """
        Getter for the ``thresholds`` attribute.

        Returns
        -------
        list[float]
            Returns the value of ``thresholds``.
        """
        return self._thresholds

    @thresholds.setter
    def thresholds(self, value: list[float]) -> None:
        """
        Setter for the ``thresholds`` attribute.

        Parameters
        ----------
        value : list[float]
            Value to set for ``thresholds``.
        """
        self._thresholds = value

    @property
    def filename(self) -> str:
        """
        Getter for the ``filename`` attribute.

        Returns
        -------
        str
            The image ``filename`` attribute.
        """
        return self._filename

    @filename.setter
    def filename(self, value: str) -> None:
        """
        Setter for the ``filename`` attribute.

        Parameters
        ----------
        value : str
            Image ``filename`` attribute.
        """
        self._filename = value

    @property
    def skeleton(self) -> npt.NDArray:
        """
        Getter for the ``skeleton`` attribute.

        Returns
        -------
        npt.NDArray
            Returns the value of ``skeleton``.
        """
        return self._skeleton

    @skeleton.setter
    def skeleton(self, value: npt.NDArray) -> None:
        """
        Setter for the ``skeleton`` attribute.

        Parameters
        ----------
        value : npt.NDArray
            Value to set for ``skeleton``.
        """
        self._skeleton = value

    @property
    def stats(self) -> dict[str, Any]:
        """
        Getter for the stats.

        Returns
        -------
        str
            Dictionary of image statistics.
        """
        return self._stats

    @stats.setter
    def stats(self, value: dict[str, Any]) -> None:
        """
        Setter for the stats.

        Parameters
        ----------
        value : dict[str, Any]
            Image stats.
        """
        self._stats = value

    @property
    def disordered_trace(self) -> DisorderedTrace:
        """
        Getter for the ``disordered_trace`` attribute.

        Returns
        -------
        dict[str: Any]
            Returns the value of ``disordered_trace``.
        """
        return self._disordered_trace

    @disordered_trace.setter
    def disordered_trace(self, value: DisorderedTrace) -> None:
        """
        Setter for the ``disordered_trace`` attribute.

        Parameters
        ----------
        value : dict[str: Any]
            Value to set for ``disordered_trace``.
        """
        self._disordered_trace = value

    @property
    def nodes(self) -> dict[int, Node]:
        """
        Getter for the ``nodes`` attribute.

        Returns
        -------
        dict[int, Nodes]
            Returns ``nodes``, a dictionary of Nodes.
        """
        return self._nodes

    @nodes.setter
    def nodes(self, value: dict[int, Node]) -> None:
        """
        Setter for the ``nodes`` attribute.

        Parameters
        ----------
        value : Nodes
            Value to set for ``nodes``.
        """
        self._nodes = value

    @property
    def ordered_trace(self) -> OrderedTrace:
        """
        Getter for the ``ordered_trace`` attribute.

        Returns
        -------
        dict[str: Any]
            Returns the value of ``ordered_trace``.
        """
        return self._ordered_trace

    @ordered_trace.setter
    def ordered_trace(self, value: OrderedTrace) -> None:
        """
        Setter for the ``ordered_trace`` attribute.

        Parameters
        ----------
        value : dict[str: Any]
            Value to set for ``ordered_trace``.
        """
        self._ordered_trace = value

    @property
    def threshold_method(self) -> list[float]:
        """
        The ``threshold_method`` used to find the grain.

        Returns
        -------
        list[float]
            Returns the value of ``threshold_method``.
        """
        return self._threshold_method

    @threshold_method.setter
    def threshold_method(self, value: list[float]) -> None:
        """
        Setter for the ``threshold_method`` attribute.

        Parameters
        ----------
        value : list[float]
            Value to set for ``threshold_method``.
        """
        self._threshold_method = value

    @property
    def threshold_idx(self) -> int:
        """
        Getter for the ``threshold_idx`` attribute.

        Returns
        -------
        list[float]
            Returns the value of ``threshold_idx``.
        """
        return self._threshold_idx

    @threshold_idx.setter
    def threshold_idx(self, value: int) -> None:
        """
        Setter for the ``threshold_idx`` attribute.

        Parameters
        ----------
        value : int
            Value to set for ``threshold_idx``.
        """
        self._threshold_idx = value

    @property
    def molecules(self) -> dict[int, MoleculeData]:
        """
        Getter for the ``molecules`` attribute.

        Returns
        -------
        dict[int, Molecule]
            Dictionary of molecules for this grain.
        """
        if self._molecules is None:
            raise ValueError(f"Grain {self.unique_grain_id} : molecules is None.")
        return self._molecules

    @molecules.setter
    def molecules(self, value: dict[int, MoleculeData] | None) -> None:
        self._molecules = value

    def debug_locate_difference(self, other: object) -> None:  # noqa: C901 # pylint: disable=too-many-branches
        """
        Debug function to find the culprit when two GrainCrop objects are not equal.

        Parameters
        ----------
        other : object
            Object to compare to.

        Raises
        ------
        ValueError
            If the objects are not equal
        """
        if not isinstance(other, GrainCrop):
            raise ValueError(f"Cannot compare GrainCrop with {type(other)}")
        if not np.array_equal(self.image, other.image):
            raise ValueError(f"Image is different\n self.image  : {self.image}\n other.image : {other.image}")
        if not np.array_equal(self.mask, other.mask):
            raise ValueError(f"Mask is different\n self.mask  : {self.mask}\n other.mask : {other.mask}")
        if self.padding != other.padding:
            raise ValueError(f"Padding is different\n self.padding  : {self.padding}\n other.padding : {other.padding}")
        if self.bbox != other.bbox:
            raise ValueError(f"Bounding box is different\n self.bbox  : {self.bbox}\n other.bbox : {other.bbox}")
        if self.pixel_to_nm_scaling != other.pixel_to_nm_scaling:
            raise ValueError(
                "Pixel to nm scaling is different\n"
                f" self.pixel_to_nm_scaling  : {self.pixel_to_nm_scaling}\n"
                f" other.pixel_to_nm_scaling : {other.pixel_to_nm_scaling}"
            )
        if self.thresholds != other.thresholds:
            raise ValueError(
                f"Thresholds differ\n self.thresholds  : {self.thresholds}\n other.thresholds : {other.thresholds}"
            )
        if self.filename != other.filename:
            raise ValueError(
                f"Filename is different\n self.filename  : {self.filename}\n other.filename : {other.filename}"
            )
        if self.skeleton != other.skeleton:
            raise ValueError(
                f"Skeleton is different\n self.skeleton  : {self.skeleton}\n other.skeleton : {other.skeleton}"
            )
        if self.disordered_trace != other.disordered_trace:
            raise ValueError(
                "Disordered traces are different\n"
                f" self.disordered_trace  : {self.disordered_trace}\n"
                f" other.disordered_trace : {other.disordered_trace}"
            )
        if self.nodes != other.nodes:
            raise ValueError(f"Nodes are different\n self.nodes  : {self.nodes}\n other.nodes : {other.nodes}")
        if self.threshold_method != other.threshold_method:
            raise ValueError(
                "Threshold Method is different\n"
                f" self.threshold_method  : {self.threshold_method}\n"
                f" other.threshold_method : {other.threshold_method}"
            )
        if self.threshold_idx != other.threshold_idx:
            raise ValueError(
                "Threshold Index is different\n"
                f" self.threshold_idx  : {self.threshold_idx}\n"
                f" other.threshold_idx : {other.threshold_idx}"
            )
        LOGGER.info("Cannot find difference between graincrops")

    def plot(  # noqa: C901
        self,
        mask_alpha: float = 0.3,
        linemode: Literal["smoothed_trace", "curvature", "turn_in_distance_deg", "none"] = "none",
        linewidth: float = 1.0,
        curvature_defects: bool = False,
        curvature_defect_marker_size: float = 10.0,
        curvature_defect_marker_color: str = "magenta",
        height_defects: bool = False,
        height_defect_marker_size: float = 10.0,
        height_defect_marker_color: str = "cyan",
        save_path: Path | None = None,
        figsize: tuple[float, float] = (10, 10),
        show: bool = False,
        cmap: plt.Colormap | None = None,
        vmin: float | None = None,
        vmax: float | None = None,
        curvature_norm_bounds: tuple[float, float] = (0.0, 0.1),
        turn_in_distance_norm_bounds_deg: tuple[float, float] = (0.0, 100.0),
        title: str = "",
        subtitle: str = "",
    ) -> None:
        """
        Plot the grain crop with optional overlays.

        Parameters
        ----------
        mask_alpha : float, optional
            Alpha value for the mask overlay.
        linemode : str, optional
            Mode for line plotting.
        linewidth : float, optional
            Width of the lines in the plot.
        save_path : Path, optional
            Path to save the plot.
        show : bool, optional
            Whether to show the plot.
        title : str, optional
            Title for the plot.
        """

        def tick_px_to_nm_formatter(pixels: float, pos) -> str:
            """Format tick labels from pixels to nanometres."""
            return f"{pixels * self.pixel_to_nm_scaling:.0f}"

        fig, ax = plt.subplots(figsize=figsize)
        ax.imshow(self.image, cmap=cmap, vmin=vmin, vmax=vmax)
        ax.imshow(self.mask[:, :, 1], alpha=mask_alpha)
        if linemode == "smoothed_trace":
            if self.ordered_trace is not None:
                if self.ordered_trace.molecule_data is not None:
                    for _molecule_number, molecule in self.ordered_trace.molecule_data.items():
                        smoothed_coords = molecule.splined_coords
                        if smoothed_coords is not None:
                            ax.plot(smoothed_coords[:, 1], smoothed_coords[:, 0], linewidth=linewidth)
                            if molecule.circular:
                                # plot the first point again to close the loop
                                ax.plot(
                                    [smoothed_coords[-1, 1], smoothed_coords[0, 1]],
                                    [smoothed_coords[-1, 0], smoothed_coords[0, 0]],
                                    linewidth=linewidth,
                                )
        elif linemode == "curvature":
            if self.ordered_trace is not None:
                if self.ordered_trace.molecule_data is not None:
                    for _molecule_number, molecule in self.ordered_trace.molecule_data.items():
                        if molecule.curvature_stats is not None:
                            curvatures = molecule.curvature_stats.curvatures
                            smoothed_coords = molecule.splined_coords
                            if smoothed_coords is not None:
                                curvature_absolute = np.abs(curvatures)
                                curvature_values_clipped = np.clip(
                                    curvature_absolute, curvature_norm_bounds[0], curvature_norm_bounds[1]
                                )
                                curvature_values_normalised = (curvature_values_clipped - curvature_norm_bounds[0]) / (
                                    curvature_norm_bounds[1] - curvature_norm_bounds[0]
                                )
                                for index, point in enumerate(smoothed_coords):
                                    colour = plt.cm.Blues(curvature_values_normalised[index])
                                    if index > 0:
                                        previous_point = smoothed_coords[index - 1]
                                        ax.plot(
                                            [previous_point[1], point[1]],
                                            [previous_point[0], point[0]],
                                            color=colour,
                                            linewidth=linewidth,
                                        )
        elif linemode == "turn_in_distance_deg":
            for _molecule_number, molecule in self.molecules.items():
                if molecule.curvature_data is not None:
                    if molecule.curvature_data.turn_in_distances_deg is not None:
                        smoothed_coords_px = molecule.spline_coords_px
                        turn_in_distances_deg = molecule.curvature_data.turn_in_distances_deg
                        turn_in_distances_clipped = np.clip(
                            turn_in_distances_deg,
                            turn_in_distance_norm_bounds_deg[0],
                            turn_in_distance_norm_bounds_deg[1],
                        )
                        turn_in_distances_normalised = (
                            turn_in_distances_clipped - turn_in_distance_norm_bounds_deg[0]
                        ) / (turn_in_distance_norm_bounds_deg[1] - turn_in_distance_norm_bounds_deg[0])
                        for index, point in enumerate(smoothed_coords_px):
                            colour = plt.cm.Reds(turn_in_distances_normalised[index])
                            if index > 0:
                                previous_point = smoothed_coords_px[index - 1]
                                ax.plot(
                                    [previous_point[1], point[1]],
                                    [previous_point[0], point[0]],
                                    color=colour,
                                    linewidth=linewidth,
                                )
        if height_defects:
            for molecule_number, molecule in self.molecules.items():
                if molecule.height_defect_data is not None:
                    for defect_or_gap in molecule.height_defect_data.ordered_defects_and_gaps.defect_gap_list:
                        if isinstance(defect_or_gap, Defect):
                            defect = defect_or_gap
                            trace_coords_px = molecule.spline_coords_px
                            defect_coords_px = trace_coords_px[defect.start_index : defect.end_index + 1]
                            ax.scatter(
                                defect_coords_px[:, 1],
                                defect_coords_px[:, 0],
                                color=height_defect_marker_color,
                                s=height_defect_marker_size,
                                label=f"Height Defect {molecule_number}",
                            )
        if curvature_defects:
            for molecule_number, molecule in self.molecules.items():
                if molecule.curvature_defect_data is not None:
                    for defect_or_gap in molecule.curvature_defect_data.ordered_defects_and_gaps.defect_gap_list:
                        if isinstance(defect_or_gap, Defect):
                            defect = defect_or_gap
                            trace_coords_px = molecule.spline_coords_px
                            defect_coords_px = trace_coords_px[defect.start_index : defect.end_index + 1]
                            ax.scatter(
                                defect_coords_px[:, 1],
                                defect_coords_px[:, 0],
                                color=curvature_defect_marker_color,
                                s=curvature_defect_marker_size,
                                label=f"Curvature Defect {molecule_number}",
                            )

        ax.xaxis.set_major_formatter(FuncFormatter(tick_px_to_nm_formatter))
        ax.set_xlabel("nm")
        ax.yaxis.set_major_formatter(FuncFormatter(tick_px_to_nm_formatter))
        ax.set_ylabel("nm")
        # add a new line to the title every 50 characters
        if len(title) > 50:
            split_title = ""
            for i in range(0, len(title), 50):
                split_title += title[i : i + 50] + "\n"
            title = split_title
        ax.set_title(title, wrap=True)
        fig.tight_layout()
        if save_path is not None:
            plt.savefig(save_path)
        if show:
            plt.show()
        else:
            plt.close()


def validate_full_mask_tensor_shape(array: npt.NDArray[np.bool_]) -> npt.NDArray[np.bool_]:
    """
    Validate the shape of the full mask tensor.

    Parameters
    ----------
    array : npt.NDArray
        Numpy array to validate.

    Returns
    -------
    npt.NDArray
        Numpy array if valid.
    """
    if len(array.shape) != 3 or array.shape[2] < 2:
        raise ValueError(f"Full mask tensor must be WxHxC with C >= 2 but has shape {array.shape}")
    return array


@dataclass(
    repr=True, eq=True, config=ConfigDict(arbitrary_types_allowed=True, validate_assignment=True), validate_on_init=True
)
class DisorderedTrace:
    """
    Dataclass for storing the disordered tracing data.

    Attributes
    ----------
    images : dict[str: npt.NDArray]
        Dictionary of images generated during disordered tracing, should include ''pruned_skeleton''.
    grain_endpoints : int
        Number of Grain endpoints.
    grain_junctions : int
        Number of Grain junctions.
    total_branch_length : float
        Total branch length in nanometres.
    grain_width_mean : float
        Mean grain width in nanometres.
    stats : dict[int, Any]
        Dictionary of stats for each branch of a grain.
    """

    images: dict[str, npt.NDArray] | None = None
    grain_endpoints: int | None = None
    grain_junctions: int | None = None
    total_branch_length: float | None = None
    grain_width_mean: float | None = None
    stats: dict[int, Any] | None = None

    def __str__(self) -> str:
        """
        Representation function for useful statistics for the class.

        Returns
        -------
        str
            Set of formatted statistics on matched branches.
        """
        image_gens = ", ".join(self.images.keys())
        return (
            f"generated images : {image_gens}\n"
            f"grain endpoints : {self.grain_endpoints}\n"
            f"grain junctions : {self.grain_junctions}\n"
            f"total branch length (nm) : {self.total_branch_length}\n"
            f"mean grain width (nm) : {self.grain_width_mean}\n"
            f"number of branches : {len(self.stats)}"
        )


@dataclass(
    repr=True, eq=True, config=ConfigDict(arbitrary_types_allowed=True, validate_assignment=True), validate_on_init=True
)
class TopoStats:
    """
    Class for storing TopoStats objects.

    Attributes
    ----------
    grain_crops : dict[int, GrainCrop] | None
        Dictionary of ``GrainCrop`` objects.
    filename : str | None
        Filename.
    image_name : str | None
        Filename without its extension.
    pixel_to_nm_scaling : str | None
        Pixel to nanometre scaling.
    img_path : str | None
        Original path to image.
    image : npt.NDArray | None
        Flattened image (post ``Filter()``).
    image_original : npt.NDArray | None
        Original image.
    image_statistics : pd.DataFrame | None
        Pandas dataframe of
    full_mask_tensor : npt.NDArray
        Tensor mask for the full image.
    topostats_version : str | None
        TopoStats version.
    config : dict[str, Any] | None
        Configuration used when processing the grain.
    full_image_plots : dict[str, npt.NDArray[np.float64]]
        Dictionary of numpy arrays where disordered tracing, nodestats and ordered tracing skeletons are mapped back to
        the original image.
    basename : str
        Basename of image locations.
    """

    grain_crops: dict[int, GrainCrop] | None = None
    filename: str | None = None
    image_name: str | None = None
    pixel_to_nm_scaling: float | None = None
    img_path: Path | str | None = None
    image: npt.NDArray | None = None
    image_original: npt.NDArray | None = None
    image_statistics: dict[str, int | float | str] | None = None
    full_mask_tensor: npt.NDArray | None = None
    topostats_version: str | None = None
    config: dict[str, Any] | None = None
    full_image_plots: dict[str, npt.NDArray[np.float64]] | None = None
    basename: str | None = None

    def __str__(self) -> str:
        """
        Representation function for useful statistics for the class.

        Returns
        -------
        str
            Set of formatted and user-friendly statistics.
        """
        return (
            f"number of grain crops : {len(self.grain_crops)}\n"
            f"filename : {self.filename}\n"
            f"pixel to nm scaling : {self.pixel_to_nm_scaling}\n"
            f"image shape (px) : {self.image.shape}\n"
            f"image path : {self.img_path}\n"
            f"TopoStats version : {self.topostats_version}\n"
            f"Basename : {self.basename}"
        )

    def __eq__(self, other: object) -> bool:
        """
        Check if two ``TopoStats`` objects are equal.

        Parameters
        ----------
        other : object
            Other ``TopoStats`` object to compare to.

        Returns
        -------
        bool
            ``True`` if the objects are equal, ``False`` otherwise.
        """
        if not isinstance(other, TopoStats):
            return False
        return (
            self.grain_crops == other.grain_crops
            and self.filename == other.filename
            and self.pixel_to_nm_scaling == other.pixel_to_nm_scaling
            and self.img_path == other.img_path
            and self.topostats_version == other.topostats_version
            and self.config == other.config
            and np.array_equal(self.image, other.image)
            and np.array_equal(self.image_original, other.image_original)
            and np.array_equal(self.full_mask_tensor, other.full_mask_tensor)
        )

    def require_grain_crops(self) -> dict[int, GrainCrop]:
        """
        Return a non-None grain_crops mapping or raise and exception.

        Returns
        -------
        dict[int, GrainCrop]
            The grain crops for the molecule.

        Raises
        ------
        RuntimeError
            If grain_crops is None.
        """
        if self.grain_crops is None:
            raise RuntimeError("grain_crops is None")
        return self.grain_crops

    def require_pixel_to_nm_scaling(self) -> float:
        """
        Return a non-None pixel_to_nm_scaling value or raise and exception.

        Returns
        -------
        float
            The pixel to nanometre scaling factor.

        Raises
        ------
        RuntimeError
            If pixel_to_nm_scaling is None.
        """
        if self.pixel_to_nm_scaling is None:
            raise RuntimeError("pixel_to_nm_scaling is None")
        return self.pixel_to_nm_scaling

    def calculate_image_statistics(self) -> dict[str, int | float]:
        """
        Calculate the image statistics via ``statistics.image_statistics()``.

        Returns
        -------
        dict[str, int | float]
            Dictionary of image size and area in both metres and pixels, the number of grains, density and the
            root mean square of the image roughness.
        """
        self.image_statistics = image_statistics(
            image=self.image,
            filename=self.filename,
            pixel_to_nm_scaling=self.pixel_to_nm_scaling,
            n_grains=len(self.grain_crops) if self.grain_crops is not None and len(self.grain_crops) > 0 else 0,
        )
        return self.image_statistics


@dataclass(
    repr=True, eq=True, config=ConfigDict(arbitrary_types_allowed=True, validate_assignment=True), validate_on_init=True
)
class MatchedBranch:
    """
    Class for storing matched branches data and attributes.

    Attributes
    ----------
    ordered_coords : npt.NDArray[np.int32], optional
        Numpy array of ordered coordinates.
    heights : npt.NDArray[np.number], optional
        Numpy array of heights.
    distances : npt.NDArray[np.number], optional
        Numpy array of distances.
    fwhm : float, optional
        Full-width half maximum.
    fwhm_half_maxs : list[float], optional
        Half-maximums from a matched branch.
    fwhm_peaks : list[float], optional
        Peaks from a matched branch.
    angles : float | list[float], optional
        Angle between branches.
    branch_statistics : dict[str, float | int | list[Any] | str], optional
        Dictionary of branch statistics, ``fwhm``, ``fwhm_half_maxs`` and ``fwhm_peaks``.
    """

    ordered_coords: npt.NDArray[np.int32] | None = None
    heights: npt.NDArray[np.number] | None = None
    distances: npt.NDArray[np.number] | None = None
    fwhm: float | None = None
    fwhm_half_maxs: list[float] | None = None
    fwhm_peaks: list[float] | None = None
    angles: float | list[float] | None = None
    branch_statistics: dict[str, float | int | list[Any] | str] | None = None

    def __str__(self) -> str:
        """
        Representation function for useful statistics for the class.

        Returns
        -------
        str
            Set of formatted and user-friendly statistics.
        """
        return (
            f"number of coords : {self.ordered_coords.shape[0]}\n"
            f"full width half maximum : {self.fwhm}\n"
            f"full width half maximum maximums : {self.fwhm_half_maxs}\n"
            f"full width half maximum peaks : {self.fwhm_peaks}\n"
            f"angles : {self.angles}"
        )

    def collate_branch_statistics(self, image: str, basename: str) -> dict[str, float | int | list[Any] | str]:
        """
        Collate matched branch statistics to dictionary.

        Parameters
        ----------
        image : str
            Image being processed, added to dictionary for subsequent aggregation, typically ``TopoStats.filename``.
        basename : str
            Base image path, added to dictionary for subsequent aggregation, typically ``TopoStats.img_path``.

        Returns
        -------
        dict[str, float | int | list[Any] | str]
            Dictionary of ``fwhm``, ``fwhm_half_maxs`` and ``fwhm_peaks`` along with ``image`` and ``basename``.
        """
        self.branch_statistics = {
            "image": image,
            "fwhm": self.fwhm,
            "fwhm_half_maxs": self.fwhm_half_maxs,
            "fwhm_peaks": self.fwhm_peaks,
            "basename": str(basename),
        }
        return self.branch_statistics


@dataclass(
    repr=True, eq=True, config=ConfigDict(arbitrary_types_allowed=True, validate_assignment=True), validate_on_init=True
)
class UnMatchedBranch:
    """
    Class for storing matched branches data and attributes.

    Attributes
    ----------
    angles : float | list[float]
        Angle between branches.
    """

    angles: float | list[float]

    def __str__(self) -> str:
        """
        Representation function for useful statistics for the class.

        Returns
        -------
        str
            Set of formatted and user-friendly statistics.
        """
        return f"angles : {self.angles}"


@dataclass(
    repr=True, eq=True, config=ConfigDict(arbitrary_types_allowed=True, validate_assignment=True), validate_on_init=True
)
class Node:
    """
    Class for storing Node data and attributes.

    Attributes
    ----------
    error : bool
        Whether an error occurred calculating statistics for this node.
    pixel_to_nm_scaling : np.float64
        Pixel to nanometre scaling.
    branch_stats : dict[int, MatchedBranch]
        Dictionary of ``MatchedBranch`` objects.
    unmatched_branch_stats : dict[int, UnMatchedBranch]
        Dictionary of ``UnmatchedBranch`` objects.
    node_coords : npt.NDArray[np.int32]
        Numpy array of node coordinates.
    confidence : np.float64
        Normalised confidence of the crossing in the range of ``0-1``.
    reduced_node_area : npt.NDArray[np.int32]
        The molecule skeleton, with all branches removed that are not connected to the current node.
    node_area_skeleton : npt.NDArray[np.int32]
        Numpy array of skeleton.
    node_branch_mask : npt.NDArray[np.int32]
        Numpy array of branch mask.
    node_avg_mask : npt.NDArray[np.int32]
        Numpy array of averaged mask.
    writhe : str
        Writhe type for the node.
    """

    error: bool | None = None
    pixel_to_nm_scaling: float | None = None
    branch_stats: dict[int, MatchedBranch] | None = None
    unmatched_branch_stats: dict[int, UnMatchedBranch] | None = None
    node_coords: npt.NDArray[np.int32] | None = None
    confidence: float | None = None
    reduced_node_area: npt.NDArray[np.int32] | None = None
    node_area_skeleton: npt.NDArray[np.int32] | None = None
    node_branch_mask: npt.NDArray[np.int32] | None = None
    node_avg_mask: npt.NDArray[np.int32] | None = None
    writhe: str | None = None

    def __str__(self) -> str:
        """
        Representation function for useful statistics for the class.

        Returns
        -------
        str
            Set of formatted and user-friendly statistics.
        """
        return (
            f"error : {self.error}\n"
            f"pixel to nm scaling (nm) : {self.pixel_to_nm_scaling}\n"
            f"number of matched branches : {len(self.branch_stats)}\n"
            f"number of unmatched branches : {len(self.unmatched_branch_stats)}\n"
            f"number of coords : {self.node_coords.shape[0]}\n"
            f"confidence : {self.confidence}\n"
            f"reduced node area : {self.reduced_node_area}"
        )


@dataclass(
    repr=True, eq=True, config=ConfigDict(arbitrary_types_allowed=True, validate_assignment=True), validate_on_init=True
)
class OrderedTrace:
    """
    Class for Ordered Trace data and attributes.

    molecule_data : dict[int, Molecule], optional
        Dictionary of ``Molecule`` objects indexed by molecule number.
    tracing_stats : dict, optional
        Tracing statistics.
    grain_molstats : Any, optional
        Grain molecule statistics.
    molecules : int, optional
        Number of molecules within the grain.
    writhe : str, optional
        The writhe sign, can be either `+`, `-` or `0` for positive, negative or no writhe.
    pixel_to_nm_scaling: np.float64, optional
        Pixel to nm scaling.
    images: dict[str, npt.NDArray], optional
        Diagnostic images produced during processing.
    error: bool, optional
        Errors encountered?
    molecule_statistics : dict[int, dict[str, bool | str | float | None]], optional
        Dictionary of molecule statistics, with one entry for each molecule.
    """

    molecule_data: dict[int, Molecule] | None = None
    tracing_stats: dict | None = None
    grain_molstats: Any | None = None
    grain_curvature_stats: GrainCurvatureStats | None = None
    molecules: int | None = None
    writhe: str | None = None
    pixel_to_nm_scaling: float | None = None
    images: dict[str, npt.NDArray] | None = None
    error: bool | None = None
    molecule_statistics: dict[int, dict[str, bool | str | float | None]] | None = None

    def __str__(self) -> str:
        """
        Representation function for useful statistics for the class.

        Returns
        -------
        str
            Set of formatted and user-friendly statistics.
        """
        writhe = {"+": "positive", "-": "negative", "0": "no writhe"}.get(self.writhe)
        return (
            f"number of molecules : {self.molecules}\n"
            f"number of images : {len(self.images) if self.images is not None else 'None'}\n"
            f"writhe : {writhe}\n"
            f"pixel to nm scaling : {self.pixel_to_nm_scaling}\n"
            f"error : {self.error}"
        )

    def require_molecule_data(self) -> dict[int, Molecule]:
        """
        Return a non-None molecule_data mapping or raise and exception.

        Returns
        -------
        dict[int, Molecule]
            The molecule data for the trace.

        Raises
        ------
        RuntimeError
            If molecule_data is None.
        """
        if self.molecule_data is None:
            raise RuntimeError("molecule_data is None")
        return self.molecule_data

    def collate_molecule_statistics(self) -> dict[int, dict[str, bool | int | str | float | None]]:
        """
        Collate molecule statistics for all molecules to dictionary.

        The resulting dictionary can be easily converted to Pandas Dataframes for writing to CSV.

        Returns
        -------
        dict[int, dict[str, bool | int | str float | None]]
            Dictionary, indexed by molecule where the value is the molecules statistics for the given molecule.
        """
        if self.molecule_data is None:
            raise ValueError("No molecule data found")

        self.molecule_statistics = {
            molecule_number: molecule.collate_molecule_statistics()
            for molecule_number, molecule in self.molecule_data.items()
        }
        return self.molecule_statistics


@dataclass(
    repr=True, eq=True, config=ConfigDict(arbitrary_types_allowed=True, validate_assignment=True), validate_on_init=True
)
class Molecule:
    """
    Class for Molecules identified during ordered tracing.

    threshold : int
        Index of threshold used (from list in config).
    molecule_number : int
        Index of the molecule (per grain)
    circular : str, bool, optional
        Whether the molecule is circular or linear.
    processing : str
        Which processing type was used, topostats or nodestats.
    topology : str, optional
        Topological classification of the molecule.
    topology_flip : Any, optional
        Unknown?
    ordered_coords : npt.NDArray, optional
        Ordered coordinates for the molecule.
    splined_coords : npt.NDArray, optional
        Smoothed (aka splined) coordinates for the molecule.
    splined_coords_heights : npt.NDArray[np.float64]
        Height values for the splined coords.
    splined_coords_smoothed_heights : npt.NDArray[np.float64]
        Smoothed height values for the splined coords.
    contour_length : float
        Length of the molecule.
    end_to_end_distance : float
        Distance between ends of molecule. Will be ``0.0`` for circular molecules which don't have ends.
    heights : npt.NDArray
        Height along molecule.
    distances : npt.NDArray
        Distance between points on the molecule.
    curvature_stats : npt.NDArray, optional
        Angle changes along molecule. NB - These are always positive due to use of ``np.abs()`` during calculation.
    bbox : tuple[int, int, int, int], optional
        Bounding box.
    """

    threshold: int | None = None
    molecule_number: int | None = None
    circular: str | bool | None = None
    processing: str | None = None
    topology: str | None = None
    topology_flip: Any | None = None
    ordered_coords: npt.NDArray | None = None
    splined_coords: npt.NDArray | None = None
    splined_coords_heights: npt.NDArray | None = None
    splined_coords_smoothed_heights: npt.NDArray | None = None
    contour_length: float | None = None
    end_to_end_distance: float | None = None
    heights: npt.NDArray | None = None
    distances: npt.NDArray | None = None
    curvature_stats: MoleculeCurvatureStats | None = None
    bbox: tuple[int, int, int, int] | None = None
    molecule_statistics: dict[str, bool | str | float | None] | None = None

    def __str__(self) -> str:
        """
        Representation function for useful statistics for the class.

        Returns
        -------
        str
            Set of formatted and user-friendly statistics.
        """
        return (
            f"circular : {self.circular}\n"
            f"topology : {self.topology}\n"
            f"topology flip : {self.topology_flip}\n"
            f"number of ordered coords : {self.ordered_coords.shape[0]}\n"
            f"number of spline coords : {self.splined_coords.shape[0]}\n"
            f"contour length : {self.contour_length}\n"
            f"end to end distance : {self.end_to_end_distance}\n"
            f"bounding box coords : {self.bbox}"
        )

    def collate_molecule_statistics(self) -> dict[str, bool | str | float | None]:
        """
        Collate the molecule statsistics to a dictionary.

        Returns
        -------
        dict[str, bool | str | float | None]
            Dataframe of the classes attributes and their data.
        """
        self.molecule_statistics = {
            "circular": self.circular,
            "topology": self.topology,
            "topology_flip": self.topology_flip,
            "contour_length": self.contour_length,
            "end_to_end_distance": self.end_to_end_distance,
            "curvature_num_turns": self.curvature_stats.num_turns if self.curvature_stats is not None else None,
            "curvature_mean": self.curvature_stats.curvature_mean if self.curvature_stats is not None else None,
            "curvature_max": self.curvature_stats.curvature_max if self.curvature_stats is not None else None,
            "curvature_min": self.curvature_stats.curvature_min if self.curvature_stats is not None else None,
            "curvature_std": self.curvature_stats.curvature_std if self.curvature_stats is not None else None,
            "curvature_var": self.curvature_stats.curvature_var if self.curvature_stats is not None else None,
            "curvature_total": self.curvature_stats.curvature_total if self.curvature_stats is not None else None,
            "curvature_median": self.curvature_stats.curvature_median if self.curvature_stats is not None else None,
            "curvature_iqr": self.curvature_stats.curvature_iqr if self.curvature_stats is not None else None,
            "curvature_90th": self.curvature_stats.curvature_90th if self.curvature_stats is not None else None,
        }

        return self.molecule_statistics

    def require_splined_coords(self) -> npt.NDArray[np.float64]:
        """
        Return a non-None splined_coords array or raise and exception.

        Returns
        -------
        np.ndarray
            The splined coordinates of the molecule.

        Raises
        ------
        RuntimeError
            If splined_coords is None.
        """
        if self.splined_coords is None:
            raise RuntimeError("splined_coords is None")
        return self.splined_coords

    def require_curvature_stats(self) -> MoleculeCurvatureStats:
        """
        Require the curvature statistics for the molecule.

        Returns
        -------
        MoleculeCurvatureStats
            The curvature statistics for the molecule.

        Raises
        ------
        ValueError
            If the curvature statistics are not available.
        """
        curvature_stats = self.curvature_stats
        if curvature_stats is None:
            raise RuntimeError(f"curvature_stats not set for molecule {self.molecule_number}")
        return curvature_stats


@dataclass(
    repr=True, eq=True, config=ConfigDict(arbitrary_types_allowed=True, validate_assignment=True), validate_on_init=True
)
class MoleculeCurvatureStats:
    """
    Class for curvature statistics.

    curvatures : npt.NDArray[np.float64]
        The curvatures for each point along the trace. (1/nm).
    turn_in_distances_deg : npt.NDArray[np.float64]
        Alternative measure of curvature defined by the angle subtended in a certain length of trace.
    turn_in_distances_window_length_nm : float
        The window length in nanometres for turn-in-distance measurements.
    is_circular : bool
        Whether the molecule is circular or not.
    num_turns : int
        The number of times the molecule significantly changes direction of turn.
    curvature_mean : float
        The mean curvature.
    curvature_max : float
        The maximum curvature.
    curvature_min : float
        The minimum curvature.
    curvature_std : float
        The standard deviation of curvature.
    curvature_var : float
        The variance of curvature.
    curvature_total : float
        The sum of all the curvature values.
    curvature_median : float
        The median curvature.
    curvature_iqr : float
        The interquartile range of the curvature.
    curvature_90th : float
        The 90th percentile of the curvatures.
    """

    curvatures: npt.NDArray[np.float64]
    turn_in_distances_deg: npt.NDArray[np.float64]
    turn_in_distance_window_length_nm: float
    is_circular: bool
    num_turns: int
    curvature_mean: float
    curvature_max: float
    curvature_min: float
    curvature_std: float
    curvature_var: float
    curvature_total: float
    curvature_median: float
    curvature_iqr: float
    curvature_90th: float
    turn_in_distances_deg: npt.NDArray[np.float64]
    turn_in_distance_window_length_nm: float
    turn_in_distance_end_sampling_points: int

    def __eq__(self, other: object) -> bool:
        """
        Check if two ``MoleculeCurvatureStats`` objects are equal.

        Parameters
        ----------
        other : object
            Other ``MoleculeCurvatureStats`` object to compare to.

        Returns
        -------
        bool
            ``True`` if the objects are equal, ``False`` otherwise.
        """
        if not isinstance(other, MoleculeCurvatureStats):
            return False

        if not np.allclose(self.curvatures, other.curvatures, atol=1e-7, equal_nan=True):
            return False

        if self.is_circular != other.is_circular or self.num_turns != other.num_turns:
            return False

        float_fields = (
            "curvature_mean",
            "curvature_max",
            "curvature_min",
            "curvature_std",
            "curvature_var",
            "curvature_total",
            "curvature_median",
            "curvature_iqr",
            "curvature_90th",
        )
        for floating_value_field in float_fields:
            a = getattr(self, floating_value_field)
            b = getattr(other, floating_value_field)
            if not np.isclose(a, b, rtol=1e-7, atol=1e-12, equal_nan=True):
                return False

        return True


@dataclass(
    repr=True, eq=True, config=ConfigDict(arbitrary_types_allowed=True, validate_assignment=True), validate_on_init=True
)
class GrainCurvatureStats:
    """
    Class for curvature statistics.

    num_turns : int
        The number of times the molecule significantly changes direction of turn.
    curvature_mean : float
        The mean curvature.
    curvature_max : float
        The maximum curvature.
    curvature_min : float
        The minimum curvature.
    curvature_std : float
        The standard deviation of curvature.
    curvature_var : float
        The variance of curvature.
    curvature_total : float
        The sum of all the curvature values.
    curvature_median : float
        The median curvature.
    curvature_iqr : float
        The interquartile range of the curvature.
    curvature_90th : float
        The 90th percentile of the curvatures.
    """

    num_turns: int
    curvature_mean: float
    curvature_max: float
    curvature_min: float
    curvature_std: float
    curvature_var: float
    curvature_total: float
    curvature_median: float
    curvature_iqr: float
    curvature_90th: float

    def __eq__(self, other: object) -> bool:
        """
        Check if two ``GrainCurvatureStats`` objects are equal.

        Parameters
        ----------
        other : object
            Other ``GrainCurvatureStats`` object to compare to.

        Returns
        -------
        bool
            ``True`` if the objects are equal, ``False`` otherwise.
        """
        if not isinstance(other, GrainCurvatureStats):
            return False

        if self.num_turns != other.num_turns:
            return False

        float_fields = (
            "curvature_mean",
            "curvature_max",
            "curvature_min",
            "curvature_std",
            "curvature_var",
            "curvature_total",
            "curvature_median",
            "curvature_iqr",
            "curvature_90th",
        )
        for floating_value_field in float_fields:
            a = getattr(self, floating_value_field)
            b = getattr(other, floating_value_field)
            if not np.isclose(a, b, rtol=1e-7, atol=1e-12, equal_nan=True):
                return False

        return True


def convert_to_dict(to_convert: Any) -> dict[str, Any]:
    """
    Convert a class to a dictionary representation of itself.

    Classes that are part of the ``topostats`` package (``TopoStats``, ``GrainCrop``, ``DisorderedTrace``, ``Node``,
    ``OrderedTrace``, ``MatchedBranch``, ``UnMatchedBranch`` and ``Molecule``) can be converted to dictionaries along
    with any other class that has the ``__dict__`` attribute.

    The keys are the attribute names (with the ``_`` prefix removed) and the values are the stored values of the
    attribute. Values of type ``str``, ``int``, ``float``, ``bool``, ``tuple``, ``np.ndarray`` and ``pathlib.Path`` are
    returned as is. If a value is itself a dictionary (e.g. ``TopoStats.grain_crops`` ``Node.branch_stats`` or
    ``OrderedTrace.molecule_data`` which are all dictionaries of the objects) then the object is recursed.

    If lists or dictionaries are provided a ``TypeError`` is raised and any object that doesn't have the ``__dict__``
    attribute then an ``AttributeError`` is raised.

    Parameters
    ----------
    to_convert : dict[str, Any]
        An object to be converted to a dictionary / dictionary item.

    Returns
    -------
    Any
        Input parameter as a dictionary / dictionary item.
    """
    if isinstance(to_convert, (int | float | str | Path | bool | np.ndarray | tuple | None)):
        return to_convert
    if isinstance(to_convert, list):
        return [convert_to_dict(item) for item in to_convert]
    if isinstance(to_convert, dict):
        return {key: convert_to_dict(value) for key, value in to_convert.items()}
    if hasattr(to_convert, "__dict__"):
        return {re.sub(r"^_", "", key): convert_to_dict(value) for key, value in to_convert.__dict__.items()}

    return to_convert
