"""Plotting data."""

import logging
import math
from importlib import resources
from pathlib import Path

import matplotlib as mpl
import matplotlib.patheffects as path_effects
import matplotlib.pyplot as plt
import numpy as np
import numpy.typing as npt
from matplotlib.colors import ListedColormap
from matplotlib.figure import Figure
from matplotlib.patches import Patch, Rectangle
from mpl_toolkits.axes_grid1 import make_axes_locatable
from mpl_toolkits.axes_grid1.anchored_artists import AnchoredSizeBar
from skimage.morphology import dilation

import topostats
from topostats.classes import GrainCrop
from topostats.logs.logs import LOGGER_NAME
from topostats.theme import Colormap

# pylint: disable=dangerous-default-value
# pylint: disable=too-many-arguments
# pylint: disable=too-many-instance-attributes
# pylint: disable=too-many-locals
# pylint: disable=too-many-nested-blocks
# pylint: disable=too-many-positional-arguments
# pylint: disable=unused-argument

LOGGER = logging.getLogger(LOGGER_NAME)


def add_pixel_to_nm_to_plotting_config(plotting_config: dict, pixel_to_nm_scaling: float) -> dict:
    """
    Add the pixel to nanometre scaling factor to plotting configs.

    Ensures plots are in nanometres and not pixels.

    Parameters
    ----------
    plotting_config : dict
        TopoStats plotting configuration dictionary.
    pixel_to_nm_scaling : float
        Pixel to nanometre scaling factor for the image.

    Returns
    -------
    dict
        Updated plotting config with the pixel to nanometre scaling factor applied to all the image configurations.
    """
    # Update PLOT_DICT with pixel_to_nm_scaling (can't add _output_dir since it changes)
    plot_opts = {"pixel_to_nm_scaling": pixel_to_nm_scaling}
    for image, options in plotting_config["plot_dict"].items():
        plotting_config["plot_dict"][image] = {**options, **plot_opts}
    return plotting_config


def dilate_binary_image(binary_image: npt.NDArray, dilation_iterations: int) -> npt.NDArray:
    """
    Dilate a supplied binary image a given number of times.

    Parameters
    ----------
    binary_image : npt.NDArray
        Binary image to be dilated.
    dilation_iterations : int
        Number of dilation iterations to be performed.

    Returns
    -------
    npt.NDArray
        Dilated binary image.
    """
    binary_image = binary_image.copy()
    for _ in range(dilation_iterations):
        binary_image = dilation(binary_image)

    return binary_image


def load_mplstyle(style: str | Path) -> None:
    """
    Load the Matplotlibrc parameter file.

    Parameters
    ----------
    style : str | Path
        Path to a Matplotlib Style file.
    """
    if style == "topostats.mplstyle":
        plt.style.use(resources.files(topostats) / style)
    else:
        plt.style.use(style)


class Images:
    """
    Plots image arrays.

    Parameters
    ----------
    data : npt.NDArray
        Numpy array to plot.
    output_dir : str | Path
        Output directory to save the file to.
    filename : str
        Filename to save image as.
    style : str | Path
        Filename of matplotlibrc parameters.
    pixel_to_nm_scaling : float
        The scaling factor showing the real length of 1 pixel in nanometers (nm).
    masked_array : npt.NDArray
        Optional mask array to overlay onto an image.
    plot_coords : npt.NDArray
        ??? Needs defining.
    title : str
        Title for plot.
    image_type : str
        The image data type, options are 'binary' or 'non-binary'.
    module : str
            The name of the module plotting the images.
    image_set : str
        The set of images to process, options are 'core' or 'all'.
    core_set : bool
        Flag to identify image as part of the core image set or not.
    pixel_interpolation : str, optional
        Interpolation to use (default is 'None').
    grain_crop_plot_size_nm : float, optional
        Size in nm of the square cropped grain images if using the grains image set. If -1,
        will use the grain's default bounding box size.
    cmap : str, optional
        Colour map to use (default 'nanoscope', 'afmhot' also available).
    mask_cmap : str
        Colour map to use for the secondary (masked) data (default 'jet_r', 'blu' provides more contrast).
    region_properties : dict
        Dictionary of region properties, adds bounding boxes if specified.
    zrange : list
        Lower and upper bound to clip core images to.
    colorbar : bool
        Optionally add a colorbar to plots, default is False.
    axes : bool
        Optionally add/remove axes from the image.
    num_ticks : tuple[int | None]
        The number of x and y ticks to display on the iage.
    save : bool
        Whether to save the image.
    savefig_format : str, optional
        Format to save the image as.
    histogram_log_axis : bool
        Optionally use a loagrithmic y-axis for the histogram plots.
    histogram_bins : int, optional
        Number of bins for histograms to use.
    savefig_dpi : str | float, optional
        The resolution of the saved plot (default 'figure').
    number_grains : bool
        Optionally number each grain in a plot.
    trace_linewidth : float
        Width of lines when plotting splines/curvature.
    """

    def __init__(
        self,
        data: npt.NDArray,
        output_dir: str | Path,
        filename: str,
        style: str | Path = None,
        pixel_to_nm_scaling: float = 1.0,
        masked_array: npt.NDArray = None,
        plot_coords: npt.NDArray = None,
        title: str = None,
        image_type: str = "non-binary",
        module: str = "",
        image_set: str = "core",
        core_set: bool = False,
        pixel_interpolation: str | None = None,
        grain_crop_plot_size_nm: float = -1,
        cmap: str | None = None,
        mask_cmap: str = "jet_r",
        region_properties: dict = None,
        zrange: list = None,
        colorbar: bool = True,
        axes: bool = True,
        num_ticks: tuple[int | None] = (None, None),
        save: bool = True,
        savefig_format: str | None = None,
        histogram_log_axis: bool = True,
        histogram_bins: int | None = None,
        savefig_dpi: str | float | None = None,
        number_grains: bool = False,
        trace_linewidth: float = 1.0,
    ) -> None:
        """
        Initialise the class.

        There are two key parameters that ensure whether an image is plotted that are passed in from the updated
        plotting dictionary. These are the ``image_set`` which defines which images to plot. ``all`` images plots
        everything, or ``core`` only plots the core set.
        There is then the 'core_set' which defines whether an individual images belongs to the 'core_set' or
        not. If it doesn't then it is not plotted when `image_set` is `["core"]`.

        Parameters
        ----------
        data : npt.NDArray
            Numpy array to plot.
        output_dir : str | Path
            Output directory to save the file to.
        filename : str
            Filename to save image as.
        style : str | Path
            Filename of matplotlibrc parameters.
        pixel_to_nm_scaling : float
            The scaling factor showing the real length of 1 pixel in nanometers (nm).
        masked_array : npt.NDArray
            Optional mask array to overlay onto an image.
        plot_coords : npt.NDArray
            ??? Needs defining.
        title : str
            Title for plot.
        image_type : str
            The image data type, options are 'binary' or 'non-binary'.
        module : str
            The name of the module plotting the images.
        image_set : str
            The set of images to process, options are 'core' or 'all'.
        core_set : bool
            Flag to identify image as part of the core image set or not.
        pixel_interpolation : str, optional
            Interpolation to use (default is 'None').
        grain_crop_plot_size_nm : float, optional
            Size in nm of the square cropped grain images if using the grains image set. If -1,
            will use the grain's default bounding box size.
        cmap : str, optional
            Colour map to use (default 'nanoscope', 'afmhot' also available).
        mask_cmap : str
            Colour map to use for the secondary (masked) data (default 'jet_r', 'blu' provides more contrast).
        region_properties : dict
            Dictionary of region properties, adds bounding boxes if specified.
        zrange : list
            Lower and upper bound to clip core images to.
        colorbar : bool
            Optionally add a colorbar to plots, default is False.
        axes : bool
            Optionally add/remove axes from the image.
        num_ticks : tuple[int | None]
            The number of x and y ticks to display on the iage.
        save : bool
            Whether to save the image.
        savefig_format : str, optional
            Format to save the image as.
        histogram_log_axis : bool
            Optionally use a loagrithmic y-axis for the histogram plots.
        histogram_bins : int, optional
            Number of bins for histograms to use.
        savefig_dpi : str | float, optional
            The resolution of the saved plot (default 'figure').
        number_grains : bool
            Optionally number each grain in a plot.
        trace_linewidth : float
            Width of lines when plotting splines/curvature.
        """
        if style is None:
            style = "topostats.mplstyle"
        load_mplstyle(style)
        if zrange is None:
            zrange = [None, None]
        self.data = data
        self.output_dir = Path(output_dir)
        self.filename = filename
        self.pixel_to_nm_scaling = pixel_to_nm_scaling
        self.masked_array = masked_array
        self.plot_coords = plot_coords
        self.title = title
        self.image_type = image_type
        self.module = module
        self.image_set = image_set
        self.core_set = core_set
        self.interpolation = mpl.rcParams["image.interpolation"] if pixel_interpolation is None else pixel_interpolation
        cmap = mpl.rcParams["image.cmap"] if cmap is None else cmap
        self.cmap = Colormap(cmap).get_cmap()
        self.mask_cmap = Colormap(mask_cmap).get_cmap()
        self.region_properties = region_properties
        self.zrange = zrange
        self.colorbar = colorbar
        self.axes = axes
        self.num_ticks = num_ticks
        self.save = save
        self.savefig_format = mpl.rcParams["savefig.format"] if savefig_format is None else savefig_format
        self.histogram_log_axis = histogram_log_axis
        self.histogram_bins = mpl.rcParams["hist.bins"] if histogram_bins is None else histogram_bins
        self.savefig_dpi = mpl.rcParams["savefig.dpi"] if savefig_dpi is None else savefig_dpi
        self.number_grains = number_grains
        self.trace_linewidth = trace_linewidth

    def plot_histogram_and_save(self) -> tuple | None:
        """
        Plot and save a histogram of the height map.

        Returns
        -------
        tuple | None
            Matplotlib.pyplot figure object and Matplotlib.pyplot axes object.
        """
        if "all" in self.image_set:
            fig, ax = plt.subplots(1, 1)

            ax.hist(self.data.flatten().astype(float), bins=self.histogram_bins, log=self.histogram_log_axis)
            ax.set_xlabel("pixel height")
            if self.histogram_log_axis:
                ax.set_ylabel("frequency in image (log)")
            else:
                ax.set_ylabel("frequency in image")
            plt.title(self.title)
            plt.savefig(
                (self.output_dir / f"{self.filename}_histogram.{self.savefig_format}"),
                bbox_inches="tight",
                pad_inches=0.5,
                dpi=self.savefig_dpi,
            )
            plt.close()

            return fig, ax
        return None

    def plot_curvatures(
        self,
        image: npt.NDArray,
        grain_crops: dict[int, GrainCrop],
        colourmap_normalisation_bounds: tuple[float, float],
    ) -> tuple[plt.Figure | None, plt.Axes | None]:
        """
        Plot curvature intensity and defects of grains in an image.

        Parameters
        ----------
        image : npt.NDArray
            Image to plot.
        grain_crops : dict[int, GrainCrop]
            Dictionary of ``GrainCrops`` which (should) contain cropped images of grains, bounding boxes and padding
            attributes.
        colourmap_normalisation_bounds : tuple[float, float]
            Tuple of the colour map normalisation bounds.

        Returns
        -------
        tuple[plt.Figure | None, plt.Axes | None]
            Matplotlib.pyplot figure object and Matplotlib.pyplot axes object.
        """
        fig, ax = None, None

        # Only plot if image_set is "all" (i.e. user wants all images) or an image is in the core_set
        if "all" in self.image_set or self.module in self.image_set or self.core_set:
            # Get the shape of the image

            shape = image.shape
            fig, ax = plt.subplots(1, 1)
            ax.imshow(
                image,
                extent=(0, shape[1] * self.pixel_to_nm_scaling, 0, shape[0] * self.pixel_to_nm_scaling),
                interpolation=self.interpolation,
                cmap=self.cmap,
                vmin=self.zrange[0],
                vmax=self.zrange[1],
            )

            # Iterate over the grains plotting splined traces using the curvature value
            for _, grain_crop in grain_crops.items():
                # Get the coordinate for the grain to accurately position the points
                min_row = grain_crop.bbox[0]
                min_col = grain_crop.bbox[1]

                # Iterate over molecules within a grain
                if grain_crop.ordered_trace.molecule_data is not None:
                    for _, molecule in grain_crop.ordered_trace.molecule_data.items():
                        # Normalise the curvature values to the colourmap bounds
                        normalised_curvature = (
                            np.array(molecule.require_curvature_stats().curvatures) - colourmap_normalisation_bounds[0]
                        ) / (colourmap_normalisation_bounds[1] - colourmap_normalisation_bounds[0])

                        # pylint cannot see that mpl.cm.viridis is a valid attribute
                        # pylint: disable=no-member
                        cmap = mpl.cm.coolwarm
                        splined_coords = molecule.require_splined_coords()
                        for index, point in enumerate(splined_coords):
                            color = cmap(normalised_curvature[index])
                            if index > 0:
                                previous_point = splined_coords[index - 1]
                                ax.plot(
                                    [
                                        (min_col + previous_point[1]) * self.pixel_to_nm_scaling,
                                        (min_col + point[1]) * self.pixel_to_nm_scaling,
                                    ],
                                    [
                                        (image.shape[0] - (min_row + previous_point[0])) * self.pixel_to_nm_scaling,
                                        (image.shape[0] - (min_row + point[0])) * self.pixel_to_nm_scaling,
                                    ],
                                    color=color,
                                    linewidth=self.trace_linewidth,
                                )
            # save the figure
            plt.title(self.title)
            plt.xlabel("Nanometres")
            plt.ylabel("Nanometres")
            set_n_ticks(ax, self.num_ticks)
            plt.axis(self.axes)
            fig.tight_layout()
            plt.savefig(
                (self.output_dir / f"{self.filename}.{self.savefig_format}"),
                bbox_inches="tight",
                pad_inches=0,
                dpi=self.savefig_dpi,
            )
            plt.close()

        return fig, ax

    def plot_curvatures_individual_grain(
        self,
        grain_crop: GrainCrop,
        grain_number: int,
        colourmap_normalisation_bounds: tuple[float, float],
    ) -> tuple[plt.Figure | None, plt.Axes | None]:
        """
        Plot curvature intensity and defects of individual grains.

        Parameters
        ----------
        grain_crop : GrainCrop
            Graincrop to be plotted.
        grain_number : int
            Grain number being plotted.
        colourmap_normalisation_bounds : tuple
            Tuple of the colour map normalisation bounds.

        Returns
        -------
        tuple[plt.Figure | None, plt.Axes | None]
            Matplotlib.pyplot figure object and Matplotlib.pyplot axes object.
        """
        fig, ax = None, None
        # Only plot if image_set is "all" (i.e. user wants all images) or an image is in the core_set
        if "all" in self.image_set or self.module in self.image_set or self.core_set:
            fig, ax = plt.subplots(1, 1)
            ax.imshow(
                # grain_image,
                grain_crop.image,
                extent=(
                    0,
                    grain_crop.image.shape[1] * self.pixel_to_nm_scaling,
                    0,
                    grain_crop.image.shape[0] * self.pixel_to_nm_scaling,
                ),
                interpolation=self.interpolation,
                cmap=self.cmap,
                vmin=self.zrange[0],
                vmax=self.zrange[1],
            )

            # Iterate over molecules
            for _, molecule in grain_crop.ordered_trace.require_molecule_data().items():
                normalised_curvature = molecule.require_curvature_stats().curvatures - colourmap_normalisation_bounds[
                    0
                ] / (colourmap_normalisation_bounds[1] - colourmap_normalisation_bounds[0])

                # pylint cannot see that mpl.cm.viridis is a valid attribute
                # pylint: disable=no-member
                cmap = mpl.cm.coolwarm

                splined_coords = molecule.require_splined_coords()
                for index, point in enumerate(splined_coords):
                    colour = cmap(normalised_curvature[index])
                    if index > 0:
                        previous_point = splined_coords[index - 1]
                        ax.plot(
                            [
                                previous_point[1] * self.pixel_to_nm_scaling,
                                point[1] * self.pixel_to_nm_scaling,
                            ],
                            [
                                (grain_crop.image.shape[0] - previous_point[0]) * self.pixel_to_nm_scaling,
                                (grain_crop.image.shape[0] - point[0]) * self.pixel_to_nm_scaling,
                            ],
                            color=colour,
                            linewidth=self.trace_linewidth,
                        )
                plt.title(self.title)
                plt.xlabel("Nanometres")
                plt.ylabel("Nanometres")
                set_n_ticks(ax, self.num_ticks)
                plt.axis(self.axes)
                fig.tight_layout()

                fig.savefig(
                    (self.output_dir / f"{grain_number}_curvature.{self.savefig_format}"),
                    bbox_inches="tight",
                    pad_inches=0,
                    dpi=self.savefig_dpi,
                )
                plt.close()

            LOGGER.debug(
                f"[{self.filename}] : Image saved to : {str(self.output_dir / self.filename)}.{self.savefig_format}"
                f" | DPI: {self.savefig_dpi}"
            )
        return fig, ax

    def plot_and_save(self):
        """
        Plot and save the image.

        Returns
        -------
        tuple
            Matplotlib.pyplot figure object and Matplotlib.pyplot axes object.
        """
        fig, ax = None, None
        if self.save:
            # Only plot if image_set is "all" (i.e. user wants all images) or an image is in the core_set
            if "all" in self.image_set or self.module in self.image_set or self.core_set:
                fig, ax = self.save_figure()
                LOGGER.debug(
                    f"[{self.filename}] : Image saved to : {str(self.output_dir / self.filename)}.{self.savefig_format}"
                    f" | DPI: {self.savefig_dpi}"
                )
                plt.close()
                return fig, ax
        return fig, ax

    def save_figure(self):
        """
        Save figures as plt.savefig objects.

        Returns
        -------
        tuple
            Matplotlib.pyplot figure object and Matplotlib.pyplot axes object.
        """
        fig, ax = plt.subplots(1, 1)
        shape = self.data.shape
        if isinstance(self.data, np.ndarray):
            im = ax.imshow(
                self.data,
                extent=(0, shape[1] * self.pixel_to_nm_scaling, 0, shape[0] * self.pixel_to_nm_scaling),
                interpolation=self.interpolation,
                cmap=self.cmap,
                vmin=self.zrange[0],
                vmax=self.zrange[1],
            )
            if isinstance(self.masked_array, np.ndarray):
                mask = np.ma.masked_where(self.masked_array == 0, self.masked_array)
                ax.imshow(
                    mask,
                    cmap=self.mask_cmap,
                    extent=(
                        0,
                        shape[1] * self.pixel_to_nm_scaling,
                        0,
                        shape[0] * self.pixel_to_nm_scaling,
                    ),
                    interpolation=self.interpolation,
                    alpha=0.7,
                )
                patch = [Patch(color=self.mask_cmap(1, 0.7), label="Mask")]
                plt.legend(handles=patch, loc="upper right", bbox_to_anchor=(1.02, 1.09))
            # If coordinates are provided (such as in splines), plot those. These can be in two forms, a list of numpy
            # arrays for each grain (if plotting whole image) or a single list if plotting grain/molecule
            elif self.plot_coords is not None:
                # If self.plot_coords is a numpy array then we are plotting on a grain/molecule basis and have nothing
                # to loop over so addit to a list so we can loop over it
                if isinstance(self.plot_coords, np.ndarray):
                    self.plot_coords = [self.plot_coords]
                for grain_coords in self.plot_coords:
                    ax.plot(
                        grain_coords[:, 1] * self.pixel_to_nm_scaling,
                        (shape[0] - grain_coords[:, 0]) * self.pixel_to_nm_scaling,
                        c="c",
                        linewidth=self.trace_linewidth,
                    )

            plt.title(self.title)
            plt.xlabel("Nanometres")
            plt.ylabel("Nanometres")
            set_n_ticks(ax, self.num_ticks)
            plt.axis(self.axes)
            if self.colorbar and self.image_type == "non-binary":
                divider = make_axes_locatable(ax)
                cax = divider.append_axes("right", size="5%", pad=0.05)
                plt.colorbar(im, cax=cax, label="Height (Nanometres)")
            if self.region_properties:
                fig, ax = add_bounding_boxes_to_plot(fig, ax, shape, self.region_properties, self.pixel_to_nm_scaling)
                if self.number_grains:
                    fig, ax = number_grain_plots(
                        fig,
                        ax,
                        shape,
                        self.region_properties,
                        self.pixel_to_nm_scaling,
                        (2, -2),
                    )
            self.output_dir.mkdir(parents=True, exist_ok=True)
            if not self.axes and not self.colorbar:
                plt.title("")
                fig.frameon = False
                plt.box(False)
                plt.tight_layout()
                plt.savefig(
                    (self.output_dir / f"{self.filename}.{self.savefig_format}"),
                    bbox_inches="tight",
                    pad_inches=0,
                    dpi=self.savefig_dpi,
                )
            else:
                plt.savefig((self.output_dir / f"{self.filename}.{self.savefig_format}"), dpi=self.savefig_dpi)
        else:
            plt.xlabel("Nanometres")
            plt.ylabel("Nanometres")
            self.data.show(
                ax=ax,
                extent=(0, shape[1] * self.pixel_to_nm_scaling, 0, shape[0] * self.pixel_to_nm_scaling),
                interpolation=self.interpolation,
                cmap=self.cmap,
            )
        plt.close()
        return fig, ax


def add_bounding_boxes_to_plot(fig, ax, shape: tuple, region_properties: list, pixel_to_nm_scaling: float) -> tuple:
    """
    Add the bounding boxes to a plot.

    Parameters
    ----------
    fig : plt.figure.Figure
        Matplotlib.pyplot figure object.
    ax : plt.axes._subplots.AxesSubplot
        Matplotlib.pyplot axes object.
    shape : tuple
        Tuple of the image-to-be-plot's shape.
    region_properties : list
        Region properties to add bounding boxes from.
    pixel_to_nm_scaling : float
        The scaling factor from px to nm.

    Returns
    -------
    tuple
        Matplotlib.pyplot figure object and Matplotlib.pyplot axes object.
    """
    for region in region_properties:
        min_y, min_x, max_y, max_x = (x * pixel_to_nm_scaling for x in region.bbox)
        # Correct y-axis
        min_y = (shape[0] * pixel_to_nm_scaling) - min_y
        max_y = (shape[0] * pixel_to_nm_scaling) - max_y
        rectangle = Rectangle((min_x, min_y), max_x - min_x, max_y - min_y, fill=False, edgecolor="white", linewidth=2)
        ax.add_patch(rectangle)
    return fig, ax


def number_grain_plots(
    fig, ax, shape: tuple, region_properties: list, pixel_to_nm_scaling: float, offset: tuple
) -> tuple:
    """
    Add the grain numbers to the plot.

    Parameters
    ----------
    fig : plt.figure.Figure
        Matplotlib.pyplot figure object.
    ax : plt.axes._subplots.AxesSubplot
        Matplotlib.pyplot axes object.
    shape : tuple
        Tuple of the image-to-be-plot's shape.
    region_properties : list
        Region properties to add bounding boxes from.
    pixel_to_nm_scaling : float
        The scaling factor from px to nm.
    offset : tuple
        The amount to shift the number to avoid overlap with bounding boxes (x, y).

    Returns
    -------
    tuple
        Matplotlib.pyplot figure object and Matplotlib.pyplot axes object.
    """
    for i, region in enumerate(region_properties):
        min_y, min_x, _max_y, _max_x = (x * pixel_to_nm_scaling for x in region.bbox)
        # Correct y-axis
        min_y = (shape[0] * pixel_to_nm_scaling) - min_y

        # Stop overlap with bbox
        x_loc = min_x + offset[0]
        y_loc = min_y + offset[1]
        numbering = ax.text(x_loc, y_loc, i, fontsize=10, color="white", ha="left", va="top")
        numbering.set_path_effects([path_effects.Stroke(linewidth=2, foreground="black"), path_effects.Normal()])
    return fig, ax


def set_n_ticks(ax: plt.Axes.axes, n_xy: list[int | None, int | None]) -> None:
    """
    Set the number of ticks along the y and x axes and lets matplotlib assign the values.

    Parameters
    ----------
    ax : plt.Axes.axes
        The axes to add ticks to.
    n_xy : list[int, int]
        The number of ticks.

    Returns
    -------
    plt.Axes.axes
        The axes with the new ticks.
    """
    if n_xy[0] is not None:
        xlim = ax.get_xlim()
        xstep = (max(xlim) - min(xlim)) / (n_xy[0] - 1)
        xticks = np.arange(min(xlim), max(xlim) + xstep, xstep)
        ax.set_xticks(np.round(xticks))
    if n_xy[1] is not None:
        ylim = ax.get_ylim()
        ystep = (max(ylim) - min(ylim)) / (n_xy[1] - 1)
        yticks = np.arange(min(ylim), max(ylim) + ystep, ystep)
        ax.set_yticks(np.round(yticks))


def plot_binding_angles_crop(  # pylint: disable=too-many-arguments,too-many-locals
    *,
    pixel_to_nm_scaling: float,
    image: np.ndarray,
    mask: np.ndarray,
    skeleton: np.ndarray,
    proteins: list[dict],
    output_path: Path,
    title: str = "",
    dna_class: int = 1,
    protein_class: int = 2,
    mask_alpha: float = 0.8,
    zoom_px: float = 30.0,
    dpi: int = 200,
) -> None:
    """
    Save a picture of one grain with its binding angles.

    Left: the whole grain, height image with the DNA (blue) and protein (magenta) masks overlaid semi-transparently,
    proteins numbered. Then one zoomed panel per protein: the pruned skeleton (white dots), every strand direction
    used (white arrows), the two strands giving the smallest angle (yellow arrows), and that angle drawn at the
    protein centre (cyan: both strand directions moved to one point, with the arc between them).

    Parameters
    ----------
    pixel_to_nm_scaling : float
        Size of one pixel in nm, for the scale bars.
    image : np.ndarray
        Height image of the grain crop.
    mask : np.ndarray
        Class mask tensor of the grain crop (H, W, C).
    skeleton : np.ndarray
        Pruned DNA skeleton of the grain crop.
    proteins : list[dict]
        Results from ``binding_angles_for_crop()`` for this grain.
    output_path : Path
        File to save the picture to.
    title : str
        Title of the whole-grain panel.
    dna_class : int
        Index of the DNA class in ``mask``.
    protein_class : int
        Index of the protein class in ``mask``.
    mask_alpha : float
        Opacity of the mask overlay.
    zoom_px : float
        Half-width of each zoomed panel, in pixels.
    dpi : int
        Resolution of the saved picture.
    """
    overlay = np.zeros(image.shape, dtype=np.uint8)
    overlay[mask[:, :, dna_class].astype(bool)] = 1
    overlay[mask[:, :, protein_class].astype(bool)] = 2
    overlay = np.ma.masked_equal(overlay, 0)
    mask_cmap = ListedColormap(["#2f6bff", "#ff00e1"])
    skel_rows, skel_cols = np.nonzero(skeleton)

    n_panels = 1 + len(proteins)
    fig = Figure(figsize=(5 * n_panels, 5.4))
    axes = [fig.add_subplot(1, n_panels, k + 1) for k in range(n_panels)]

    def draw_base(ax) -> None:
        """
        Draw the height image with the mask overlay, without ticks.

        Parameters
        ----------
        ax : matplotlib.axes.Axes
            Axes to draw on.
        """
        ax.imshow(image, cmap="afmhot")
        ax.imshow(overlay, cmap=mask_cmap, vmin=1, vmax=2, alpha=mask_alpha, interpolation="nearest")
        ax.set_xticks([])
        ax.set_yticks([])

    # whole grain
    draw_base(axes[0])
    axes[0].set_title(title, fontsize=9)
    for number, protein in enumerate(proteins, start=1):
        cy, cx = protein["centroid"]
        axes[0].add_patch(
            Rectangle((cx - zoom_px, cy - zoom_px), 2 * zoom_px, 2 * zoom_px, fill=False, edgecolor="cyan", lw=1)
        )
        axes[0].text(
            cx + zoom_px + 2,
            cy - zoom_px,
            f"{number}: {protein['min_angle']:.1f}°",
            color="white",
            fontsize=9,
            va="top",
            bbox={"facecolor": "black", "alpha": 0.5, "edgecolor": "none", "pad": 1.5},
        )
    _add_scalebar(axes[0], pixel_to_nm_scaling, image.shape[1])
    axes[0].legend(
        handles=[Patch(color="#2f6bff", alpha=0.7, label="DNA"), Patch(color="#ff00e1", alpha=0.7, label="protein")],
        loc="lower right",
        fontsize=8,
        framealpha=0.6,
    )

    # one zoomed panel per protein
    for number, (ax, protein) in enumerate(zip(axes[1:], proteins), start=1):
        cy, cx = protein["centroid"]
        draw_base(ax)
        ax.scatter(skel_cols, skel_rows, s=6, c="white", marker="s", linewidths=0, alpha=0.7)
        i_min, j_min = protein["min_pair"]
        for index, (root, vector) in enumerate(protein["branches"]):
            highlighted = index in (i_min, j_min)
            ax.annotate(
                "",
                xy=(root[1] + vector[1], root[0] + vector[0]),
                xytext=(root[1], root[0]),
                arrowprops={
                    "arrowstyle": "-|>",
                    "color": "yellow" if highlighted else "white",
                    "lw": 2.5 if highlighted else 1.5,
                    "mutation_scale": 15,
                },
            )
        v1, v2 = protein["branches"][i_min][1], protein["branches"][j_min][1]
        radius = float(min(np.linalg.norm(v1), np.linalg.norm(v2)))
        for v in (v1, v2):
            unit = v / (np.linalg.norm(v) + 1e-12)
            ax.plot([cx, cx + radius * unit[1]], [cy, cy + radius * unit[0]], color="cyan", lw=1.5, ls="--")
        arc_x, arc_y = _arc_points((cy, cx), v1, v2, 0.5 * radius)
        ax.plot(arc_x, arc_y, color="cyan", lw=2)
        ax.plot(cx, cy, "o", color="cyan", ms=3)
        ax.set_xlim(cx - zoom_px, cx + zoom_px)
        ax.set_ylim(cy + zoom_px, cy - zoom_px)  # image orientation (row 0 at the top)
        _add_scalebar(ax, pixel_to_nm_scaling, 2 * zoom_px)

        # with 2 strands the same pair appears twice (both ways round the protein), so compare pairs as sets
        others = [
            f"{a:.1f}°" for k, a in enumerate(protein["angles"]) if set(protein["pairs"][k]) != set(protein["min_pair"])
        ]
        panel_title = f"Protein {number}: {protein['min_angle']:.1f}° (bend {180 - protein['min_angle']:.1f}°)"
        if others:
            panel_title += f"\nother angles: {', '.join(others)}"
        ax.set_title(panel_title, fontsize=9)
    fig.tight_layout()
    fig.savefig(output_path, dpi=dpi)


def _arc_points(
    centre: tuple[float, float], v1: np.ndarray, v2: np.ndarray, radius: float, n: int = 40
) -> tuple[np.ndarray, np.ndarray]:
    """
    Calculate the points of the arc from direction ``v1`` to ``v2``, the shorter way round.

    Parameters
    ----------
    centre : tuple[float, float]
        Centre of the arc (row, col).
    v1 : np.ndarray
        Direction the arc starts in (row, col).
    v2 : np.ndarray
        Direction the arc ends in (row, col).
    radius : float
        Radius of the arc, in pixels.
    n : int
        Number of points along the arc.

    Returns
    -------
    tuple[np.ndarray, np.ndarray]
        The x (column) and y (row) coordinates of the arc, for plotting.
    """
    a1, a2 = math.atan2(v1[0], v1[1]), math.atan2(v2[0], v2[1])
    delta = (a2 - a1 + math.pi) % (2 * math.pi) - math.pi
    t = a1 + np.linspace(0.0, delta, n)
    return centre[1] + radius * np.cos(t), centre[0] + radius * np.sin(t)


def _add_scalebar(ax, pixel_to_nm_scaling: float, view_width_px: float, colour: str = "white") -> None:
    """
    Add a scale bar to the lower left of a plot.

    The bar has a round length (1, 2 or 5 x 10^n nm) of about a fifth of the view.

    Parameters
    ----------
    ax : matplotlib.axes.Axes
        Axes to add the scale bar to.
    pixel_to_nm_scaling : float
        Size of one pixel in nm.
    view_width_px : float
        Width of the area shown in the axes, in pixels.
    colour : str
        Colour of the bar and its label.
    """
    target_nm = 0.2 * view_width_px * pixel_to_nm_scaling
    magnitude = 10 ** math.floor(math.log10(target_nm))
    length_nm = max(step * magnitude for step in (1, 2, 5) if step * magnitude <= target_nm)
    scalebar = AnchoredSizeBar(
        ax.transData,
        length_nm / pixel_to_nm_scaling,
        f"{length_nm:g} nm",
        "lower left",
        pad=0.3,
        borderpad=0.5,
        sep=3,
        color=colour,
        frameon=True,
        size_vertical=view_width_px / 120,
        fontproperties={"size": 8},
    )
    scalebar.patch.set(facecolor="black", alpha=0.5, edgecolor="none")  # keeps it readable over the masks
    ax.add_artist(scalebar)
