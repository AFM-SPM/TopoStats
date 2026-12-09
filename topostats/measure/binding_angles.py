"""Binding angles: the angle between DNA strands where they meet a protein.

Adapted from Laura's cleaned_binding_angles.py. For each protein (class 2) in a grain, find where the pruned DNA
skeleton touches the protein, follow each strand outwards for ``follow_distance_nm``, and measure the angle between
neighbouring strands (ordered around the protein). The smallest of those angles is reported per protein.
"""

# pylint: disable=no-name-in-module

from __future__ import annotations

import logging
import math
from pathlib import Path

import numpy as np
from scipy.ndimage import binary_dilation, distance_transform_edt, label
from skimage.measure import label as skimage_label

from topostats.logs.logs import LOGGER_NAME
from topostats.plottingfuncs import plot_binding_angles_crop

LOGGER = logging.getLogger(LOGGER_NAME)

NEIGHBOURS = [(-1, -1), (-1, 0), (-1, 1), (0, -1), (0, 1), (1, -1), (1, 0), (1, 1)]


def calculate_angle(vec1: np.ndarray, vec2: np.ndarray) -> float:
    """
    Calculate the angle between two vectors in degrees.

    Parameters
    ----------
    vec1 : np.ndarray
        First vector.
    vec2 : np.ndarray
        Second vector.

    Returns
    -------
    float
        Angle between the vectors in degrees (0-180), or NaN if either vector has zero length.
    """
    dot = float(np.dot(vec1, vec2))
    n1 = float(np.linalg.norm(vec1))
    n2 = float(np.linalg.norm(vec2))
    if n1 == 0 or n2 == 0:
        return float("nan")
    cos_theta = np.clip(dot / (n1 * n2), -1.0, 1.0)
    return float(np.degrees(np.arccos(cos_theta)))


def find_point_along_branch(  # noqa: C901 # pylint: disable=too-many-locals
    skeleton_mask: np.ndarray,
    start_point: np.ndarray,
    centroid: tuple[float, float],
    distance_px: float,
    min_len_px: float = 2.0,
    local_radius: int = 4,
) -> np.ndarray | None:
    """
    Follow one strand of an 8-connected skeleton from ``start_point`` away from the protein centroid.

    The local direction is estimated by PCA of nearby skeleton pixels, signed to point away from the centroid, then
    the walk repeatedly takes the neighbour that best continues that direction (never turning by 90 degrees or more)
    until ``distance_px`` has been covered.

    Parameters
    ----------
    skeleton_mask : np.ndarray
        Skeleton to walk along (outside the protein region).
    start_point : np.ndarray
        Start of the strand (row, col), next to the protein.
    centroid : tuple[float, float]
        Protein centre (row, col); the walk heads away from it.
    distance_px : float
        Distance to follow the strand for, in pixels.
    min_len_px : float
        Minimum length of walk for the strand to count, in pixels.
    local_radius : int
        Radius of the patch of skeleton used to estimate the starting direction, in pixels.

    Returns
    -------
    np.ndarray | None
        End point of the walk (row, col), or None if the walk was shorter than ``min_len_px``.
    """
    skel = skeleton_mask.astype(bool)
    height, width = skel.shape
    r0, c0 = int(start_point[0]), int(start_point[1])
    if not (0 <= r0 < height and 0 <= c0 < width) or not skel[r0, c0]:
        return None
    cy, cx = centroid

    # local tangent around the start point
    patch = skel[max(0, r0 - local_radius) : r0 + local_radius + 1, max(0, c0 - local_radius) : c0 + local_radius + 1]
    ys, xs = np.nonzero(patch)
    if len(ys) < 2:
        return None
    coords = np.column_stack([ys + max(0, r0 - local_radius), xs + max(0, c0 - local_radius)]).astype(float)
    centered = coords - coords.mean(axis=0, keepdims=True)
    eigvals, eigvecs = np.linalg.eigh(centered.T @ centered)
    tangent = eigvecs[:, np.argmax(eigvals)]
    if np.dot(tangent, np.array([r0 - cy, c0 - cx], dtype=float)) < 0:
        tangent = -tangent
    tangent /= np.linalg.norm(tangent) + 1e-12

    # walk along the skeleton
    current = np.array([r0, c0], dtype=float)
    prev = current - tangent
    total_len = 0.0
    while True:
        cr, cc = int(round(current[0])), int(round(current[1]))
        pr, pc = int(round(prev[0])), int(round(prev[1]))
        best_nb, best_score = None, -1e9
        for dr, dc in NEIGHBOURS:
            nr, nc = cr + dr, cc + dc
            if not (0 <= nr < height and 0 <= nc < width) or not skel[nr, nc] or (nr, nc) == (pr, pc):
                continue
            step_vec = np.array([dr, dc], dtype=float)
            step_norm = np.linalg.norm(step_vec)
            step_dir = step_vec / step_norm
            score = float(np.dot(step_dir, tangent))
            if score <= 0:  # no turns of 90 degrees or more
                continue
            if score > best_score:
                best_score, best_nb = score, (nr, nc, step_norm, step_dir)
        if best_nb is None:
            break
        nr, nc, step_len, step_dir = best_nb
        total_len += step_len
        prev, current = current, np.array([nr, nc], dtype=float)
        tangent = tangent * 0.7 + step_dir * 0.3  # follow gentle bends
        tangent /= np.linalg.norm(tangent) + 1e-12
        if total_len >= distance_px:
            break
    return current if total_len >= min_len_px else None


def binding_angles_for_crop(  # noqa: C901 # pylint: disable=too-many-locals
    dna_mask: np.ndarray,
    protein_mask: np.ndarray,
    pruned_skeleton: np.ndarray,
    pixel_to_nm_scaling: float,
    *,
    follow_distance_nm: float = 5.0,
    min_dna_size_px: int = 500,
    protein_dilation_px: int = 2,
    strand_search_nm: float = 3.0,
) -> list[dict]:
    """
    Calculate binding angles for every protein in one grain crop.

    Parameters
    ----------
    dna_mask : np.ndarray
        DNA mask of the grain crop.
    protein_mask : np.ndarray
        Protein mask of the grain crop.
    pruned_skeleton : np.ndarray
        Pruned DNA skeleton from disordered tracing.
    pixel_to_nm_scaling : float
        Size of one pixel in nm.
    follow_distance_nm : float
        How far to follow each strand out of the protein to find its direction, in nm.
    min_dna_size_px : int
        Grains whose largest DNA piece is smaller than this (pixels) are skipped.
    protein_dilation_px : int
        Number of pixels to dilate each protein by before looking for strands.
    strand_search_nm : float
        How far from the protein region to look for strands, in nm, for skeletons that stop short of the protein.

    Returns
    -------
    list[dict]
        One dict per protein that has at least two usable strands: ``region`` (bool mask of the dilated protein
        region), ``min_angle`` (smallest angle between neighbouring strands, degrees), ``n_strands``, ``angles`` (all
        neighbouring-strand angles), and for plotting ``centroid`` (row, col), ``branches`` ([(root, vector)], in
        pixels), ``pairs`` (branch index pairs matching ``angles``) and ``min_pair``.
    """
    dna_mask = dna_mask.astype(np.uint8)
    protein_mask = protein_mask.astype(bool)
    skeleton = pruned_skeleton.astype(bool)
    if not (dna_mask.any() and protein_mask.any()):
        return []

    # skip grains whose largest DNA piece is small
    labelled_dna, _ = label(dna_mask)
    dna_sizes = np.bincount(labelled_dna.ravel())[1:]
    if dna_sizes.size == 0 or dna_sizes.max() < min_dna_size_px:
        return []

    distance_px = follow_distance_nm / pixel_to_nm_scaling
    min_branch_len_px = 0.5 * distance_px

    dilated = binary_dilation(protein_mask, structure=np.ones((3, 3)), iterations=protein_dilation_px)
    labelled_regions, n_regions = label(dilated)

    results = []
    for protein in range(1, n_regions + 1):
        region_mask = labelled_regions == protein
        ys, xs = np.nonzero(region_mask)
        cy, cx = ys.mean(), xs.mean()
        skel_outside = skeleton & ~region_mask

        # skeleton pieces near the protein edge = where strands leave the protein
        touching = _find_entry_points(skel_outside, region_mask, strand_search_nm / pixel_to_nm_scaling)

        if not touching:
            continue
        touching = np.array(touching)
        roots = [touching[0]]
        for point in touching[1:]:
            if np.linalg.norm(point - roots[-1]) > 3:  # merge touching points within 3 px
                roots.append(point)

        # one direction vector per strand
        branches = []
        for p in roots:
            q = find_point_along_branch(
                skel_outside, np.asarray(p, dtype=float), (cy, cx), distance_px, min_branch_len_px
            )
            if q is None:
                continue
            v = q - np.asarray(p, dtype=float)
            if np.linalg.norm(v) < min_branch_len_px:
                continue
            branches.append((p, v))
        if len(branches) < 2:
            continue

        # neighbouring strands in order around the protein
        bearings = [math.degrees(math.atan2(root[0] - cy, root[1] - cx)) % 360 for root, _ in branches]
        order = sorted(range(len(branches)), key=bearings.__getitem__)
        pairs = [(order[k], order[(k + 1) % len(order)]) for k in range(len(order))]
        angles = [calculate_angle(branches[i][1], branches[j][1]) for i, j in pairs]
        min_index = int(np.argmin(angles))
        results.append(
            {
                "region": region_mask,
                "min_angle": float(angles[min_index]),
                "n_strands": len(branches),
                "angles": angles,
                "centroid": (float(cy), float(cx)),
                "branches": branches,
                "pairs": pairs,
                "min_pair": pairs[min_index],
            }
        )

    return results


# NOTE: Function can be swapped out for checking for DNA skeletons directly touching protein
# after skeletonisation shortening DNA ends issue has been fixed.
def _find_entry_points(skel_outside: np.ndarray, region_mask: np.ndarray, search_px: float) -> list[tuple[int, int]]:
    """
    Find where DNA strands leave a protein.

    Looks for skeleton pixels within ``search_px`` of the region (not only ones touching it to account for
    skeletonisation errors shortening DNA ends). Each separate skeleton piece in that band is one strand.

    Parameters
    ----------
    skel_outside : np.ndarray
        DNA skeleton with the protein region removed.
    region_mask : np.ndarray
        Boolean mask of the (dilated) protein region.
    search_px : float
        How far from the region to look for skeleton pixels, in pixels.

    Returns
    -------
    list[tuple[int, int]]
        One start point (row, col) per strand: the pixel of that strand closest to the region.
    """
    distance = distance_transform_edt(~region_mask)  # distance of every pixel from the region
    band = skel_outside & (distance <= search_px)
    pieces, n_pieces = label(band, structure=np.ones((3, 3)))
    roots = []
    for piece in range(1, n_pieces + 1):
        rows, cols = np.nonzero(pieces == piece)
        closest = int(np.argmin(distance[rows, cols]))
        roots.append((int(rows[closest]), int(cols[closest])))
    return roots


def calculate_binding_angles_image(  # pylint: disable=too-many-locals
    topostats_object,
    *,
    follow_distance_nm: float = 5.0,
    dna_class: int = 1,
    protein_class: int = 2,
    min_dna_size_px: int = 500,
    protein_dilation_px: int = 2,
    output_dir: Path | None = None,
    strand_search_nm: float = 3.0,
) -> None:
    """
    Add binding angles to each grain's statistics, on the rows of the protein subgrains they belong to.

    Adds ``binding_angle_min`` to ``grain_crop.stats[protein_class][subgrain]``, which ends up as a column of
    grain_statistics.csv. With ``plot``, also saves a picture per grain with an angle to ``output_dir``.

    Parameters
    ----------
    topostats_object : TopoStats
        TopoStats object after grainstats and disordered tracing.
    follow_distance_nm : float
        How far to follow each strand out of the protein to find its direction, in nm.
    dna_class : int
        Index of the DNA class in the grain masks.
    protein_class : int
        Index of the protein class in the grain masks.
    min_dna_size_px : int
        Grains whose largest DNA piece is smaller than this (pixels) are skipped.
    protein_dilation_px : int
        Number of pixels to dilate each protein by before looking for strands.
    output_dir : Path | None
        Folder to save the pictures in.
    strand_search_nm : float
        How far from the protein region to look for strands, in nm, for skeletons that stop short of the protein.
    """
    n_angles = 0
    for grain_number, grain_crop in topostats_object.grain_crops.items():
        if grain_crop.disordered_trace is None or grain_crop.disordered_trace.images is None:
            LOGGER.debug(f"[{topostats_object.filename}] : Grain {grain_number} has no disordered trace, skipping.")
            continue
        if not grain_crop.stats or protein_class not in grain_crop.stats:
            LOGGER.debug(f"[{topostats_object.filename}] : Grain {grain_number} has no class {protein_class} stats.")
            continue
        protein_mask = grain_crop.mask[:, :, protein_class]
        proteins = binding_angles_for_crop(
            dna_mask=grain_crop.mask[:, :, dna_class],
            protein_mask=protein_mask,
            pruned_skeleton=grain_crop.disordered_trace.images["pruned_skeleton"],
            pixel_to_nm_scaling=grain_crop.pixel_to_nm_scaling,
            follow_distance_nm=follow_distance_nm,
            min_dna_size_px=min_dna_size_px,
            protein_dilation_px=protein_dilation_px,
            strand_search_nm=strand_search_nm,
        )
        # grainstats numbers the subgrains of a class in skimage label order, starting at 0
        labelled_subgrains = skimage_label(protein_mask)
        for protein in proteins:
            subgrain_labels = np.unique(labelled_subgrains[protein["region"] & protein_mask])
            for subgrain_label in subgrain_labels[subgrain_labels > 0]:
                subgrain_index = int(subgrain_label) - 1
                if subgrain_index not in grain_crop.stats[protein_class]:
                    continue  # grainstats skipped this subgrain (too small)
                grain_crop.stats[protein_class][subgrain_index].update({"binding_angle_min": protein["min_angle"]})
        n_angles += len(proteins)
        # Check config to see if results should be plotted
        image_set = topostats_object.config["plotting"]["image_set"]
        plot = {"all", "binding_angles", "core"} & set(image_set)
        if plot and proteins and output_dir is not None:
            plot_dir = Path(output_dir)
            plot_dir.mkdir(parents=True, exist_ok=True)
            plot_binding_angles_crop(
                pixel_to_nm_scaling=grain_crop.pixel_to_nm_scaling,
                image=grain_crop.image,
                mask=grain_crop.mask,
                skeleton=grain_crop.disordered_trace.images["pruned_skeleton"],
                proteins=proteins,
                output_path=plot_dir / f"grain_{grain_number}_binding_angles.png",
                title=f"{topostats_object.filename} - grain {grain_number}",
                dna_class=dna_class,
                protein_class=protein_class,
            )
    LOGGER.info(f"[{topostats_object.filename}] : {n_angles} binding angle(s) found.")
