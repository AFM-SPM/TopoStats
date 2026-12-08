# HU nnU-Net: info and instructions

## Config / setup

All settings below go in your `config.yaml` file.

### `unet_config`

| Option                                  | Description                                                                                                                                                |
| --------------------------------------- | ---------------------------------------------------------------------------------------------------------------------------------------------------------- |
| `model_path`                            | Points to a **folder** rather than a specific file. The directory has been added to the `tobyallwood/hu-unet` branch at `/topostats/unet_models/hu_model`. |
| `model_type`                            | Leave as `"pytorch"`.                                                                                                                                      |
| `upper_norm_bound` / `lower_norm_bound` | Max and min for normalisation. Set to just above/below expected DNA/background heights.                                                                    |
| `remove_disconnected_grains`            | Probably leave as `true`. Avoids unnecessary segmentation of other grains/strands in the image.                                                            |
| `confidence`                            | Minimum confidence required to label a pixel as x (DNA, protein).                                                                                          |

### `binding_angles` (NEW)

| Option                        | Description                                                                                                                             |
| ----------------------------- | --------------------------------------------------------------------------------------------------------------------------------------- |
| `run`                         | You know what this is                                                                                                                   |
| `follow_distance_nm`          | How much DNA to use when calculating the direction of a strand out of a protein.                                                        |
| `dna_class` / `protein_class` | Self-explanatory.                                                                                                                       |
| `min_dna_size_px`             | Avoids errors by setting a minimum size. Default `500`, but the exact value doesn't matter too much.                                    |
| `protein_dilation_px`         | DNA skeletonisation can sometimes shorten the ends, so this helps to close that gap. Larger dilations cause less accurate measurements. |
| `plot`                        | Whether to export the annotated diagrams of proteins + angles.                                                                          |

## Usage

With the above config set up, just run TopoStats normally

## Outputs

- **`grain_statistics.csv`**: new column `binding_angle_min` for every protein row (`class = 2`).
- **`output_dir/processed/<image>.spm/dnatracing/binding_angles/`**: binding angle images, showing:
  - DNA + protein segmentation, with angle labels next to each protein;
  - zoomed views of each protein with labelled angles, for confirmation.
