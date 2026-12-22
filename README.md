# PlenoGS: Direct 3D Gaussian Splatting Training from Plenoptic Camera Images

[Project page](https://lisa-vr.github.io/PlenoGS/) | [Paper](https://dipot.ulb.ac.be/dspace/bitstream/2013/415326/3/PlenoGS___Euvip_paper.pdf)

PlenoGS trains 3D Gaussian Splatting directly on raw images from a plenoptic camera.
This repo is a fork of [gsplat](https://github.com/nerfstudio-project/gsplat).

## Installation

Install [PyTorch](https://pytorch.org/get-started/locally/) with CUDA first, then clone this repo with its submodule and install it in editable mode:

```bash
git clone --recursive https://github.com/LISA-VR/PlenoGS.git
cd PlenoGS
pip install -e .
pip install -r examples/requirements.txt
```

Do not use the `pip install gsplat` command of the [original README](./gsplat_README.md): it installs the original gsplat, without the plenoptic camera.

## Datasets

Coming soon.

## Running an experiment

The easiest way to run an experiment is to use the config files in `examples/experiments_cfgs/`. For example:

```bash
cd examples
python run_experiments.py --cfg experiments_cfgs/pleno/full_fujita.yaml
```

## Citation

```bibtex
@inproceedings{bienfait2026plenogs,
    title={{PlenoGS}: Direct {3D} {Gaussian} Splatting Training from Plenoptic Camera Images},
    author={Bienfait, Alexandre and Dury, Sarah and Bonatto, Daniele},
    booktitle={14th European Conference on Visual Information Processing (EUVIP)},
    year={2026}
}
```

## For developers

### How base gsplat works

The `examples/` folder contains all runnable scripts. The main training script is `simple_trainer.py`, which wraps the training loop: it loads configs, then iteratively calls the main rasterization function (in [`gsplat/rendering.py`](./gsplat/rendering.py)) to render images and compute loss. Gaussian parameters (mean, covariance, color) are updated in alternating optimization steps with adaptive density control.

The main rasterization function (see [Rasterization](https://docs.gsplat.studio/main/apis/rasterization.html#gsplat.rasterization)) takes 3D Gaussians and camera parameters as input, then executes three stages: projection, tile intersection, and rasterization. All stages run on GPU in CUDA, interfaced through [`gsplat/cuda/_wrapper.py`](./gsplat/cuda/_wrapper.py). The CUDA code in `gsplat/cuda/` is organized by rendering stage and feature (e.g., unscented transform, multi-GPU packed mode).

### Plenoptic camera adaptation

**What is a plenoptic camera?** A plenoptic camera has a microlens array placed before the sensor. Each microlens captures directional information by subdividing the light field into multiple sub-apertures. This enables simultaneous capture of geometry and light direction from a single image, but requires specialized rendering math compared to pinhole cameras.

#### Architecture overview

- **Core utilities** ([`gsplat/plenoptic/utils.py`](./gsplat/plenoptic/utils.py)): Defines a `PlenoCamera` class that extends standard cameras with plenoptic parameters, a `PlenopticSceneManager` for loading COLMAP data from plenoptic reconstruction software (PlenoSFM), and helper functions for depth, disparity, and plenoptic-specific metrics.

- **Dataset parsing** ([`examples/datasets/colmap.py`](./examples/datasets/colmap.py)): Extended COLMAP parser to handle plenoptic camera format. Loads a dictionary of plenoptic-specific parameters (lens geometry, microlens spacing, etc.) and passes it to the rasterization function.

- **Metrics** ([`examples/simple_trainer.py`](./examples/simple_trainer.py)): Training uses masked metrics (`masked_ssim`, `masked_lpips`, `MaskedPSNR`) that only evaluate within the valid regions of microlens images.

#### Projection stage

The plenoptic projection stage is implemented only in the fully-fused GPU kernel (no multi-GPU, packed, or unscented transform variants available currently).

**Kernel design**: The main kernel `projection_ewa_3dgs_fused_fwd_kernel` is parallelized over Batch (typically 1), Camera (1 for plenoptic), Gaussians, and the number of microlenses viewing each Gaussian.

**Microlens grid**: Microlenses are arranged in a hexagonal grid. For a given hexagonal radius `lens_ray`, the total number of microlenses is computed as:
```
microlenses_number = 3 * lens_ray * (lens_ray - 1) + 1
```

**Three-step projection pipeline**: For each 3D Gaussian, the kernel performs:
1. **Main lens projection**: Project the 3D Gaussian through the camera's main lens to get a "virtual Gaussian".
2. **Microlens selection**: Find the nearest microlens to this virtual Gaussian, then select the neighboring microlens according to the thread's microlens index within the hexagonal grid.
3. **Microlens projection**: Project the virtual Gaussian through the selected microlens to get 2D screen positions and covariances.

**Output**: For each 3D Gaussian, this produces L projected Gaussians (one per viewing microlens). The total output is L × N × B × C 2D Gaussians (L = number of microlenses viewing a Gaussian, N = number of 3D Gaussians in the scene, B = batch size, C = number of cameras).

The projection math is implemented in GPU functions within [`gsplat/cuda/include/Utils.cuh`](./gsplat/cuda/include/Utils.cuh), dispatched based on camera type.

**Backward pass**: Gradients flow through the same three-step pipeline in reverse order, implemented in `ProjectionEWA3DGSFused.cu` and `Utils.cuh`. Parallelization and thread layout mirror the forward pass.

#### Rasterization stage

The rasterization kernel `rasterize_to_pixels_3dgs_fwd_kernel` in [`gsplat/cuda/csrc/RasterizeToPixels3DGSFwd.cu`](./gsplat/cuda/csrc/RasterizeToPixels3DGSFwd.cu) is mostly unchanged from standard gsplat. The key adaptation is a **spatial mask** applied during per-pixel compositing: each 2D Gaussian only contributes to pixels that fall within its corresponding microlens's sensor region (the microlens diameter on the sensor).

**Backward pass**: The backward kernel in [`gsplat/cuda/csrc/RasterizeToPixels3DGSBwd.cu`](./gsplat/cuda/csrc/RasterizeToPixels3DGSBwd.cu) applies the same mask when accumulating gradients, ensuring gradients only flow from valid pixel regions.


