"""Tests for the functions in the CUDA extension.

Usage:
```bash
pytest <THIS_PY_FILE> -s
```
"""

import math
import os

import pytest
import torch
from typing_extensions import Literal, Tuple, assert_never

from gsplat._helper import load_test_data
from gsplat.plenoptic.utils import PlenoCamera

device = torch.device("cuda:0")


PLENO_CAMERA_FILE = "../examples/data/pleno/rabbit/sparse/cameras.txt"
cam = PlenoCamera.CameraFromTxtFile(PLENO_CAMERA_FILE)
C = 1

cam.width = 3840
cam.height = 2160
lens_ray = 4
lens_per_gaussian = 3*lens_ray*(lens_ray-1)+1

# here the /1000 is to convert from mm to meters

params = {"mla_center_x": cam.mla_center_x,
        "mla_center_y": cam.mla_center_y,
        "mla_rotation": cam.mla_rotation,
        "mla_diameter": cam.mla_diameter,
        "pix": cam.pix/1000.0,
        "F": cam.F/1000.0,
        "M": cam.M/1000.0,
        "s": cam.s/1000.0,
        "ml_center_x": cam.ml_center_x/1000.0,
        "ml_center_y": cam.ml_center_y/1000.0,
        "microlens_nbr": cam.microlens_nbr,
        "width": cam.width,
        "height": cam.height,
        "lens_ray": lens_ray,
        "lens_per_gaussian": lens_per_gaussian,
        "MLA_grid_orientation": "horizontal"}
            
cam_params = {}
cam_params[0] = params


cam_params_tensor = torch.zeros((C, 16), device=device)  # Assuming P=14 for plenoptic parameters
for i in range(C):
    cam_params_tensor[i, 0] = cam_params[i]["mla_center_x"]
    cam_params_tensor[i, 1] = cam_params[i]["mla_center_y"]
    cam_params_tensor[i, 2] = cam_params[i]["mla_rotation"]
    cam_params_tensor[i, 3] = cam_params[i]["mla_diameter"]
    cam_params_tensor[i, 4] = cam_params[i]["pix"]
    cam_params_tensor[i, 5] = cam_params[i]["F"]
    cam_params_tensor[i, 6] = cam_params[i]["M"]
    cam_params_tensor[i, 7] = cam_params[i]["s"]
    cam_params_tensor[i, 8] = cam_params[i]["ml_center_x"]
    cam_params_tensor[i, 9] = cam_params[i]["ml_center_y"]
    cam_params_tensor[i, 10] = cam_params[i]["microlens_nbr"]
    cam_params_tensor[i, 11] = cam_params[i]["width"]
    cam_params_tensor[i, 12] = cam_params[i]["height"]
    cam_params_tensor[i, 13] = cam_params[i]["lens_ray"]
    cam_params_tensor[i, 14] = cam_params[i]["lens_per_gaussian"]
    cam_params_tensor[i, 15] = 0.0 if cam_params[i]["MLA_grid_orientation"] == "horizontal" else 1.0  


def expand(data: dict, batch_dims: Tuple[int, ...]):
    # append multiple batch dimensions to the front of the tensor
    # eg. x.shape = [N, 3], batch_dims = (1, 2), return shape is [1, 2, N, 3]
    # eg. x.shape = [N, 3], batch_dims = (), return shape is [N, 3]
    ret = {}
    for k, v in data.items():
        if isinstance(v, torch.Tensor) and len(batch_dims) > 0:
            new_shape = batch_dims + v.shape
            ret[k] = v.expand(new_shape)
        else:
            ret[k] = v
    return ret



@pytest.fixture
def test_data():
    (
        means,
        quats,
        scales,
        opacities,
        colors,
        viewmats,
        Ks,
        width,
        height,
    ) = load_test_data(
        device=device,
        data_path=os.path.join(os.path.dirname(__file__), "../assets/test_garden.npz"),
    )
    return {
        "means": means,  # [N, 3]
        "quats": quats,  # [N, 4]
        "scales": scales,  # [N, 3]
        "opacities": opacities,  # [N]
        "viewmats": viewmats,  # [C, 4, 4]
        "Ks": Ks,  # [C, 3, 3]
        "width": width,
        "height": height,
    }





@pytest.mark.skipif(not torch.cuda.is_available(), reason="No CUDA device")
@pytest.mark.parametrize("camera_model", ["plenoptic"])
@pytest.mark.parametrize("fused", [True])
@pytest.mark.parametrize("calc_compensations", [False])
@pytest.mark.parametrize("batch_dims", [()]) #, (2,), (1, 2)
def test_projection(
    test_data,
    fused: bool,
    calc_compensations: bool,
    camera_model: Literal["plenoptic"],
    batch_dims: Tuple[int, ...],
):
    from gsplat.cuda._torch_impl import _fully_fused_projection
    from gsplat.cuda._wrapper import fully_fused_projection, quat_scale_to_covar_preci

    torch.manual_seed(42)
    
    

    test_data = expand(test_data, batch_dims)
    
    #update cam_params height and width to match test data
    cam_params_tensor[:, 11] = test_data["width"]
    cam_params_tensor[:, 12] = test_data["height"]
    
    Ks = test_data["Ks"]
    viewmats = test_data["viewmats"]
    height = test_data["height"]
    width = test_data["width"]
    quats = test_data["quats"]
    scales = test_data["scales"]
    means = test_data["means"]

    viewmats.requires_grad = True
    quats.requires_grad = True
    scales.requires_grad = True
    means.requires_grad = True

    # forward
    if fused:
        radii, means2d, depths, conics, compensations, microlens_centers = fully_fused_projection(
            means,
            None,
            quats,
            scales,
            viewmats,
            Ks,
            width,
            height,
            calc_compensations=calc_compensations,
            camera_model=camera_model,
            cam_params=cam_params_tensor,
        )
    else:
        covars, _ = quat_scale_to_covar_preci(quats, scales, triu=True)  # [..., N, 6]
        radii, means2d, depths, conics, compensations, microlens_centers = fully_fused_projection(
            means,
            covars,
            None,
            None,
            viewmats,
            Ks,
            width,
            height,
            calc_compensations=calc_compensations,
            camera_model=camera_model,
            cam_params=cam_params_tensor,
        )
    _covars, _ = quat_scale_to_covar_preci(quats, scales, triu=False)  # [..., N, 3, 3]
    _radii, _means2d, _depths, _conics, _compensations, _microlens_centers = _fully_fused_projection(
        means,
        _covars,
        viewmats,
        Ks,
        width,
        height,
        calc_compensations=calc_compensations,
        camera_model=camera_model,
        cam_params=cam_params,
    )
    
    # After computing both results, add this before the assert:
    # radii shape: [C, N, L, 2]
    cuda_valid = (radii > 0).any(dim=-1).any(dim=-1)  # [C, N] - any microlens valid
    torch_valid = (_radii > 0).any(dim=-1).any(dim=-1)  # [C, N]
    mismatch_mask = cuda_valid != torch_valid

    if mismatch_mask.any():
        # Get first mismatched Gaussian
        idx = torch.where(mismatch_mask)
        c_idx = idx[0][0].item()
        n_idx = idx[1][0].item()
        
        print(f"\n=== Debug for Gaussian (c={c_idx}, n={n_idx}) ===")
        
        # Compare depths
        print(f"CUDA depths[{c_idx},{n_idx},0]: {depths[c_idx, n_idx, 0].item():.6f}")
        print(f"PyTorch depths[{c_idx},{n_idx},0]: {_depths[c_idx, n_idx, 0].item():.6f}")
        
        # Compare means2d
        print(f"\nCUDA means2d[0:3]:\n{means2d[c_idx, n_idx, :3]}")
        print(f"PyTorch means2d[0:3]:\n{_means2d[c_idx, n_idx, :3]}")
        
        # Compare conics (related to covariance)
        print(f"\nCUDA conics[0]: {conics[c_idx, n_idx, 0]}")
        print(f"PyTorch conics[0]: {_conics[c_idx, n_idx, 0]}")
        
        # Compare microlens centers
        print(f"\nCUDA microlens_centers[0:3]:\n{microlens_centers[c_idx, n_idx, :3]}")
        print(f"PyTorch microlens_centers[0:3]:\n{_microlens_centers[c_idx, n_idx, :3]}")
        
        # Check radii values
        print(f"\nCUDA radii: {radii[c_idx, n_idx, 0]}")
        print(f"PyTorch radii: {_radii[c_idx, n_idx, 0]}")
        
        # Check image bounds
        print(f"\nImage size: {width}x{height}")

    # radii is integer so we allow for 1 unit difference
    valid = (radii > 0).all(dim=-1) & (_radii > 0).all(dim=-1)
    torch.testing.assert_close(radii, _radii, rtol=0, atol=1)
    torch.testing.assert_close(means2d[valid], _means2d[valid], rtol=1e-4, atol=1e-4)
    torch.testing.assert_close(depths[valid], _depths[valid], rtol=1e-4, atol=1e-4)
    torch.testing.assert_close(conics[valid], _conics[valid], rtol=1e-4, atol=1e-4)
    
    
    if calc_compensations:
        torch.testing.assert_close(
            compensations[valid], _compensations[valid], rtol=1e-4, atol=1e-3
        )
    torch.testing.assert_close(
        microlens_centers[valid], _microlens_centers[valid], rtol=1e-4, atol=1e-3
    )
    # backward
    v_means2d = torch.randn_like(means2d) * valid[..., None]
    v_depths = torch.randn_like(depths) * valid
    v_conics = torch.randn_like(conics) * valid[..., None]
    if calc_compensations:
        v_compensations = torch.randn_like(compensations) * valid
    v_viewmats, v_quats, v_scales, v_means = torch.autograd.grad(
        (means2d * v_means2d).sum()
        + (depths * v_depths).sum()
        + (conics * v_conics).sum()
        + ((compensations * v_compensations).sum() if calc_compensations else 0),
        (viewmats, quats, scales, means),
    )
    _v_viewmats, _v_quats, _v_scales, _v_means = torch.autograd.grad(
        (_means2d * v_means2d).sum()
        + (_depths * v_depths).sum()
        + (_conics * v_conics).sum()
        + ((_compensations * v_compensations).sum() if calc_compensations else 0),
        (viewmats, quats, scales, means),
    )

    #torch.testing.assert_close(v_viewmats, _v_viewmats, rtol=2e-3, atol=2e-3)
    torch.testing.assert_close(v_quats, _v_quats, rtol=2e-1, atol=2e-2)
    torch.testing.assert_close(v_scales, _v_scales, rtol=5e-1, atol=2e-1)
    torch.testing.assert_close(v_means, _v_means, rtol=1e-2, atol=6e-2)