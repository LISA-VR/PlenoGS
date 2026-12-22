import math
import os
import time
from dataclasses import dataclass, field
from tqdm import tqdm
from pathlib import Path
from typing import Literal, Optional, List

import numpy as np
import torch
import tyro
from PIL import Image
from torch import Tensor, optim

from gsplat import rasterization, rasterization_2dgs
from gsplat.plenoptic.utils import PlenoCamera, PlenopticSceneManager


@dataclass
class PlenopticParams:
    """Parameters for plenoptic camera model."""
    mla_center_x: float = 0.0
    mla_center_y: float = 0.0
    mla_rotation: float = 0.0
    mla_diameter: float = 0.014  # microlens diameter in meters
    pix: float = 0.0000052  # pixel size in meters
    F: float = 0.050  # main lens focal length in meters
    M: float = 0.000125  # microlens focal length in meters
    s: float = 0.0005  # distance between MLA and sensor in meters
    ml_center_x: float = 0.0
    ml_center_y: float = 0.0
    microlens_nbr: int = 100
    width: int = 256
    height: int = 256
    lens_ray: int = 4
    lens_per_gaussian: int = 37  # 3*lens_ray*(lens_ray-1)+1

    @classmethod
    def from_colmap_dir(cls, data_dir: str, lens_ray: int = 4) -> "PlenopticParams":
        """Load plenoptic camera parameters from a COLMAP-style directory.
        
        Args:
            data_dir: Path to data directory containing sparse/0/cameras.txt or sparse/cameras.txt
            lens_ray: Number of lens rays for rendering
            
        Returns:
            PlenopticParams instance with loaded parameters
        """
        # Find the colmap directory
        colmap_dir = os.path.join(data_dir, "sparse/0/")
        if not os.path.exists(colmap_dir):
            colmap_dir = os.path.join(data_dir, "sparse/")
        
        if not os.path.exists(colmap_dir):
            raise ValueError(f"COLMAP directory not found in {data_dir}")
        
        # Load cameras using PlenopticSceneManager
        manager = PlenopticSceneManager(colmap_dir)
        manager.load_cameras()
        
        # Get the first camera (assuming single camera setup for image fitting)
        camera_id = list(manager.cameras.keys())[0]
        cam = manager.cameras[camera_id]
        
        if cam.camera_type != 6 and cam.camera_type != 'PLENOPTIC':
            raise ValueError(f"Camera is not plenoptic type. Got type: {cam.camera_type}")
        
        # Convert mm to meters where needed (matching colmap.py)
        return cls(
            mla_center_x=cam.mla_center_x,
            mla_center_y=cam.mla_center_y,
            mla_rotation=cam.mla_rotation,
            mla_diameter=cam.mla_diameter,
            pix=cam.pix / 1000.0,  # mm to meters
            F=cam.F / 1000.0,      # mm to meters
            M=cam.M / 1000.0,      # mm to meters
            s=cam.s / 1000.0,      # mm to meters
            ml_center_x=cam.ml_center_x / 1000.0,  # mm to meters
            ml_center_y=cam.ml_center_y / 1000.0,  # mm to meters
            microlens_nbr=cam.microlens_nbr,
            width=cam.width,
            height=cam.height,
            lens_ray=lens_ray,
            lens_per_gaussian=3 * lens_ray * (lens_ray - 1) + 1,
        )
    
    @classmethod
    def from_camera_file(cls, camera_file: str, lens_ray: int = 4) -> "PlenopticParams":
        """Load plenoptic camera parameters directly from a cameras.txt file.
        
        Args:
            camera_file: Path to cameras.txt file
            lens_ray: Number of lens rays for rendering
            
        Returns:
            PlenopticParams instance with loaded parameters
        """
        cam = PlenoCamera.CameraFromTxtFile(camera_file)
        
        if cam.camera_type != 6 and cam.camera_type != 'PLENOPTIC':
            raise ValueError(f"Camera is not plenoptic type. Got type: {cam.camera_type}")
        
        # Convert mm to meters where needed
        return cls(
            mla_center_x=cam.mla_center_x,
            mla_center_y=cam.mla_center_y,
            mla_rotation=cam.mla_rotation,
            mla_diameter=cam.mla_diameter,
            pix=cam.pix / 1000.0,
            F=cam.F / 1000.0,
            M=cam.M / 1000.0,
            s=cam.s / 1000.0,
            ml_center_x=cam.ml_center_x / 1000.0,
            ml_center_y=cam.ml_center_y / 1000.0,
            microlens_nbr=cam.microlens_nbr,
            width=cam.width,
            height=cam.height,
            lens_ray=lens_ray,
            lens_per_gaussian=3 * lens_ray * (lens_ray - 1) + 1,
        )
    
    def get_K_matrix(self) -> np.ndarray:
        """Get the 4x4 K matrix for plenoptic camera."""
        F = self.F * 1000  # convert back to mm for K matrix
        return np.array([
            [F, 0, 0, 0],
            [0, F, 0, 0],
            [0, 0, F, 0],
            [0, 0, -1, F]
        ], dtype=np.float32)
    
    def to_cam_params_array(self) -> np.ndarray:
        """Convert to the cam_params array format expected by rasterization."""
        return np.array([
            self.mla_center_x,
            self.mla_center_y,
            self.mla_rotation,
            self.mla_diameter,
            self.pix,
            self.F,
            self.M,
            self.s,
            self.ml_center_x,
            self.ml_center_y,
            self.microlens_nbr,
            self.width,
            self.height,
            self.lens_ray,
            self.lens_per_gaussian,
        ], dtype=np.float32)


class SimpleTrainer:
    """Trains random gaussians to fit an image."""

    def __init__(
        self,
        gt_image: Tensor,
        num_points: int = 2000,
        camera_model: Literal["pinhole", "ortho", "fisheye", "plenoptic"] = "plenoptic",
        plenoptic_params: Optional[PlenopticParams] = None,
    ):
        self.device = torch.device("cuda:0")
        self.gt_image = gt_image.to(device=self.device)
        self.num_points = num_points

        fov_x = math.pi / 2.0
        self.H, self.W = gt_image.shape[0], gt_image.shape[1]
        self.focal = 0.5 * float(self.W) / math.tan(0.5 * fov_x)
        self.img_size = torch.tensor([self.W, self.H, 1], device=self.device)
        
        self.camera_model = camera_model
        self.plenoptic_params = plenoptic_params
        
        # Setup cam_params for plenoptic camera
        if camera_model == "plenoptic":
            if plenoptic_params is None:
                raise ValueError("plenoptic_params is required for plenoptic camera model. "
                               "Use PlenopticParams.from_colmap_dir() to load from a data directory.")
            self.cam_params = {0: plenoptic_params.to_cam_params_array()}
        else:
            self.cam_params = None

        self._init_gaussians()

    def _init_gaussians(self):
        """Random gaussians"""
        bd = 2

        self.means = bd * (torch.rand(self.num_points, 3, device=self.device) - 0.5)
        self.scales = torch.rand(self.num_points, 3, device=self.device)
        d = 3
        self.rgbs = torch.rand(self.num_points, d, device=self.device)

        u = torch.rand(self.num_points, 1, device=self.device)
        v = torch.rand(self.num_points, 1, device=self.device)
        w = torch.rand(self.num_points, 1, device=self.device)

        self.quats = torch.cat(
            [
                torch.sqrt(1.0 - u) * torch.sin(2.0 * math.pi * v),
                torch.sqrt(1.0 - u) * torch.cos(2.0 * math.pi * v),
                torch.sqrt(u) * torch.sin(2.0 * math.pi * w),
                torch.sqrt(u) * torch.cos(2.0 * math.pi * w),
            ],
            -1,
        )
        self.opacities = torch.ones((self.num_points), device=self.device)

        self.viewmat = torch.tensor(
            [
                [1.0, 0.0, 0.0, 0.0],
                [0.0, 1.0, 0.0, 0.0],
                [0.0, 0.0, 1.0, 8.0],
                [0.0, 0.0, 0.0, 1.0],
            ],
            device=self.device,
        )
        self.background = torch.zeros(d, device=self.device)

        self.means.requires_grad = True
        self.scales.requires_grad = True
        self.quats.requires_grad = True
        self.rgbs.requires_grad = True
        self.opacities.requires_grad = True
        self.viewmat.requires_grad = False

    def train(
        self,
        iterations: int = 1000,
        lr: float = 0.01,
        save_imgs: bool = False,
        model_type: Literal["3dgs", "2dgs"] = "3dgs",
    ):
        optimizer = optim.Adam(
            [self.rgbs, self.means, self.scales, self.opacities, self.quats], lr
        )
        mse_loss = torch.nn.MSELoss()
        frames = []
        times = [0] * 2  # rasterization, backward
        
        # Setup K matrix based on camera model
        if self.camera_model == "plenoptic":
            # For plenoptic, K is 4x4
            K = torch.from_numpy(self.plenoptic_params.get_K_matrix()).to(self.device)
        else:
            K = torch.tensor(
                [
                    [self.focal, 0, self.W / 2],
                    [0, self.focal, self.H / 2],
                    [0, 0, 1],
                ],
                device=self.device,
            )

        if model_type == "3dgs":
            rasterize_fnc = rasterization
        elif model_type == "2dgs":
            rasterize_fnc = rasterization_2dgs

        for iter in tqdm(range(iterations)):
            start = time.time()

            renders = rasterize_fnc(
                self.means,
                self.quats / self.quats.norm(dim=-1, keepdim=True),
                self.scales,
                torch.sigmoid(self.opacities),
                torch.sigmoid(self.rgbs),
                self.viewmat[None],
                K[None],
                self.W,
                self.H,
                packed=False,
                camera_model=self.camera_model,
                cam_params=self.cam_params,
            )[0]
            out_img = renders[0]
            torch.cuda.synchronize()
            times[0] += time.time() - start
            loss = mse_loss(out_img, self.gt_image)
            optimizer.zero_grad()
            start = time.time()
            loss.backward()
            torch.cuda.synchronize()
            times[1] += time.time() - start
            optimizer.step()
            print(f"Iteration {iter + 1}/{iterations}, Loss: {loss.item()}")

            if save_imgs and iter % 5 == 0:
                frames.append((out_img.detach().cpu().numpy() * 255).astype(np.uint8))
        if save_imgs:
            # save them as a gif with PIL
            frames = [Image.fromarray(frame) for frame in frames]
            out_dir = os.path.join(os.getcwd(), "results")
            os.makedirs(out_dir, exist_ok=True)
            frames[0].save(
                f"{out_dir}/training.gif",
                save_all=True,
                append_images=frames[1:],
                optimize=False,
                duration=5,
                loop=0,
            )
        print(f"Total(s):\nRasterization: {times[0]:.3f}, Backward: {times[1]:.3f}")
        print(
            f"Per step(s):\nRasterization: {times[0]/iterations:.5f}, Backward: {times[1]/iterations:.5f}"
        )


def image_path_to_tensor(image_path: Path):
    import torchvision.transforms as transforms

    img = Image.open(image_path)
    transform = transforms.ToTensor()
    img_tensor = transform(img).permute(1, 2, 0)[..., :3]
    return img_tensor


def main(
    height: int = 256,
    width: int = 256,
    num_points: int = 100000,
    save_imgs: bool = True,
    img_path: Optional[Path] = None,
    iterations: int = 200,
    lr: float = 0.01,
    model_type: Literal["3dgs", "2dgs"] = "3dgs",
    camera_model: Literal["pinhole", "ortho", "fisheye", "plenoptic"] = "plenoptic",
    # For plenoptic: path to COLMAP-style data directory containing sparse/0/cameras.txt
    data_dir: Optional[Path] = None,
    # Or direct path to cameras.txt file
    camera_file: Optional[Path] = None,
    # Plenoptic rendering parameter
    lens_ray: int = 4,
) -> None:
    """Train Gaussians to fit an image.
    
    For plenoptic cameras, provide either:
    - data_dir: Path to COLMAP-style directory (e.g., data/pleno/rabbit_solo/)
    - camera_file: Direct path to cameras.txt file
    
    Examples:
        # Pinhole camera (default)
        python image_fitting.py --img_path image.png
        
        # Plenoptic camera from data directory
        python image_fitting.py --camera_model plenoptic --data_dir data/pleno/rabbit_solo/ --img_path image.png
        
        # Plenoptic camera from camera file
        python image_fitting.py --camera_model plenoptic --camera_file path/to/cameras.txt --img_path image.png
    """
    if img_path:
        gt_image = image_path_to_tensor(img_path)
    else:
        gt_image = torch.ones((height, width, 3)) * 1.0
        # make top left and bottom right red, blue
        gt_image[: height // 2, : width // 2, :] = torch.tensor([1.0, 0.0, 0.0])
        gt_image[height // 2 :, width // 2 :, :] = torch.tensor([0.0, 0.0, 1.0])

    # Setup plenoptic params if needed
    plenoptic_params = None
    if camera_model == "plenoptic":
        if data_dir is not None:
            print(f"Loading plenoptic camera parameters from: {data_dir}")
            plenoptic_params = PlenopticParams.from_colmap_dir(str(data_dir), lens_ray=lens_ray)
        elif camera_file is not None:
            print(f"Loading plenoptic camera parameters from: {camera_file}")
            plenoptic_params = PlenopticParams.from_camera_file(str(camera_file), lens_ray=lens_ray)
        else:
            raise ValueError(
                "For plenoptic camera, you must provide either:\n"
                "  --data_dir: Path to COLMAP-style data directory\n"
                "  --camera_file: Direct path to cameras.txt file"
            )
        print(f"Loaded plenoptic params: F={plenoptic_params.F:.6f}m, "
              f"M={plenoptic_params.M:.6f}m, mla_diameter={plenoptic_params.mla_diameter}")

    trainer = SimpleTrainer(
        gt_image=gt_image,
        num_points=num_points,
        camera_model=camera_model,
        plenoptic_params=plenoptic_params,
    )
    trainer.train(
        iterations=iterations,
        lr=lr,
        save_imgs=save_imgs,
        model_type=model_type,
    )


if __name__ == "__main__":
    tyro.cli(main)
