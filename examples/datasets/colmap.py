import json
import os
import re
from typing import Any, Dict, List, Optional

import cv2
import imageio.v2 as imageio
import numpy as np
import torch
from PIL import Image
from pycolmap import SceneManager
from tqdm import tqdm
from typing_extensions import assert_never

from gsplat.plenoptic.utils import (
    PlenopticSceneManager,
    load_disparity_maps_from_folder,
)

from .normalize import (
    align_principal_axes,
    similarity_from_cameras,
    transform_cameras,
    transform_points,
)


def _get_rel_paths(path_dir: str) -> List[str]:
    """Recursively get relative paths of files in a directory."""
    paths = []
    for dp, dn, fn in os.walk(path_dir):
        for f in fn:
            paths.append(os.path.relpath(os.path.join(dp, f), path_dir))
    return paths


def _natural_key(path_str: str) -> List[object]:
    """Key for natural sorting (e.g., 2 before 11)."""
    parts = re.split(r"(\d+)", path_str)
    key: List[object] = []
    for part in parts:
        if part.isdigit():
            key.append(int(part))
        else:
            key.append(part.lower())
    return key


def _resize_image_folder(image_dir: str, resized_dir: str, factor: int) -> str:
    """Resize image folder."""
    print(f"Downscaling images by {factor}x from {image_dir} to {resized_dir}.")
    os.makedirs(resized_dir, exist_ok=True)

    image_files = _get_rel_paths(image_dir)
    for image_file in tqdm(image_files):
        image_path = os.path.join(image_dir, image_file)
        resized_path = os.path.join(
            resized_dir, os.path.splitext(image_file)[0] + ".png"
        )
        if os.path.isfile(resized_path):
            continue
        image = imageio.imread(image_path)[..., :3]
        resized_size = (
            int(round(image.shape[1] / factor)),
            int(round(image.shape[0] / factor)),
        )
        resized_image = np.array(
            Image.fromarray(image).resize(resized_size, Image.BICUBIC)
        )
        imageio.imwrite(resized_path, resized_image)
    return resized_dir


class Parser:
    """COLMAP parser."""

    def __init__(
        self,
        data_dir: str,
        factor: int = 1,
        normalize: bool = False,
        test_every: int = 8,
        max_disparity: float = 14.0625,
        depth_loss: bool = False,
    ):
        self.data_dir = data_dir
        self.factor = factor
        self.normalize = normalize
        self.test_every = test_every
        self.max_disparity = max_disparity
        self.depth_loss = depth_loss
        colmap_dir = os.path.join(data_dir, "sparse/0/")
        if not os.path.exists(colmap_dir):
            colmap_dir = os.path.join(data_dir, "sparse")
        assert os.path.exists(
            colmap_dir
        ), f"COLMAP directory {colmap_dir} does not exist."

        manager = PlenopticSceneManager(colmap_dir)
        manager.load_cameras()
        manager.load_images()
        manager.load_points3D()

        # Extract extrinsic matrices in world-to-camera format.
        imdata = manager.images
        w2c_mats = []
        camera_ids = []
        Ks_dict = dict()
        params_dict = dict()
        imsize_dict = dict()  # width, height
        mask_dict = dict()
        bottom = np.array([0, 0, 0, 1]).reshape(1, 4)
        for k in imdata:
            im = imdata[k]
            rot = im.R()
            trans = im.tvec.reshape(3, 1)
            w2c = np.concatenate([np.concatenate([rot, trans], 1), bottom], axis=0)
            w2c_mats.append(w2c)

            # support different camera intrinsics
            camera_id = im.camera_id
            camera_ids.append(camera_id)

            # camera intrinsics
            cam = manager.cameras[camera_id]
            if cam.camera_type != 6 and cam.camera_type != 'PLENOPTIC':
                fx, fy, cx, cy = cam.fx, cam.fy, cam.cx, cam.cy
                K = np.array([[fx, 0, cx], [0, fy, cy], [0, 0, 1]])
                K[:2, :] /= factor
                Ks_dict[camera_id] = K

            # Get distortion parameters.
            type_ = cam.camera_type
            if type_ == 0 or type_ == "SIMPLE_PINHOLE":
                params = np.empty(0, dtype=np.float32)
                camtype = "perspective"
            elif type_ == 1 or type_ == "PINHOLE":
                params = np.empty(0, dtype=np.float32)
                camtype = "perspective"
            if type_ == 2 or type_ == "SIMPLE_RADIAL":
                params = np.array([cam.k1, 0.0, 0.0, 0.0], dtype=np.float32)
                camtype = "perspective"
            elif type_ == 3 or type_ == "RADIAL":
                params = np.array([cam.k1, cam.k2, 0.0, 0.0], dtype=np.float32)
                camtype = "perspective"
            elif type_ == 4 or type_ == "OPENCV":
                params = np.array([cam.k1, cam.k2, cam.p1, cam.p2], dtype=np.float32)
                camtype = "perspective"
            elif type_ == 5 or type_ == "OPENCV_FISHEYE":
                params = np.array([cam.k1, cam.k2, cam.k3, cam.k4], dtype=np.float32)
                camtype = "fisheye"
            elif type_ == 6 or type_ == "PLENOPTIC":
                assert(factor == 1), "Plenoptic camera model not supported for downsampled images."
                # here the /1000 is to convert from mm to meters
                params = {"mla_center_x": cam.mla_center_x,
                    "mla_center_y": cam.mla_center_y,
                    "mla_rotation": cam.mla_rotation,
                    "mla_diameter": cam.mla_diameter,
                    "pix": cam.pix,
                    "F": cam.F,
                    "M": cam.M,
                    "s": cam.s,
                    "ml_center_x": cam.ml_center_x,
                    "ml_center_y": cam.ml_center_y,
                    "microlens_nbr": cam.microlens_nbr,
                    "width": cam.width,
                    "height": cam.height,
                    "MLA_grid_orientation": cam.MLA_grid_orientation}
                
                    
                camtype = "plenoptic"
                F, M = cam.F, cam.M
                KM = np.array([[F, 0, 0, 0], [0, F, 0, 0], [0, 0, F, 0], [0, 0, -1, F]])
                Ks_dict[camera_id] = KM
                
            assert (
                camtype == "perspective" or camtype == "fisheye" or camtype == "plenoptic"
            ), f"Only perspective, fisheye and plenoptic cameras are supported, got {type_}"

            params_dict[camera_id] = params
            imsize_dict[camera_id] = (cam.width // factor, cam.height // factor)
            mask_dict[camera_id] = None
        print(
            f"[Parser] {len(imdata)} images, taken by {len(set(camera_ids))} cameras."
        )

        if len(imdata) == 0:
            raise ValueError("No images found in COLMAP.")
        if not (type_ == 0 or type_ == 1) and camtype != "plenoptic":
            print("Warning: COLMAP Camera is not PINHOLE. Images have distortion.")

        w2c_mats = np.stack(w2c_mats, axis=0)

        # Convert extrinsics to camera-to-world.
        camtoworlds = np.linalg.inv(w2c_mats)

        # Image names from COLMAP. No need for permuting the poses according to
        # image names anymore.
        image_names = [imdata[k].name for k in imdata]

        # Previous Nerf results were generated with images sorted by filename,
        # ensure metrics are reported on the same test set.
        inds = sorted(range(len(image_names)), key=lambda i: _natural_key(image_names[i]))
        image_names = [image_names[i] for i in inds]
        camtoworlds = camtoworlds[inds]
        camera_ids = [camera_ids[i] for i in inds]

        # Load extended metadata. Used by Bilarf dataset.
        self.extconf = {
            "spiral_radius_scale": 1.0,
            "no_factor_suffix": False,
        }
        extconf_file = os.path.join(data_dir, "ext_metadata.json")
        if os.path.exists(extconf_file):
            with open(extconf_file) as f:
                self.extconf.update(json.load(f))

        # Load bounds if possible (only used in forward facing scenes).
        self.bounds = np.array([0.01, 1.0])
        posefile = os.path.join(data_dir, "poses_bounds.npy")
        if os.path.exists(posefile):
            self.bounds = np.load(posefile)[:, -2:]

        # Load images.
        if factor > 1 and not self.extconf["no_factor_suffix"]:
            image_dir_suffix = f"_{factor}"
        else:
            image_dir_suffix = ""
        colmap_image_dir = os.path.join(data_dir, "images")
        image_dir = os.path.join(data_dir, "images" + image_dir_suffix)
        for d in [image_dir, colmap_image_dir]:
            if not os.path.exists(d):
                raise ValueError(f"Image folder {d} does not exist.")

        # Downsampled images may have different names vs images used for COLMAP,
        # so we need to map between the two sorted lists of files.
        colmap_files = sorted(_get_rel_paths(colmap_image_dir), key=_natural_key)
        image_files = sorted(_get_rel_paths(image_dir), key=_natural_key)
        if factor > 1 and os.path.splitext(image_files[0])[1].lower() == ".jpg":
            image_dir = _resize_image_folder(
                colmap_image_dir, image_dir + "_png", factor=factor
            )
            image_files = sorted(_get_rel_paths(image_dir), key=_natural_key)
        colmap_to_image = dict(zip(colmap_files, image_files))
        print("colmap_to_image:", colmap_to_image)
        image_paths = [os.path.join(image_dir, colmap_to_image[f]) for f in image_names]

        # 3D points and {image_name -> [point_idx]}
        points = manager.points3D.astype(np.float32)
        points_err = manager.point3D_errors.astype(np.float32)
        points_rgb = manager.point3D_colors.astype(np.uint8)
        point_indices = dict()

        image_id_to_name = {v: k for k, v in manager.name_to_image_id.items()}
        print(image_id_to_name)
        for point_id, data in manager.point3D_id_to_images.items():
            for image_id, _ in data:
                image_name = image_id_to_name[image_id]
                point_idx = manager.point3D_id_to_point3D_idx[point_id]
                point_indices.setdefault(image_name, []).append(point_idx)
        point_indices = {
            k: np.array(v).astype(np.int32) for k, v in point_indices.items()
        }

        # Normalize the world space.
        if normalize:
            T1 = similarity_from_cameras(camtoworlds)
            camtoworlds = transform_cameras(T1, camtoworlds)
            points = transform_points(T1, points)

            T2 = align_principal_axes(points)
            camtoworlds = transform_cameras(T2, camtoworlds)
            points = transform_points(T2, points)

            transform = T2 @ T1

            # Fix for up side down. We assume more points towards
            # the bottom of the scene which is true when ground floor is
            # present in the images.
            if np.median(points[:, 2]) > np.mean(points[:, 2]):
                # rotate 180 degrees around x axis such that z is flipped
                T3 = np.array(
                    [
                        [1.0, 0.0, 0.0, 0.0],
                        [0.0, -1.0, 0.0, 0.0],
                        [0.0, 0.0, -1.0, 0.0],
                        [0.0, 0.0, 0.0, 1.0],
                    ]
                )
                camtoworlds = transform_cameras(T3, camtoworlds)
                points = transform_points(T3, points)
                transform = T3 @ transform
        else:
            transform = np.eye(4)

        if normalize and camtype == "plenoptic":
            # Apply world scale to physical-length parameters (meters).
            world_scale = np.linalg.norm(transform[:3, 0])
            for params in params_dict.values():
                params["pix"] *= world_scale
                params["F"] *= world_scale
                params["M"] *= world_scale
                params["s"] *= world_scale
                params["ml_center_x"] *= world_scale
                params["ml_center_y"] *= world_scale

        self.image_names = image_names  # List[str], (num_images,)
        self.image_paths = image_paths  # List[str], (num_images,)
        self.camtoworlds = camtoworlds  # np.ndarray, (num_images, 4, 4)
        self.camera_ids = camera_ids  # List[int], (num_images,)
        self.Ks_dict = Ks_dict  # Dict of camera_id -> K
        self.params_dict = params_dict  # Dict of camera_id -> params
        self.imsize_dict = imsize_dict  # Dict of camera_id -> (width, height)
        self.mask_dict = mask_dict  # Dict of camera_id -> mask
        self.points = points  # np.ndarray, (num_points, 3)
        self.points_err = points_err  # np.ndarray, (num_points,)
        self.points_rgb = points_rgb  # np.ndarray, (num_points, 3)
        self.point_indices = point_indices  # Dict[str, np.ndarray], image_name -> [M,]
        self.transform = transform  # np.ndarray, (4, 4)
        
        # Load plenoptic disparity maps if available (for depth loss)
        self.depth_maps = {}  # Dict[str, np.ndarray], image_name -> depth map
        self.is_plenoptic = camtype == "plenoptic"
        if self.is_plenoptic and depth_loss:
            disparity_dir = os.path.join(data_dir, "disparity")
            if os.path.exists(disparity_dir):
                # Get plenoptic camera parameters for disparity-to-depth conversion
                cam_id = list(params_dict.keys())[0]
                plenoptic_params = params_dict[cam_id]
                
                
                self.depth_maps = load_disparity_maps_from_folder(
                    disparity_dir=disparity_dir,
                    image_names=image_names,
                    plenoptic_params=plenoptic_params,
                    convert_to_depth=True,
                    max_disparity=max_disparity,
                )
                print(f"[Parser] Loaded {len(self.depth_maps)} plenoptic depth maps.")
            else:
                print(f"[Parser] No disparity folder found at {disparity_dir}")

        # load one image to check the size. In the case of tanksandtemples dataset, the
        # intrinsics stored in COLMAP corresponds to 2x upsampled images.
        actual_image = imageio.imread(self.image_paths[0])[..., :3]
        actual_height, actual_width = actual_image.shape[:2]
        print("camera_ids:", set(self.camera_ids))
        colmap_width, colmap_height = self.imsize_dict[self.camera_ids[0]]
        print("colmap image size:", (colmap_width, colmap_height))
        s_height, s_width = actual_height / colmap_height, actual_width / colmap_width
        for camera_id, K in self.Ks_dict.items():
            K[0, :] *= s_width
            K[1, :] *= s_height
            self.Ks_dict[camera_id] = K
            width, height = self.imsize_dict[camera_id]
            self.imsize_dict[camera_id] = (int(width * s_width), int(height * s_height))

        # undistortion
        self.mapx_dict = dict()
        self.mapy_dict = dict()
        self.roi_undist_dict = dict()
        for camera_id in self.params_dict.keys():
            params = self.params_dict[camera_id]
            if len(params) == 0:
                continue  # no distortion
            assert camera_id in self.Ks_dict, f"Missing K for camera {camera_id}"
            assert (
                camera_id in self.params_dict
            ), f"Missing params for camera {camera_id}"
            K = self.Ks_dict[camera_id]
            width, height = self.imsize_dict[camera_id]

            if camtype == "perspective":
                K_undist, roi_undist = cv2.getOptimalNewCameraMatrix(
                    K, params, (width, height), 0
                )
                mapx, mapy = cv2.initUndistortRectifyMap(
                    K, params, None, K_undist, (width, height), cv2.CV_32FC1
                )
                mask = None
            elif camtype == "fisheye":
                fx = K[0, 0]
                fy = K[1, 1]
                cx = K[0, 2]
                cy = K[1, 2]
                grid_x, grid_y = np.meshgrid(
                    np.arange(width, dtype=np.float32),
                    np.arange(height, dtype=np.float32),
                    indexing="xy",
                )
                x1 = (grid_x - cx) / fx
                y1 = (grid_y - cy) / fy
                theta = np.sqrt(x1**2 + y1**2)
                r = (
                    1.0
                    + params[0] * theta**2
                    + params[1] * theta**4
                    + params[2] * theta**6
                    + params[3] * theta**8
                )
                mapx = (fx * x1 * r + width // 2).astype(np.float32)
                mapy = (fy * y1 * r + height // 2).astype(np.float32)

                # Use mask to define ROI
                mask = np.logical_and(
                    np.logical_and(mapx > 0, mapy > 0),
                    np.logical_and(mapx < width - 1, mapy < height - 1),
                )
                y_indices, x_indices = np.nonzero(mask)
                y_min, y_max = y_indices.min(), y_indices.max() + 1
                x_min, x_max = x_indices.min(), x_indices.max() + 1
                mask = mask[y_min:y_max, x_min:x_max]
                K_undist = K.copy()
                K_undist[0, 2] -= x_min
                K_undist[1, 2] -= y_min
                roi_undist = [x_min, y_min, x_max - x_min, y_max - y_min]
                
            elif camtype == "plenoptic":
                # No undistortion for plenoptic cameras
                mapx = np.zeros((height, width), dtype=np.float32)
                mapy = np.zeros((height, width), dtype=np.float32)
                for y in range(height):
                    for x in range(width):
                        mapx[y, x] = x
                        mapy[y, x] = y
                K_undist = K
                roi_undist = [0, 0, width, height]
                mask = None
            else:
                assert_never(camtype)

            self.mapx_dict[camera_id] = mapx
            self.mapy_dict[camera_id] = mapy
            self.Ks_dict[camera_id] = K_undist
            self.roi_undist_dict[camera_id] = roi_undist
            self.imsize_dict[camera_id] = (roi_undist[2], roi_undist[3])
            self.mask_dict[camera_id] = mask

        # size of the scene measured by cameras
        camera_locations = camtoworlds[:, :3, 3]
        scene_center = np.mean(camera_locations, axis=0)
        dists = np.linalg.norm(camera_locations - scene_center, axis=1)
        self.scene_scale = np.max(dists)


class Dataset:
    """A simple dataset class."""

    def _needs_undistort(self, params: Any) -> bool:
        return not isinstance(params, dict) and len(params) > 0

    def _load_image(self, index: int, camera_id: int, params: Any) -> np.ndarray:
        image = imageio.imread(self.parser.image_paths[index])[..., :3]
        if self._needs_undistort(params):
            mapx, mapy = (
                self.parser.mapx_dict[camera_id],
                self.parser.mapy_dict[camera_id],
            )
            image = cv2.remap(image, mapx, mapy, cv2.INTER_LINEAR)
            x, y, w, h = self.parser.roi_undist_dict[camera_id]
            image = image[y : y + h, x : x + w]
        return image

    def __init__(
        self,
        parser: Parser,
        split: str = "train",
        patch_size: Optional[int] = None,
        load_depths: bool = False,
        cache_images: bool = True,  # Cache images in memory for small datasets
        images_to_exclude: Optional[List[str]] = None,  # List of image names to exclude (for bad poses)
    ):
        self.parser = parser
        self.split = split
        self.patch_size = patch_size
        self.load_depths = load_depths
        self.images_to_exclude = images_to_exclude if images_to_exclude is not None else []
        indices = np.arange(len(self.parser.image_names))
        
        print(f"[Dataset] Total images: {len(indices)}")
        print("images names:", self.parser.image_names)
        
        # Handle edge case: if only 1 image, use it for both train and val
        if len(indices) == 1:
            self.indices = indices  
        elif split == "train":
            self.indices = indices[indices % self.parser.test_every != 0]
        elif split == "val":
            self.indices = indices[indices % self.parser.test_every == 0]
        elif split == "all":
            self.indices = indices
        
        # print indices and corresponding image names for debugging
        print(f"[Dataset] {split} indices and image names:")
        for idx in self.indices:
            print(f"  Index: {idx}, Image Name: {self.parser.image_names[idx]}")
        
        
        # # TEMP FIX: Exclude image 8 (bad camera pose)
        # self.indices = self.indices[self.indices != 8]
        # self.indices = self.indices[self.indices != 9]
        if self.images_to_exclude:
            print(f"[Dataset] Excluding images: {self.images_to_exclude}")
            exclude_indices = [i for i, name in enumerate(self.parser.image_names) if name in self.images_to_exclude]
            self.indices = np.array([idx for idx in self.indices if idx not in exclude_indices])
            print("[Dataset] Excluded indices:", exclude_indices, "corresponding to images:", [self.parser.image_names[i] for i in exclude_indices])
            print(f"[Dataset] Final {split} indices after exclusion: {self.indices}")
        
        
        
        # Cache images in memory if dataset is small (avoids disk I/O every iteration)
        self.image_cache = {}
        if cache_images and len(self.indices) <= 32:
            print(f"[Dataset] Caching {len(self.indices)} images in memory...")
            for idx in self.indices:
                camera_id = self.parser.camera_ids[idx]
                params = self.parser.params_dict[camera_id]
                self.image_cache[idx] = self._load_image(idx, camera_id, params)

    def __len__(self):
        return len(self.indices)

    def load_image(self, index: int) -> np.ndarray:
        camera_id = self.parser.camera_ids[index]
        params = self.parser.params_dict[camera_id]
        return self._load_image(index, camera_id, params)

    def __getitem__(self, item: int) -> Dict[str, Any]:
        index = self.indices[item]
        camera_id = self.parser.camera_ids[index]
        params = self.parser.params_dict[camera_id]
        
        # Use cached image if available, otherwise read from disk
        if index in self.image_cache:
            image = self.image_cache[index]  # copy to avoid modifying cache
        else:
            image = self._load_image(index, camera_id, params)
        K = self.parser.Ks_dict[camera_id].copy()  # undistorted K
        camtoworlds = self.parser.camtoworlds[index]
        mask = self.parser.mask_dict[camera_id]

        if self.patch_size is not None:
            # Random crop.
            h, w = image.shape[:2]
            x = np.random.randint(0, max(w - self.patch_size, 1))
            y = np.random.randint(0, max(h - self.patch_size, 1))
            image = image[y : y + self.patch_size, x : x + self.patch_size]
            K[0, 2] -= x
            K[1, 2] -= y

        data = {
            "K": torch.from_numpy(K).float(),
            "camtoworld": torch.from_numpy(camtoworlds).float(),
            "image": torch.from_numpy(image).float(),
            "image_id": item,  # the index of the image in the dataset
        }
        if mask is not None:
            data["mask"] = torch.from_numpy(mask).bool()

        if self.load_depths:
            image_name = self.parser.image_names[index]
            
            # Check if we have plenoptic depth maps (dense depth from disparity)
            if hasattr(self.parser, 'is_plenoptic') and self.parser.is_plenoptic and image_name in self.parser.depth_maps:
                # Use plenoptic depth map (dense depth)
                depth_map = self.parser.depth_maps[image_name]
                data["depth_map"] = torch.from_numpy(depth_map).float()
                data["plenoptic_depth"] = True
            else:
                # Use sparse point-based depth (original method)
                worldtocams = np.linalg.inv(camtoworlds)
                point_indices = self.parser.point_indices[image_name]
                points_world = self.parser.points[point_indices]
                points_cam = (worldtocams[:3, :3] @ points_world.T + worldtocams[:3, 3:4]).T
                points_proj = (K @ points_cam.T).T
                points = points_proj[:, :2] / points_proj[:, 2:3]  # (M, 2)
                depths = points_cam[:, 2]  # (M,)
                # filter out points outside the image
                selector = (
                    (points[:, 0] >= 0)
                    & (points[:, 0] < image.shape[1])
                    & (points[:, 1] >= 0)
                    & (points[:, 1] < image.shape[0])
                    & (depths > 0)
                )
                points = points[selector]
                depths = depths[selector]
                data["points"] = torch.from_numpy(points).float()
                data["depths"] = torch.from_numpy(depths).float()
                data["plenoptic_depth"] = False

        return data


if __name__ == "__main__":
    import argparse

    import imageio.v2 as imageio

    parser = argparse.ArgumentParser()
    parser.add_argument("--data_dir", type=str, default="data/360_v2/garden")
    parser.add_argument("--factor", type=int, default=4)
    args = parser.parse_args()

    # Parse COLMAP data.
    parser = Parser(
        data_dir=args.data_dir, factor=args.factor, normalize=True, test_every=8
    )
    dataset = Dataset(parser, split="train", load_depths=True)
    print(f"Dataset: {len(dataset)} images.")

    writer = imageio.get_writer("results/points.mp4", fps=30)
    for data in tqdm(dataset, desc="Plotting points"):
        image = data["image"].numpy().astype(np.uint8)
        points = data["points"].numpy()
        depths = data["depths"].numpy()
        for x, y in points:
            cv2.circle(image, (int(x), int(y)), 2, (255, 0, 0), -1)
        writer.append_data(image)
    writer.close()
