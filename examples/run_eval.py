"""Standalone evaluation script for cross-dataset rendering."""

import argparse
import csv
import json
import math
import os
import re
import time
from typing import Dict, List, Optional, Tuple

import imageio
import numpy as np
import torch
import tqdm
import yaml
from torch import Tensor
from torchmetrics.image import PeakSignalNoiseRatio, StructuralSimilarityIndexMeasure
from torchmetrics.image.lpip import LearnedPerceptualImagePatchSimilarity

from datasets.colmap import Dataset, Parser
from datasets.traj import (
    generate_ellipse_path_z,
    generate_interpolated_path,
    generate_lateral_shift_path,
    generate_spiral_path,
    generate_small_extrapolation,
)
from gsplat.plenoptic.utils import (
    generate_microlens_mask_torch,
    MaskedPSNR,
    masked_lpips,
    masked_ssim,
)
from gsplat.rendering import _rasterization, rasterization
from utils import AppearanceOptModule


CKPT_RE = re.compile(r"^ckpt_(\d+)_rank(\d+)\.pt$")
PLY_STEP_RE = re.compile(r"(\d+)(?=\.ply$)", re.IGNORECASE)


def _natural_key(text: str) -> List:
    return [int(tok) if tok.isdigit() else tok.lower() for tok in re.split(r"(\d+)", text)]


def _image_key(name: str) -> str:
    return os.path.basename(name).strip()


def _directory_order_indices(parser: Parser) -> List[int]:
    names = [os.path.basename(path) for path in parser.image_paths]
    indexed = list(enumerate(names))
    indexed.sort(key=lambda item: _natural_key(item[1]))
    return [idx for idx, _ in indexed]


def _build_image_index_map(parser: Parser) -> Dict[str, int]:
    mapping: Dict[str, int] = {}
    for idx, name in enumerate(parser.image_names):
        key = _image_key(name)
        if key in mapping:
            raise ValueError(
                f"Duplicate image key '{key}' in dataset {parser.data_dir}"
            )
        mapping[key] = idx
    return mapping


def _load_pair_file(pair_file: str) -> Tuple[Dict[str, str], Dict[str, str]]:
    plenoptic_to_pinhole: Dict[str, str] = {}
    pinhole_to_plenoptic: Dict[str, str] = {}

    with open(pair_file, newline="") as f:
        reader = csv.DictReader(f)
        fieldnames = reader.fieldnames or []
        field_map = {name.strip().lower(): name for name in fieldnames}
        if "plenoptic_image" not in field_map or "pinhole_image" not in field_map:
            raise ValueError(
                "Pair file must have columns: plenoptic_image,pinhole_image"
            )
        plenoptic_col = field_map["plenoptic_image"]
        pinhole_col = field_map["pinhole_image"]

        for row in reader:
            plenoptic_name = (row.get(plenoptic_col) or "").strip()
            pinhole_name = (row.get(pinhole_col) or "").strip()
            if not plenoptic_name or not pinhole_name:
                continue
            plenoptic_key = _image_key(plenoptic_name)
            pinhole_key = _image_key(pinhole_name)

            existing = plenoptic_to_pinhole.get(plenoptic_key)
            if existing is not None and existing != pinhole_key:
                raise ValueError(
                    f"Duplicate plenoptic key '{plenoptic_key}' maps to both "
                    f"'{existing}' and '{pinhole_key}'"
                )
            plenoptic_to_pinhole[plenoptic_key] = pinhole_key

            existing = pinhole_to_plenoptic.get(pinhole_key)
            if existing is not None and existing != plenoptic_key:
                raise ValueError(
                    f"Duplicate pinhole key '{pinhole_key}' maps to both "
                    f"'{existing}' and '{plenoptic_key}'"
                )
            pinhole_to_plenoptic[pinhole_key] = plenoptic_key

    if not plenoptic_to_pinhole:
        raise ValueError(f"No pairs found in {pair_file}")

    return plenoptic_to_pinhole, pinhole_to_plenoptic


def _find_ckpt_paths(ckpt_dir: str, ckpt_step: Optional[int]) -> List[str]:
    if not os.path.isdir(ckpt_dir):
        raise FileNotFoundError(f"Checkpoint dir not found: {ckpt_dir}")

    matches = []
    for fname in os.listdir(ckpt_dir):
        match = CKPT_RE.match(fname)
        if match is None:
            continue
        step = int(match.group(1))
        rank = int(match.group(2))
        matches.append((step, rank, os.path.join(ckpt_dir, fname)))

    if not matches:
        raise FileNotFoundError(f"No checkpoints found in: {ckpt_dir}")

    if ckpt_step is None:
        ckpt_step = max(step for step, _, _ in matches)

    selected = [item for item in matches if item[0] == ckpt_step]
    if not selected:
        raise FileNotFoundError(
            f"No checkpoints found for step {ckpt_step} in {ckpt_dir}"
        )

    selected.sort(key=lambda item: item[1])
    return [path for _, _, path in selected]


def _load_cfg(cfg_path: str) -> Dict:
    with open(cfg_path, "r") as f:
        return yaml.safe_load(f)


def _get_cfg_value(cfg: Dict, key: str, default):
    value = cfg.get(key)
    if value is None:
        return default
    return value


def _parse_shift_factors(value: Optional[str]) -> List[float]:
    if value is None:
        return []
    tokens = re.split(r"[\s,]+", value.strip())
    factors = [float(tok) for tok in tokens if tok]
    return factors


def _parse_render_traj_filter(value: Optional[str]) -> Optional[set]:
    if value is None:
        return None
    names = [item.strip() for item in value.split(",") if item.strip()]
    if not names:
        raise ValueError("render_traj_eval must list at least one eval name")
    return set(names)


def _should_render_traj(eval_name: str, eval_filter: Optional[set]) -> bool:
    if eval_filter is None:
        return True
    return eval_name in eval_filter


def _format_factor_label(value: float) -> str:
    label = f"{value:g}".replace("-", "m").replace(".", "p")
    return f"f{label}"


def _ensure_plenoptic_params(parser: Parser, lens_ray: int, pitch: bool) -> None:
    if not getattr(parser, "is_plenoptic", False):
        return
    lens_per_gaussian = 3 * lens_ray * (lens_ray - 1) + 1
    for cam_id, params in parser.params_dict.items():
        if isinstance(params, dict):
            params["lens_ray"] = lens_ray
            params["lens_per_gaussian"] = lens_per_gaussian
            params["pitch"] = pitch


def _load_ckpts(ckpt_paths: List[str], device: torch.device) -> Tuple[Dict, int]:
    ckpts = []
    for path in ckpt_paths:
        try:
            ckpts.append(torch.load(path, map_location=device, weights_only=True))
        except TypeError:
            ckpts.append(torch.load(path, map_location=device))

    step = ckpts[0]["step"]
    splats_state = {}
    for key in ckpts[0]["splats"].keys():
        splats_state[key] = torch.cat([ckpt["splats"][key] for ckpt in ckpts]).to(
            device
        )
    return splats_state, step


def _infer_step_from_ply_path(ply_path: str) -> int:
    match = PLY_STEP_RE.search(os.path.basename(ply_path))
    if match is None:
        return 0
    return int(match.group(1))


def _load_ply(ply_path: str, device: torch.device) -> Tuple[Dict, int, int]:
    ply_dtypes = {
        "char": "i1",
        "int8": "i1",
        "uchar": "u1",
        "uint8": "u1",
        "short": "i2",
        "int16": "i2",
        "ushort": "u2",
        "uint16": "u2",
        "int": "i4",
        "int32": "i4",
        "uint": "u4",
        "uint32": "u4",
        "float": "f4",
        "float32": "f4",
        "double": "f8",
        "float64": "f8",
    }

    with open(ply_path, "rb") as f:
        if f.readline().decode("ascii").strip() != "ply":
            raise ValueError(f"Not a PLY file: {ply_path}")

        format_line = f.readline().decode("ascii").strip().split()
        if format_line[:2] != ["format", "binary_little_endian"]:
            raise ValueError(
                f"Only binary_little_endian PLY files are supported: {ply_path}"
            )

        vertex_count = None
        vertex_properties = []
        current_element = None
        saw_only_vertex = True

        while True:
            line = f.readline()
            if not line:
                raise ValueError(f"Unexpected EOF while reading PLY header: {ply_path}")
            text = line.decode("ascii").strip()
            if text == "end_header":
                break
            if not text or text.startswith("comment"):
                continue

            tokens = text.split()
            if tokens[0] == "element":
                current_element = tokens[1]
                if current_element == "vertex":
                    vertex_count = int(tokens[2])
                else:
                    saw_only_vertex = False
            elif tokens[0] == "property":
                if current_element != "vertex":
                    continue
                if tokens[1] == "list":
                    raise NotImplementedError(
                        f"List properties are not supported in PLY files: {ply_path}"
                    )
                if tokens[1] not in ply_dtypes:
                    raise ValueError(f"Unsupported PLY property type '{tokens[1]}'")
                vertex_properties.append((tokens[2], tokens[1]))

        if vertex_count is None:
            raise ValueError(f"PLY file has no vertex element: {ply_path}")
        if not saw_only_vertex:
            raise NotImplementedError(
                "Only standard vertex-only PLY files are supported for evaluation"
            )

        dtype = np.dtype(
            [(name, "<" + ply_dtypes[type_name]) for name, type_name in vertex_properties]
        )
        vertex_data = np.fromfile(f, dtype=dtype, count=vertex_count)

    field_names = set(vertex_data.dtype.names or ())

    def _sorted_fields(prefix: str) -> List[str]:
        matches = [name for name in field_names if name.startswith(prefix)]
        return sorted(matches, key=lambda name: int(name.split("_")[-1]))

    for required in ("x", "y", "z", "opacity"):
        if required not in field_names:
            raise ValueError(f"PLY file is missing required field '{required}'")

    scale_fields = _sorted_fields("scale_")
    rot_fields = _sorted_fields("rot_")
    dc_fields = _sorted_fields("f_dc_")
    rest_fields = _sorted_fields("f_rest_")

    if len(dc_fields) != 3:
        raise ValueError(
            f"Expected 3 f_dc fields in PLY file, found {len(dc_fields)}"
        )
    if len(scale_fields) != 3:
        raise ValueError(
            f"Expected 3 scale fields in PLY file, found {len(scale_fields)}"
        )
    if len(rot_fields) != 4:
        raise ValueError(
            f"Expected 4 rot fields in PLY file, found {len(rot_fields)}"
        )
    if len(rest_fields) % 3 != 0:
        raise ValueError(
            f"f_rest field count must be divisible by 3, found {len(rest_fields)}"
        )

    sh_coeff_count = len(rest_fields) // 3 + 1
    sh_degree_root = math.isqrt(sh_coeff_count)
    if sh_degree_root * sh_degree_root != sh_coeff_count:
        raise ValueError(
            f"PLY file has an invalid SH coefficient count: {len(rest_fields)}"
        )
    sh_degree = sh_degree_root - 1

    means = torch.from_numpy(
        np.stack([vertex_data["x"], vertex_data["y"], vertex_data["z"]], axis=-1)
    ).float().to(device)
    sh0 = torch.from_numpy(
        np.stack([vertex_data[name] for name in dc_fields], axis=-1)
    ).float().to(device).unsqueeze(1)
    if rest_fields:
        shN = torch.from_numpy(
            np.stack([vertex_data[name] for name in rest_fields], axis=-1)
        ).float().to(device).reshape(vertex_count, -1, 3)
    else:
        shN = torch.empty((vertex_count, 0, 3), device=device)
    opacities = torch.from_numpy(vertex_data["opacity"]).float().to(device)
    scales = torch.from_numpy(
        np.stack([vertex_data[name] for name in scale_fields], axis=-1)
    ).float().to(device)
    quats = torch.from_numpy(
        np.stack([vertex_data[name] for name in rot_fields], axis=-1)
    ).float().to(device)

    splats_state = {
        "means": means,
        "scales": scales,
        "quats": quats,
        "opacities": opacities,
        "sh0": sh0,
        "shN": shN,
    }
    step = _infer_step_from_ply_path(ply_path)
    return splats_state, step, sh_degree


def _build_eval_pairs(
    pose_parser: Parser,
    image_parser: Parser,
    pose_indices: np.ndarray,
    match_mode: str,
    pair_map: Optional[Dict[str, str]],
) -> Tuple[List[Tuple[int, int]], List[str]]:
    if match_mode == "pair_file":
        if pair_map is None:
            raise ValueError("pair_file match_mode requires pair_map")
        image_index_map = _build_image_index_map(image_parser)
        pairs = []
        missing = []
        for pose_idx in pose_indices:
            pose_key = _image_key(pose_parser.image_names[pose_idx])
            target_key = pair_map.get(pose_key)
            if target_key is None:
                missing.append(pose_parser.image_names[pose_idx])
                continue
            image_idx = image_index_map.get(target_key)
            if image_idx is None:
                missing.append(pose_parser.image_names[pose_idx])
                continue
            pairs.append((pose_idx, image_idx))
        return pairs, missing

    if match_mode == "directory":
        pose_order = _directory_order_indices(pose_parser)
        image_order = _directory_order_indices(image_parser)
        limit = min(len(pose_order), len(image_order))
        pairs = list(zip(pose_order[:limit], image_order[:limit]))
        missing = []
        if len(pose_order) > limit:
            missing.extend(
                [pose_parser.image_names[i] for i in pose_order[limit:]]
            )
        if len(image_order) > limit:
            missing.extend(
                [image_parser.image_names[i] for i in image_order[limit:]]
            )
        return pairs, missing

    name_to_index = {
        name: idx for idx, name in enumerate(image_parser.image_names)
    }
    pairs = []
    missing = []
    for pose_idx in pose_indices:
        image_idx = None
        if match_mode in {"name", "name_or_index"}:
            image_idx = name_to_index.get(pose_parser.image_names[pose_idx])
        if image_idx is None and match_mode in {"index", "name_or_index"}:
            if pose_idx < len(image_parser.image_names):
                image_idx = pose_idx
        if image_idx is None:
            missing.append(pose_parser.image_names[pose_idx])
            continue
        pairs.append((pose_idx, image_idx))
    return pairs, missing


def _camera_centers(parser: Parser, indices: List[int]) -> np.ndarray:
    centers = [parser.camtoworlds[i][:3, 3] for i in indices]
    return np.asarray(centers, dtype=np.float64)


def _pairwise_median_distance(points: np.ndarray) -> float:
    if points.shape[0] < 2:
        return 0.0
    diffs = points[:, None, :] - points[None, :, :]
    dists = np.linalg.norm(diffs, axis=-1)
    tri = dists[np.triu_indices(points.shape[0], k=1)]
    if tri.size == 0:
        return 0.0
    return float(np.median(tri))


def _compute_scale_ratio(
    pose_parser: Parser,
    image_parser: Parser,
    pose_indices: np.ndarray,
    match_mode: str,
    pair_map: Optional[Dict[str, str]],
) -> float:
    pairs, _ = _build_eval_pairs(
        pose_parser=pose_parser,
        image_parser=image_parser,
        pose_indices=pose_indices,
        match_mode=match_mode,
        pair_map=pair_map,
    )
    if len(pairs) < 2:
        return 1.0
    pose_ids = [p for p, _ in pairs]
    image_ids = [i for _, i in pairs]
    pose_centers = _camera_centers(pose_parser, pose_ids)
    image_centers = _camera_centers(image_parser, image_ids)
    pose_med = _pairwise_median_distance(pose_centers)
    image_med = _pairwise_median_distance(image_centers)
    if image_med <= 0:
        return 1.0
    return pose_med / image_med


def _scale_plenoptic_params(cam_params: Dict, scale: float) -> Dict:
    scaled = {}
    for cam_id, params in cam_params.items():
        if not isinstance(params, dict):
            scaled[cam_id] = params
            continue
        new_params = dict(params)
        for key in ("pix", "F", "M", "s", "ml_center_x", "ml_center_y"):
            if key in new_params:
                new_params[key] = new_params[key] * scale
        scaled[cam_id] = new_params
    return scaled


def _load_app_module(
    cfg: Dict,
    splats_state: Dict,
    ckpt_paths: List[str],
    num_images: int,
    device: torch.device,
) -> Optional[AppearanceOptModule]:
    if "features" not in splats_state or "colors" not in splats_state:
        return None

    feature_dim = splats_state["features"].shape[-1]
    embed_dim = _get_cfg_value(cfg, "app_embed_dim", 16)
    sh_degree = _get_cfg_value(cfg, "sh_degree", 1)

    app_module = AppearanceOptModule(
        num_images, feature_dim, embed_dim=embed_dim, sh_degree=sh_degree
    ).to(device)

    try:
        ckpt = torch.load(ckpt_paths[0], map_location=device, weights_only=True)
    except TypeError:
        ckpt = torch.load(ckpt_paths[0], map_location=device)
    state = ckpt.get("app_module")
    if state is None:
        raise ValueError("app_module weights missing in checkpoint")
    app_module.load_state_dict(state)
    app_module.eval()
    return app_module


def _rasterize_splats(
    splats: Dict,
    app_module: Optional[AppearanceOptModule],
    camtoworlds: Tensor,
    Ks: Tensor,
    width: int,
    height: int,
    camera_model: str,
    cam_params: Dict,
    device: torch.device,
    sh_degree: int,
    backend: str,
    packed: bool,
    sparse_grad: bool,
    with_ut: bool,
    with_eval3d: bool,
    image_ids: Optional[Tensor] = None,
    masks: Optional[Tensor] = None,
) -> Tensor:
    means = splats["means"]
    quats = splats["quats"]
    scales = torch.exp(splats["scales"])
    opacities = torch.sigmoid(splats["opacities"])

    if app_module is not None:
        dirs = means[None, :, :] - camtoworlds[:, None, :3, 3]
        colors = app_module(
            features=splats["features"],
            embed_ids=image_ids,
            dirs=dirs,
            sh_degree=sh_degree,
        )
        colors = colors + splats["colors"]
        colors = torch.sigmoid(colors)
    else:
        colors = torch.cat([splats["sh0"], splats["shN"]], 1)

    render_fn = rasterization if backend == "cuda" else _rasterization
    render_sh_degree = sh_degree if app_module is None else None
    render_colors, _, _ = render_fn(
        means=means,
        quats=quats,
        scales=scales,
        opacities=opacities,
        colors=colors,
        viewmats=torch.linalg.inv(camtoworlds),
        Ks=Ks,
        width=width,
        height=height,
        packed=packed,
        absgrad=False,
        sparse_grad=sparse_grad,
        rasterize_mode="classic",
        distributed=False,
        camera_model=camera_model,
        with_ut=with_ut,
        with_eval3d=with_eval3d,
        sh_degree=render_sh_degree,
        render_mode="RGB",
        cam_params=cam_params,
    )

    if masks is not None:
        render_colors[0][~masks] = 0
    return render_colors


def _print_stats(eval_name: str, stats: Dict, is_plenoptic: bool) -> None:
    if is_plenoptic:
        print(
            f"[{eval_name}] PSNR(masked): {stats['psnr']:.3f}, SSIM(masked): {stats['ssim']:.4f}, "
            f"LPIPS(masked): {stats['lpips']:.3f} "
            f"PSNR(full): {stats['psnr_full']:.3f}, SSIM(full): {stats['ssim_full']:.4f}, "
            f"LPIPS(full): {stats['lpips_full']:.3f} "
            f"Time: {stats['ellipse_time']:.3f}s/image "
            f"Number of GS: {stats['num_GS']}"
        )
    else:
        print(
            f"[{eval_name}] PSNR: {stats['psnr']:.3f}, SSIM: {stats['ssim']:.4f}, "
            f"LPIPS: {stats['lpips']:.3f} "
            f"Time: {stats['ellipse_time']:.3f}s/image "
            f"Number of GS: {stats['num_GS']}"
        )


@torch.no_grad()
def _evaluate(
    splats: Dict,
    app_module: Optional[AppearanceOptModule],
    step: int,
    pose_parser: Parser,
    pose_dataset: Dataset,
    image_parser: Parser,
    image_dataset: Dataset,
    eval_name: str,
    render_camera_model: str,
    train_camera_model: str,
    match_mode: str,
    pair_map: Optional[Dict[str, str]],
    render_cam_params: Optional[Dict],
    eval_output_root: str,
    save_renders: bool,
    device: torch.device,
    sh_degree: int,
    backend: str,
    packed: bool,
    sparse_grad: bool,
    with_ut: bool,
    with_eval3d: bool,
    lpips_net: str,
) -> None:
    pose_indices = pose_dataset.indices
    pairs, missing = _build_eval_pairs(
        pose_parser=pose_parser,
        image_parser=image_parser,
        pose_indices=pose_indices,
        match_mode=match_mode,
        pair_map=pair_map,
    )
    if not pairs:
        print(f"[WARN] No eval pairs for {eval_name}.")
        return

    psnr = PeakSignalNoiseRatio(data_range=1.0).to(device)
    ssim = StructuralSimilarityIndexMeasure(data_range=1.0).to(device)
    if lpips_net == "alex":
        lpips = LearnedPerceptualImagePatchSimilarity(
            net_type="alex", normalize=True
        ).to(device)
    else:
        lpips = LearnedPerceptualImagePatchSimilarity(
            net_type="vgg", normalize=False
        ).to(device)
    masked_psnr_fn = MaskedPSNR(data_range=1.0)

    metrics = {"psnr": [], "ssim": [], "lpips": []}
    if image_parser.is_plenoptic:
        metrics.update({"psnr_full": [], "ssim_full": [], "lpips_full": []})

    ellipse_time = 0.0
    for i, (pose_idx, image_idx) in enumerate(pairs):
        camtoworlds = torch.from_numpy(
            pose_parser.camtoworlds[pose_idx]
        ).float().to(device)[None]

        camera_id = image_parser.camera_ids[image_idx]
        K = torch.from_numpy(image_parser.Ks_dict[camera_id]).float().to(device)[
            None
        ]
        image = image_dataset.load_image(image_idx)
        pixels = torch.from_numpy(image).float().to(device) / 255.0
        pixels = pixels.unsqueeze(0)
        height, width = pixels.shape[1:3]

        masks = None
        mask_np = image_parser.mask_dict[camera_id]
        if mask_np is not None:
            masks = torch.from_numpy(mask_np).bool().to(device)

        image_ids = None
        if app_module is not None:
            image_ids = torch.tensor([pose_idx], device=device)

        if torch.cuda.is_available():
            torch.cuda.synchronize()
        tic = time.time()
        colors = _rasterize_splats(
            splats=splats,
            app_module=app_module,
            camtoworlds=camtoworlds,
            Ks=K,
            width=width,
            height=height,
            camera_model=render_camera_model,
            cam_params=render_cam_params or image_parser.params_dict,
            device=device,
            sh_degree=sh_degree,
            backend=backend,
            packed=packed,
            sparse_grad=sparse_grad,
            with_ut=with_ut,
            with_eval3d=with_eval3d,
            image_ids=image_ids,
            masks=masks,
        )
        if torch.cuda.is_available():
            torch.cuda.synchronize()
        ellipse_time += max(time.time() - tic, 1e-10)

        colors = torch.clamp(colors, 0.0, 1.0)

        if save_renders:
            dataset_name = os.path.basename(os.path.normpath(image_parser.data_dir))
            render_dir = os.path.join(eval_output_root, dataset_name, "renders")
            os.makedirs(render_dir, exist_ok=True)
            canvas = torch.cat([pixels, colors], dim=2).squeeze(0).cpu().numpy()
            canvas = (canvas * 255).astype(np.uint8)
            imageio.imwrite(
                f"{render_dir}/{eval_name}_step{step}_{i:04d}.png", canvas
            )

        pixels_p = pixels.permute(0, 3, 1, 2)
        colors_p = colors.permute(0, 3, 1, 2)

        if image_parser.is_plenoptic:
            cam_params = image_parser.params_dict[camera_id]
            ml_mask = generate_microlens_mask_torch(
                width=width,
                height=height,
                mla_center_x=cam_params["mla_center_x"],
                mla_center_y=cam_params["mla_center_y"],
                mla_diameter=cam_params["mla_diameter"],
                mla_grid_orientation=cam_params.get(
                    "MLA_grid_orientation", "horizontal"
                ),
                margin_ratio=0.0,
                device=device,
            )
            metrics["psnr"].append(masked_psnr_fn(colors_p, pixels_p, ml_mask))
            metrics["ssim"].append(masked_ssim(colors_p, pixels_p, ml_mask))
            metrics["lpips"].append(masked_lpips(lpips, colors_p, pixels_p, ml_mask))
            metrics["psnr_full"].append(psnr(colors_p, pixels_p))
            metrics["ssim_full"].append(ssim(colors_p, pixels_p))
            metrics["lpips_full"].append(lpips(colors_p, pixels_p))
        else:
            metrics["psnr"].append(psnr(colors_p, pixels_p))
            metrics["ssim"].append(ssim(colors_p, pixels_p))
            metrics["lpips"].append(lpips(colors_p, pixels_p))

    ellipse_time /= len(pairs)
    stats = {k: torch.stack(v).mean().item() for k, v in metrics.items()}
    stats.update(
        {
            "ellipse_time": ellipse_time,
            "num_GS": len(splats["means"]),
            "num_images": len(pairs),
            "num_missing": len(missing),
            "train_camera_model": train_camera_model,
            "render_camera_model": render_camera_model,
            "pose_dataset": pose_parser.data_dir,
            "image_dataset": image_parser.data_dir,
            "match_mode": match_mode,
        }
    )

    dataset_name = os.path.basename(os.path.normpath(image_parser.data_dir))
    eval_dir = os.path.join(eval_output_root, dataset_name)
    os.makedirs(eval_dir, exist_ok=True)
    with open(f"{eval_dir}/{eval_name}_step{step:04d}.json", "w") as f:
        json.dump(stats, f)
    if missing:
        with open(f"{eval_dir}/{eval_name}_missing_step{step:04d}.txt", "w") as f:
            f.write("\n".join(missing))

    _print_stats(eval_name, stats, image_parser.is_plenoptic)


@torch.no_grad()
def _render_traj(
    splats: Dict,
    app_module: Optional[AppearanceOptModule],
    step: int,
    pose_parser: Parser,
    render_parser: Parser,
    render_camera_model: str,
    render_cam_params: Optional[Dict],
    eval_name: str,
    eval_output_root: str,
    render_traj_path: str,
    traj_extrap_scale: float,
    scene_scale: float,
    shift_factors: Optional[List[float]],
    shift_step: float,
    shift_direction: str,
    shift_base_index: int,
    save_frames: bool,
    frames_dir_name: str,
    device: torch.device,
    sh_degree: int,
    backend: str,
    packed: bool,
    sparse_grad: bool,
    with_ut: bool,
    with_eval3d: bool,
) -> None:
    camtoworlds_all = pose_parser.camtoworlds
    if render_traj_path != "lateral_shift":
        camtoworlds_all = camtoworlds_all[5:-5]
        if len(camtoworlds_all) < 2:
            print(f"[WARN] Not enough poses for trajectory rendering: {eval_name}")
            return
    else:
        if len(camtoworlds_all) < 1:
            print(f"[WARN] No poses available for trajectory rendering: {eval_name}")
            return

    if render_traj_path == "interp":
        camtoworlds_all = generate_interpolated_path(camtoworlds_all, 1)
    elif render_traj_path == "ellipse":
        height = camtoworlds_all[:, 2, 3].mean()
        camtoworlds_all = generate_ellipse_path_z(camtoworlds_all, height=height)
    elif render_traj_path == "spiral":
        camtoworlds_all = generate_spiral_path(
            camtoworlds_all,
            bounds=pose_parser.bounds * scene_scale,
            spiral_scale_r=pose_parser.extconf["spiral_radius_scale"],
        )
    elif render_traj_path == "small_extrapolation":
        camtoworlds_all = generate_small_extrapolation(
            camtoworlds_all, scale=1.005, num_frames=5
        )
    elif render_traj_path == "lateral_shift":
        if not shift_factors:
            raise ValueError("lateral_shift requires non-empty shift_factors")
        camtoworlds_all = generate_lateral_shift_path(
            camtoworlds_all,
            step=shift_step,
            factors=shift_factors,
            base_pose_index=shift_base_index,
            direction=shift_direction,
        )
    else:
        raise ValueError(f"Render trajectory type not supported: {render_traj_path}")

    camtoworlds_all = np.concatenate(
        [
            camtoworlds_all,
            np.repeat(
                np.array([[[0.0, 0.0, 0.0, 1.0]]]),
                len(camtoworlds_all),
                axis=0,
            ),
        ],
        axis=1,
    )

    if traj_extrap_scale != 1.0:
        center = camtoworlds_all[:, :3, 3].mean(axis=0)
        camtoworlds_all[:, :3, 3] = center + (
            camtoworlds_all[:, :3, 3] - center
        ) * traj_extrap_scale

    camtoworlds_all = torch.from_numpy(camtoworlds_all).float().to(device)
    K = torch.from_numpy(list(render_parser.Ks_dict.values())[0]).float().to(device)
    width, height = list(render_parser.imsize_dict.values())[0]

    dataset_name = os.path.basename(os.path.normpath(render_parser.data_dir))
    video_dir = os.path.join(eval_output_root, dataset_name, "videos")
    os.makedirs(video_dir, exist_ok=True)
    video_path = f"{video_dir}/traj_{eval_name}_step{step}.mp4"
    writer = imageio.get_writer(video_path, fps=30)
    
    #hot fix: augment the fov
    K[0, 0] *= 1.15
    K[1, 1] *= 1.15

    frames_dir = None
    frame_labels = None
    if save_frames:
        frames_dir = os.path.join(
            eval_output_root,
            dataset_name,
            frames_dir_name,
            f"traj_{eval_name}_step{step}",
        )
        os.makedirs(frames_dir, exist_ok=True)
        print(f"Frames will be saved to {frames_dir}")
        if render_traj_path == "lateral_shift" and shift_factors:
            frame_labels = [_format_factor_label(val) for val in shift_factors]

    for i in tqdm.trange(len(camtoworlds_all), desc=f"Rendering traj ({eval_name})"):
        camtoworlds = camtoworlds_all[i : i + 1]
        image_ids = None
        if app_module is not None:
            image_ids = torch.tensor([0], device=device)
        colors = _rasterize_splats(
            splats=splats,
            app_module=app_module,
            camtoworlds=camtoworlds,
            Ks=K[None],
            width=width,
            height=height,
            camera_model=render_camera_model,
            cam_params=render_cam_params or render_parser.params_dict,
            device=device,
            sh_degree=sh_degree,
            backend=backend,
            packed=packed,
            sparse_grad=sparse_grad,
            with_ut=with_ut,
            with_eval3d=with_eval3d,
            image_ids=image_ids,
            masks=None,
        )
        colors = torch.clamp(colors[..., 0:3], 0.0, 1.0)
        canvas = colors.squeeze(0).cpu().numpy()
        writer.append_data((canvas * 255).astype(np.uint8))
        if frames_dir is not None:
            label = ""
            if frame_labels is not None and i < len(frame_labels):
                label = f"_{frame_labels[i]}"
            frame_path = os.path.join(frames_dir, f"frame_{i:04d}{label}.png")
            imageio.imwrite(frame_path, (canvas * 255).astype(np.uint8))
    writer.close()
    print(f"Video saved to {video_path}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Standalone eval for gsplat")
    parser.add_argument("--cfg", required=True, help="Path to a config yaml")
    parser.add_argument(
        "--ply",
        type=str,
        default=None,
        help="PLY export to evaluate instead of checkpoints",
    )
    parser.add_argument(
        "--ckpt", type=str, nargs="+", help="Checkpoint path(s) to evaluate"
    )
    parser.add_argument(
        "--ckpt_dir",
        type=str,
        help="Checkpoint directory (defaults to <result_dir>/ckpts)",
    )
    parser.add_argument("--ckpt_step", type=int, help="Checkpoint step to load")
    parser.add_argument(
        "--pinhole_data_dir", type=str, help="Path to pinhole dataset"
    )
    parser.add_argument(
        "--plenoptic_data_dir", type=str, help="Path to plenoptic dataset"
    )
    parser.add_argument(
        "--match_mode",
        default="index",
        choices=["name", "index", "name_or_index", "directory", "pair_file"],
    )
    parser.add_argument(
        "--pair_file",
        default=None,
        help="CSV with plenoptic_image,pinhole_image",
    )
    parser.add_argument(
        "--eval_output_root", default="results/eval", help="Eval output root"
    )
    parser.add_argument(
        "--save_renders", action="store_true", help="Save eval render images"
    )
    parser.add_argument(
        "--render_traj", action="store_true", help="Render trajectory videos"
    )
    parser.add_argument(
        "--render_traj_path",
        default=None,
        choices=["interp", "ellipse", "spiral", "small_extrapolation", "lateral_shift"],
    )
    parser.add_argument(
        "--render_traj_eval",
        default=None,
        help="Comma-separated eval names to render trajectories for",
    )
    parser.add_argument(
        "--render_traj_shift_factors",
        default="1,2,3,4,5,6,7,8,9,10,15,20,50,100",
        help="Comma/space separated shift factors for lateral_shift",
    )
    parser.add_argument(
        "--render_traj_shift_step",
        type=float,
        default=1.0,
        help="Base spacing for lateral_shift (e.g., inter-subaperture distance)",
    )
    parser.add_argument(
        "--render_traj_shift_direction",
        choices=["left", "right"],
        default="left",
        help="Direction along camera x-axis for lateral_shift",
    )
    parser.add_argument(
        "--render_traj_shift_base_index",
        type=int,
        default=0,
        help="Base pose index for lateral_shift",
    )
    parser.add_argument(
        "--render_traj_save_frames",
        action="store_true",
        help="Save trajectory frames as images",
    )
    parser.add_argument(
        "--render_traj_frames_dir",
        default="traj_frames",
        help="Subfolder under eval_output_root/<dataset> to store frames",
    )
    parser.add_argument(
        "--traj_extrap_scale",
        type=float,
        default=1.0,
        help="Scale camera positions for extrapolation",
    )
    parser.add_argument(
        "--eval_lens_ray",
        type=int,
        default=None,
        help="Override lens_ray for plenoptic eval",
    )
    parser.add_argument(
        "--plenoptic_param_scale_mode",
        default="off",
        choices=["off", "auto", "manual"],
        help="Scale plenoptic physical params for pinhole->plenoptic eval",
    )
    parser.add_argument(
        "--plenoptic_param_scale",
        type=float,
        default=None,
        help="Manual scale for plenoptic params",
    )
    parser.add_argument("--device", default=None, help="cuda or cpu")
    args = parser.parse_args()

    script_dir = os.path.dirname(os.path.abspath(__file__))
    if not os.path.isabs(args.eval_output_root):
        args.eval_output_root = os.path.normpath(
            os.path.join(script_dir, args.eval_output_root)
        )

    cfg = _load_cfg(args.cfg)

    data_dir = _get_cfg_value(cfg, "data_dir", None)
    if data_dir is None:
        raise ValueError("Config must define data_dir")

    camera_model = _get_cfg_value(cfg, "camera_model", "pinhole")
    normalize_world_space = _get_cfg_value(cfg, "normalize_world_space", False)
    test_every = _get_cfg_value(cfg, "test_every", 8)
    data_factor = _get_cfg_value(cfg, "data_factor", 1)
    lens_ray = _get_cfg_value(cfg, "lens_ray", 6)
    pitch = _get_cfg_value(cfg, "pitch", False)
    if args.eval_lens_ray is not None:
        lens_ray = args.eval_lens_ray
    disparity_max = _get_cfg_value(cfg, "disparity_max", 14.4)
    images_to_exclude = _get_cfg_value(cfg, "images_to_exclude", [])
    sh_degree = _get_cfg_value(cfg, "sh_degree", 1)
    backend = _get_cfg_value(cfg, "backend", "cuda")
    packed = _get_cfg_value(cfg, "packed", False)
    sparse_grad = _get_cfg_value(cfg, "sparse_grad", False)
    with_ut = _get_cfg_value(cfg, "with_ut", False)
    with_eval3d = _get_cfg_value(cfg, "with_eval3d", False)
    lpips_net = _get_cfg_value(cfg, "lpips_net", "alex")
    render_traj_path = args.render_traj_path or _get_cfg_value(
        cfg, "render_traj_path", "interp"
    )
    render_traj_eval_filter = _parse_render_traj_filter(args.render_traj_eval)
    render_traj_shift_factors = _parse_shift_factors(args.render_traj_shift_factors)
    scale_mode = args.plenoptic_param_scale_mode
    scale_override = args.plenoptic_param_scale
    if scale_mode == "manual" and scale_override is None:
        raise ValueError("manual plenoptic_param_scale_mode requires --plenoptic_param_scale")

    pair_file = args.pair_file or cfg.get("pair_file")
    match_mode = args.match_mode
    if pair_file and match_mode != "pair_file":
        print("[WARN] pair_file provided; overriding match_mode to pair_file")
        match_mode = "pair_file"
    if match_mode == "pair_file" and pair_file is None:
        raise ValueError("match_mode=pair_file requires --pair_file")
    pair_plenoptic_to_pinhole = None
    pair_pinhole_to_plenoptic = None
    if match_mode == "pair_file":
        pair_plenoptic_to_pinhole, pair_pinhole_to_plenoptic = _load_pair_file(
            pair_file
        )

    device = (
        torch.device(args.device)
        if args.device is not None
        else torch.device("cuda" if torch.cuda.is_available() else "cpu")
    )

    if args.ply is not None:
        if args.ckpt is not None or args.ckpt_dir is not None or args.ckpt_step is not None:
            print("[WARN] --ply overrides checkpoint arguments")
        splats_state, step, sh_degree = _load_ply(args.ply, device)
        ckpt_paths = None
    else:
        if args.ckpt:
            ckpt_paths = args.ckpt
        else:
            ckpt_dir = args.ckpt_dir
            if ckpt_dir is None:
                result_dir = _get_cfg_value(cfg, "result_dir", None)
                if result_dir is None:
                    raise ValueError(
                        "Provide --ckpt, --ckpt_dir, or --ply when result_dir is missing"
                    )
                ckpt_dir = os.path.join(result_dir, "ckpts")
            ckpt_paths = _find_ckpt_paths(ckpt_dir, args.ckpt_step)

        splats_state, step = _load_ckpts(ckpt_paths, device)

    train_parser = Parser(
        data_dir=data_dir,
        factor=data_factor,
        normalize=normalize_world_space,
        test_every=test_every,
        max_disparity=disparity_max,
        depth_loss=False,
    )
    _ensure_plenoptic_params(train_parser, lens_ray, pitch)
    train_dataset = Dataset(
        train_parser,
        split="all",
        patch_size=None,
        load_depths=False,
        images_to_exclude=images_to_exclude,
    )
    global_scale = _get_cfg_value(cfg, "global_scale", 1.0)
    scene_scale = train_parser.scene_scale * 1.1 * global_scale

    if args.ply is None:
        app_module = _load_app_module(
            cfg=cfg,
            splats_state=splats_state,
            ckpt_paths=ckpt_paths,
            num_images=len(train_parser.image_names),
            device=device,
        )
    else:
        app_module = None

    pinhole_data_dir = args.pinhole_data_dir or cfg.get("eval_pinhole_data_dir")
    plenoptic_data_dir = args.plenoptic_data_dir or cfg.get(
        "eval_plenoptic_data_dir"
    )

    if camera_model == "pinhole" and plenoptic_data_dir is None:
        print("[WARN] plenoptic_data_dir missing, will skip pinhole->plenoptic eval")
    if camera_model == "plenoptic" and pinhole_data_dir is None:
        print("[WARN] pinhole_data_dir missing, will skip plenoptic->pinhole eval")

    if camera_model == "pinhole":
        eval_name = "pinhole_train_pinhole_render"
        self_match_mode = "index" if match_mode == "pair_file" else match_mode
        _evaluate(
            splats=splats_state,
            app_module=app_module,
            step=step,
            pose_parser=train_parser,
            pose_dataset=train_dataset,
            image_parser=train_parser,
            image_dataset=train_dataset,
            eval_name=eval_name,
            render_camera_model="pinhole",
            train_camera_model=camera_model,
            match_mode=self_match_mode,
            pair_map=None,
            render_cam_params=None,
            eval_output_root=args.eval_output_root,
            save_renders=args.save_renders,
            device=device,
            sh_degree=sh_degree,
            backend=backend,
            packed=packed,
            sparse_grad=sparse_grad,
            with_ut=with_ut,
            with_eval3d=with_eval3d,
            lpips_net=lpips_net,
        )
        if args.render_traj and _should_render_traj(
            eval_name, render_traj_eval_filter
        ):
            _render_traj(
                splats=splats_state,
                app_module=app_module,
                step=step,
                pose_parser=train_parser,
                render_parser=train_parser,
                render_camera_model="pinhole",
                render_cam_params=None,
                eval_name=eval_name,
                eval_output_root=args.eval_output_root,
                render_traj_path=render_traj_path,
                traj_extrap_scale=args.traj_extrap_scale,
                scene_scale=scene_scale,
                shift_factors=render_traj_shift_factors,
                shift_step=args.render_traj_shift_step,
                shift_direction=args.render_traj_shift_direction,
                shift_base_index=args.render_traj_shift_base_index,
                save_frames=args.render_traj_save_frames,
                frames_dir_name=args.render_traj_frames_dir,
                device=device,
                sh_degree=sh_degree,
                backend=backend,
                packed=packed,
                sparse_grad=sparse_grad,
                with_ut=with_ut,
                with_eval3d=with_eval3d,
            )

        if plenoptic_data_dir is not None:
            plenoptic_parser = Parser(
                data_dir=plenoptic_data_dir,
                factor=data_factor,
                normalize=False,
                test_every=test_every,
                max_disparity=disparity_max,
                depth_loss=False,
            )
            _ensure_plenoptic_params(plenoptic_parser, lens_ray, pitch)
            plenoptic_dataset = Dataset(
                plenoptic_parser,
                split="all",
                patch_size=None,
                load_depths=False,
                images_to_exclude=None,
            )
            eval_name = "pinhole_train_plenoptic_render"
            cross_pair_map = (
                pair_pinhole_to_plenoptic if match_mode == "pair_file" else None
            )
            render_cam_params = None
            if scale_mode != "off":
                scale_value = (
                    scale_override
                    if scale_mode == "manual"
                    else _compute_scale_ratio(
                        pose_parser=train_parser,
                        image_parser=plenoptic_parser,
                        pose_indices=train_dataset.indices,
                        match_mode=match_mode,
                        pair_map=cross_pair_map,
                    )
                )
                if scale_value <= 0:
                    scale_value = 1.0
                print(f"[INFO] plenoptic param scale: {scale_value:.6f}")
                render_cam_params = _scale_plenoptic_params(
                    plenoptic_parser.params_dict, scale_value
                )
            _evaluate(
                splats=splats_state,
                app_module=app_module,
                step=step,
                pose_parser=train_parser,
                pose_dataset=train_dataset,
                image_parser=plenoptic_parser,
                image_dataset=plenoptic_dataset,
                eval_name=eval_name,
                render_camera_model="plenoptic",
                train_camera_model=camera_model,
                match_mode=match_mode,
                pair_map=cross_pair_map,
                render_cam_params=render_cam_params,
                eval_output_root=args.eval_output_root,
                save_renders=args.save_renders,
                device=device,
                sh_degree=sh_degree,
                backend=backend,
                packed=packed,
                sparse_grad=sparse_grad,
                with_ut=with_ut,
                with_eval3d=with_eval3d,
                lpips_net=lpips_net,
            )
            if args.render_traj and _should_render_traj(
                eval_name, render_traj_eval_filter
            ):
                _render_traj(
                    splats=splats_state,
                    app_module=app_module,
                    step=step,
                    pose_parser=train_parser,
                    render_parser=plenoptic_parser,
                    render_camera_model="plenoptic",
                    render_cam_params=render_cam_params,
                    eval_name=eval_name,
                    eval_output_root=args.eval_output_root,
                    render_traj_path=render_traj_path,
                    traj_extrap_scale=args.traj_extrap_scale,
                    scene_scale=scene_scale,
                    shift_factors=render_traj_shift_factors,
                    shift_step=args.render_traj_shift_step,
                    shift_direction=args.render_traj_shift_direction,
                    shift_base_index=args.render_traj_shift_base_index,
                    save_frames=args.render_traj_save_frames,
                    frames_dir_name=args.render_traj_frames_dir,
                    device=device,
                    sh_degree=sh_degree,
                    backend=backend,
                    packed=packed,
                    sparse_grad=sparse_grad,
                    with_ut=with_ut,
                    with_eval3d=with_eval3d,
                )

    elif camera_model == "plenoptic":
        eval_name = "plenoptic_train_plenoptic_render"
        self_match_mode = "index" if match_mode == "pair_file" else match_mode
        _evaluate(
            splats=splats_state,
            app_module=app_module,
            step=step,
            pose_parser=train_parser,
            pose_dataset=train_dataset,
            image_parser=train_parser,
            image_dataset=train_dataset,
            eval_name=eval_name,
            render_camera_model="plenoptic",
            train_camera_model=camera_model,
            match_mode=self_match_mode,
            pair_map=None,
            render_cam_params=None,
            eval_output_root=args.eval_output_root,
            save_renders=args.save_renders,
            device=device,
            sh_degree=sh_degree,
            backend=backend,
            packed=packed,
            sparse_grad=sparse_grad,
            with_ut=with_ut,
            with_eval3d=with_eval3d,
            lpips_net=lpips_net,
        )
        if args.render_traj and _should_render_traj(
            eval_name, render_traj_eval_filter
        ):
            _render_traj(
                splats=splats_state,
                app_module=app_module,
                step=step,
                pose_parser=train_parser,
                render_parser=train_parser,
                render_camera_model="plenoptic",
                render_cam_params=None,
                eval_name=eval_name,
                eval_output_root=args.eval_output_root,
                render_traj_path=render_traj_path,
                traj_extrap_scale=args.traj_extrap_scale,
                scene_scale=scene_scale,
                shift_factors=render_traj_shift_factors,
                shift_step=args.render_traj_shift_step,
                shift_direction=args.render_traj_shift_direction,
                shift_base_index=args.render_traj_shift_base_index,
                save_frames=args.render_traj_save_frames,
                frames_dir_name=args.render_traj_frames_dir,
                device=device,
                sh_degree=sh_degree,
                backend=backend,
                packed=packed,
                sparse_grad=sparse_grad,
                with_ut=with_ut,
                with_eval3d=with_eval3d,
            )

        if pinhole_data_dir is not None:
            pinhole_parser = Parser(
                data_dir=pinhole_data_dir,
                factor=data_factor,
                normalize=False,
                test_every=test_every,
                max_disparity=disparity_max,
                depth_loss=False,
            )
            pinhole_dataset = Dataset(
                pinhole_parser,
                split="all",
                patch_size=None,
                load_depths=False,
                images_to_exclude=None,
            )
            eval_name = "plenoptic_train_pinhole_render"
            cross_pair_map = (
                pair_plenoptic_to_pinhole if match_mode == "pair_file" else None
            )
            _evaluate(
                splats=splats_state,
                app_module=app_module,
                step=step,
                pose_parser=train_parser,
                pose_dataset=train_dataset,
                image_parser=pinhole_parser,
                image_dataset=pinhole_dataset,
                eval_name=eval_name,
                render_camera_model="pinhole",
                train_camera_model=camera_model,
                match_mode=match_mode,
                pair_map=cross_pair_map,
                render_cam_params=None,
                eval_output_root=args.eval_output_root,
                save_renders=args.save_renders,
                device=device,
                sh_degree=sh_degree,
                backend=backend,
                packed=packed,
                sparse_grad=sparse_grad,
                with_ut=with_ut,
                with_eval3d=with_eval3d,
                lpips_net=lpips_net,
            )
            if args.render_traj and _should_render_traj(
                eval_name, render_traj_eval_filter
            ):
                _render_traj(
                    splats=splats_state,
                    app_module=app_module,
                    step=step,
                    pose_parser=train_parser,
                    render_parser=pinhole_parser,
                    render_camera_model="pinhole",
                    render_cam_params=None,
                    eval_name=eval_name,
                    eval_output_root=args.eval_output_root,
                    render_traj_path=render_traj_path,
                    traj_extrap_scale=args.traj_extrap_scale,
                    scene_scale=scene_scale,
                    shift_factors=render_traj_shift_factors,
                    shift_step=args.render_traj_shift_step,
                    shift_direction=args.render_traj_shift_direction,
                    shift_base_index=args.render_traj_shift_base_index,
                    save_frames=args.render_traj_save_frames,
                    frames_dir_name=args.render_traj_frames_dir,
                    device=device,
                    sh_degree=sh_degree,
                    backend=backend,
                    packed=packed,
                    sparse_grad=sparse_grad,
                    with_ut=with_ut,
                    with_eval3d=with_eval3d,
                )
    else:
        raise ValueError(f"Unsupported camera_model: {camera_model}")


if __name__ == "__main__":
    main()
