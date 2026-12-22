import viser
import viser.transforms as vtf
import numpy as np
import os
from pathlib import Path
from typing import Literal, List, Optional
from typing import Tuple, Callable
from nerfview import Viewer, RenderTabState
from gsplat.plenoptic.utils import PlenoCamera
from datasets.colmap_cameras import load_colmap_cameras, ColmapCamera


class GsplatRenderTabState(RenderTabState):
    # non-controlable parameters
    total_gs_count: int = 0
    rendered_gs_count: int = 0

    # controlable parameters
    max_sh_degree: int = 5
    near_plane: float = 1e-2
    far_plane: float = 1e2
    radius_clip: float = 0
    eps2d: float = 0.3
    backgrounds: Tuple[float, float, float] = (0.0, 0.0, 0.0)
    render_mode: Literal[
        "rgb", "depth(accumulated)", "depth(expected)", "alpha"
    ] = "rgb"
    normalize_nearfar: bool = False
    inverse: bool = False
    colormap: Literal[
        "turbo", "viridis", "magma", "inferno", "cividis", "gray"
    ] = "turbo"
    rasterize_mode: Literal["classic", "antialiased"] = "classic"
    camera_model: Literal["pinhole", "ortho", "fisheye", "plenoptic"] = "pinhole"
    implementation: Literal["cuda", "torch"] = "cuda"
    up_direction: Literal["+x", "+y", "+z", "-x", "-y", "-z"] = "+z"
    
    # plenoptic parameters factor
    plenoptic_camera_file: str = ""
    plenoptic_camera: Optional[PlenoCamera] = None
    plenoptic_camera_error: Optional[str] = None

    def load_plenoptic_camera(self, file_path: str) -> bool:
        self.plenoptic_camera_file = file_path or ""
        if not self.plenoptic_camera_file:
            self.plenoptic_camera = None
            self.plenoptic_camera_error = "No plenoptic camera file specified."
            print(
                "Plenoptic camera file not set. Provide one to enable the plenoptic camera. "
                "The plenoptic option will remain unavailable until then."
            )
            return False
        if not os.path.exists(self.plenoptic_camera_file):
            self.plenoptic_camera = None
            self.plenoptic_camera_error = (
                f"Plenoptic camera file not found: {self.plenoptic_camera_file}"
            )
            print(
                f"{self.plenoptic_camera_error}. The plenoptic option will remain unavailable until a valid file is loaded."
            )
            return False
        try:
            self.plenoptic_camera = PlenoCamera.CameraFromTxtFile(
                self.plenoptic_camera_file
            )
            self.plenoptic_camera_error = None
            return True
        except Exception as exc:
            self.plenoptic_camera = None
            self.plenoptic_camera_error = (
                f"Failed to load plenoptic camera file: {exc}"
            )
            print(self.plenoptic_camera_error)
            return False

    F: float = 1.0
    M: float = 1.0
    s: float = 1.0
    D: float = 1.0
    fix_res: bool = True
    fixed_res: Tuple[int, int] = (3840, 2160)
    lens_ray: int = 2
    lens_per_gaussian: int = 3 * lens_ray * (lens_ray - 1) + 1
    MLA_grid_orientation: Literal["horizontal", "vertical"] = "horizontal"
    pitch: bool = False

    # Camera navigation from COLMAP files
    colmap_images_file: str = ""
    loaded_cameras: List[ColmapCamera] = None
    current_camera_index: int = 0


class GsplatViewer(Viewer):
    """
    Viewer for gsplat.
    """

    def __init__(
        self,
        server: viser.ViserServer,
        render_fn: Callable,
        output_dir: Path,
        mode: Literal["rendering", "training"] = "rendering",
        default_plenoptic_camera_file: Optional[str] = None,
    ):
        self._default_plenoptic_camera_file = default_plenoptic_camera_file

        super().__init__(server, render_fn, output_dir, mode)
        server.gui.set_panel_label("gsplat viewer")
        self._colmap_cameras: List[ColmapCamera] = []
        self._current_camera_idx: int = 0
        print("CAMERA FILE:", self._default_plenoptic_camera_file)

    def _init_rendering_tab(self):
        self.render_tab_state = GsplatRenderTabState()
        if self._default_plenoptic_camera_file is not None:
            self.render_tab_state.load_plenoptic_camera(
                self._default_plenoptic_camera_file
            )
        self._rendering_tab_handles = {}
        self._rendering_folder = self.server.gui.add_folder("Rendering")

    def _populate_rendering_tab(self):
        server = self.server
        with self._rendering_folder:
            with server.gui.add_folder("Gsplat"):
                total_gs_count_number = server.gui.add_number(
                    "Total",
                    initial_value=self.render_tab_state.total_gs_count,
                    disabled=True,
                    hint="Total number of splats in the scene.",
                )
                rendered_gs_count_number = server.gui.add_number(
                    "Rendered",
                    initial_value=self.render_tab_state.rendered_gs_count,
                    disabled=True,
                    hint="Number of splats rendered.",
                )

                max_sh_degree_number = server.gui.add_number(
                    "Max SH",
                    initial_value=self.render_tab_state.max_sh_degree,
                    min=0,
                    max=5,
                    step=1,
                    hint="Maximum SH degree used",
                )

                @max_sh_degree_number.on_update
                def _(_) -> None:
                    self.render_tab_state.max_sh_degree = int(
                        max_sh_degree_number.value
                    )
                    self.rerender(_)

                near_far_plane_vec2 = server.gui.add_vector2(
                    "Near/Far",
                    initial_value=(
                        self.render_tab_state.near_plane,
                        self.render_tab_state.far_plane,
                    ),
                    min=(1e-3, 2),
                    max=(2, 1e3),
                    step=1e-3,
                    hint="Near and far plane for rendering.",
                )

                @near_far_plane_vec2.on_update
                def _(_) -> None:
                    self.render_tab_state.near_plane = near_far_plane_vec2.value[0]
                    self.render_tab_state.far_plane = near_far_plane_vec2.value[1]
                    self.rerender(_)

                radius_clip_slider = server.gui.add_number(
                    "Radius Clip",
                    initial_value=self.render_tab_state.radius_clip,
                    min=0.0,
                    max=100.0,
                    step=1.0,
                    hint="2D radius clip for rendering.",
                )

                @radius_clip_slider.on_update
                def _(_) -> None:
                    self.render_tab_state.radius_clip = radius_clip_slider.value
                    self.rerender(_)

                eps2d_slider = server.gui.add_number(
                    "2D Epsilon",
                    initial_value=self.render_tab_state.eps2d,
                    min=0.0,
                    max=1.0,
                    step=0.01,
                    hint="Epsilon added to the egienvalues of projected 2D covariance matrices.",
                )

                @eps2d_slider.on_update
                def _(_) -> None:
                    self.render_tab_state.eps2d = eps2d_slider.value
                    self.rerender(_)

                backgrounds_slider = server.gui.add_rgb(
                    "Background",
                    initial_value=self.render_tab_state.backgrounds,
                    hint="Background color for rendering.",
                )

                @backgrounds_slider.on_update
                def _(_) -> None:
                    self.render_tab_state.backgrounds = backgrounds_slider.value
                    self.rerender(_)

                render_mode_dropdown = server.gui.add_dropdown(
                    "Render Mode",
                    ("rgb", "depth(accumulated)", "depth(expected)", "alpha"),
                    initial_value=self.render_tab_state.render_mode,
                    hint="Render mode to use.",
                )

                @render_mode_dropdown.on_update
                def _(_) -> None:
                    if "depth" in render_mode_dropdown.value:
                        normalize_nearfar_checkbox.disabled = False
                        inverse_checkbox.disabled = False
                    else:
                        normalize_nearfar_checkbox.disabled = True
                        inverse_checkbox.disabled = True
                    self.render_tab_state.render_mode = render_mode_dropdown.value
                    self.rerender(_)
                
                implementation_dropdown = server.gui.add_dropdown(
                    "Implementation",
                    ("cuda", "torch"),
                    initial_value=self.render_tab_state.implementation,
                    hint="Whether to use CUDA or PyTorch implementation for rendering. CUDA is faster but may have compatibility issues on some systems.",
                )

                @implementation_dropdown.on_update
                def _(_) -> None:
                    self.render_tab_state.implementation = implementation_dropdown.value
                    self.rerender(_)

                normalize_nearfar_checkbox = server.gui.add_checkbox(
                    "Normalize Near/Far",
                    initial_value=self.render_tab_state.normalize_nearfar,
                    disabled=True,
                    hint="Normalize depth with near/far plane.",
                )

                @normalize_nearfar_checkbox.on_update
                def _(_) -> None:
                    self.render_tab_state.normalize_nearfar = (
                        normalize_nearfar_checkbox.value
                    )
                    self.rerender(_)

                inverse_checkbox = server.gui.add_checkbox(
                    "Inverse",
                    initial_value=self.render_tab_state.inverse,
                    disabled=True,
                    hint="Inverse the depth.",
                )

                @inverse_checkbox.on_update
                def _(_) -> None:
                    self.render_tab_state.inverse = inverse_checkbox.value
                    self.rerender(_)

                colormap_dropdown = server.gui.add_dropdown(
                    "Colormap",
                    ("turbo", "viridis", "magma", "inferno", "cividis", "gray"),
                    initial_value=self.render_tab_state.colormap,
                    hint="Colormap used for rendering depth/alpha.",
                )

                @colormap_dropdown.on_update
                def _(_) -> None:
                    self.render_tab_state.colormap = colormap_dropdown.value
                    self.rerender(_)

                rasterize_mode_dropdown = server.gui.add_dropdown(
                    "Anti-Aliasing",
                    ("classic", "antialiased"),
                    initial_value=self.render_tab_state.rasterize_mode,
                    hint="Whether to use classic or antialiased rasterization.",
                )

                @rasterize_mode_dropdown.on_update
                def _(_) -> None:
                    self.render_tab_state.rasterize_mode = rasterize_mode_dropdown.value
                    self.rerender(_)

                camera_model_dropdown = server.gui.add_dropdown(
                    "Camera",
                    ("pinhole", "ortho", "fisheye", "plenoptic"),
                    initial_value=self.render_tab_state.camera_model,
                    hint="Camera model used for rendering.",
                )

                @camera_model_dropdown.on_update
                def _(_) -> None:
                    if (
                        camera_model_dropdown.value == "plenoptic"
                        and self.render_tab_state.plenoptic_camera is None
                    ):
                        print(
                            "Plenoptic camera not loaded. Load a camera file before selecting plenoptic."
                        )
                        camera_model_dropdown.value = (
                            self.render_tab_state.camera_model
                        )
                        return
                    self.render_tab_state.camera_model = camera_model_dropdown.value
                    self.rerender(_)

                up_direction_dropdown = server.gui.add_dropdown(
                    "Up Direction",
                    ("+x", "+y", "+z", "-x", "-y", "-z"),
                    initial_value=self.render_tab_state.up_direction,
                    hint="Scene up axis. Use this to align the view with your dataset.",
                )

                @up_direction_dropdown.on_update
                def _(_) -> None:
                    self.render_tab_state.up_direction = up_direction_dropdown.value
                    self.server.scene.set_up_direction(
                        self.render_tab_state.up_direction
                    )
                    self.rerender(_)
            
            
            with server.gui.add_folder("Plenoptic"):
                
                plenofov = server.gui.add_number(
                    "Pleno FOV",
                    initial_value=self.render_tab_state.F,
                    min=0.001,
                    max=1000,
                    step=0.001,
                    hint="Plenoptic FOV",
                )
                
                @plenofov.on_update
                def _(_) -> None:
                    if plenofov.value < 0.001:
                        plenofov.value = 0.1
                    self.render_tab_state.F = plenofov.value
                    self.rerender(_)
                    
                plenoM = server.gui.add_number(
                    "Pleno M",
                    initial_value=self.render_tab_state.M,
                    min=-1000,
                    max=1000,
                    step=0.1,
                    hint="Plenoptic M",
                )
                
                @plenoM.on_update
                def _(_) -> None:
                    self.render_tab_state.M = plenoM.value
                    self.rerender(_)
                
                pleno_s = server.gui.add_number(
                    "Pleno s",
                    initial_value=self.render_tab_state.s,
                    min=-1000,
                    max=1000,
                    step=0.1,
                    hint="Plenoptic s",
                )
                
                @pleno_s.on_update
                def _(_) -> None:
                    self.render_tab_state.s = pleno_s.value
                    self.rerender(_)
                pleno_D = server.gui.add_number(
                    "Pleno D",
                    initial_value=self.render_tab_state.D,
                    min=1e-3,
                    max=200,
                    step=1e-3,
                    hint="Plenoptic D",
                )
                
                @pleno_D.on_update
                def _(_) -> None:
                    self.render_tab_state.D = pleno_D.value
                    self.rerender(_)
                
                pleno_fix_res = server.gui.add_checkbox(
                    "Fix Resolution",
                    initial_value=self.render_tab_state.fix_res,
                    hint="Fix the resolution for plenoptic camera rendering(3840x2160). It cause slower moving rendering.",
                )
                
                @pleno_fix_res.on_update
                def _(_) -> None:
                    self.render_tab_state.fix_res = pleno_fix_res.value
                    self.rerender(_)
                    
                fixed_res_vector2 = server.gui.add_vector2(
                    "Fixed Resolution",
                    initial_value=(self.render_tab_state.fixed_res[0], self.render_tab_state.fixed_res[1]),
                    min=(1, 1),
                    max=(7680, 4320),
                    step=1,
                    disabled=False,
                    hint="Fixed resolution for plenoptic camera rendering.",
                )
                @fixed_res_vector2.on_update
                def _(_) -> None:
                    self.render_tab_state.fixed_res = (int(fixed_res_vector2.value[0]), int(fixed_res_vector2.value[1]))
                    self.rerender(_)
                
                lens_ray_slider = server.gui.add_number(
                    "Lens Ray",
                    initial_value=self.render_tab_state.lens_ray,
                    min=1,
                    max=8,
                    step=1,
                    hint="Number of microlens rings around center (LENS_RAY parameter). Determines how many microlenses are used per Gaussian.",
                )
                
                @lens_ray_slider.on_update
                def _(_) -> None:
                    self.render_tab_state.lens_ray = int(lens_ray_slider.value)
                    # Update lens_per_gaussian based on the formula
                    self.render_tab_state.lens_per_gaussian = 3 * self.render_tab_state.lens_ray * (self.render_tab_state.lens_ray - 1) + 1
                    lens_per_gaussian_display.value = self.render_tab_state.lens_per_gaussian
                    self.rerender(_)
                
                lens_per_gaussian_display = server.gui.add_number(
                    "Lenses per Gaussian",
                    initial_value=self.render_tab_state.lens_per_gaussian,
                    disabled=True,
                    hint="Computed from LENS_RAY: 3*LENS_RAY*(LENS_RAY-1)+1. Read-only.",
                )
                
                @lens_per_gaussian_display.on_update
                def _(_) -> None:
                    self.render_tab_state.fix_res = pleno_fix_res.value
                    self.rerender(_)
                
                MLA_grid_orientation_dropdown = server.gui.add_dropdown(
                    "MLA Grid Orientation",
                    ("horizontal", "vertical"),
                    initial_value=self.render_tab_state.MLA_grid_orientation,
                    hint="Orientation of the microlens array grid.",
                )
                
                @MLA_grid_orientation_dropdown.on_update
                def _(_) -> None:
                    self.render_tab_state.MLA_grid_orientation = MLA_grid_orientation_dropdown.value
                    self.rerender(_)
                
                pitch_checkbox = server.gui.add_checkbox(
                    "Pitch",
                    initial_value=self.render_tab_state.pitch,
                    hint="Whether the plenoptic camera has a pitch between the main lens and the microlens array. This affects the effective focal length and microlens diameter.",
                )
                
                @pitch_checkbox.on_update
                def _(_) -> None:
                    self.render_tab_state.pitch = pitch_checkbox.value
                    self.rerender(_)
                    
                    
                plenotptic_camera_file_input = server.gui.add_text(
                    "Pleno Camera File",
                    initial_value=self.render_tab_state.plenoptic_camera_file,
                    hint="Path to the plenoptic camera file.",
                )

                load_camera_button = server.gui.add_button(
                    "Load Camera File",
                    hint="Click to load the camera file from the path above.",
                )

                @load_camera_button.on_click
                def _(_) -> None:
                    file_path = plenotptic_camera_file_input.value
                    if self.render_tab_state.load_plenoptic_camera(file_path):
                        print(f"Successfully loaded camera file: {file_path}")
                        self.rerender(_)
                    else:
                        if self.render_tab_state.camera_model == "plenoptic":
                            self.render_tab_state.camera_model = "pinhole"
                            camera_model_dropdown.value = "pinhole"
            
            # Camera Navigation section
            with server.gui.add_folder("Camera Navigation"):
                colmap_file_input = server.gui.add_text(
                    "Images File",
                    initial_value="./data/pleno/rabbit/sparse/images.txt",
                    hint="Path to COLMAP images.txt or images.bin file.",
                )
                
                load_colmap_button = server.gui.add_button(
                    "Load Cameras",
                    hint="Load camera poses from COLMAP images file.",
                )
                
                camera_count_display = server.gui.add_number(
                    "Loaded Cameras",
                    initial_value=0,
                    disabled=True,
                    hint="Number of cameras loaded from file.",
                )
                
                camera_selector = server.gui.add_slider(
                    "Camera Index",
                    min=0,
                    max=0,
                    step=1,
                    initial_value=0,
                    disabled=True,
                    hint="Select camera by index.",
                )
                
                camera_name_display = server.gui.add_text(
                    "Camera Name",
                    initial_value="(no camera loaded)",
                    disabled=True,
                    hint="Name of the currently selected camera.",
                )
                
                go_to_camera_button = server.gui.add_button(
                    "Go to Camera",
                    disabled=True,
                    hint="Move viewer to selected camera position.",
                )
                
                prev_camera_button = server.gui.add_button(
                    "◀ Previous",
                    disabled=True,
                    hint="Go to previous camera.",
                )
                
                next_camera_button = server.gui.add_button(
                    "Next ▶",
                    disabled=True,
                    hint="Go to next camera.",
                )
                
                @load_colmap_button.on_click
                def _(_) -> None:
                    file_path = colmap_file_input.value
                    if os.path.exists(file_path):
                        try:
                            self._colmap_cameras = load_colmap_cameras(file_path)
                            self._current_camera_idx = 0
                            
                            num_cameras = len(self._colmap_cameras)
                            camera_count_display.value = num_cameras
                            
                            if num_cameras > 0:
                                camera_selector.max = num_cameras - 1
                                camera_selector.value = 0
                                camera_selector.disabled = False
                                camera_name_display.value = self._colmap_cameras[0].name
                                go_to_camera_button.disabled = False
                                prev_camera_button.disabled = False
                                next_camera_button.disabled = False
                                
                            print(f"Successfully loaded {num_cameras} cameras from: {file_path}")
                        except Exception as e:
                            print(f"Error loading cameras: {e}")
                    else:
                        print(f"File not found: {file_path}")
                
                @camera_selector.on_update
                def _(_) -> None:
                    if len(self._colmap_cameras) > 0:
                        self._current_camera_idx = int(camera_selector.value)
                        camera_name_display.value = self._colmap_cameras[self._current_camera_idx].name
                
                def _go_to_current_camera():
                    """Move the viewer camera to the currently selected COLMAP camera."""
                    if len(self._colmap_cameras) == 0:
                        return
                    
                    cam = self._colmap_cameras[self._current_camera_idx]
                    c2w = cam.camera_to_world
                    
                    # Extract rotation and translation from c2w
                    R = c2w[:3, :3]
                    t = c2w[:3, 3]
                    
                    # Convert rotation matrix to quaternion (wxyz format for viser)
                    wxyz = vtf.SO3.from_matrix(R).wxyz
                    
                    # Set camera for all connected clients
                    for client in server.get_clients().values():
                        client.camera.wxyz = wxyz
                        client.camera.position = t
                    
                    print(f"Moved to camera: {cam.name} (index {self._current_camera_idx})")
                
                @go_to_camera_button.on_click
                def _(_) -> None:
                    _go_to_current_camera()
                
                @prev_camera_button.on_click
                def _(_) -> None:
                    if len(self._colmap_cameras) > 0:
                        self._current_camera_idx = (self._current_camera_idx - 1) % len(self._colmap_cameras)
                        camera_selector.value = self._current_camera_idx
                        camera_name_display.value = self._colmap_cameras[self._current_camera_idx].name
                        _go_to_current_camera()
                
                @next_camera_button.on_click
                def _(_) -> None:
                    if len(self._colmap_cameras) > 0:
                        self._current_camera_idx = (self._current_camera_idx + 1) % len(self._colmap_cameras)
                        camera_selector.value = self._current_camera_idx
                        camera_name_display.value = self._colmap_cameras[self._current_camera_idx].name
                        _go_to_current_camera()
                

        self._rendering_tab_handles.update(
            {
                "total_gs_count_number": total_gs_count_number,
                "rendered_gs_count_number": rendered_gs_count_number,
                "near_far_plane_vec2": near_far_plane_vec2,
                "radius_clip_slider": radius_clip_slider,
                "eps2d_slider": eps2d_slider,
                "backgrounds_slider": backgrounds_slider,
                "render_mode_dropdown": render_mode_dropdown,
                "normalize_nearfar_checkbox": normalize_nearfar_checkbox,
                "inverse_checkbox": inverse_checkbox,
                "colormap_dropdown": colormap_dropdown,
                "rasterize_mode_dropdown": rasterize_mode_dropdown,
                "camera_model_dropdown": camera_model_dropdown,
                "up_direction_dropdown": up_direction_dropdown,
                "plenofov": plenofov,
                "plenoM": plenoM,
                "pleno_s": pleno_s,
                "pleno_D": pleno_D,
            }
        )
        super()._populate_rendering_tab()

    def _after_render(self):
        # Update the GUI elements with current values
        self._rendering_tab_handles[
            "total_gs_count_number"
        ].value = self.render_tab_state.total_gs_count
        self._rendering_tab_handles[
            "rendered_gs_count_number"
        ].value = self.render_tab_state.rendered_gs_count
