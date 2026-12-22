import os
import re
import struct
import numpy as np

from collections import OrderedDict

from pycolmap.scene_manager import SceneManager
from pycolmap.rotation import Quaternion
from pycolmap.image import Image


from pycolmap import Camera
from pycolmap.camera import simple_radial_distortion, radial_distortion, opencv_distortion

def _natural_key(path_str: str):
    """Key for natural sorting (e.g., 2 before 11)."""
    parts = re.split(r"(\d+)", path_str)
    key = []
    for part in parts:
        if part.isdigit():
            key.append(int(part))
        else:
            key.append(part.lower())
    return key
class PlenoCamera(Camera):
    """Extended Camera class to support PLENO camera type."""
    @staticmethod
    def GetNumParams(type_):
        if type_ == 0 or type_ == 'SIMPLE_PINHOLE':
            return 3
        if type_ == 1 or type_ == 'PINHOLE':
            return 4
        if type_ == 2 or type_ == 'SIMPLE_RADIAL':
            return 4
        if type_ == 3 or type_ == 'RADIAL':
            return 5
        if type_ == 4 or type_ == 'OPENCV':
            return 8
        if type_ == 5 or type_ == 'OPENCV_FISHEYE':
           return 8
        if type_ == 6 or type_ == 'PLENOPTIC':
            return 15  # PLENO camera has 15 parameters
        #if type_ == 6 or type_ == 'FULL_OPENCV':
        #    return 12
        #if type_ == 7 or type_ == 'FOV':
        #    return 5
        #if type_ == 8 or type_ == 'SIMPLE_RADIAL_FISHEYE':
        #    return 4
        #if type_ == 9 or type_ == 'RADIAL_FISHEYE':
        #    return 5
        #if type_ == 10 or type_ == 'THIN_PRISM_FISHEYE':
        #    return 12

        # TODO: not supporting other camera types, currently
        raise Exception('Camera type not supported')



    
    @staticmethod
    def GetNameFromType(type_):
        if type_ == 0: return 'SIMPLE_PINHOLE'
        if type_ == 1: return 'PINHOLE'
        if type_ == 2: return 'SIMPLE_RADIAL'
        if type_ == 3: return 'RADIAL'
        if type_ == 4: return 'OPENCV'
        if type_ == 5: return 'OPENCV_FISHEYE'
        if type_ == 6: return 'PLENOPTIC'
        #if type_ == 6: return 'FULL_OPENCV'
        #if type_ == 7: return 'FOV'
        #if type_ == 8: return 'SIMPLE_RADIAL_FISHEYE'
        #if type_ == 9: return 'RADIAL_FISHEYE'
        #if type_ == 10: return 'THIN_PRISM_FISHEYE'

        raise Exception('Camera type not supported')
    
    @staticmethod
    def CameraFromTxtFile(input_file):
        with open(input_file, 'r') as f:
            for line in f:
                if line.startswith('#'):
                    continue
                elems = line.split()
                camera_type = elems[1]
                w = int(elems[2])
                h = int(elems[3])
                num_params = PlenoCamera.GetNumParams(camera_type)
                params = list(map(float, elems[4:4 + num_params]))
                return PlenoCamera(camera_type, w, h, params)
    
    def __init__(self, type_, width_, height_, params):
        self.width = width_
        self.height = height_
        
        assert(self.width > 0 and self.height > 0), "Invalid image dimensions, check camera.txt parameters"

        if type_ == 0 or type_ == 'SIMPLE_PINHOLE':
            self.fx, self.cx, self.cy = params
            self.fy = self.fx
            self.distortion_func = None
            self.camera_type = 0

        elif type_ == 1 or type_ == 'PINHOLE':
            self.fx, self.fy, self.cx, self.cy = params
            self.distortion_func = None
            self.camera_type = 1

        elif type_ == 2 or type_ == 'SIMPLE_RADIAL':
            self.fx, self.cx, self.cy, self.k1 = params
            self.fy = self.fx
            self.distortion_func = simple_radial_distortion
            self.camera_type = 2

        elif type_ == 3 or type_ == 'RADIAL':
            self.fx, self.cx, self.cy, self.k1, self.k2 = params
            self.fy = self.fx
            self.distortion_func = radial_distortion
            self.camera_type = 3

        elif type_ == 4 or type_ == 'OPENCV':
            self.fx, self.fy, self.cx, self.cy = params[:4]
            self.k1, self.k2, self.p1, self.p2 = params[4:]
            self.distortion_func = opencv_distortion
            self.camera_type = 4

        elif type_ == 5 or type_ == 'OPENCV_FISHEYE':
            self.fx, self.fy, self.cx, self.cy = params[:4]
            self.k1, self.k2, self.k3, self.k4 = params[4:]
            def fn(camera, x):
                raise Exception('Fisheye distortion not supported')
            self.distortion_func = fn
            self.camera_type = 5
            
        elif type_ == 6 or type_ == 'PLENOPTIC':
            self.mla_center_x = params[0]      # pixels
            self.mla_center_y = params[1]      # pixels
            self.mla_rotation = params[2]      # radians
            self.mla_diameter = params[3]      # pixels
            # Convert physical dimensions from mm (COLMAP) to meters
            self.pix = params[4] / 1000.0      # mm -> m
            self.F = params[5] / 1000.0        # mm -> m
            self.M = params[6] / 1000.0        # mm -> m
            self.s = params[7] / 1000.0        # mm -> m
            self.ml_center_x = params[8] / 1000.0  # mm -> m
            self.ml_center_y = params[9] / 1000.0  # mm -> m
            self.microlens_nbr = self.get_microlens_nbr()
            if self.mla_rotation == 0.0:
                self.MLA_grid_orientation = "horizontal"  # pointy-top
            elif abs(self.mla_rotation - np.pi/2) < 1e-3:
                self.MLA_grid_orientation = "vertical"  # flat-top
            else:
                print(f"Warning: Unusual MLA rotation {self.mla_rotation:.2f} radians. Only 0 or 90 degrees are expected. Defaulting to horizontal (pointy-top) orientation.")
        
            self.camera_type = 6
            
        else:
            raise Exception('Camera type not supported')
    
    def get_microlens_nbr(self):
        hex_x = int(self.width/self.mla_diameter) + 2 #+2 for margin
        hex_y = int(self.height/(self.mla_diameter*np.sqrt(3)/2)) + 2
        return hex_x*hex_y
        
    def __str__(self):
        if type == 6 or self.camera_type == 'PLENOPTIC':
            return f'PLENO Camera: mla_center=({self.mla_center_x}, {self.mla_center_y}), mla_rotation={self.mla_rotation}, mla_diameter={self.mla_diameter}, pix={self.pix}, F={self.F}, M={self.M}, s={self.s}, ml_center=({self.ml_center_x}, {self.ml_center_y})'
        else:
            return super().__str__()
    
    def get_params(self):
        if self.camera_type == 6 or self.camera_type == 'PLENOPTIC':
            return [self.mla_center_x, self.mla_center_y, self.mla_rotation, self.mla_diameter,
                    self.pix, self.F, self.M, self.s, self.ml_center_x, self.ml_center_y, self.microlens_nbr]
        else:
            return super().get_params()
        

        
    
    

class PlenopticSceneManager(SceneManager):
    """Adapter to load plenoptic camera.txt into pycolmap.SceneManager."""

    def load_cameras(self, input_file=None):
        if input_file is None:
            input_file = self.folder + 'cameras.bin'
            if os.path.exists(input_file):
                self._load_cameras_bin(input_file)
            else:
                input_file = self.folder + 'cameras.txt'
                if os.path.exists(input_file):
                    self._load_cameras_txt(input_file)
                elif os.path.exists(self.folder + 'cameras_pleno.txt'):
                    self._load_cameras_txt(self.folder + 'cameras_pleno.txt')
                    print(f"Loaded cameras from {self.folder + 'cameras_pleno.txt'}")
                else:
                    raise IOError('no cameras file found')
    
    def _load_cameras_bin(self, input_file):
            self.cameras = OrderedDict()

            with open(input_file, 'rb') as f:
                num_cameras = struct.unpack('L', f.read(8))[0]

                for _ in range(num_cameras):
                    camera_id, camera_type, w, h = struct.unpack('IiLL', f.read(24))
                    num_params = PlenoCamera.GetNumParams(camera_type)
                    params = struct.unpack('d' * num_params, f.read(8 * num_params))
                    self.cameras[camera_id] = PlenoCamera(camera_type, w, h, params)
                    self.last_camera_id = max(self.last_camera_id, camera_id) 
                       
    def _load_cameras_txt(self, input_file):
        self.cameras = OrderedDict()

        with open(input_file, 'r') as f:
            for line in f:
                if line.startswith('#'):
                    continue
                elems = line.split()
                camera_id = int(elems[0])
                camera_type = elems[1]
                w = int(elems[2])
                h = int(elems[3])
                num_params = PlenoCamera.GetNumParams(camera_type)
                params = list(map(float, elems[4:4 + num_params]))
                self.cameras[camera_id] = PlenoCamera(camera_type, w, h, params)
                self.last_camera_id = max(self.last_camera_id, camera_id)
                
    # 
    
    def _load_images_txt(self, input_file):
        self.images = OrderedDict()
        
        # check if cameras has been loaded, if not, load cameras first to get the camera types
        if not self.cameras:
            self.load_cameras()

        with open(input_file, 'r') as f:
            is_camera_description_line = False
            lines = [line.strip() for line in f.readlines() if line and not line.startswith('#')]

            # for line in iter(lambda: f.readline().strip(), ''):
            for line in lines: 
                if not line or line.startswith('#'):
                    continue

                is_camera_description_line = not is_camera_description_line

                data = line.split()

                if is_camera_description_line:
                    image_id = int(data[0])
                    # Convert map to list before creating numpy array
                    qvec = np.array(list(map(float, data[1:5])))
                    tvec = np.array(list(map(float, data[5:8])))
                    # Convert translation from mm to meters for plenoptic cameras
                    camera_id = int(data[-2])
                    cam = self.cameras.get(camera_id)
                    if cam is not None and cam.camera_type == 6:
                        tvec = tvec / 1000.0
                    image = Image(data[-1], camera_id, Quaternion(qvec), tvec)
                else:
                    if(len(data) > 1):
                        # Convert map to list here as well
                        image.points2D = np.array([
                            list(map(float, data[::3])), 
                            list(map(float, data[1::3]))]).T
                        image.point3D_ids = np.array(list(map(np.uint64, data[2::3])))

                self.images[image_id] = image
                self.name_to_image_id[image.name] = image_id
                self.last_image_id = max(self.last_image_id, image_id)
                
            # check if the image name in the .txt file is the actual image file name, if not, we need to map the image IDs to the real names using the matched_images.txt file
            if not all(os.path.exists(os.path.join(self.folder, img.name)) for img in self.images.values()):
                print("Image names in the .txt file do not match the actual image file names. Attempting to map image IDs to real names using matched_images.txt...")
                self.map_image_ids_to_real_name()
            
            # # check the id of images. if it does not start from 0, shift the image ids to start from 0.
            # if self.images and (min(self.images.keys()) != 0 or max(self.images.keys()) != len(self.images) - 1):
            #     print("shift image ids to start from 0")
            #     new_images = OrderedDict()
            #     for new_id, old_id in enumerate(self.images.keys()):
            #         new_images[new_id] = self.images[old_id]
            #         self.name_to_image_id[self.images[old_id].name] = new_id
            #     self.images = new_images
            #     self.last_image_id = len(self.images) - 1
                
        print(f"Loaded {len(self.images)} images.")
        print(f"Image IDs: {list(self.images.keys())}")
        print(f"Image Names: {[self.images[img_id].name for img_id in self.images]}")
    
    def map_image_ids_to_real_name(self):
        # this function will be called for plenoptic datasets where the image name in the .txt file is not the actual image file name
        # the actual image file name can be found in matched_images.txt file, which contains lines of the form: 
            # IMAGE_ID, QW, QX, QY, QZ, TX, TY, TZ, CAMERA_ID, NAME, NAME_DISPARITY, NAME_MASK, MAX_DISPARITY
            # POINTS2D[] as (X, Y, DISP, POINT3D_ID)
        matched_images_file = os.path.join(self.folder, 'matched_images.txt')
        if not os.path.exists(matched_images_file):
            print(f"Warning: matched_images.txt not found in {self.folder}. Cannot map image IDs to real names.")
            return
        with open(matched_images_file, 'r') as f:
            description_line = True
            for line in f:
                if line.startswith('#'):
                    continue
                description_line = not description_line
                if description_line:
                    continue
                data = line.strip().split()
                if len(data) < 10:
                    continue
                image_id = int(data[0])
                real_name = data[8]
                # keep only the end of the real name after the last '/' to match the image names in the .txt file
                real_name = real_name.split('/')[-1]
                if image_id in self.images:
                    self.images[image_id].name = real_name
                    self.name_to_image_id[real_name] = image_id
                else:
                    print(f"Warning: Image ID {image_id} from matched_images.txt not found in loaded images.")
        
        print(f"Mapped image IDs to real names for {len(self.images)} images.")
        
                
    def _load_points3D_txt(self, input_file):
        self.points3D = []
        self.point3D_ids = []
        self.point3D_colors = []
        self.point3D_id_to_point3D_idx = dict()
        self.point3D_id_to_images = dict()
        self.point3D_errors = []
        with open(input_file, 'r') as f:
            
            for line in f:
                if line.startswith('#'):
                    continue
                data = line.strip().split()
                if len(data) < 8:  # Minimum required fields
                    continue
                    
                point3D_id = int(data[0])
                xyz = np.array(list(map(float, data[1:4])))
                rgb = np.array(list(map(int, data[4:7])))
                error = float(data[7])
                
                # Track elements should be pairs of (image_id, point2D_idx)
                track_data = data[8:]
                if len(track_data) % 2 != 0:
                    print(f"Warning: Invalid track data for point {point3D_id}")
                    continue
                    
                track = np.array(list(map(np.uint32, track_data))).reshape(-1, 2)

                idx = len(self.points3D)
                self.points3D.append(xyz)
                self.point3D_ids.append(point3D_id)
                self.point3D_colors.append(rgb)
                self.point3D_errors.append(error)
                self.point3D_id_to_point3D_idx[point3D_id] = idx
                self.point3D_id_to_images[point3D_id] = [(image_id, point2D_idx) 
                                                        for image_id, point2D_idx in track]


         # Convert lists to numpy arrays
        self.points3D = np.array(self.points3D)
        self.point3D_ids = np.array(self.point3D_ids)
        self.point3D_colors = np.array(self.point3D_colors)
        self.point3D_errors = np.array(self.point3D_errors)
        
        # Convert 3D points from mm to meters for plenoptic cameras
        if any(cam.camera_type == 6 for cam in self.cameras.values()):
            self.points3D = self.points3D / 1000.0
            print("Converted 3D points from mm to meters (plenoptic).")
        
        print(f"Loaded {len(self.points3D)} 3D points.")
        print(f"Point3D IDs: {self.point3D_ids}")


def disparity_to_depth(disparity: np.ndarray, plenoptic_params: dict, max_disparity: float = None) -> np.ndarray:
    """
    Convert plenoptic disparity map to depth map.
    

    
    Returns:
        depth: Depth map of shape (H, W) in meters
    """
    # Avoid division by zero - create a mask for valid disparity values
    valid_mask = np.abs(disparity) > 1e-8
    depth = np.zeros_like(disparity, dtype=np.float32)
    
    # Extract plenoptic parameters
    s = plenoptic_params['s']  # Distance between MLA and sensor plane (in
    mla_diameter = plenoptic_params['mla_diameter']  # Micro-lens diameter D_λ (in pixels)
    
    # P'_z = s * D_λ / d(p)
    disparity = (disparity/255.0) * max_disparity  # Scale disparity from [0, 255] to [0, max_disparity]
    depth[valid_mask] = (s * mla_diameter) / disparity[valid_mask]
    
    print("max depth: ", np.nanmax(depth))
    print("min depth: ", np.nanmin(depth[valid_mask]))
    print("mean depth: ", np.nanmean(depth[valid_mask]))
    return depth

def disp_to_depth(disp: np.ndarray, cam_params: dict, max_disparity: float = None) -> np.ndarray:
    """Convert disparity to depth directly.
    
    Derived from inverse_projection matrix operations:
    1. z_raw = s * D / disp  (virtual object depth from MLA)
    2. After TM: z_tm = -z_raw - F - M
    3. After KM_inv: depth = F * z_tm / (z_tm + F)
    
    Simplifies to: depth = F * (z_raw + F + M) / (z_raw + M)
    """
    
    # avoid division by zero
    valid_mask = np.abs(disp) > 1e-8
    depth = np.zeros_like(disp, dtype=np.float32)
    
    
    disp_scaled = ((disp) / 255.0) * max_disparity
    s = cam_params["s"] 
    D = cam_params["mla_diameter"]
    z_raw = (s * D) / (disp_scaled)
    F = cam_params["F"]
    M = cam_params["M"]
    depth[valid_mask] = F * ((z_raw[valid_mask] + F + M) / (z_raw[valid_mask] + M))
    return depth


def load_disparity_map(disparity_path: str) -> np.ndarray:
    """
    Load a disparity map from file.
    
    Supports common image formats (PNG, EXR, NPY, etc.)
    For PNG files, assumes 16-bit encoding with a scale factor.
    
    Args:
        disparity_path: Path to the disparity map file
    
    Returns:
        disparity: Disparity map as float32 numpy array of shape (H, W)
    """
    import imageio.v2 as imageio
    
    ext = os.path.splitext(disparity_path)[1].lower()
    
    if ext == '.npy':
        disparity = np.load(disparity_path).astype(np.float32)
    elif ext == '.exr':
        try:
            import OpenEXR
            import Imath
            exr_file = OpenEXR.InputFile(disparity_path)
            header = exr_file.header()
            dw = header['dataWindow']
            width = dw.max.x - dw.min.x + 1
            height = dw.max.y - dw.min.y + 1
            
            # Read the first channel (assuming single-channel disparity)
            channel_name = list(header['channels'].keys())[0]
            pt = Imath.PixelType(Imath.PixelType.FLOAT)
            data = exr_file.channel(channel_name, pt)
            disparity = np.frombuffer(data, dtype=np.float32).reshape(height, width)
        except ImportError:
            # Fallback to imageio for EXR
            disparity = imageio.imread(disparity_path).astype(np.float32)
            if len(disparity.shape) == 3:
                disparity = disparity[..., 0]
    elif ext in ['.png', '.tiff', '.tif']:
        disparity = imageio.imread(disparity_path)
        if len(disparity.shape) == 3:
            disparity = disparity[..., 0]
        # Check if it's 16-bit (common for disparity maps)
        if disparity.dtype == np.uint16:
            # Assume 16-bit encoding with typical scale (adjust if needed)
            # Common convention: disparity = pixel_value / 256.0 - 128.0
            disparity = disparity.astype(np.float32) / 256.0 - 128.0
        else:
            disparity = disparity.astype(np.float32)
    else:
        # Try generic imageio loading
        disparity = imageio.imread(disparity_path).astype(np.float32)
        if len(disparity.shape) == 3:
            disparity = disparity[..., 0]
    
    return disparity


def load_disparity_maps_from_folder(
    disparity_dir: str,
    image_names: list,
    plenoptic_params: dict,
    convert_to_depth: bool = True,
    max_disparity: float = None
) -> dict:
    """
    Load all disparity maps from a folder and optionally convert to depth.
    
    Disparity files are matched to images by sorted order (not by name).
    
    Args:
        disparity_dir: Path to folder containing disparity maps
        image_names: List of image names (matched by sorted order)
        s: Distance between MLA and sensor plane (in meters)
        mla_diameter: Micro-lens diameter D_λ (in pixels)
        convert_to_depth: If True, convert disparity to depth maps
    
    Returns:
        Dictionary mapping image_name -> depth/disparity map (np.ndarray)
    """
    depth_maps = {}
    
    # Check if disparity folder exists
    if not os.path.exists(disparity_dir):
        print(f"Warning: Disparity directory {disparity_dir} does not exist.")
        return depth_maps
    
    disparity_extensions = ['.png', '.exr', '.npy', '.tiff', '.tif']
    
    # Get all disparity files sorted naturally (numeric order)
    all_files = sorted(os.listdir(disparity_dir), key=_natural_key)
    disparity_files = [
        f for f in all_files 
        if os.path.splitext(f)[1].lower() in disparity_extensions
    ]
    
    if len(disparity_files) == 0:
        print(f"Warning: No disparity files found in {disparity_dir}")
        return depth_maps
    
    # Sort image names naturally to match disparity ordering
    sorted_image_names = sorted(image_names, key=_natural_key)
    
    if len(disparity_files) != len(sorted_image_names):
        print(f"Warning: Number of disparity files ({len(disparity_files)}) does not match "
              f"number of images ({len(sorted_image_names)}). Matching by order up to minimum.")
    
    # Match by sorted order
    num_to_load = min(len(disparity_files), len(sorted_image_names))
    print(f"Matching {num_to_load} disparity files to images by sorted order:")
    
    for i in range(num_to_load):
        disparity_path = os.path.join(disparity_dir, disparity_files[i])
        image_name = sorted_image_names[i]
        
        print(f"  {disparity_files[i]} -> {image_name}")
        
        disparity = load_disparity_map(disparity_path)
        
        if convert_to_depth:
            depth = disp_to_depth(disparity, plenoptic_params, max_disparity)
            depth_maps[image_name] = depth
        else:
            depth_maps[image_name] = disparity
        
        print("image_name: ", image_name , " depth max: ", np.nanmax(depth), " depth min: ", np.nanmin(depth), " depth mean: ", np.nanmean(depth))
    
    print(f"Loaded {len(depth_maps)} disparity/depth maps from {disparity_dir}")
    return depth_maps


def generate_microlens_mask(
    width: int,
    height: int,
    mla_center_x: float,
    mla_center_y: float,
    mla_diameter: float,
    mla_grid_orientation: str = "horizontal",
    margin_ratio: float = 0.0,
) -> np.ndarray:
    """
    Generate a binary mask indicating which pixels fall inside a microlens.

    This mask is useful for comparing plenoptic rendered images (which have round
    microlenses with black gaps) against ground truth images (which may have
    hexagonal microlenses that fill the entire space).

    Args:
        width: Image width in pixels
        height: Image height in pixels
        mla_center_x: X coordinate of MLA center in pixels
        mla_center_y: Y coordinate of MLA center in pixels
        mla_diameter: Diameter of each microlens in pixels
        mla_grid_orientation: "horizontal" (pointy-top) or "vertical" (flat-top)
        margin_ratio: Shrink the valid radius by this ratio (0.0 = no margin,
                     0.1 = 10% smaller radius). Useful to exclude edge artifacts.

    Returns:
        mask: Boolean numpy array of shape (H, W), True for pixels inside a microlens
    """
    # Compute hex grid parameters based on orientation
    # "horizontal" = pointy-top, "vertical" = flat-top
    is_pointy_top = (mla_grid_orientation == "horizontal")

    # The "size" is the circumradius (center to vertex distance)
    # D is the flat-to-flat diameter, so size = D / sqrt(3) for both orientations
    # This matches the CUDA implementation in Utils.cuh
    size = mla_diameter / np.sqrt(3.0)

    # Effective radius for masking (use inscribed circle radius for round lens)
    # Inscribed radius = D/2 for our rendering
    effective_radius = (mla_diameter / 2.0) * (1.0 - margin_ratio)
    effective_radius_sq = effective_radius ** 2

    # Create pixel coordinate grids
    y_coords, x_coords = np.mgrid[0:height, 0:width].astype(np.float32)

    # Transform to local coordinates centered at MLA center
    x_local = x_coords - mla_center_x
    y_local = y_coords - mla_center_y

    # Convert to axial hex coordinates (q, r)
    if is_pointy_top:
        # Pointy-top: q = (sqrt(3)/3 * x - 1/3 * y) / size
        #             r = (2/3 * y) / size
        q_frac = (np.sqrt(3.0) / 3.0 * x_local - 1.0 / 3.0 * (-y_local)) / size
        r_frac = (2.0 / 3.0 * (-y_local)) / size
    else:
        # Flat-top: q = (2/3 * x) / size
        #           r = (-1/3 * x + sqrt(3)/3 * y) / size
        q_frac = (2.0 / 3.0 * x_local) / size
        r_frac = (-1.0 / 3.0 * x_local + np.sqrt(3.0) / 3.0 * (-y_local)) / size

    # Round to nearest hex using cube coordinate rounding
    s_frac = -q_frac - r_frac

    q_round = np.round(q_frac).astype(np.int32)
    r_round = np.round(r_frac).astype(np.int32)
    s_round = np.round(s_frac).astype(np.int32)

    # Fix rounding errors
    q_diff = np.abs(q_round - q_frac)
    r_diff = np.abs(r_round - r_frac)
    s_diff = np.abs(s_round - s_frac)

    # Correct the coordinate with largest rounding error
    q_needs_fix = (q_diff > r_diff) & (q_diff > s_diff)
    r_needs_fix = (~q_needs_fix) & (r_diff > s_diff)

    q_round = np.where(q_needs_fix, -r_round - s_round, q_round)
    r_round = np.where(r_needs_fix, -q_round - s_round, r_round)

    # Convert back to pixel coordinates - find center of nearest hex
    if is_pointy_top:
        center_x_local = size * np.sqrt(3.0) * (q_round.astype(np.float32) + r_round.astype(np.float32) / 2.0)
        center_y_local = size * 1.5 * r_round.astype(np.float32)
    else:
        center_x_local = size * 1.5 * q_round.astype(np.float32)
        center_y_local = size * np.sqrt(3.0) * (r_round.astype(np.float32) + q_round.astype(np.float32) / 2.0)

    # Convert back to pixel coordinates
    nearest_center_x = center_x_local + mla_center_x
    nearest_center_y = -center_y_local + mla_center_y

    # Compute squared distance to nearest microlens center
    dist_sq = (x_coords - nearest_center_x) ** 2 + (y_coords - nearest_center_y) ** 2

    # Create mask: True if inside the circular microlens
    mask = dist_sq <= effective_radius_sq

    return mask


def generate_microlens_mask_torch(
    width: int,
    height: int,
    mla_center_x: float,
    mla_center_y: float,
    mla_diameter: float,
    mla_grid_orientation: str = "horizontal",
    margin_ratio: float = 0.0,
    device: str = "cuda",
) -> "torch.Tensor":
    """
    Generate a binary mask indicating which pixels fall inside a microlens.
    PyTorch version for GPU acceleration.

    Args:
        width: Image width in pixels
        height: Image height in pixels
        mla_center_x: X coordinate of MLA center in pixels
        mla_center_y: Y coordinate of MLA center in pixels
        mla_diameter: Diameter of each microlens in pixels
        mla_grid_orientation: "horizontal" (pointy-top) or "vertical" (flat-top)
        margin_ratio: Shrink the valid radius by this ratio
        device: PyTorch device

    Returns:
        mask: Boolean tensor of shape (H, W), True for pixels inside a microlens
    """
    import torch
    is_pointy_top = (mla_grid_orientation == "horizontal")

    # The "size" is the circumradius (center to vertex distance)
    # D is the flat-to-flat diameter, so size = D / sqrt(3) for both orientations
    # This matches the CUDA implementation in Utils.cuh
    size = mla_diameter / np.sqrt(3.0)

    effective_radius = (mla_diameter / 2.0) * (1.0 - margin_ratio)
    effective_radius_sq = effective_radius ** 2

    # Create coordinate grids
    y_coords = torch.arange(height, device=device, dtype=torch.float32).unsqueeze(1).expand(height, width)
    x_coords = torch.arange(width, device=device, dtype=torch.float32).unsqueeze(0).expand(height, width)

    x_local = x_coords - mla_center_x
    y_local = y_coords - mla_center_y

    if is_pointy_top:
        q_frac = (np.sqrt(3.0) / 3.0 * x_local - 1.0 / 3.0 * (-y_local)) / size
        r_frac = (2.0 / 3.0 * (-y_local)) / size
    else:
        q_frac = (2.0 / 3.0 * x_local) / size
        r_frac = (-1.0 / 3.0 * x_local + np.sqrt(3.0) / 3.0 * (-y_local)) / size

    s_frac = -q_frac - r_frac

    q_round = torch.round(q_frac).to(torch.int32)
    r_round = torch.round(r_frac).to(torch.int32)
    s_round = torch.round(s_frac).to(torch.int32)

    q_diff = torch.abs(q_round.float() - q_frac)
    r_diff = torch.abs(r_round.float() - r_frac)
    s_diff = torch.abs(s_round.float() - s_frac)

    q_needs_fix = (q_diff > r_diff) & (q_diff > s_diff)
    r_needs_fix = (~q_needs_fix) & (r_diff > s_diff)

    q_round = torch.where(q_needs_fix, -r_round - s_round, q_round)
    r_round = torch.where(r_needs_fix, -q_round - s_round, r_round)

    if is_pointy_top:
        center_x_local = size * np.sqrt(3.0) * (q_round.float() + r_round.float() / 2.0)
        center_y_local = size * 1.5 * r_round.float()
    else:
        center_x_local = size * 1.5 * q_round.float()
        center_y_local = size * np.sqrt(3.0) * (r_round.float() + q_round.float() / 2.0)

    nearest_center_x = center_x_local + mla_center_x
    nearest_center_y = -center_y_local + mla_center_y

    dist_sq = (x_coords - nearest_center_x) ** 2 + (y_coords - nearest_center_y) ** 2

    mask = dist_sq <= effective_radius_sq

    return mask


class MaskedPSNR:
    """Compute PSNR only on masked (valid) pixels."""

    def __init__(self, data_range: float = 1.0):
        self.data_range = data_range

    def __call__(self, pred: "torch.Tensor", target: "torch.Tensor", mask: "torch.Tensor") -> "torch.Tensor":
        """
        Args:
            pred: Predicted image [B, C, H, W]
            target: Ground truth image [B, C, H, W]
            mask: Boolean mask [H, W] or [B, 1, H, W], True for valid pixels

        Returns:
            PSNR value as a scalar tensor
        """
        import torch

        # Expand mask to match image dimensions if needed
        if mask.dim() == 2:
            mask = mask.unsqueeze(0).unsqueeze(0)  # [1, 1, H, W]

        # Expand mask to match channels
        mask = mask.expand_as(pred)

        # Compute MSE only on masked pixels
        diff_sq = (pred - target) ** 2
        mse = diff_sq[mask].mean()

        # Compute PSNR
        psnr = 10 * torch.log10((self.data_range ** 2) / mse)

        return psnr


def masked_ssim(
    pred: "torch.Tensor",
    target: "torch.Tensor",
    mask: "torch.Tensor",
    window_size: int = 11,
    data_range: float = 1.0,
) -> "torch.Tensor":
    """
    Compute SSIM only on masked regions.

    This implementation uses a weighted approach where pixels outside the mask
    contribute zero weight to the SSIM computation.

    Args:
        pred: Predicted image [B, C, H, W]
        target: Ground truth image [B, C, H, W]
        mask: Boolean mask [H, W], True for valid pixels
        window_size: Size of the Gaussian window
        data_range: Dynamic range of the images

    Returns:
        SSIM value as a scalar tensor
    """
    import torch
    import torch.nn.functional as F

    # Create Gaussian window
    def gaussian_window(size, sigma=1.5):
        coords = torch.arange(size, dtype=torch.float32) - size // 2
        g = torch.exp(-(coords ** 2) / (2 * sigma ** 2))
        g = g / g.sum()
        return g.unsqueeze(0) * g.unsqueeze(1)

    window = gaussian_window(window_size).to(pred.device)
    window = window.unsqueeze(0).unsqueeze(0)  # [1, 1, H, W]

    C, H, W = pred.shape[1:]
    window = window.expand(C, 1, window_size, window_size)

    # Prepare mask as float weight
    if mask.dim() == 2:
        weight = mask.float().unsqueeze(0).unsqueeze(0)  # [1, 1, H, W]
    else:
        weight = mask.float()

    # Apply mask to images (zero out invalid pixels)
    pred_masked = pred * weight
    target_masked = target * weight

    # Compute weighted local statistics
    pad = window_size // 2

    # mu = E[X] computed with Gaussian weighting
    mu_pred = F.conv2d(pred_masked, window, padding=pad, groups=C)
    mu_target = F.conv2d(target_masked, window, padding=pad, groups=C)

    # Normalization by local mask weight
    weight_sum = F.conv2d(weight.expand(-1, C, -1, -1), window, padding=pad, groups=C)
    weight_sum = torch.clamp(weight_sum, min=1e-8)

    mu_pred = mu_pred / weight_sum
    mu_target = mu_target / weight_sum

    # sigma^2 = E[X^2] - E[X]^2
    pred_sq_masked = (pred ** 2) * weight
    target_sq_masked = (target ** 2) * weight
    pred_target_masked = pred * target * weight

    sigma_pred_sq = F.conv2d(pred_sq_masked, window, padding=pad, groups=C) / weight_sum - mu_pred ** 2
    sigma_target_sq = F.conv2d(target_sq_masked, window, padding=pad, groups=C) / weight_sum - mu_target ** 2
    sigma_pred_target = F.conv2d(pred_target_masked, window, padding=pad, groups=C) / weight_sum - mu_pred * mu_target

    # Clamp variances to be non-negative
    sigma_pred_sq = torch.clamp(sigma_pred_sq, min=0)
    sigma_target_sq = torch.clamp(sigma_target_sq, min=0)

    # SSIM constants
    C1 = (0.01 * data_range) ** 2
    C2 = (0.03 * data_range) ** 2

    # SSIM formula
    ssim_map = ((2 * mu_pred * mu_target + C1) * (2 * sigma_pred_target + C2)) / \
               ((mu_pred ** 2 + mu_target ** 2 + C1) * (sigma_pred_sq + sigma_target_sq + C2))

    # Average SSIM over masked pixels only
    # Use original mask (not convolved) - expand to match ssim_map
    if mask.dim() == 2:
        orig_mask = mask.unsqueeze(0).unsqueeze(0).expand_as(ssim_map)
    else:
        orig_mask = mask.expand_as(ssim_map)

    return ssim_map[orig_mask].mean()


def masked_lpips(
    lpips_fn,
    pred: "torch.Tensor",
    target: "torch.Tensor",
    mask: "torch.Tensor",
) -> "torch.Tensor":
    """
    Compute LPIPS on masked images.

    For LPIPS, we fill the masked-out regions with a neutral value (0.5 for normalized images)
    to avoid biasing the perceptual loss computation.

    Args:
        lpips_fn: Initialized LPIPS function/module
        pred: Predicted image [B, C, H, W] in range [0, 1]
        target: Ground truth image [B, C, H, W] in range [0, 1]
        mask: Boolean mask [H, W], True for valid pixels

    Returns:
        LPIPS value as a scalar tensor
    """
    import torch

    # Expand mask
    if mask.dim() == 2:
        mask = mask.unsqueeze(0).unsqueeze(0)  # [1, 1, H, W]
    mask = mask.expand_as(pred)

    # Fill masked-out regions with neutral gray (0.5)
    neutral = 0.5
    pred_filled = torch.where(mask, pred, torch.full_like(pred, neutral))
    target_filled = torch.where(mask, target, torch.full_like(target, neutral))

    return lpips_fn(pred_filled, target_filled)


def compute_plenoptic_metrics(
    pred: "torch.Tensor",
    target: "torch.Tensor",
    psnr_fn,
    ssim_fn,
    lpips_fn,
    cam_params: dict,
    width: int,
    height: int,
    margin_ratio: float = 0.0,
    device: str = "cuda",
) -> dict:
    """
    Compute PSNR, SSIM, and LPIPS metrics for plenoptic images with masking.

    This is a convenience function that generates the mask and computes all metrics.

    Args:
        pred: Predicted image [B, C, H, W] in range [0, 1]
        target: Ground truth image [B, C, H, W] in range [0, 1]
        psnr_fn: Standard PSNR function (for unmasked comparison)
        ssim_fn: Standard SSIM function (for unmasked comparison)
        lpips_fn: LPIPS function/module
        cam_params: Dictionary with plenoptic camera parameters
        width: Image width
        height: Image height
        margin_ratio: Shrink valid radius by this ratio
        device: PyTorch device

    Returns:
        Dictionary with 'psnr', 'ssim', 'lpips' (masked versions) and
        'psnr_full', 'ssim_full', 'lpips_full' (unmasked versions)
    """
    # Generate mask
    mask = generate_microlens_mask_torch(
        width=width,
        height=height,
        mla_center_x=cam_params["mla_center_x"],
        mla_center_y=cam_params["mla_center_y"],
        mla_diameter=cam_params["mla_diameter"],
        mla_grid_orientation=cam_params.get("MLA_grid_orientation", "horizontal"),
        margin_ratio=margin_ratio,
        device=device,
    )

    # Compute masked metrics
    masked_psnr_fn = MaskedPSNR(data_range=1.0)

    metrics = {
        # Masked metrics (only count valid pixels)
        "psnr": masked_psnr_fn(pred, target, mask),
        "ssim": masked_ssim(pred, target, mask),
        "lpips": masked_lpips(lpips_fn, pred, target, mask),
        # Full image metrics for comparison
        "psnr_full": psnr_fn(pred, target),
        "ssim_full": ssim_fn(pred, target),
        "lpips_full": lpips_fn(pred, target),
    }

    return metrics


def save_mask_visualization(
    mask: np.ndarray,
    output_path: str,
    image: np.ndarray = None,
):
    """
    Save a visualization of the microlens mask for debugging.

    Args:
        mask: Boolean numpy array of shape (H, W)
        output_path: Path to save the visualization
        image: Optional image to overlay the mask on (H, W, 3)
    """
    import imageio.v2 as imageio

    if image is not None:
        # Overlay mask on image (dim invalid regions)
        masked_image = image.copy().astype(np.float32)
        masked_image[~mask] = masked_image[~mask] * 0.3
        imageio.imwrite(output_path, masked_image.astype(np.uint8))
    else:
        # Save mask as grayscale image
        mask_img = (mask.astype(np.uint8) * 255)
        imageio.imwrite(output_path, mask_img)
