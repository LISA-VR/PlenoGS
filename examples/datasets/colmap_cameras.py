"""
Utility to load camera poses from COLMAP images.txt or images.bin files.
"""

import os
import struct
import numpy as np
from typing import List, Tuple, Dict, Optional
from dataclasses import dataclass


@dataclass
class ColmapCamera:
    """Represents a camera pose from COLMAP."""
    image_id: int
    name: str
    qw: float
    qx: float
    qy: float
    qz: float
    tx: float
    ty: float
    tz: float
    camera_id: int

    @property
    def quaternion(self) -> np.ndarray:
        """Returns quaternion as [w, x, y, z] array."""
        return np.array([self.qw, self.qx, self.qy, self.qz], dtype=np.float32)

    @property
    def translation(self) -> np.ndarray:
        """Returns translation as [x, y, z] array."""
        return np.array([self.tx, self.ty, self.tz], dtype=np.float32)

    @property
    def rotation_matrix(self) -> np.ndarray:
        """Convert quaternion to rotation matrix."""
        q = self.quaternion
        w, x, y, z = q[0], q[1], q[2], q[3]
        
        R = np.array([
            [1 - 2*y*y - 2*z*z, 2*x*y - 2*w*z, 2*x*z + 2*w*y],
            [2*x*y + 2*w*z, 1 - 2*x*x - 2*z*z, 2*y*z - 2*w*x],
            [2*x*z - 2*w*y, 2*y*z + 2*w*x, 1 - 2*x*x - 2*y*y]
        ], dtype=np.float32)
        
        return R

    @property
    def world_to_camera(self) -> np.ndarray:
        """Returns 4x4 world-to-camera matrix."""
        R = self.rotation_matrix
        t = self.translation.reshape(3, 1)
        w2c = np.eye(4, dtype=np.float32)
        w2c[:3, :3] = R
        w2c[:3, 3] = t.flatten()
        return w2c

    @property
    def camera_to_world(self) -> np.ndarray:
        """Returns 4x4 camera-to-world matrix."""
        return np.linalg.inv(self.world_to_camera)

    @property
    def camera_position(self) -> np.ndarray:
        """Returns camera position in world coordinates."""
        c2w = self.camera_to_world
        return c2w[:3, 3]


def parse_images_txt(filepath: str) -> List[ColmapCamera]:
    """
    Parse a COLMAP images.txt file.
    
    Format (2 lines per image):
    IMAGE_ID, QW, QX, QY, QZ, TX, TY, TZ, CAMERA_ID, NAME
    POINTS2D[] as (X, Y, POINT3D_ID)
    
    Args:
        filepath: Path to the images.txt file
        
    Returns:
        List of ColmapCamera objects
    """
    cameras = []
    
    with open(filepath, 'r') as f:
        lines = f.readlines()
    
    i = 0
    while i < len(lines):
        line = lines[i].strip()
        
        # Skip comments and empty lines
        if line.startswith('#') or len(line) == 0:
            i += 1
            continue
        
        # Parse image line
        parts = line.split()
        if len(parts) < 10:
            i += 1
            continue
        
        try:
            image_id = int(parts[0])
            qw = float(parts[1])
            qx = float(parts[2])
            qy = float(parts[3])
            qz = float(parts[4])
            tx = float(parts[5])
            ty = float(parts[6])
            tz = float(parts[7])
            camera_id = int(parts[8])
            name = parts[9]
            
            # apply scale factor to translation (if needed, e.g., from mm to m)
            tx /= 1000.0
            ty /= 1000.0
            tz /= 1000.0
            
            camera = ColmapCamera(
                image_id=image_id,
                name=name,
                qw=qw, qx=qx, qy=qy, qz=qz,
                tx=tx, ty=ty, tz=tz,
                camera_id=camera_id
            )
            cameras.append(camera)
            
            # Skip the next line (POINTS2D data)
            i += 2
        except (ValueError, IndexError) as e:
            print(f"Warning: Failed to parse line {i}: {e}")
            i += 1
    
    return cameras


def parse_images_bin(filepath: str) -> List[ColmapCamera]:
    """
    Parse a COLMAP images.bin file.
    
    Binary format per image:
    - image_id: uint32
    - qw, qx, qy, qz: double[4]
    - tx, ty, tz: double[3]
    - camera_id: uint32
    - name: null-terminated string
    - num_points2D: uint64
    - points2D: (x, y, point3D_id) * num_points2D
    
    Args:
        filepath: Path to the images.bin file
        
    Returns:
        List of ColmapCamera objects
    """
    cameras = []
    
    with open(filepath, 'rb') as f:
        # Read number of images
        num_images = struct.unpack('<Q', f.read(8))[0]
        
        for _ in range(num_images):
            # Read image_id
            image_id = struct.unpack('<I', f.read(4))[0]
            
            # Read quaternion (qw, qx, qy, qz)
            qw, qx, qy, qz = struct.unpack('<dddd', f.read(32))
            
            # Read translation (tx, ty, tz)
            tx, ty, tz = struct.unpack('<ddd', f.read(24))
            
            # Read camera_id
            camera_id = struct.unpack('<I', f.read(4))[0]
            
            # Read name (null-terminated string)
            name_chars = []
            while True:
                char = f.read(1)
                if char == b'\x00':
                    break
                name_chars.append(char.decode('utf-8'))
            name = ''.join(name_chars)
            
            # Read num_points2D and skip points2D data
            num_points2D = struct.unpack('<Q', f.read(8))[0]
            # Each point2D is (x: double, y: double, point3D_id: uint64) = 24 bytes
            f.seek(num_points2D * 24, 1)
            
            camera = ColmapCamera(
                image_id=image_id,
                name=name,
                qw=qw, qx=qx, qy=qy, qz=qz,
                tx=tx, ty=ty, tz=tz,
                camera_id=camera_id
            )
            cameras.append(camera)
    
    return cameras


def load_colmap_cameras(filepath: str) -> List[ColmapCamera]:
    """
    Load cameras from either images.txt or images.bin file.
    
    Args:
        filepath: Path to images.txt or images.bin
        
    Returns:
        List of ColmapCamera objects sorted by image name
    """
    if not os.path.exists(filepath):
        raise FileNotFoundError(f"File not found: {filepath}")
    
    if filepath.endswith('.txt'):
        cameras = parse_images_txt(filepath)
    elif filepath.endswith('.bin'):
        cameras = parse_images_bin(filepath)
    else:
        # Try to detect format
        with open(filepath, 'rb') as f:
            first_bytes = f.read(1)
            f.seek(0)
        
        # Binary files typically start with a number (num_images)
        # Text files start with '#' or a digit character
        try:
            with open(filepath, 'r') as f:
                first_line = f.readline()
            if first_line.startswith('#') or first_line[0].isdigit():
                cameras = parse_images_txt(filepath)
            else:
                cameras = parse_images_bin(filepath)
        except UnicodeDecodeError:
            cameras = parse_images_bin(filepath)
    
    # Sort by image name
    cameras.sort(key=lambda c: c.name)
    
    return cameras


def cameras_to_poses(cameras: List[ColmapCamera]) -> Tuple[np.ndarray, List[str]]:
    """
    Convert list of ColmapCamera to array of camera-to-world matrices.
    
    Args:
        cameras: List of ColmapCamera objects
        
    Returns:
        Tuple of (poses array [N, 4, 4], list of image names)
    """
    poses = np.stack([cam.camera_to_world for cam in cameras], axis=0)
    names = [cam.name for cam in cameras]
    return poses, names


if __name__ == "__main__":
    # Test with the provided images.txt
    import sys
    
    if len(sys.argv) > 1:
        filepath = sys.argv[1]
    else:
        filepath = "./data/pleno/rabbit/sparse/images.txt"
    
    if os.path.exists(filepath):
        cameras = load_colmap_cameras(filepath)
        print(f"Loaded {len(cameras)} cameras from {filepath}")
        
        for i, cam in enumerate(cameras[:3]):
            print(f"\nCamera {i}: {cam.name}")
            print(f"  Position: {cam.camera_position}")
            print(f"  Quaternion (wxyz): {cam.quaternion}")
    else:
        print(f"File not found: {filepath}")
