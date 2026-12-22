"""
3D Camera Position Visualizer for COLMAP images.txt + points3D.txt
Provides an interactive 3D view of camera positions, orientations, and 3D points.
"""

import numpy as np
from pathlib import Path


def parse_images_txt(filepath):
    """
    Parse COLMAP images.txt file to extract camera poses.
    
    Returns:
        list of dicts with keys: id, name, quat (qw,qx,qy,qz), trans (tx,ty,tz)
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
        
        parts = line.split()
        
        # Image line has at least 10 elements: ID, QW, QX, QY, QZ, TX, TY, TZ, CAMERA_ID, NAME
        if len(parts) >= 10:
            try:
                image_id = int(parts[0])
                qw, qx, qy, qz = float(parts[1]), float(parts[2]), float(parts[3]), float(parts[4])
                tx, ty, tz = float(parts[5]), float(parts[6]), float(parts[7])
                camera_id = int(parts[8])
                name = parts[9]
                
                cameras.append({
                    'id': image_id,
                    'name': name,
                    'quat': np.array([qw, qx, qy, qz]),
                    'trans': np.array([tx, ty, tz]),
                    'camera_id': camera_id
                })
                
                # Skip the next line (2D points)
                i += 2
                continue
            except (ValueError, IndexError):
                pass
        
        i += 1
    
    return cameras


def parse_points3d_txt(filepath):
    """
    Parse COLMAP points3D.txt file.
    
    Returns:
        dict mapping point3d_id -> {xyz, rgb, error, track}
        track is a list of (image_id, point2d_idx) tuples
    """
    points = {}
    
    with open(filepath, 'r') as f:
        for line in f:
            line = line.strip()
            if line.startswith('#') or len(line) == 0:
                continue
            
            parts = line.split()
            if len(parts) < 8:
                continue
            
            try:
                point3d_id = int(parts[0])
                x, y, z = float(parts[1]), float(parts[2]), float(parts[3])
                r, g, b = int(parts[4]), int(parts[5]), int(parts[6])
                error = float(parts[7])
                
                # Parse track: pairs of (IMAGE_ID, POINT2D_IDX)
                track = []
                for j in range(8, len(parts) - 1, 2):
                    track.append((int(parts[j]), int(parts[j+1])))
                
                points[point3d_id] = {
                    'xyz': np.array([x, y, z]),
                    'rgb': np.array([r, g, b]),
                    'error': error,
                    'track': track
                }
            except (ValueError, IndexError):
                continue
    
    return points


def compute_depths(cameras, points):
    """
    Compute depth of each 3D point as seen from each camera.
    Depth = distance along the camera's viewing (Z) axis.
    
    Returns:
        dict mapping camera_id -> {'min', 'max', 'mean', 'median', 'count', 'depths'}
    """
    # Build camera transforms
    cam_data = {}
    for cam in cameras:
        R = quat_to_rotation_matrix(cam['quat'])
        t = cam['trans']
        cam_data[cam['id']] = {'R': R, 't': t, 'name': cam['name']}
    
    # Collect depths per camera using the track information
    depths_per_cam = {cam['id']: [] for cam in cameras}
    
    for pt in points.values():
        pw = pt['xyz']
        for (img_id, _) in pt['track']:
            if img_id in cam_data:
                # Transform point to camera space: p_cam = R * p_world + t
                p_cam = cam_data[img_id]['R'] @ pw + cam_data[img_id]['t']
                depth = p_cam[2]  # Z coordinate in camera space
                depths_per_cam[img_id].append(depth)
    
    results = {}
    for cam_id, depths in depths_per_cam.items():
        if len(depths) > 0:
            d = np.array(depths)
            results[cam_id] = {
                'min': float(np.min(d)),
                'max': float(np.max(d)),
                'mean': float(np.mean(d)),
                'median': float(np.median(d)),
                'count': len(d),
            }
        else:
            results[cam_id] = {
                'min': 0, 'max': 0, 'mean': 0, 'median': 0, 'count': 0
            }
    
    return results


def quat_to_rotation_matrix(quat):
    """Convert quaternion (qw, qx, qy, qz) to 3x3 rotation matrix."""
    qw, qx, qy, qz = quat
    
    # Normalize quaternion
    norm = np.sqrt(qw*qw + qx*qx + qy*qy + qz*qz)
    qw, qx, qy, qz = qw/norm, qx/norm, qy/norm, qz/norm
    
    R = np.array([
        [1 - 2*(qy*qy + qz*qz), 2*(qx*qy - qz*qw), 2*(qx*qz + qy*qw)],
        [2*(qx*qy + qz*qw), 1 - 2*(qx*qx + qz*qz), 2*(qy*qz - qx*qw)],
        [2*(qx*qz - qy*qw), 2*(qy*qz + qx*qw), 1 - 2*(qx*qx + qy*qy)]
    ])
    
    return R


def get_camera_position(quat, trans):
    """
    Get camera position in world coordinates.
    COLMAP stores world-to-camera transform, so we need to invert it.
    Camera position C = -R^T * t
    """
    R = quat_to_rotation_matrix(quat)
    C = -R.T @ trans
    return C


def get_camera_direction(quat):
    """Get camera viewing direction (negative Z axis in camera space transformed to world)."""
    R = quat_to_rotation_matrix(quat)
    # Camera looks along -Z in camera coordinates
    direction = R.T @ np.array([0, 0, 1])
    return direction


def visualize_with_plotly(cameras, arrow_scale=20.0, points=None, depth_info=None):
    """
    Interactive 3D visualization using Plotly (opens in browser).
    """
    import plotly.graph_objects as go
    
    positions = []
    directions = []
    ids = []
    names = []
    
    for cam in cameras:
        pos = get_camera_position(cam['quat'], cam['trans'])
        direction = get_camera_direction(cam['quat'])
        positions.append(pos)
        directions.append(direction)
        ids.append(cam['id'])
        names.append(cam['name'])
    
    positions = np.array(positions)
    directions = np.array(directions)
    
    # Create figure
    fig = go.Figure()
    
    # Add 3D points if available
    if points:
        pts_xyz = np.array([p['xyz'] for p in points.values()])
        pts_rgb = np.array([p['rgb'] for p in points.values()])
        pts_ids = list(points.keys())
        
        # Convert RGB to plotly color strings
        colors = [f'rgb({r},{g},{b})' for r, g, b in pts_rgb]
        
        fig.add_trace(go.Scatter3d(
            x=pts_xyz[:, 0],
            y=pts_xyz[:, 1],
            z=pts_xyz[:, 2],
            mode='markers',
            marker=dict(size=3.5, color=colors, opacity=0.6),
            name='3D Points',
            hovertemplate='Point %{customdata}<br>'
                          'X: %{x:.2f}<br>Y: %{y:.2f}<br>Z: %{z:.2f}<extra></extra>',
            customdata=pts_ids
        ))
    
    # Build hover text for cameras including depth info
    hover_texts = []
    for i, cam_id in enumerate(ids):
        txt = (f'<b>Camera {cam_id}</b><br>'
               f'Name: {names[i]}<br>'
               f'X: {positions[i,0]:.2f}<br>'
               f'Y: {positions[i,1]:.2f}<br>'
               f'Z: {positions[i,2]:.2f}')
        if depth_info and cam_id in depth_info:
            di = depth_info[cam_id]
            txt += (f'<br>---Depth---<br>'
                    f'Min: {di["min"]:.2f}<br>'
                    f'Max: {di["max"]:.2f}<br>'
                    f'Mean: {di["mean"]:.2f}<br>'
                    f'Median: {di["median"]:.2f}<br>'
                    f'Points: {di["count"]}')
        hover_texts.append(txt)
    
    # Add camera positions as scatter points
    fig.add_trace(go.Scatter3d(
        x=positions[:, 0],
        y=positions[:, 1],
        z=positions[:, 2],
        mode='markers',
        marker=dict(size=8, color='blue'),
        text=[f"Cam {i}" for i in ids],
        textposition='top center',
        name='Cameras',
        hovertemplate='%{customdata}<extra></extra>',
        customdata=hover_texts
    ))
    
    # Add direction arrows using cones
    fig.add_trace(go.Cone(
        x=positions[:, 0],
        y=positions[:, 1],
        z=positions[:, 2],
        u=directions[:, 0] * arrow_scale,
        v=directions[:, 1] * arrow_scale,
        w=directions[:, 2] * arrow_scale,
        sizemode='absolute',
        sizeref=arrow_scale / 2,
        anchor='tail',
        colorscale=[[0, 'red'], [1, 'red']],
        showscale=False,
        name='View Direction'
    ))
    
    # Add lines connecting cameras in order
    fig.add_trace(go.Scatter3d(
        x=positions[:, 0],
        y=positions[:, 1],
        z=positions[:, 2],
        mode='lines',
        line=dict(color='gray', width=2, dash='dash'),
        name='Camera Path'
    ))
    
    fig.update_layout(
        title='COLMAP Camera Positions & 3D Points',
        scene=dict(
            xaxis_title='X',
            yaxis_title='Y',
            zaxis_title='Z',
            aspectmode='data'
        ),
        showlegend=True,
        width=1200,
        height=800
    )
    
    fig.show()


def visualize_with_open3d(cameras, arrow_scale=20.0, points=None, depth_info=None):
    """
    Interactive 3D visualization using Open3D.
    """
    import open3d as o3d
    
    geometries = []
    
    # Add 3D points as point cloud
    if points:
        pts_xyz = np.array([p['xyz'] for p in points.values()])
        pts_rgb = np.array([p['rgb'] for p in points.values()]) / 255.0
        
        pcd = o3d.geometry.PointCloud()
        pcd.points = o3d.utility.Vector3dVector(pts_xyz)
        pcd.colors = o3d.utility.Vector3dVector(pts_rgb)
        geometries.append(pcd)
    
    for cam in cameras:
        pos = get_camera_position(cam['quat'], cam['trans'])
        R = quat_to_rotation_matrix(cam['quat']).T  # World rotation
        
        # Create camera frustum
        frustum = create_camera_frustum(pos, R, scale=arrow_scale)
        geometries.extend(frustum)
    
    # Create coordinate frame at origin
    coord_frame = o3d.geometry.TriangleMesh.create_coordinate_frame(size=arrow_scale * 2)
    geometries.append(coord_frame)
    
    # Create line connecting all cameras
    positions = [get_camera_position(cam['quat'], cam['trans']) for cam in cameras]
    if len(positions) > 1:
        lines = [[i, i+1] for i in range(len(positions)-1)]
        line_set = o3d.geometry.LineSet()
        line_set.points = o3d.utility.Vector3dVector(positions)
        line_set.lines = o3d.utility.Vector2iVector(lines)
        line_set.colors = o3d.utility.Vector3dVector([[0.5, 0.5, 0.5] for _ in lines])
        geometries.append(line_set)
    
    print("\n=== Open3D Viewer Controls ===")
    print("Left mouse: Rotate")
    print("Middle mouse/Scroll: Zoom")
    print("Right mouse: Pan")
    print("Q: Quit")
    print("==============================\n")
    
    o3d.visualization.draw_geometries(geometries, 
                                       window_name="COLMAP Camera Positions",
                                       width=1200, height=800)


def create_camera_frustum(position, rotation, scale=1.0):
    """Create a simple camera frustum representation."""
    import open3d as o3d
    
    # Camera pyramid vertices in camera space
    w, h, d = 0.3 * scale, 0.2 * scale, 0.5 * scale
    
    vertices = np.array([
        [0, 0, 0],           # Apex (camera center)
        [-w, -h, d],         # Bottom-left
        [w, -h, d],          # Bottom-right
        [w, h, d],           # Top-right
        [-w, h, d],          # Top-left
    ])
    
    # Transform to world coordinates
    vertices = (rotation @ vertices.T).T + position
    
    # Create line set for frustum
    lines = [
        [0, 1], [0, 2], [0, 3], [0, 4],  # Edges from apex
        [1, 2], [2, 3], [3, 4], [4, 1]   # Base rectangle
    ]
    
    line_set = o3d.geometry.LineSet()
    line_set.points = o3d.utility.Vector3dVector(vertices)
    line_set.lines = o3d.utility.Vector2iVector(lines)
    line_set.colors = o3d.utility.Vector3dVector([[0, 0, 1] for _ in lines])  # Blue
    
    # Create a small sphere at camera position
    sphere = o3d.geometry.TriangleMesh.create_sphere(radius=scale * 0.1)
    sphere.translate(position)
    sphere.paint_uniform_color([1, 0, 0])  # Red
    
    return [line_set, sphere]


def visualize_with_matplotlib(cameras, arrow_scale=20.0, points=None, depth_info=None):
    """
    Simple 3D visualization using Matplotlib (works everywhere).
    """
    import matplotlib.pyplot as plt
    from mpl_toolkits.mplot3d import Axes3D
    
    fig = plt.figure(figsize=(12, 8))
    ax = fig.add_subplot(111, projection='3d')
    
    # Add 3D points
    if points:
        pts_xyz = np.array([p['xyz'] for p in points.values()])
        pts_rgb = np.array([p['rgb'] for p in points.values()]) / 255.0
        ax.scatter(pts_xyz[:, 0], pts_xyz[:, 1], pts_xyz[:, 2],
                   c=pts_rgb, s=0.5, alpha=0.3)
    
    positions = []
    directions = []
    
    for cam in cameras:
        pos = get_camera_position(cam['quat'], cam['trans'])
        direction = get_camera_direction(cam['quat'])
        positions.append(pos)
        directions.append(direction)
        
        # Plot camera position
        ax.scatter(pos[0], pos[1], pos[2], c='blue', s=100)
        
        # # Add camera ID label
        # ax.text(pos[0], pos[1], pos[2] + arrow_scale * 0.2, f'Cam {cam["id"]}', fontsize=8)
        
        # Draw viewing direction arrow
        ax.quiver(pos[0], pos[1], pos[2],
                  direction[0] * arrow_scale, 
                  direction[1] * arrow_scale, 
                  direction[2] * arrow_scale,
                  color='red', arrow_length_ratio=0.1)
    
    positions = np.array(positions)
    
    # Connect cameras with dotted line
    ax.plot(positions[:, 0], positions[:, 1], positions[:, 2], 
            'g--', alpha=0.5, label='Camera Path')
    
    ax.set_xlabel('X')
    ax.set_ylabel('Y')
    ax.set_zlabel('Z')
    ax.set_title('COLMAP Camera Positions')
    
    # Equal aspect ratio
    max_range = np.array([positions[:, 0].max() - positions[:, 0].min(),
                          positions[:, 1].max() - positions[:, 1].min(),
                          positions[:, 2].max() - positions[:, 2].min()]).max() / 2.0
    mid_x = (positions[:, 0].max() + positions[:, 0].min()) * 0.5
    mid_y = (positions[:, 1].max() + positions[:, 1].min()) * 0.5
    mid_z = (positions[:, 2].max() + positions[:, 2].min()) * 0.5
    ax.set_xlim(mid_x - max_range, mid_x + max_range)
    ax.set_ylim(mid_y - max_range, mid_y + max_range)
    ax.set_zlim(mid_z - max_range, mid_z + max_range)
    
    plt.tight_layout()
    plt.show()


def print_camera_info(cameras, depth_info=None):
    """Print camera information with depth statistics."""
    print(f"\n{'='*80}")
    print(f"Found {len(cameras)} cameras")
    print(f"{'='*80}")
    
    for cam in cameras:
        pos = get_camera_position(cam['quat'], cam['trans'])
        line = (f"Camera {cam['id']:2d} ({cam['name']:15s}): "
                f"Position ({pos[0]:8.2f}, {pos[1]:8.2f}, {pos[2]:8.2f})")
        
        if depth_info and cam['id'] in depth_info:
            di = depth_info[cam['id']]
            line += (f"  |  Depth: min={di['min']:8.2f}  max={di['max']:8.2f}  "
                     f"mean={di['mean']:8.2f}  median={di['median']:8.2f}  "
                     f"pts={di['count']}")
        print(line)
    print()


def main():
    import argparse
    
    parser = argparse.ArgumentParser(description='Visualize COLMAP camera positions')
    parser.add_argument('--input', '-i', type=str, default='images.txt',
                        help='Path to images.txt file (default: images.txt)')
    parser.add_argument('--viewer', '-v', type=str, default='plotly',
                        choices=['plotly', 'open3d', 'matplotlib'],
                        help='Visualization backend (default: plotly)')
    parser.add_argument('--scale', '-s', type=float, default=20.0,
                        help='Arrow/frustum scale factor (default: 20.0)')
    parser.add_argument('--points', '-p', type=str, default=None,
                        help='Path to points3D.txt file (default: auto-detect next to images.txt)')
    parser.add_argument('--no-points', action='store_true',
                        help='Do not load/display 3D points')
    
    args = parser.parse_args()
    
    # Find images.txt file
    input_path = Path(args.input)
    if not input_path.exists():
        # Try in current directory
        input_path = Path(__file__).parent / 'images.txt'
    
    if not input_path.exists():
        print(f"Error: Could not find images.txt at {args.input}")
        return
    
    print(f"Loading cameras from: {input_path}")
    
    # Parse cameras
    cameras = parse_images_txt(input_path)
    
    if not cameras:
        print("Error: No cameras found in file")
        return
    
    # Parse 3D points
    points = None
    depth_info = None
    if not args.no_points:
        if args.points:
            points_path = Path(args.points)
        else:
            points_path = input_path.parent / 'points3D.txt'
        
        if points_path.exists():
            print(f"Loading 3D points from: {points_path}")
            points = parse_points3d_txt(points_path)
            print(f"Loaded {len(points)} 3D points")
            
            # Compute depth statistics
            depth_info = compute_depths(cameras, points)
        else:
            print(f"points3D.txt not found at {points_path}, skipping point cloud")
    
    print_camera_info(cameras, depth_info)
    
    # Visualize
    if args.viewer == 'plotly':
        print("Opening Plotly viewer in browser...")
        visualize_with_plotly(cameras, args.scale, points, depth_info)
    elif args.viewer == 'open3d':
        print("Opening Open3D viewer...")
        visualize_with_open3d(cameras, args.scale, points, depth_info)
    else:
        print("Opening Matplotlib viewer...")
        visualize_with_matplotlib(cameras, args.scale, points, depth_info)


if __name__ == '__main__':
    main()
