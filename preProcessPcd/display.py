#!/usr/bin/env python3
import open3d as o3d
import numpy as np

pcd_files = [
    "objects/laser_plate/plate1.ply"
]
# "objects/laser_cube/cube1.ply"
def draw(source):
    bbox = o3d.geometry.AxisAlignedBoundingBox(min_bound=(-0.00006, -0.0001, -0.00008), max_bound=(0.00006, 0.00012, 0.00004))
    visualizer = o3d.visualization.Visualizer()
    visualizer.create_window(window_name="pp")
    visualizer.add_geometry(bbox)
    visualizer.add_geometry(source)
    visualizer.run()
    visualizer.destroy_window()

def align_to_geometric_center(pcd):
    """
    Aligns the point cloud's origin to its geometric center.
    """
    points = np.asarray(pcd.points)
    centroid = np.mean(points, axis=0)
    print("Centroid after alignment:", centroid)
    pcd.translate(-centroid)
    return pcd

def create_and_visualize_colored_bounding_box(pcd, min_bound, max_bound, color=(1, 0, 0)):
    """
    Creates and visualizes a colored bounding box along with the point cloud.
    """
    # Create the bounding box
    bbox = o3d.geometry.AxisAlignedBoundingBox(min_bound=min_bound, max_bound=max_bound)

    # Convert the bounding box to a LineSet for visualization
    bbox_lines = o3d.geometry.LineSet.create_from_axis_aligned_bounding_box(bbox)

    # Set the color of the bounding box lines
    bbox_lines.colors = o3d.utility.Vector3dVector([color] * len(bbox_lines.lines))

    # Visualize the bounding box and point cloud
    visualizer = o3d.visualization.Visualizer()
    visualizer.create_window(window_name="Colored Bounding Box Visualization")
    visualizer.add_geometry(bbox_lines)
    visualizer.add_geometry(pcd)
    visualizer.run()
    visualizer.destroy_window()

def crop_point_cloud(pcd, min_bound, max_bound):
    """
    Crops the point cloud using the specified bounding box.
    """
    bbox = o3d.geometry.AxisAlignedBoundingBox(min_bound=min_bound, max_bound=max_bound)
    cropped_pcd = pcd.crop(bbox)
    return cropped_pcd


for file in pcd_files:
    pcd = o3d.io.read_point_cloud(file)
    print("Original Point Cloud Shape:", np.asarray(pcd.points).shape)

    # Align to geometric center
    #pcd = align_to_geometric_center(pcd)

    scale_factor = 1 / 14.8
    pcd = pcd.scale(scale_factor, center=pcd.get_center())
    pcd = align_to_geometric_center(pcd)
    min_bound = (-50,-50,-50)
    max_bound =(70,46,60)
    create_and_visualize_colored_bounding_box(pcd, min_bound,max_bound, color=(0, 1, 0))
    pcd=crop_point_cloud(pcd, min_bound, max_bound)
    scale_factor = 14.8
    pcd = pcd.scale(scale_factor, center=pcd.get_center())
    #o3d.io.write_point_cloud("objects/laser_cube/cube11.ply", pcd)
    
    """
    pcd = o3d.io.read_point_cloud("objects/sterio_sphare/sphare1.ply")
    scale_factor = 1000000
    pcd = pcd.scale(scale_factor, center=pcd.get_center())
    print("Point cloud bounds:", pcd.get_min_bound(), pcd.get_max_bound())


    pcd2 = o3d.io.read_point_cloud("sphare.ply")
    print("Original Point Cloud Shape:", np.asarray(pcd2.points).shape)

    # Align to geometric center
    pcd2 = align_to_geometric_center(pcd2)

    o3d.visualization.draw_geometries([pcd, pcd2])
    """