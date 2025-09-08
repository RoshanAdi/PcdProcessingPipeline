#!/usr/bin/env python3
import open3d as o3d
import numpy as np

techs = ["stereo"]
objects = ["flower"]
num_values = 5

def crop_point_cloud(pcd, min_bound, max_bound):
    bbox = o3d.geometry.AxisAlignedBoundingBox(min_bound=min_bound, max_bound=max_bound)
    return pcd.crop(bbox)

def align_to_geometric_center(pcd):
    points = np.asarray(pcd.points)
    centroid = np.mean(points, axis=0)
    pcd.translate(-centroid)
    return pcd

def create_and_visualize_colored_bounding_box(pcd, min_bound, max_bound, color=(0, 1, 0)):
    bbox = o3d.geometry.AxisAlignedBoundingBox(min_bound=min_bound, max_bound=max_bound)
    bbox_lines = o3d.geometry.LineSet.create_from_axis_aligned_bounding_box(bbox)
    bbox_lines.colors = o3d.utility.Vector3dVector([color] * len(bbox_lines.lines))
    vis = o3d.visualization.Visualizer()
    vis.create_window(window_name="Bounding Box")
    vis.add_geometry(pcd)
    vis.add_geometry(bbox_lines)
    vis.run()
    vis.destroy_window()

def perform_dbscan_clustering(pcd, eps=10, min_points=100):

    labels = np.array(pcd.cluster_dbscan(eps=eps, min_points=min_points, print_progress=False))

    if labels.max() < 0:
        print("  No clusters found, skipping...")
        return None, None, len(pcd.points), 0, len(pcd.points)

    # Find the largest cluster
    main_label = np.bincount(labels[labels >= 0]).argmax()
    inlier_indices = np.where(labels == main_label)[0]
    outlier_indices = np.where(labels != main_label)[0]

    # Separate point clouds
    inlier_cloud = pcd.select_by_index(inlier_indices)
    outlier_cloud = pcd.select_by_index(outlier_indices)

    # Color the clusters
    inlier_cloud.paint_uniform_color([0, 0, 1])  # Blue for inliers
    outlier_cloud.paint_uniform_color([1, 0, 0])  # Red for outliers

    total_points = len(pcd.points)
    inlier_points = len(inlier_cloud.points)
    outlier_points = len(outlier_cloud.points)

    print(f"  Total points: {total_points}")
    print(f"  Inlier (main body) points: {inlier_points}")
    print(f"  Outlier (noise) points: {outlier_points}")

    return inlier_cloud, outlier_cloud, total_points, inlier_points, outlier_points

if __name__ == "__main__":
    for tech in techs:
        for obj in objects:
            for i in range(1, num_values + 1):
                print(f"\nRunning for tech: {tech}, object: {obj}, i: {i}")
                testPCDFile = f"objects/{tech}_{obj}/{obj}{i}.ply"

                pcd = o3d.io.read_point_cloud(testPCDFile)

                if tech == "stereo":
                    scale_factor = 1000000
                elif tech == "laser":
                    scale_factor = 1 / 14.8
                pcd = pcd.scale(scale_factor, center=pcd.get_center())


                pcd = align_to_geometric_center(pcd)
                min_bound = (-50, -50, -50)
                max_bound = (70, 60, 60)

                if obj == "sphare":
                    min_bound = (-50, -50, -50)
                    max_bound = (70, 30, 60)
                elif obj == "plate":
                    min_bound = (-50,-50,-50)
                    max_bound =(70,43,60)
                elif obj == "flower":
                    min_bound = (-50,-50,-50)
                    max_bound =(70,31,60)
                create_and_visualize_colored_bounding_box(pcd, min_bound,max_bound, color=(0, 1, 0))
                pcd = crop_point_cloud(pcd, min_bound, max_bound)
                pcd = pcd.voxel_down_sample(voxel_size=1)

                inlier_cloud, outlier_cloud, total_points, inlier_points, outlier_points = perform_dbscan_clustering(pcd, eps=7, min_points=100)

                if inlier_cloud is None or outlier_cloud is None:
                    continue
               
                o3d.visualization.draw_geometries([inlier_cloud, outlier_cloud])
