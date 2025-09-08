#!/usr/bin/env python3

import open3d as o3d
import numpy as np
import copy
import sys
import os
sys.path.append(os.path.join(os.path.dirname(__file__), "initTransformation"))
import csv
import globalReg_cube_stereo
import globalReg_cube_laser
import globalReg_plate_stereo
import globalReg_plate_laser
import globalReg_flower_stereo
import globalReg_flower_laser
import globalReg_sphare_stereo
import globalReg_sphare_laser



def draw_registration_result(source, target, transformation):
    
    source_temp = copy.deepcopy(source)
    target_temp = copy.deepcopy(target)
    source_temp.colors = o3d.utility.Vector3dVector([])  
    target_temp.colors = o3d.utility.Vector3dVector([])  
    source_temp.paint_uniform_color([0, 0, 1]) 
    target_temp.paint_uniform_color([1, 0, 0]) 
    print("transformation after ICP = ",transformation)
    source_temp.transform(transformation)
    visualizer = o3d.visualization.Visualizer()
    visualizer.create_window( window_name="ICP Registration")
    visualizer.add_geometry(source_temp)
    visualizer.add_geometry(target_temp)
    visualizer.run()
    visualizer.destroy_window()

    
def perform_registration(pcd_1, pcd_2,threshold,globalRegClass):
    np.random.seed(42)
    trans_init_for_global = np.asarray([[1, 0, 0, 0],
                         [0, 1, 0, 0],
                         [0, 0, 1, 0],
                         [0, 0, 0, 1]])

    trans_init = globalRegClass.getInitialGuess(pcd_1,pcd_2, trans_init_for_global)

    print("global alignment evaluation")
    evaluation = o3d.pipelines.registration.evaluate_registration(
        pcd_1, pcd_2, threshold, trans_init)
    print(evaluation)

    print("Apply point-to-point ICP")
    current_transformation = trans_init
    for i in range(100):  
        reg_p2p = o3d.pipelines.registration.registration_icp(
            pcd_1, pcd_2, threshold, current_transformation,
            o3d.pipelines.registration.TransformationEstimationPointToPoint(),
            o3d.pipelines.registration.ICPConvergenceCriteria(
                max_iteration=3000  
            )
        )
        current_transformation = reg_p2p.transformation
        print(f"Step {i+1}, Fitness: {reg_p2p.fitness}")
        if reg_p2p.fitness > 0.9: 
            break

    print("ICP alignment evaluation")
    evaluation = o3d.pipelines.registration.evaluate_registration(
        pcd_1, pcd_2, threshold, reg_p2p.transformation)
    print(evaluation)
    draw_registration_result(pcd_1, pcd_2, reg_p2p.transformation)

    return evaluation

def scale_point_cloud(pcd, scale_factor):
    pcd.scale(scale_factor, center=pcd.get_center())
    return pcd

def align_to_geometric_center(pcd):
    points = np.asarray(pcd.points)
    centroid = np.mean(points, axis=0)
    print("Centroid after alignment:", centroid)
    pcd.translate(-centroid)
    return pcd

def create_and_visualize_colored_bounding_box(pcd, min_bound, max_bound, color=(1, 0, 0)):
    bbox = o3d.geometry.AxisAlignedBoundingBox(min_bound=min_bound, max_bound=max_bound)
    bbox_lines = o3d.geometry.LineSet.create_from_axis_aligned_bounding_box(bbox)
    bbox_lines.colors = o3d.utility.Vector3dVector([color] * len(bbox_lines.lines))
    visualizer = o3d.visualization.Visualizer()
    visualizer.create_window(window_name="Colored Bounding Box Visualization")
    visualizer.add_geometry(bbox_lines)
    visualizer.add_geometry(pcd)
    visualizer.run()
    visualizer.destroy_window()

def crop_point_cloud(pcd, min_bound, max_bound):
    bbox = o3d.geometry.AxisAlignedBoundingBox(min_bound=min_bound, max_bound=max_bound)
    cropped_pcd = pcd.crop(bbox)
    return cropped_pcd


def perform_dbscan_clustering(pcd, eps=10, min_points=100):

    labels = np.array(pcd.cluster_dbscan(eps=eps, min_points=min_points, print_progress=False))

    if labels.max() < 0:
        print("  No clusters found, skipping...")
        return None, None, len(pcd.points), 0, len(pcd.points)

    # Find the largest cluster
    main_label = np.bincount(labels[labels >= 0]).argmax()
    inlier_indices = np.where(labels == main_label)[0]
    outlier_indices = np.where(labels != main_label)[0]


    inlier_cloud = pcd.select_by_index(inlier_indices)
    outlier_cloud = pcd.select_by_index(outlier_indices)


    inlier_cloud.paint_uniform_color([0, 0, 1])  # Blue for inliers
    outlier_cloud.paint_uniform_color([1, 0, 0])  # Red for outliers

    total_points = len(pcd.points)
    inlier_points = len(inlier_cloud.points)
    outlier_points = len(outlier_cloud.points)

    print(f"  Total points: {total_points}")
    print(f"  Inlier (main body) points: {inlier_points}")
    print(f"  Outlier (noise) points: {outlier_points}")

    return inlier_cloud, outlier_points, total_points,inlier_points



if __name__ == "__main__":
    csv_file = "registration_results.csv"
    file_exists = os.path.exists(csv_file)
    with open(csv_file, mode="a", newline="") as file:
        writer = csv.writer(file)
        if not file_exists:
            writer.writerow(["tech", "object", "fitness", "inlier_rmse", "correspondence_set_size", "total_points", "inlier_points", "outlier_points"])

    
    techs = ["stereo"] 
    objects = ["plate"] 
    num_values = 5 

    for tech in techs:
        for obj in objects:
            for i in range(1, num_values + 1): 
                print(f"Running for tech: {tech}, object: {obj}, i: {i}")

                testPCDFile = f"objects/{tech}_{obj}/{obj}{i}.ply"
                basePCDFile = f"downsampledBase/{obj}.ply"
                globalRegClass = f"globalReg_{obj}_{tech}"

                scale_factor = 0
                globalRegClass = eval(globalRegClass)
                pcd1 = o3d.io.read_point_cloud(testPCDFile)
                pcd2 = o3d.io.read_point_cloud(basePCDFile)
                if tech == "stereo":
                    scale_factor = 1000000
                elif tech == "laser":
                    scale_factor = 1 / 14.8
                pcd1 = pcd1.scale(scale_factor, center=pcd1.get_center())
                pcd1 = align_to_geometric_center(pcd1)
                pcd2 = align_to_geometric_center(pcd2)
                print("Point cloud bounds:", pcd2.get_min_bound(), pcd2.get_max_bound())
                min_bound = (-50,-50,-50)
                max_bound =(70,60,60)
                if obj == "sphare":
                    min_bound = (-50,-50,-50)
                    max_bound =(70,34,60)
                elif obj == "plate":
                    min_bound = (-50,-50,-50)
                    max_bound =(70,50,60)
                create_and_visualize_colored_bounding_box(pcd2, min_bound,max_bound, color=(0, 1, 0))

                pcd1, outlier_points, total_points,inlier_points = perform_dbscan_clustering(pcd1, eps=10, min_points=100)
                evaluation_results=perform_registration(pcd1,pcd2, 0.5, globalRegClass)
                with open(csv_file, mode="a", newline="") as file:
                    writer = csv.writer(file)
                    writer.writerow([
                        tech,
                        f"{obj}{i}",
                        evaluation_results.fitness,
                        evaluation_results.inlier_rmse,
                        len(evaluation_results.correspondence_set),
                        total_points,
                        inlier_points,
                        outlier_points
                    ])
