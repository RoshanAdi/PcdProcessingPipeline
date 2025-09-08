import open3d as o3d
import numpy as np
import copy


voxel_size = 0.5 # means 5cm for this dataset

# Initial guess transformation matrix
np.random.seed(42)


def draw_registration_result(source, target, transformation):
    source_temp = copy.deepcopy(source)
    target_temp = copy.deepcopy(target)
    source_temp.paint_uniform_color([1, 0.706, 0])
    target_temp.paint_uniform_color([0, 0.651, 0.929])
    print("transformation after global = ",transformation)
    source_temp.transform(transformation)
    visualizer = o3d.visualization.Visualizer()
    visualizer.create_window( window_name="Global Registration")
    visualizer.add_geometry(source)
    visualizer.add_geometry(target)
    visualizer.run()
    visualizer.destroy_window()

def preprocess_point_cloud(pcd, voxel_size):
    print(":: Downsample with a voxel size %.3f." % voxel_size)
    pcd_down = pcd.voxel_down_sample(voxel_size)

    if len(pcd_down.points) == 0:
        raise RuntimeError("Downsampled point cloud has no points. Check voxel size or input point cloud.")

    radius_normal = voxel_size * 4
    print(":: Estimate normal with search radius %.3f." % radius_normal)
    pcd_down.estimate_normals(
        search_param=o3d.geometry.KDTreeSearchParamHybrid(radius=radius_normal, max_nn=20))

    if not pcd_down.has_normals():
        raise RuntimeError("Failed to compute normals for the point cloud.")

    radius_feature = voxel_size * 10
    print(":: Compute FPFH feature with search radius %.3f." % radius_feature)
    pcd_fpfh = o3d.pipelines.registration.compute_fpfh_feature(
        pcd_down,
        o3d.geometry.KDTreeSearchParamHybrid(radius=radius_feature, max_nn=100))

    return pcd_down, pcd_fpfh

def extract_iss_keypoints(pcd, voxel_size):
    keypoints = o3d.geometry.keypoint.compute_iss_keypoints(
        pcd,
        salient_radius=voxel_size * 6,
        non_max_radius=voxel_size * 4,
        gamma_21=0.5,
        gamma_32=0.5
    )

    keypoints.estimate_normals(search_param=o3d.geometry.KDTreeSearchParamHybrid(radius=voxel_size*2, max_nn=20))
    fpfh = o3d.pipelines.registration.compute_fpfh_feature(keypoints, o3d.geometry.KDTreeSearchParamHybrid(radius=voxel_size*5, max_nn=100))
    pcd_down = pcd.voxel_down_sample(voxel_size)
    return pcd_down, fpfh

def prepare_dataset(pcd1,pcd2,voxel_size, trans_init):
    print(":: Load two point clouds and disturb initial pose.")

    source = pcd1
    target = pcd2
    source.transform(trans_init)
    #draw_registration_result(source, target, np.identity(4))

    source_down, source_fpfh = preprocess_point_cloud(source, voxel_size)
    target_down, target_fpfh = preprocess_point_cloud(target, voxel_size)
    return source, target, source_down, target_down, source_fpfh, target_fpfh



def execute_global_registration(source_down, target_down, source_fpfh,
                                target_fpfh, voxel_size):
    distance_threshold = voxel_size * 1.5

    result = o3d.pipelines.registration.registration_ransac_based_on_feature_matching(
        source_down, target_down, source_fpfh, target_fpfh, True,
        distance_threshold,
        o3d.pipelines.registration.TransformationEstimationPointToPoint(False),
        3, [
            o3d.pipelines.registration.CorrespondenceCheckerBasedOnEdgeLength(
                0.9),
            o3d.pipelines.registration.CorrespondenceCheckerBasedOnDistance(
                distance_threshold)
        ], o3d.pipelines.registration.RANSACConvergenceCriteria(100000, 0.999))
    return result


def getInitialGuess(pcd1,pcd2, trans_init):
 
 
    while True:
        source, target, source_down, target_down, source_fpfh, target_fpfh = prepare_dataset(pcd1,pcd2,voxel_size, trans_init)
        
        result_ransac = execute_global_registration(source_down, target_down,
                                                    source_fpfh, target_fpfh,
                                                    voxel_size)
        print(result_ransac)
        #draw_registration_result(source_down, target_down, result_ransac.transformation)
        
        if result_ransac.fitness > 0.6:
            #draw_registration_result(source_down, target_down, result_ransac.transformation)
            print("RANSAC fitness:", result_ransac.fitness)
            return result_ransac.transformation
            
        
        # Update the initial guess with the new transformation matrix
        trans_init = result_ransac.transformation
    


