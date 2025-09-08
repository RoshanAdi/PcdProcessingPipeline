import open3d as o3d
import numpy as np

def register(testPCD, basePCD, evaluationThresould):

    trans_init = np.asarray([[0.7885949,0.43277357,0.43683535,143.55514645],
 [ -0.56307722,0.2227436,0.79581991,61.36604289],
 [  0.24710755,-0.87355156,0.41933941,99.88677776],
 [  0,0,0,1]])


    reg_p2p = o3d.pipelines.registration.registration_icp(
        testPCD, basePCD, evaluationThresould, trans_init,
        o3d.pipelines.registration.TransformationEstimationPointToPoint()
    )

    fitness = reg_p2p.fitness
    rmse = reg_p2p.inlier_rmse
    correspondence_set_size = len(reg_p2p.correspondence_set)
    num_points_test_pcd = len(testPCD.points)

    print("Registration result: ", reg_p2p)
    correspondences = np.asarray(reg_p2p.correspondence_set)
    colors = np.asarray(testPCD.colors)
    if colors.shape[0] == 0:
        colors = np.ones((np.asarray(testPCD.points).shape[0], 3))  # Default color

    # Update colors for correspondences and non-correspondences
    colors[correspondences[:, 0]] = [0, 1, 0]  # Green for correspondences
    non_corresponding_idx = np.setdiff1d(np.arange(len(testPCD.points)), correspondences[:, 0])
    colors[non_corresponding_idx] = [1, 0, 0]  # Red for non-corresponding points

    testPCD.colors = o3d.utility.Vector3dVector(colors)
    o3d.visualization.draw_geometries([testPCD, basePCD])

    return fitness, rmse, correspondence_set_size, num_points_test_pcd

def preprocess_point_cloud(pcd, voxel_size):
    pcd_down = pcd.voxel_down_sample(voxel_size)
    pcd_down.estimate_normals(
        search_param=o3d.geometry.KDTreeSearchParamHybrid(radius=voxel_size * 2, max_nn=30)
    )
    fpfh = o3d.pipelines.registration.compute_fpfh_feature(
        pcd_down,
        o3d.geometry.KDTreeSearchParamHybrid(radius=voxel_size * 5, max_nn=100)
    )
    return pcd_down, fpfh

def global_registration(testPCD, basePCD, voxel_size):
    testPCD_down, testPCD_fpfh = preprocess_point_cloud(testPCD, voxel_size)
    basePCD_down, basePCD_fpfh = preprocess_point_cloud(basePCD, voxel_size)

    distance_threshold = voxel_size * 1
    print("global started")
    result = o3d.pipelines.registration.registration_ransac_based_on_feature_matching(
        testPCD_down, basePCD_down, testPCD_fpfh, basePCD_fpfh,
        mutual_filter=True,  # Enable mutual filtering
        max_correspondence_distance=distance_threshold,
        estimation_method=o3d.pipelines.registration.TransformationEstimationPointToPoint(False),
        ransac_n=50000,  # Number of points to sample for RANSAC
        checkers=[
            o3d.pipelines.registration.CorrespondenceCheckerBasedOnEdgeLength(1000),
            o3d.pipelines.registration.CorrespondenceCheckerBasedOnDistance(distance_threshold)
        ],
        criteria=o3d.pipelines.registration.RANSACConvergenceCriteria(40000, 500)
    )
    print("Global registration result: ", result)
    return result.transformation

def align_to_geometric_center(pcd):
    # Compute the centroid of the point cloud
    points = np.asarray(pcd.points)
    centroid = np.mean(points, axis=0)
    
    # Translate the point cloud to align its centroid with the origin
    pcd.translate(-centroid)
    return pcd

def scale_point_cloud(pcd, scale_factor):
    """
    Scales the point cloud by the given scale factor.
    """
    pcd.scale(scale_factor, center=pcd.get_center())
    return pcd




if __name__ == "__main__":
    testPCDFile = "objects/laser_cube/cube1.ply"
    basePCDFile = "downsampledBase/cube.ply"
    evaluationThresould = 1

    # Load point clouds
    testPCD = o3d.io.read_point_cloud(testPCDFile)
    basePCD = o3d.io.read_point_cloud(basePCDFile)
    testPCD = align_to_geometric_center(testPCD)
    basePCD = align_to_geometric_center(basePCD)


    # Compute the bounding box sizes
    testPCD_size = np.linalg.norm(testPCD.get_max_bound() - testPCD.get_min_bound())
    basePCD_size = np.linalg.norm(basePCD.get_max_bound() - basePCD.get_min_bound())

    # Scale the smaller point cloud to match the size of the larger one
    if testPCD_size < basePCD_size:
        scale_factor = basePCD_size / testPCD_size
        testPCD = scale_point_cloud(testPCD, scale_factor)
    elif basePCD_size < testPCD_size:
        scale_factor = testPCD_size / basePCD_size
        basePCD = scale_point_cloud(basePCD, scale_factor)

    # Perform ICP registration
    fitness, rmse, correspondence_set_size, num_points_test_pcd = register(testPCD, basePCD, evaluationThresould)
    print(f"Fitness: {fitness}")
    print(f"RMSE: {rmse}")
    print(f"Correspondence Set Size: {correspondence_set_size}")
    print(f"Number of Points in Test PCD: {num_points_test_pcd}")
    num_points_base_pcd = len(basePCD.points)
    print(f"Number of Points in base PCD: {num_points_base_pcd}")