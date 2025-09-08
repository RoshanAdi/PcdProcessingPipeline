import open3d as o3d
import numpy as np
# Step 1: Load the saved point cloud
pcd = o3d.io.read_point_cloud("cube.ply")


voxel_size = 0.5 
downsampled_pcd = pcd.voxel_down_sample(voxel_size=voxel_size)


o3d.io.write_point_cloud("downsampledBase/cube.ply", downsampled_pcd)
print("Downsampled point cloud saved as 'downsampled_pointcloud.ply'.")
print(np.asarray(downsampled_pcd.points).shape)
# Step 4: Visualize the downsampled point cloud
o3d.visualization.draw_geometries([downsampled_pcd], point_show_normal=False)
