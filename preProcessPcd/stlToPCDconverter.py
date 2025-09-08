import open3d as o3d
import numpy as np

# Step 1: Load STL and save as PLY
mesh = o3d.io.read_triangle_mesh("stls/plate.STL")

if not mesh.has_vertex_normals():
    mesh.compute_vertex_normals()

print("Mesh bounds:", mesh.get_min_bound(), mesh.get_max_bound())


# Step 2: Load the saved PLY mesh
mesh_from_ply = mesh
mesh_from_ply.compute_vertex_normals()

# Step 3: Sample points to create a point cloud
pcd = mesh_from_ply.sample_points_uniformly(number_of_points=100000)

# Step 4: Verify the point cloud bounds
print("Point cloud bounds:", pcd.get_min_bound(), pcd.get_max_bound())

# Step 5: Save the point cloud to a PLY file
o3d.io.write_point_cloud("downsampledBase/platex.ply", pcd)
print("Sampled point cloud saved as 'sphare.ply'.")
print("Number of points in the point cloud:", np.asarray(pcd.points).shape)

# Step 6: Visualize the point cloud
o3d.visualization.draw_geometries([pcd], point_show_normal=False)