import random
import numpy as np
import matplotlib.pyplot as plt
from sklearn.datasets import make_s_curve
from sklearn.neighbors import NearestNeighbors
from mpl_toolkits.mplot3d import proj3d

# Set random seed for reproducibility
random.seed(11)
np.random.seed(11)

# Generate S-curve data
num_points = 500
X, t = make_s_curve(num_points, noise=0.1)  # Generate 3D S-curve data

# Use k-Nearest Neighbors to define connections
k = 7  # Number of nearest neighbors
nbrs = NearestNeighbors(n_neighbors=k).fit(X)
distances, indices = nbrs.kneighbors(X)

# Create a connection matrix based on kNN
connection_matrix = np.zeros((num_points, num_points), dtype=int)
for i in range(num_points):
    for j in indices[i]:
        connection_matrix[i, j] = 1

# Select a point to highlight
highlight_index = 179
highlight_point = X[highlight_index]

# Plot the points and connections in 3D
fig = plt.figure(figsize=(12, 10))
ax = fig.add_subplot(111, projection='3d')

# Draw connections
for i in range(num_points):
    for j in range(num_points):
        if connection_matrix[i, j] == 1:
            if i == highlight_index or j == highlight_index:
                ax.plot([X[i, 0], X[j, 0]], [X[i, 1], X[j, 1]], [X[i, 2], X[j, 2]],
                        color="red", linewidth=2)
            else:
                ax.plot([X[i, 0], X[j, 0]], [X[i, 1], X[j, 1]], [X[i, 2], X[j, 2]],
                        color="blue", alpha=0.2)

neighbours = indices[highlight_index]

# Create color and size arrays and plot all points as a single scatter for picking
colors = ["red" if i in neighbours else "blue" for i in range(num_points)]
sizes = [30 if i in neighbours else 20 for i in range(num_points)]

# Use a single Path3DCollection so we can use pick events
sc = ax.scatter(X[:, 0], X[:, 1], X[:, 2], c=colors, s=sizes, picker=5)
# sc = ax.scatter(X[:, 0], X[:, 1], X[:, 2], c=t, cmap='viridis', picker=5)


# # Create a 2D annotation (tooltip) that we'll position over the projected 3D point
# annot = ax.annotate("", xy=(0, 0), xytext=(5, 5), textcoords='offset points',
#                     bbox=dict(boxstyle="round", fc="w"), arrowprops=dict(arrowstyle="->"))
# annot.set_visible(False)

# def update_annot(ind):
#     # ind is a list of point indices; use the first one
#     i = ind[0]
#     x3, y3, z3 = X[i]
#     x2, y2, _ = proj3d.proj_transform(x3, y3, z3, ax.get_proj())
#     annot.xy = (x2, y2)
#     annot.set_text(f"idx: {i}")
#     annot.get_bbox_patch().set_facecolor('yellow')
#     annot.get_bbox_patch().set_alpha(0.8)

# def on_pick(event):
#     # Only respond to picks on our scatter
#     if event.artist != sc:
#         return
#     ind = event.ind
#     if len(ind):
#         update_annot(ind)
#         annot.set_visible(True)
#         fig.canvas.draw_idle()

# def on_motion(event):
#     # Hide annotation when the mouse is moved away from any point
#     if annot.get_visible():
#         contains, _ = sc.contains(event)
#         if not contains:
#             annot.set_visible(False)
#             fig.canvas.draw_idle()

# fig.canvas.mpl_connect('pick_event', on_pick)
# fig.canvas.mpl_connect('motion_notify_event', on_motion)



ax.view_init(elev=10, azim=-85)

# Customize plot
# ax.set_title("3D S-Curve with k-NN Connections")
# ax.set_xlabel("X")
# ax.set_ylabel("Y")
# ax.set_zlabel("Z")
ax.set_xticks([])
ax.set_yticks([])
ax.set_zticks([])
ax.tick_params(color="white", labelcolor="white")
# ax.legend(loc="upper left")
plt.savefig("1.Literature/4.Dissertation/2.Discussion/Images/NG.png", format='png', dpi=300, transparent=True, bbox_inches='tight', pad_inches=0)
plt.show()
