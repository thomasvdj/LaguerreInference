import numpy as np
import matplotlib.pyplot as plt
import vorostereology as vs
from matplotlib.collections import PolyCollection
from matplotlib.collections import LineCollection
from cmcrameri import cm
import matplotlib as mpl
rng = np.random.default_rng(1)


gamma = 1.0
upper = 1.0
side_length = 50
offset = 10
p = 0.015

n = rng.poisson(side_length*side_length*gamma)
points = rng.uniform(low=0.0, high=side_length, size=(n, 2))
points = np.column_stack((points, np.ones(n)*0.5))
heights = rng.choice(a=np.array([1.0, 10]), size=n, p=np.array([p, 1-p]))

print("number of points:", n)

domain = [[0, side_length], [0, side_length], [0, 1]]
lag = vs.Laguerre3D(points=points, weights=-1*heights, domain=domain, periodic=False)
cells = lag.get_cells()
volumes = lag.get_volumes()

pt_indices = []
empty_indices = []

cells_2d = []
for cell_idx, cell in enumerate(cells):
    if len(cell) > 0:
        pt_indices.append(cell_idx)
        for facet_idx, facet in enumerate(cell['faces']):
            if facet["adjacent_cell"] == -6:
                poly = np.array(cell['vertices'])[np.array(facet['vertices'])]
                cells_2d.append(poly[:, :2])
    else:
        empty_indices.append(cell_idx)

lines = np.array([[[offset, offset], [side_length-offset, offset]],
                  [[side_length-offset, offset], [side_length-offset, side_length - offset]],
                  [[side_length-offset, side_length - offset], [offset, side_length - offset]],
                  [[offset, side_length - offset], [offset, offset]]])
offset2 = 0.5*offset

cmap = cm.navia
norm = mpl.colors.LogNorm(vmin=0.01, vmax=np.max(volumes[pt_indices]))
scalarMap = mpl.cm.ScalarMappable(norm=norm, cmap=cmap)

fig2, ax2 = plt.subplots(figsize=(3, 3))
colors_2d = scalarMap.to_rgba(volumes[pt_indices])
coll = PolyCollection(cells_2d, array=None, facecolors=colors_2d, edgecolors='k', linewidths=0.5)
ax2.add_collection(coll)
coll = LineCollection(lines, colors="red", linewidths=1)
ax2.axis("equal")
plt.xlim(offset2, side_length-offset2)
plt.ylim(offset2, side_length-offset2)
ax2.set_axis_off()
fig2.subplots_adjust(bottom=0.0)
plt.subplots_adjust(top=1.0)
plt.subplots_adjust(left=0.0)
plt.subplots_adjust(right=1.0)
plt.show(block=False)

p1 = 0.01
p2 = 0.04

n = rng.poisson(side_length*side_length*gamma)
points = rng.uniform(low=0.0, high=side_length, size=(n, 2))
points = np.column_stack((points, np.ones(n)*0.5))
heights = rng.choice(a=np.array([1.0, 8.0, 10]), size=n, p=np.array([p1, p2, 1-(p1+p2)]))

print("number of points:", n)

domain = [[0, side_length], [0, side_length], [0, 1]]

lag = vs.Laguerre3D(points=points, weights=-1*heights, domain=domain, periodic=False)
cells = lag.get_cells()
volumes = lag.get_volumes()

pt_indices = []
empty_indices = []

cells_2d = []
for cell_idx, cell in enumerate(cells):
    if len(cell) > 0:
        pt_indices.append(cell_idx)
        for facet_idx, facet in enumerate(cell['faces']):
            if facet["adjacent_cell"] == -6:
                poly = np.array(cell['vertices'])[np.array(facet['vertices'])]
                cells_2d.append(poly[:, :2])
    else:
        empty_indices.append(cell_idx)

cmap = cm.navia
norm = mpl.colors.LogNorm(vmin=0.01, vmax=np.max(volumes[pt_indices]))
scalarMap = mpl.cm.ScalarMappable(norm=norm, cmap=cmap)

fig2, ax2 = plt.subplots(figsize=(3, 3))
colors_2d = scalarMap.to_rgba(volumes[pt_indices])
coll = PolyCollection(cells_2d, array=None, facecolors=colors_2d, edgecolors='k', linewidths=0.5)
ax2.add_collection(coll)
coll = LineCollection(lines, colors="red", linewidths=1)
ax2.axis("equal")
plt.xlim(offset2, side_length-offset2)
plt.ylim(offset2, side_length-offset2)
ax2.set_axis_off()
fig2.subplots_adjust(bottom=0.0)
plt.subplots_adjust(top=1.0)
plt.subplots_adjust(left=0.0)
plt.subplots_adjust(right=1.0)
plt.show(block=False)

patches = [plt.Circle(center, 0.05*size) for center, size in zip(points[pt_indices, :2], heights[pt_indices])]
coll2 = mpl.collections.PatchCollection(patches, facecolors='none', linewidths=0.7)

fig2, ax2 = plt.subplots(figsize=(3, 3))
coll = PolyCollection(cells_2d, array=None, facecolors='none', edgecolors='lightgrey', linewidths=0.5)
plt.scatter(points[pt_indices, 0], points[pt_indices, 1], s=1, c="k")
ax2.add_collection(coll2)
ax2.axis("equal")
plt.xlim(offset2, side_length-offset2)
plt.ylim(offset2, side_length-offset2)
ax2.set_axis_off()
fig2.subplots_adjust(bottom=0.0)
plt.subplots_adjust(top=1.0)
plt.subplots_adjust(left=0.0)
plt.subplots_adjust(right=1.0)
plt.show()
