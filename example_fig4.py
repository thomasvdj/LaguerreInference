import numpy as np
import matplotlib as mpl
import matplotlib.pyplot as plt
import vorostereology as vs
from matplotlib.collections import PolyCollection
from scipy.special import erf
from scipy.spatial import ConvexHull
from math import pi, exp, sqrt
from sklearn.isotonic import isotonic_regression
from scipy.stats import uniform
mpl.rc('font', **{'family': 'serif', 'sans-serif': ['Computer Modern Sans serif']})
mpl.rc('text', usetex=True)
rng = np.random.default_rng(0)


gamma = 1.0
upper = 1.0
side_length = 40
side_length2 = 30
offset = 10

n = rng.poisson(side_length*side_length*side_length2*gamma)
points = rng.uniform(low=0.0, high=side_length, size=(n, 2))
points = np.column_stack((points, rng.uniform(low=0.0, high=side_length2, size=n)))
heights = rng.uniform(low=0.0, high=upper, size=n)

print("number of points:", n)

domain = [[0, side_length], [0, side_length], [0, side_length2]]
lag = vs.Laguerre3D(points=points, weights=-1*heights, domain=domain, periodic=False)
section = lag.compute_section(np.array([0, 0, 1]), np.array([0, 0, side_length2*0.5]))
hitted_indices = section["polygon_indices"]
n = len(hitted_indices)

heights = heights[hitted_indices] + np.square(points[hitted_indices, 2]-0.5*side_length2)
points = points[hitted_indices, :2]

points = np.column_stack((points, np.ones(n)*0.5))
domain = [[0, side_length], [0, side_length], [0, 1]]

lag = vs.Laguerre3D(points=points, weights=-1*heights, domain=domain, periodic=False)
cells = lag.get_cells()
volumes = lag.get_volumes()

pt_indices = []
empty_indices = []
good_indices = []
observed_indices = []

cells_2d = []
for cell_idx, cell in enumerate(cells):
    if len(cell) > 0:
        pt_indices.append(cell_idx)
        for facet_idx, facet in enumerate(cell['faces']):
            if facet["adjacent_cell"] == -6:
                poly = np.array(cell['vertices'])[np.array(facet['vertices'])]

                face = ConvexHull(poly[:, :2], incremental=True)
                vol = face.volume
                face.add_points([points[cell_idx, :2]])
                if offset < points[cell_idx, 0] < side_length - offset and offset < points[cell_idx, 1] < side_length - offset:
                    observed_indices.append(cell_idx)
                    if face.volume == vol:
                        good_indices.append(cell_idx)

                cells_2d.append(poly[:, :2])
    else:
        empty_indices.append(cell_idx)


print("max height", np.max(heights[pt_indices]))
print("max height good points", np.max(heights[good_indices]))
print("Number of cells in window", len(observed_indices))
print("Ratio of used points", len(good_indices)/len(observed_indices))

fig2, ax2 = plt.subplots(figsize=(6, 6))
coll = PolyCollection(cells_2d, array=None, facecolors="white", edgecolors='k', linewidths=0.5)
ax2.add_collection(coll)
plt.scatter(points[pt_indices, 0], points[pt_indices, 1], s=2, c="k")
ax2.axis("equal")
ax2.set_axis_off()
fig2.subplots_adjust(bottom=0.0)
plt.subplots_adjust(top=1.0)
plt.subplots_adjust(left=0.0)
plt.subplots_adjust(right=1.0)
plt.show(block=False)

print("number of good indices:", len(good_indices))

fig2, ax2 = plt.subplots(figsize=(6, 6))
coll = PolyCollection(cells_2d, array=None, facecolors="white", edgecolors='k', linewidths=0.5)
ax2.add_collection(coll)
plt.scatter(points[good_indices, 0], points[good_indices, 1], s=2, c="k")
plt.xlim([offset, side_length-offset])
plt.ylim([offset, side_length-offset])
ax2.axis("equal")
ax2.set_axis_off()
fig2.subplots_adjust(bottom=0.0)
plt.subplots_adjust(top=1.0)
plt.subplots_adjust(left=0.0)
plt.subplots_adjust(right=1.0)
plt.show(block=False)

num_observed = len(good_indices)
num_observed2 = len(pt_indices)
sorted_heights = np.sort(heights[good_indices])
sorted_heights2 = np.sort(heights[pt_indices])

window_area = (side_length - 2*offset)**2

G_values = np.linspace(1, num_observed, num_observed)/window_area
N = 1000000
x = np.linspace(0, np.max(sorted_heights), N)
G_true = erf(sqrt(0.5*pi*gamma/upper)*x)*sqrt(0.5*gamma/upper)

est = np.zeros(num_observed)
u_vector = np.zeros(num_observed)
u_vector[0] = 1./window_area
est[0] = 1./window_area
alphas = np.ones(num_observed)
G_est = np.ones(num_observed)/window_area
for i in range(1, num_observed):
    u_vector[i] = exp(pi*np.sum((sorted_heights[i] - sorted_heights[:i])*u_vector[:i]))/window_area
    est[i] = np.sum(u_vector[:(i+1)])
    alphas[i] = np.exp(-pi*np.dot(sorted_heights[i] - sorted_heights[:i], u_vector[:i]))
    G_est[i] = np.dot(alphas[:(i+1)], u_vector[:(i+1)])

print("Max distance G and fitted G", np.max(np.abs(G_est - G_values)))

plt.figure()
plt.title(r"Observed and fitted $G$")
plt.step(np.append(0, np.append(sorted_heights, sorted_heights[-1]*1.000001)), np.append(0, np.append(G_est, G_est[-1])),
         where="post", label=r"Fitted $G$")
plt.step(np.append(0, np.append(sorted_heights, sorted_heights[-1]*1.000001)),
         np.append(0, np.append(G_values, G_values[-1])), where="post", label=r"Empirical $G$", linestyle="dashed")
plt.legend()
plt.show(block=False)


# Compute isotonized estimator, similar to Wicksell
dx = np.diff(sorted_heights)
y_vector = np.zeros(len(dx)+1)
for i in range(len(dx)+1):
    y_vector[i] = (2./pi)*np.dot(np.sqrt(sorted_heights[i] - sorted_heights[:i]), u_vector[:i])

dy = np.diff(y_vector)
with np.errstate(divide='ignore'):
    rawslope = dy / dx
np.nan_to_num(rawslope, copy=False)
slope = isotonic_regression(rawslope, sample_weight=dx)
slope[slope < 0.0] = 0.0
slope = np.append(slope, slope[-1])

# Compute plugin estimator
max_h = np.max(sorted_heights)*1.5
m = 100000
x = np.linspace(0, max_h, m)
x = np.sort(np.append(x, sorted_heights + 0.0000001))
x = x[x < 1.4]
F_est = np.zeros(len(x))
for i in range(len(x)):
    temp_heights = sorted_heights[sorted_heights < x[i]]
    F_est[i] = (1./pi)*np.dot(1./np.sqrt(x[i] - temp_heights), u_vector[:len(temp_heights)])

y = gamma*uniform.cdf(x, loc=0.0, scale=upper)

plt.figure(figsize=(2.8, 2.2))
plt.rcParams.update({
    'text.usetex': True,
    'text.latex.preamble': r'\usepackage{newtxtext,newtxmath}'
})
plt.title(r"Realizations of $H_n$ and $\hat{H}_n$", fontdict={'fontsize': 10})
plt.plot(x, F_est, c="silver", linestyle=(0, (1, 1)), label=r"$H_n$", linewidth=1)
plt.plot(x, y, c="red", linestyle="dashed", label=r"$H$", linewidth=1)
plt.step(np.append(0, np.append(sorted_heights, max_h)), np.append(0, np.append(slope, slope[-1])), where="post", c='tab:blue', label=r"$\hat{H}_n$", linewidth=1)
plt.ylim([-0.1, 0.1+np.max(y)])
plt.xlim([-0.07, 1.4])
plt.xlabel(r"$z$", fontsize=9)
plt.ylabel(r"$H(z)$", fontsize=9)
plt.legend(loc="lower right", fontsize=8)
plt.xticks(fontsize=8)
plt.yticks(ticks=[0.0, 0.25, 0.5, 0.75, 1.0], fontsize=8)
plt.subplots_adjust(bottom=0.19)
plt.subplots_adjust(top=0.89)
plt.subplots_adjust(left=0.185)
plt.subplots_adjust(right=0.98)
plt.show()
