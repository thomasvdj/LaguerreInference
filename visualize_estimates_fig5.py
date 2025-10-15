import pickle
import matplotlib.pyplot as plt
import matplotlib as mpl
import numpy as np
from scipy.stats import uniform
mpl.rc('font', **{'family': 'serif', 'sans-serif': ['Computer Modern Sans serif']})
mpl.rc('text', usetex=True)
max_double = np.finfo(np.double).max*0.1

# produce plots in figure 5, using results produced by "2d_uniform_repeated.py"
m = 100
upper = 1.0
size = 1000
N_pts = 10000
all_estimates = pickle.load(open("uniform_" + str(upper) + "_estimates_" + str(size) + ".pkl", "rb"))
estimates1 = [est[0] for est in all_estimates]
estimates2 = [est[1] for est in all_estimates]

max_h = upper+0.3
x_mean = np.linspace(0.0001, max_h, N_pts)
x = np.linspace(0, max_h, 1000)
y = upper*uniform.cdf(x, loc=0.0, scale=upper)

estimate_pts = [np.append(np.append(0, est[0]), max_h) for est in estimates1]
estimate_F = [np.append(np.append(0, est[1]), est[1][-1]) for est in estimates1]

cdf_matrix = np.zeros((m, N_pts))
for i in range(m):
    for j in range(N_pts):
        ix = np.searchsorted(estimate_pts[i], x_mean[j]) - 1
        cdf_matrix[i, j] = estimate_F[i][ix]
mean_cdf = np.mean(cdf_matrix, axis=0)

plt.figure(figsize=(2.8, 2.1))
plt.rcParams.update({
    'text.usetex': True,
    'text.latex.preamble': r'\usepackage{stix}'
})
plt.title(r"Realizations of $\hat{F}_n^0$", fontsize=10)
for i in range(100):
    plt.step(estimate_pts[i], estimate_F[i], where="post", alpha=0.3, c="tab:blue", rasterized=True, linewidth=1)
plt.plot(x_mean, mean_cdf, c="black", label="Mean estimate", linewidth=1)
plt.plot(x, y, c="red", linestyle="dashed", label=r"$F$", linewidth=1)
plt.xlim([0.0, max_h])
plt.ylim([0.0, upper*1.08])
plt.xlabel(r"$z$", fontsize=9)
plt.ylabel(r"$F(z)$", fontsize=9)
plt.xticks(fontsize=9)
plt.yticks(fontsize=9)
plt.legend(loc="lower right", fontsize=9)
plt.subplots_adjust(bottom=0.18)
plt.subplots_adjust(top=0.9)
plt.subplots_adjust(left=0.18)
plt.subplots_adjust(right=0.99)
plt.savefig("uniform_" + str(upper) + "_estimates1_" + str(size) + ".pdf", dpi=600)

estimate_pts = [np.append(np.append(0, est[0]), max_h) for est in estimates2]
estimate_F = [np.append(np.append(0, est[1]), est[1][-1]) for est in estimates2]

cdf_matrix = np.zeros((m, N_pts))
for i in range(m):
    for j in range(N_pts):
        ix = np.searchsorted(estimate_pts[i], x_mean[j]) - 1
        cdf_matrix[i, j] = estimate_F[i][ix]
mean_cdf = np.mean(cdf_matrix, axis=0)

plt.figure(figsize=(2.8, 2.1))
plt.rcParams.update({
    'text.usetex': True,
    'text.latex.preamble': r'\usepackage{stix}'
})
plt.title(r"Realizations of $\hat{F}_n$", fontsize=10)
for i in range(100):
    plt.step(estimate_pts[i], estimate_F[i], where="post", alpha=0.3, c="tab:blue", rasterized=True, linewidth=1)
plt.plot(x_mean, mean_cdf, c="black", label="Mean estimate", linewidth=1)
plt.plot(x, y, c="red", linestyle="dashed", label=r"$F$", linewidth=1)
plt.xlim([0.0, max_h])
plt.ylim([0.0, upper*1.08])
plt.xlabel(r"$z$", fontsize=9)
plt.ylabel(r"$F(z)$", fontsize=9)
plt.xticks(fontsize=9)
plt.yticks(fontsize=9)
plt.legend(loc="lower right", fontsize=9)
plt.subplots_adjust(bottom=0.18)
plt.subplots_adjust(top=0.9)
plt.subplots_adjust(left=0.18)
plt.subplots_adjust(right=0.99)
plt.show()

