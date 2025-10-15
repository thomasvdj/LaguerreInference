import numpy as np
import matplotlib.pyplot as plt
import vorostereology as vs
from scipy.spatial import ConvexHull
from math import pi, exp, sqrt
import pickle
from scipy.integrate import quad
from sklearn.isotonic import isotonic_regression
rng = np.random.default_rng(1)

offset = 5
# produces results shown in figure 6


def gf_integrand(x, upper):
    return exp(-pi*(8./15)*(pow(x, 5./2) - pow(max(x - upper, 0), 5./2)))*2*(sqrt(x) - sqrt(max(x - upper, 0)))


upper = 1.0
m = 10000
z = np.linspace(0, 5, m)
gf = np.zeros(m)
for i in range(m):
    gf[i] = quad(gf_integrand, 0, z[i], args=(upper,))[0]

plt.figure()
plt.plot(z, gf)
plt.show()
side_length2 = 30


def compute_estimates(rng, index, mean_sample, upper):
    print("Iteration number: ", index)
    gf_inf = quad(gf_integrand, 0, np.inf, args=(upper,))[0]
    side_length = sqrt(mean_sample / gf_inf) + 2 * offset

    n = rng.poisson(side_length * side_length * side_length2*upper)
    points = rng.uniform(low=0.0, high=side_length, size=(n, 2))
    points = np.column_stack((points, rng.uniform(low=0.0, high=side_length2, size=n)))
    heights = rng.uniform(low=0.0, high=upper, size=n)

    domain = [[0, side_length], [0, side_length], [0, side_length2]]

    lag = vs.Laguerre3D(points=points, weights=-1 * heights, domain=domain, periodic=False)

    section = lag.compute_section(np.array([0, 0, 1]), np.array([0, 0, side_length2 * 0.5]))
    hitted_indices = section["polygon_indices"]
    n = len(hitted_indices)

    heights = heights[hitted_indices] + np.square(points[hitted_indices, 2] - 0.5 * side_length2)
    # heights = heights - np.min(heights) + 0.000001
    points = points[hitted_indices, :2]

    points = np.column_stack((points, np.ones(n) * 0.5))
    domain = [[0, side_length], [0, side_length], [0, 1]]

    lag = vs.Laguerre3D(points=points, weights=-1 * heights, domain=domain, periodic=False)
    cells = lag.get_cells()

    pt_indices = []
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
                    if offset < points[cell_idx, 0] < side_length - offset and offset < points[
                        cell_idx, 1] < side_length - offset:
                        observed_indices.append(cell_idx)
                        if face.volume == vol:
                            good_indices.append(cell_idx)

                    cells_2d.append(poly[:, :2])

    num_observed = len(good_indices)
    sorted_heights = np.sort(heights[good_indices])
    # print("good indices", len(good_indices))
    # print("points of observed in window", len(observed_indices))
    window_area = (side_length - 2 * offset) ** 2

    # Computation of first estimator
    est = np.zeros(num_observed)
    u_vector = np.zeros(num_observed)
    u_vector[0] = 1. / window_area
    est[0] = 1. / window_area
    for i in range(1, num_observed):
        u_vector[i] = exp(pi * np.sum((sorted_heights[i] - sorted_heights[:i]) * u_vector[:i])) / window_area
        est[i] = np.sum(u_vector[:(i + 1)])
        if est[i] < est[i-1]:
            est[i] = est[i-1]
            print("overflow occured est 1")

    dx2 = np.diff(sorted_heights)
    y_vector2 = np.zeros(len(dx2) + 1)
    for i in range(len(dx2) + 1):
        y_vector2[i] = (2. / pi) * np.dot(np.sqrt(sorted_heights[i] - sorted_heights[:i]), u_vector[:i])

    dy2 = np.diff(y_vector2)
    with np.errstate(divide='ignore'):
        rawslope2 = dy2 / dx2
    np.nan_to_num(rawslope2, copy=False)
    slope2 = isotonic_regression(rawslope2, sample_weight=dx2)
    slope2[slope2 < 0.0] = 0.0
    slope2 = np.append(slope2, slope2[-1])

    return sorted_heights, slope2


def main():
    num_repitions = 100
    rng = np.random.default_rng(0)

    for n in [1000]:
        results = [compute_estimates(rng, i, n, 1.0) for i in range(num_repitions)]
        f = open("uniform_stereology_1.0_estimates_" + str(n) + ".pkl", "wb")
        pickle.dump(results, f)
        f.close()

        results = [compute_estimates(rng, i, n, 3.0) for i in range(num_repitions)]
        f = open("uniform_stereology_3.0_estimates_" + str(n) + ".pkl", "wb")
        pickle.dump(results, f)
        f.close()


if __name__ == "__main__":
    main()
