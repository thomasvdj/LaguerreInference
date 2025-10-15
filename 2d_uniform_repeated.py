import numpy as np
import vorostereology as vs
from scipy.special import erf
from scipy.spatial import ConvexHull
from math import pi, exp, sqrt
import pickle
rng = np.random.default_rng(1)

offset = 5
# produces results shown in figure 5


def compute_estimates(rng, index, mean_sample, upper):
    print("Iteration number: ", index)
    side_length = sqrt(sqrt(2) * mean_sample / erf(upper * sqrt(0.5 * pi))) + 2 * offset

    n = rng.poisson(side_length * side_length * upper)
    points = rng.uniform(low=0.0, high=side_length, size=(n, 2))
    points = np.column_stack((points, np.ones(n) * 0.5))
    heights = rng.uniform(low=0.0, high=upper, size=n)

    domain = [[0, side_length], [0, side_length], [0, 1]]

    lag = vs.Laguerre3D(points=points, weights=-1 * heights, domain=domain, periodic=False)
    cells = lag.get_cells()
    volumes = lag.get_volumes()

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

    # Computation of second estimator
    integral_I = 1. / est[0]
    for i in range(1, num_observed):
        exp_term = exp(-pi * np.sum((sorted_heights[i] - sorted_heights[:i]) * np.diff(np.append(0, est[:i]))))
        integral_I += exp_term * (1. / est[i] - 1. / est[i - 1])

    height_sorting = np.argsort(heights[observed_indices])
    sorted_volumes = volumes[observed_indices][height_sorting]
    sorted_heights2 = heights[observed_indices][height_sorting]

    G_values2 = np.cumsum(sorted_volumes)
    G_values2 = G_values2 / G_values2[-1]

    est2 = np.zeros(len(observed_indices))
    est2[0] = G_values2[0] / integral_I
    for i in range(1, len(G_values2)):
        exp_term = exp(-pi * np.sum((sorted_heights2[i] - sorted_heights2[:i]) * np.diff(np.append(0, est2[:i]))))
        est2[i] = est2[i - 1] * (G_values2[i] - 1 + exp_term) / (G_values2[i - 1] - 1 + exp_term)
        if est2[i] < est2[i-1]:
            est2[i] = est2[i-1]
            print("overflow occured est 2")
    return (sorted_heights, est), (sorted_heights2, est2)


def main():
    num_repitions = 100
    rng = np.random.default_rng(0)

    for n in [1000, 2000]:
        results = [compute_estimates(rng, i, n, 1.0) for i in range(num_repitions)]
        f = open("uniform_1.0_estimates_" + str(n) + ".pkl", "wb")
        pickle.dump(results, f)
        f.close()

        results = [compute_estimates(rng, i, n, 3.0) for i in range(num_repitions)]
        f = open("uniform_3.0_estimates_" + str(n) + ".pkl", "wb")
        pickle.dump(results, f)
        f.close()


if __name__ == "__main__":
    main()
