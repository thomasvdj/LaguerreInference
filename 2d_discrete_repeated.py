import numpy as np
import vorostereology as vs
from scipy.spatial import ConvexHull
from math import pi, exp, sqrt
import pickle
rng = np.random.default_rng(1)

offset = 5
p1 = 0.01
p2 = 0.04
gf_inf = 0.01 + 0.03*exp(-pi*0.07) + 0.91*exp(-pi*0.15)
# produces results summarized in tables 1 and 2


def compute_estimates(rng, index, mean_sample, upper):
    print("Iteration number: ", index)
    side_length = sqrt(mean_sample / gf_inf) + 2 * offset
    #print(side_length)

    n = rng.poisson(side_length * side_length * upper)
    points = rng.uniform(low=0.0, high=side_length, size=(n, 2))
    points = np.column_stack((points, np.ones(n) * 0.5))
    heights = rng.choice(a=np.array([1.0, 8.0, 10]), size=n, p=np.array([p1, p2, 1-(p1+p2)]))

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
    unique, counts = np.unique(sorted_heights, return_counts=True)
    G_diff = 1.0*counts/window_area
    num_jumps = len(G_diff)
    jump_locations = unique

    # Computation of first estimator
    est = np.zeros(num_jumps)
    u_vector = np.zeros(num_jumps)
    u_vector[0] = G_diff[0]
    #u_vector[0] = 1. / window_area
    est[0] = G_diff[0]
    for i in range(1, num_jumps):
        u_vector[i] = exp(pi * np.sum((jump_locations[i] - jump_locations[:i]) * u_vector[:i])) * G_diff[i]
        est[i] = np.sum(u_vector[:(i + 1)])
        if est[i] < est[i-1]:
            est[i] = est[i-1]
            print("overflow occured est 1")

    # Computation of second estimator
    integral_I = 1. / est[0]
    for i in range(1, num_jumps):
        exp_term = exp(-pi * np.sum((jump_locations[i] - jump_locations[:i]) * np.diff(np.append(0, est[:i]))))
        integral_I += exp_term * (1. / est[i] - 1. / est[i - 1])

    height_sorting = np.argsort(heights[observed_indices])
    sorted_volumes = volumes[observed_indices][height_sorting]
    sorted_heights2 = heights[observed_indices][height_sorting]
    unique2, indices2, counts2 = np.unique(sorted_heights2, return_index=True, return_counts=True)
    jump_locations2 = unique2
    num_jumps2 = len(unique2)

    # G_values2 represents the empirical volume-biased weight distribution, at the jump locations
    G_values2 = np.zeros(num_jumps2)
    cumulative = 0.0
    for i in range(num_jumps2):
        G_values2[i] = cumulative + np.sum(sorted_volumes[indices2[i]: indices2[i]+counts2[i]])
        cumulative = G_values2[i]
    G_values2 = G_values2 / G_values2[-1]

    est2 = np.zeros(num_jumps2)
    est2[0] = G_values2[0] / integral_I
    for i in range(1, num_jumps2):
        exp_term = exp(-pi * np.sum((jump_locations2[i] - jump_locations2[:i]) * np.diff(np.append(0, est2[:i]))))
        est2[i] = est2[i - 1] * (G_values2[i] - 1 + exp_term) / (G_values2[i - 1] - 1 + exp_term)
        if est2[i] < est2[i-1]:
            est2[i] = est2[i-1]
            print("overflow occured est 2")
    return (jump_locations, est), (jump_locations2, est2)


def main():
    num_repitions = 100
    rng = np.random.default_rng(0)

    for n in [500, 1000, 2000, 5000]:
        results = [compute_estimates(rng, i, n, 1.0) for i in range(num_repitions)]
        f = open("discrete_estimates_" + str(n) + ".pkl", "wb")
        pickle.dump(results, f)
        f.close()


if __name__ == "__main__":
    main()
