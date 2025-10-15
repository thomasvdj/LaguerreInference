import pickle
import numpy as np
import pandas as pd


# produces tables 1 and 2 using results produced by "2d_discrete_repeated.py"
m = 100
p1 = 0.01
p2 = 0.04
n_list = [500, 1000, 2000, 5000]

for i in [0, 1]:
    f1_est_column = []
    f1_lower_column = []
    f1_upper_column = []
    f2_est_column = []
    f2_lower_column = []
    f2_upper_column = []
    f3_est_column = []
    f3_lower_column = []
    f3_upper_column = []
    padding_column = []

    for size in n_list:
        all_estimates = pickle.load(open("discrete_estimates_" + str(size) + ".pkl", "rb"))
        estimates = [est[i] for est in all_estimates]
        true_vals = [p1, p1+p2, 1.0]

        errors = np.zeros((m, 3))
        abs_errors = np.zeros((m, 3))
        for j in range(m):
            heights, indices = np.unique(estimates[j][0], return_index=True)
            if len(heights) < 3:
                print("yes this happens")
            else:
                errors[j] = true_vals - estimates[j][1][indices]
                abs_errors[j] = np.abs(errors[j])

        f1_est_column.append(np.mean(abs_errors[:, 0]))
        f1_lower_column.append(np.quantile(errors[:, 0], 0.025))
        f1_upper_column.append(np.quantile(errors[:, 0], 0.975))
        f2_est_column.append(np.mean(abs_errors[:, 1]))
        f2_lower_column.append(np.quantile(errors[:, 1], 0.025))
        f2_upper_column.append(np.quantile(errors[:, 1], 0.975))
        f3_est_column.append(np.mean(abs_errors[:, 2]))
        f3_lower_column.append(np.quantile(errors[:, 2], 0.025))
        f3_upper_column.append(np.quantile(errors[:, 2], 0.975))
        padding_column.append(" ")

    data = {"n": n_list, "F(1)": f1_est_column, "lower": f1_lower_column, "upper": f1_upper_column,
            "F(2)": f2_est_column, "lower2": f2_lower_column, "upper2": f2_upper_column, "F(3)": f3_est_column,
            "lower3": f3_lower_column, "upper3": f3_upper_column, "padding": padding_column}

    df = pd.DataFrame(data)
    names = [r"$n$", r"$F(1)$", "lower", "upper", r"F(8)", "lower", "upper", r"F(10)", "lower", "upper", " "]
    print(df.to_latex(header=names, index=False, escape=False))

# Note: only one realization of hat{F}_n had numerical overflow (n=500)
