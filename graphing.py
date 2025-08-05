import numpy as np
import matplotlib.pyplot as plt
import time
import ot
from scipy.spatial.distance import cdist
from sklearn import datasets
import os, sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import hstot

DIM = 2
SEED = 13518057
MN = [(n, n) for n in range(1, 4102, 50)]
TRIALS = 10
np.random.seed(SEED)
fin = open("timing.txt", 'w')

def main():
    
    ###########################################################################
    # Data Structures
    costs = {"emd": [], "sinkhorn": [], "hstot": []}
    times = {"emd": [], "sinkhorn": [], "hstot": []}
    # Add data structures for storing all trials
    costs_all_trials = {"emd": [], "sinkhorn": [], "hstot": []}
    times_all_trials = {"emd": [], "sinkhorn": [], "hstot": []}

    ###########################################################################
    # Data Collection
    for ni in range(len(MN)):
        # Store all trials for this point count
        trial_costs = {"emd": [], "sinkhorn": [], "hstot": []}
        trial_times = {"emd": [], "sinkhorn": [], "hstot": []}
        
        for trial in range(TRIALS):
            print(f"--------------------------------------------------------------------------------")
            print(f"Collecting time/cost for {sum(MN[ni])} points... (Trial {trial + 1}/{TRIALS})")
            emd_cost, sinkhorn_cost, hstot_cost, emd_time, sinkhorn_time, hstot_time \
                = data_inator(MN[ni][0], MN[ni][1], DIM, mode="clumped")
            
            trial_costs["emd"].append(emd_cost)
            trial_costs["sinkhorn"].append(sinkhorn_cost)
            trial_costs["hstot"].append(hstot_cost)
            trial_times["emd"].append(emd_time)
            trial_times["sinkhorn"].append(sinkhorn_time)
            trial_times["hstot"].append(hstot_time)
        
        for s in ["emd", "sinkhorn", "hstot"]:
            costs[s].append(np.mean(trial_costs[s]))
            times[s].append(np.mean(trial_times[s]))
            costs_all_trials[s].append(trial_costs[s])
            times_all_trials[s].append(trial_times[s])

    ###########################################################################
    # N vs Time Graph
    graph_inator([sum(x) for x in MN], "Time (s)", 
                 [times["emd"], times["sinkhorn"], times["hstot"]], 
                 ["EMD", "Sinkhorn", "HSTOT"],
                 [times_all_trials["emd"], times_all_trials["sinkhorn"], times_all_trials["hstot"]])
    
    ###########################################################################
    # N vs cost Graph
    graph_inator([sum(x) for x in MN], "Cost", 
                 [costs["emd"], costs["sinkhorn"], costs["hstot"]], 
                 ["EMD", "Sinkhorn", "HSTOT"],
                 [costs_all_trials["emd"], costs_all_trials["sinkhorn"], costs_all_trials["hstot"]])

def gen_data(m, n, DIM, mode="clumped", **kwargs):
    
    if mode == "clumped":
        v0 = np.random.uniform(low=-10*m, high=10*m, size=(m, DIM))
        v1 = np.random.uniform(low=-10*n, high=10*n, size=(n, DIM))
        v = np.concatenate((v0, v1))
    
    elif mode == "two moons":
        assert "noise" in kwargs.keys(), "Noise must be specified for two moons data"
        x, y = datasets.make_moons(n_samples=m+n, noise=kwargs["noise"])
        v0, v1 = [], []
        for i in range(m+n):
            if y[i] == 0:
                v0.append(x[i])
            else:
                v1.append(x[i])
        v0, v1 = np.array(v0), np.array(v1)
        v = np.concatenate((v0, v1))
    
    elif mode == "donut":
        assert "noise" in kwargs.keys() and "factor" in kwargs.keys(), "Noise and factor must be specified for donut data"
        x, y = datasets.make_circles(n_samples=(m+n), noise=kwargs["noise"], factor=kwargs["factor"])
        v0, v1 = [], []
        for i in range(m+n):
            if y[i] == 0:
                v0.append(x[i])
            else:
                v1.append(x[i])
        v0, v1 = np.array(v0), np.array(v1)
        v = np.concatenate((v0, v1))
    
    elif mode == "rainbow":
        assert "noise" in kwargs.keys() and "cluster_std" in kwargs.keys(), "Noise and cluster_std must be specified for rainbow data"
        x, y = datasets.make_moons(n_samples=(m+n), noise=kwargs["noise"])
        v0 = np.array([x[i] for i in range(len(x)) if y[i] == 0])
        v1, _ = datasets.make_blobs(n_samples=n, n_features=2, centers=1, center_box=(0, 0), cluster_std=kwargs["cluster_std"])
        v = np.concatenate((v0, v1))
    
    elif mode == "concentric":
        assert "noise" in kwargs.keys() and "cluster_std" in kwargs.keys(), "Noise and cluster_std must be specified for concentric data"
        x, y = datasets.make_circles(n_samples=(m+n), noise=kwargs["noise"])
        v0 = np.array([x[i] for i in range(len(x)) if y[i] == 0])
        v1, _ = datasets.make_blobs(n_samples=n, n_features=2, centers=1, center_box=(0, 0), cluster_std=kwargs["cluster_std"])
        v = np.concatenate((v0, v1))
    
    else:
        raise Exception("404: Mode not found")
        
        
    d0 = np.random.uniform(low=0, high=1, size=m)
    d0 /= sum(d0)
    d1 = np.random.uniform(low=0, high=1, size=n)
    d1 /= sum(d1)
    d = np.concatenate((d0, d1))
    
    return v, d

def data_inator(m, n, DIM, mode="clumped", **kwargs):
    
    ###########################################################################
    # Data generation
    v, d = gen_data(m, n, DIM, mode, **kwargs)
    v0, v1 = v[:m], v[m:]
    d0, d1 = d[:m], d[m:]
    
    ###########################################################################
    # EMD (Earth Mover's Distance)
    emd_cost, emd_time = emd_inator(v0, v1, d0, d1)
    
    ###########################################################################
    # Sinkhorn-Knopp
    sinkhorn_cost, sinkhorn_time = sinkhorn_inator(v0, v1, d0, d1)
    
    ###########################################################################
    # HSTOT (Hierarchically Well-Separated Treet Optimal Transport)
    hstot_cost, hstot_time = hstot_inator(v, np.concatenate((d0, -d1)))
    
    return emd_cost, sinkhorn_cost, hstot_cost, emd_time, sinkhorn_time, hstot_time

def graph_inator(NN, mode, vals, names, all_trials_data=None):
    colors = ["black", "#94e5ff", "#ff3961"]
    if len(vals) != len(names):
        raise ValueError(f"'vals' has {len(vals)} series but 'names' has {len(names)} labels.")

    for i, (y_vals, name) in enumerate(zip(vals, names)):
        if len(y_vals) != len(NN):
            raise ValueError(f"Length mismatch: NN has {len(NN)} values, but '{name}' has {len(y_vals)} values.")
        
        plt.errorbar(NN, y_vals, yerr=[np.std(trial_data) for trial_data in all_trials_data[i]], label=name, capsize=2, capthick=0.5, 
                    elinewidth=0.5, color=colors[i], ecolor='lightgray')

    plt.xlabel("Number of points")
    plt.ylabel(mode)
    plt.title(f"{mode} per number of points for {', '.join(names[:-1]) + (', and ' + names[-1] if len(names) > 1 else names[0])}")
    plt.legend()
    plt.grid(True)
    plt.tight_layout()
    plt.savefig(f"fillertextgraph{mode}.png", dpi=1200)
    plt.clf()

def emd_inator(v0, v1, d0, d1):
    emd_time = time.perf_counter()
    M = cdist(v0, v1, metric="euclidean")
    emd_cost = ot.emd2(d0, d1, M, numItermax=10000000)
    emd_time = time.perf_counter() - emd_time
    # print("EMD Complete")
    return emd_cost, emd_time

def sinkhorn_inator(v0, v1, d0, d1):
    sinkhorn_time = time.perf_counter()
    M = cdist(v0, v1, metric="euclidean")
    reg = 0.04 * np.mean(M)
    sinkhorn_cost = ot.sinkhorn2(d0, d1, M, reg, numItermax=1000000000)
    # print(sinkhorn_cost)
    sinkhorn_time = time.perf_counter() - sinkhorn_time
    # print("Sinkhorn Complete")
    return sinkhorn_cost, sinkhorn_time

def hstot_inator(v, d):
    hstot_time = time.perf_counter()
    T, π, κ = hstot.frt(v, d)
    T.algorithm()
    T.calculate_cost(π)
    hstot_cost = T.get_cost()
    hstot_time = time.perf_counter() - hstot_time
    # print("HSTOT Complete")
    return hstot_cost, hstot_time

if __name__ == "__main__":
    if '-i' not in sys.argv:
        main()