import numpy as np
import matplotlib.pyplot as plt
import time
import ot
from scipy.spatial.distance import cdist
from sklearn import datasets
import os, sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from graphing import gen_data, graph_inator
import hstot
import tracemalloc

DIM = 2
SEED = 13518057
MN = [(n, n) for n in range(1, 4102, 50)]
TRIALS = 2
np.random.seed(SEED)
fin = open("timing.txt", 'w')

def main():
    
    ###########################################################################
    # Data Structures
    spaces = {"emd": [], "sinkhorn": [], "hstot": []}
    # Add data structures for storing all trials
    spaces_all_trials = {"emd": [], "sinkhorn": [], "hstot": []}

    ###########################################################################
    # Data Collection
    for ni in range(len(MN)):
        # Store all trials for this point count
        trial_spaces = {"emd": [], "sinkhorn": [], "hstot": []}
        
        for trial in range(TRIALS):
            print(f"--------------------------------------------------------------------------------")
            print(f"Collecting space for {sum(MN[ni])} points... (Trial {trial + 1}/{TRIALS})")
            emd_peak, sinkhorn_peak, hstot_peak = data_memory_inator(MN[ni][0], MN[ni][1], DIM, mode="clumped")
            
            trial_spaces["emd"].append(emd_peak)
            trial_spaces["sinkhorn"].append(sinkhorn_peak)
            trial_spaces["hstot"].append(hstot_peak)
        
        for s in ["emd", "sinkhorn", "hstot"]:
            spaces[s].append(np.mean(trial_spaces[s]))
            spaces_all_trials[s].append(trial_spaces[s])

    ###########################################################################
    # N vs Time Graph
    graph_inator([sum(x) for x in MN], "Space (MB)", 
                 [spaces["emd"], spaces["sinkhorn"], spaces["hstot"]], 
                 ["EMD", "Sinkhorn", "HSTOT"],
                 [spaces_all_trials["emd"], spaces_all_trials["sinkhorn"], spaces_all_trials["hstot"]])

def data_memory_inator(m, n, DIM, mode="clumped", **kwargs):
    
    ###########################################################################
    # Data generation
    v, d = gen_data(m, n, DIM, mode, **kwargs)
    v0, v1 = v[:m], v[m:]
    d0, d1 = d[:m], d[m:]
    
    ###########################################################################
    # EMD (Earth Mover's Distance)
    emd_peak = emd_memory_inator(v0, v1, d0, d1)
    
    ###########################################################################
    # Sinkhorn-Knopp
    sinkhorn_peak = sinkhorn_memory_inator(v0, v1, d0, d1)
    
    ###########################################################################
    # HSTOT (Hierarchically Well-Separated Treet Optimal Transport)
    hstot_peak = hstot_memory_inator(v, np.concatenate((d0, -d1)))
    
    return emd_peak, sinkhorn_peak, hstot_peak

def emd_memory_inator(v0, v1, d0, d1):
    tracemalloc.start()
    emd_time = time.perf_counter()
    M = cdist(v0, v1, metric="euclidean")
    emd_peak = ot.emd2(d0, d1, M, numItermax=10000000)
    emd_time = time.perf_counter() - emd_time
    current, peak = tracemalloc.get_traced_memory()
    tracemalloc.stop()
    return peak / 1024**2

def sinkhorn_memory_inator(v0, v1, d0, d1):
    tracemalloc.start()
    sinkhorn_time = time.perf_counter()
    M = cdist(v0, v1, metric="euclidean")
    reg = 0.04 * np.mean(M)
    sinkhorn_cost = ot.sinkhorn2(d0, d1, M, reg, numItermax=1000000000)
    sinkhorn_time = time.perf_counter() - sinkhorn_time
    current, peak = tracemalloc.get_traced_memory()
    tracemalloc.stop()
    return peak / 1024**2

def hstot_memory_inator(v, d):
    tracemalloc.start()
    hstot_time = time.perf_counter()
    T, π, κ = hstot.frt(v, d)
    T.algorithm()
    T.calculate_cost(π)
    hstot_cost = T.get_cost()
    hstot_time = time.perf_counter() - hstot_time
    current, peak = tracemalloc.get_traced_memory()
    tracemalloc.stop()
    return peak / 1024**2

if __name__ == "__main__":
    if '-i' not in sys.argv:
        main()