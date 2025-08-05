import numpy as np
import math
from Tree import Tree
from scipy.spatial import ConvexHull

SEED = 13518057

def maxi(points):
    """
    Computes the maximum distance between two points in the point cloud POINTS
    """
    if len(points) < 2:
        return 0.0
    if len(points) == 2:
        return np.linalg.norm(points[0] - points[1])

    hull = ConvexHull(points)
    hull_points = points[hull.vertices]

    n = len(hull_points)
    max_dist = 0.0
    j = 1
    for i in range(n):
        while True:
            d1 = np.linalg.norm(hull_points[i] - hull_points[j])
            d2 = np.linalg.norm(hull_points[i] - hull_points[(j + 1) % n])
            if d2 > d1:
                j = (j + 1) % n
            else:
                break
        max_dist = max(max_dist, np.linalg.norm(hull_points[i] - hull_points[j]))
    return max_dist

def mini(points):
    """
    Computes the maximum distance between two points in the point cloud POINTS
    """
    points = np.array(points)
    px = points[np.argsort(points[:, 0])]
    py = points[np.argsort(points[:, 1])]

    def recur(px, py):
        n = len(px)
        if n <= 3:
            min_dist = float('inf')
            for i in range(n):
                for j in range(i + 1, n):
                    min_dist = min(min_dist, np.linalg.norm(px[i] - px[j]))
            return min_dist

        mid = n // 2
        midpoint = px[mid][0]
        Qx, Rx = px[:mid], px[mid:]
        Qy, Ry = [], []
        for point in py:
            if point[0] <= midpoint:
                Qy.append(point)
            else:
                Ry.append(point)

        d1 = recur(Qx, Qy)
        d2 = recur(Rx, Ry)
        d = min(d1, d2)

        strip = [p for p in py if abs(p[0] - midpoint) < d]
        for i in range(len(strip)):
            for j in range(i + 1, min(i + 7, len(strip))):
                d = min(d, np.linalg.norm(strip[i] - strip[j]))
        return d

    return recur(px, py)

def frt(v, d):
    """
    Takes a point cloud V and computes the corresponding FRT embedding with visualization
    """
    n = len(v)
    
    maxd = maxi(v)
    mind = mini(v)
    
    log2_Δ = math.ceil(math.log2(maxd/mind))
    r = np.random.uniform(mind/2, mind, 1)[0] * math.pow(2, log2_Δ)
    
    permutation = np.arange(n)
    np.random.shuffle(permutation)
    π = v[permutation]
    κ = d[permutation]

    levels = []
    currlocs = {}

    root = Tree(set(range(n)), d=0)
    levels.append({root})

    for i in range(n):
        currlocs[i] = root
    
    for i in range(log2_Δ, 0, -1):
        has_non_singleton = False
        r /= 2
        nextlevel = set()
        nextcurrlocs = {}
        used = set()

        for tree in levels[-1]:
            if len(tree.label) == 1:
                continue
            has_non_singleton = True

            label_indices = list(tree.label)

            for j in label_indices:
                if j in used:
                    continue
                
                b_indices = np.flatnonzero(np.linalg.norm(π - π[j], axis=1) <= r)
                b_in_label = [p_idx for p_idx in b_indices if p_idx in tree.label and p_idx not in used]

                if not b_in_label:
                    continue

                # Assign cost
                if len(b_in_label) == 1:
                    pt_idx = b_in_label[0]
                    weight = κ[pt_idx]
                else:
                    weight = 0

                child = Tree(set(b_in_label), d=weight)
                child.parent = tree
                tree.branches.append(child)
                nextlevel.add(child)

                for pt in b_in_label:
                    nextcurrlocs[pt] = child
                    used.add(pt)

        currlocs = nextcurrlocs
        levels.append(nextlevel)
        i -= 1

    return root, π, κ

def gen_data(n, dim):
    v0 = np.random.uniform(low=-10*n, high=10*n, size=(n, dim))
    v1 = np.random.uniform(low=-10*n, high=10*n, size=(n, dim))
    
    d0 = np.random.uniform(low=0, high=1, size=n)
    d0 /= sum(d0)
    d1 = np.random.uniform(low=0, high=1, size=n)
    d1 /= sum(d1)
    
    v = np.concatenate((v0, v1))
    d = np.concatenate((d0, d1))
    
    return v, d

def main():
    np.random.seed(SEED)
    n = 32
    dim = 2
    v, d = gen_data(n, dim)
    d[n:] *= -1
    T, π, κ = frt(v, d)
    with open("before.txt", 'w') as fin:
        fin.write(T.__str__())
    T.algorithm()
    with open("after.txt", 'w') as fout:
        fout.write(T.__str__())
    T.calculate_cost(π)
    print(T.get_cost())
    T.display(y_spacing=3.0)

if __name__ == "__main__":
    main()