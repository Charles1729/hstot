import numpy as np
import matplotlib.pylab as pl
import matplotlib.patches as patches
import math
from Tree import Tree
from scipy.spatial import ConvexHull
from sklearn import datasets
import time

np.random.seed(781729)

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
    Computes the minimum distance between two points in the point cloud POINTS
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

def frt(v, d, n):
    """
    Takes a point cloud V and computes the corresponding FRT embedding with visualization.
    This version incorporates the core logic from hstot.py for tree construction.
    """
    num_points = len(v)
    
    # Handle the edge case of a single point
    if num_points <= 1:
        root = Tree(set(range(num_points)), d=0)
        return root, v, d

    maxd = maxi(v)
    mind = mini(v)
    
    # Handle the edge case where all points are colocated
    if mind == 0.0:
        root = Tree(set(range(num_points)), d=0)
        return root, v, d

    log2_Δ = math.ceil(math.log2(maxd/mind))
    r = np.random.uniform(mind/2, mind, 1)[0] * math.pow(2, log2_Δ)
    
    permutation = np.arange(num_points)
    np.random.shuffle(permutation)
    π = v[permutation]
    κ = d[permutation]

    levels = []
    currlocs = {}

    root = Tree(set(range(num_points)), d=0)
    levels.append({root})

    for i in range(num_points):
        currlocs[i] = root
    
    # For visualization
    fig, ax = pl.subplots(1, 1, figsize=(12, 10))
    circles_by_level = {}
    colors = pl.cm.viridis(np.linspace(0, 1, log2_Δ + 1))
    
    current_level = 0
    for i in range(log2_Δ, 0, -1):
        r /= 2
        nextlevel = set()
        nextcurrlocs = {}
        used = set()
        
        if current_level not in circles_by_level:
            circles_by_level[current_level] = []
        
        for tree in levels[-1]:
            if len(tree.label) == 1:
                continue

            label_indices = list(tree.label)

            for j in label_indices:
                if j in used:
                    continue
                
                b_indices = np.flatnonzero(np.linalg.norm(π - π[j], axis=1) <= r)
                b_in_label = [p_idx for p_idx in b_indices if p_idx in tree.label and p_idx not in used]

                if not b_in_label:
                    continue

                # Store circle info for visualization
                circle_info = {
                    'center': π[j],
                    'radius': r,
                    'color': colors[current_level],
                    'level': current_level,
                    'points_in_ball': b_in_label.copy()
                }
                circles_by_level[current_level].append(circle_info)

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

        if not nextlevel: # No new children were created
            break

        currlocs = nextcurrlocs
        levels.append(nextlevel)
        current_level += 1
    
    _draw_frt_visualization(ax, circles_by_level, π, v, n)
    
    return root, π, κ

def _draw_frt_visualization(ax, circles_by_level, π, v, n):
    """
    Helper function to draw the FRT visualization.
    This version plots all circles generated by the algorithm.
    """
    # Draw circles from largest radius to smallest (level 0, 1, 2...).
    # This ensures smaller circles are drawn on top of larger ones.
    sorted_levels = sorted(circles_by_level.keys())
    labeled_levels = set()
    
    for level in sorted_levels:
        for circle_info in circles_by_level[level]:
            center = circle_info['center']
            radius = circle_info['radius']
            color = circle_info['color']
            
            # Add a label for the first circle of each level
            label = f'Level {level} (r={radius:.2f})' if level not in labeled_levels else ""
            if level not in labeled_levels:
                labeled_levels.add(level)
                
            circle = patches.Circle((center[0], center[1]), radius,
                                    linewidth=1.5, edgecolor="black", facecolor=color, alpha=0.4,
                                    label=label)
            ax.add_patch(circle)

    # Plot points
    p0 = v[:n]
    p1 = v[n:]
    ax.plot(p0[:, 0], p0[:, 1], "P", color="blue", label="source", markersize=8, markeredgewidth=1, markeredgecolor='black')
    ax.plot(p1[:, 0], p1[:, 1], "X", color="red", label="target", markersize=8, markeredgewidth=1, markeredgecolor='black')

    ax.set_aspect('equal')
    ax.grid(True, alpha=0.3)
    ax.legend(loc='upper right', bbox_to_anchor=(1.25, 1))
    ax.set_title("FRT Clustering Visualization")
    ax.set_xlabel("X coordinate")
    ax.set_ylabel("Y coordinate")
    pl.tight_layout()
    pl.draw()
    pl.savefig(f"graph{time.time()}.png", dpi=1200)

###############################################################################
###############################################################################
###############################################################################

def main():
    n = 8 # Increased n for a more interesting visualization
    dim = 2
    
    # Using make_moons for a structured point set
    x, y = datasets.make_moons(n_samples=2*n, noise=0.1, random_state=np.random.randint(1000))
    v0, v1 = [], []
    for i in range(2*n):
        if y[i] == 0:
            v0.append(x[i])
        else:
            v1.append(x[i])
    v0, v1 = np.array(v0), np.array(v1)
    
    # Assigning weights
    d0 = np.random.uniform(low=0, high=1, size=n)
    d0 /= sum(d0)
    d1 = np.random.uniform(low=-1, high=0, size=n)
    d1 /= -sum(d1)
    
    v = np.concatenate((v0, v1))
    d = np.concatenate((d0, d1))
    
    ################################################
    
    T, π, κ = frt(v, d, n)
    
    with open("before.txt", 'w') as fin:
        fin.write(T.__str__())
    
    T.algorithm()
    
    with open("after.txt", 'w') as fout:
        fout.write(T.__str__())

    T.calculate_cost(π)
    print(f"Final Cost: {T.get_cost()}")

    # Show the clustering visualization
    pl.show()
    # T.display(y_spacing=2.0)


if __name__ == "__main__":
    main()
