import numpy as np
from display import display

class Tree(object):
    def __init__(self, label, d=0, p=0, c=0, branches=[]):
        for b in branches:
            assert isinstance(b, Tree)
        self.label = label
        self.branches = list(branches)
        self.difference = d
        self.flow_prop = p
        self.parent = None
        self.cost = c

    def is_leaf(self):
        return not self.branches

    def map(self, fn):
        self.label = fn(self.label)
        for b in self.branches:
            b.map(fn)

    def algorithm(self):
        # this is redundant
        for b in self.branches:
            b.algorithm()
        
        if self.branches:
            nₜ = 0
            nₛ = 0
            for b in self.branches:
                self.difference += b.difference
                if b.difference > 0:
                    nₛ += 1
                else:
                    nₜ += 1
            if nₜ == 0:
                self.flow_prop = 0.0
            if nₛ == 0:
                self.flow_prop = float('nan')
            elif self.difference > 0:
                self.flow_prop = 1 / nₛ
            else:
                self.flow_prop = 1 / nₜ
    """          
    def avg_dist(self, tree, p, π):
        sum = 0
        num = 0
        for child in tree.branches:
            if (tree.difference < 0 and child.difference < 0) or (tree.difference > 0 and child.difference > 0):
                num += 1
                if child.branches:
                    sum += self.avg_dist(child, p, π)
                else:
                    sum += np.linalg.norm(π[p.label[0]] - π[child.label[0]])
        return (sum / num) if num != 0 else 0
    
    def avg_tree_dist(self, tree1, tree2, π):
        sum = 0
        num = 0
        for child in tree1.branches:
            if (tree1.difference < 0 and child.difference < 0) or (tree1.difference > 0 and child.difference > 0):
                num += 1
                if child.branches:
                    sum += self.avg_tree_dist(tree2, child, π)
                else:
                    sum += self.avg_dist(tree2, child, π)
        return (sum / num) if num != 0 else 0

    def push_mass(self, mass, source):
        if not self.branches:
            if source:
                self.difference -= mass
            else:
                self.difference += mass
            return

        eligible = [b for b in self.branches if (b.difference > 0 if source else b.difference < 0)]
        total = sum(abs(b.difference) for b in eligible)

        for b in eligible:
            portion = mass * abs(b.difference) / total if total != 0 else 0
            b.push_mass(portion, source)
    """

    def push_mass(self, mass, source, point, π):
        if not self.branches:
            if source:
                self.difference -= mass
            else:
                self.difference += mass
            return
        
        eligible = [b for b in self.branches if (b.difference > 0 if source else b.difference < 0)]
        total = sum(abs(b.difference) for b in eligible)

        for b in eligible:
            portion = mass * abs(b.difference) / total if total != 0 else 0
            self.cost += np.linalg.norm(π[list(point.label)[0]] - π[list(b.label)[0]]) * portion # this adds to the child not the parent but i think this works better because you don't have to pass the parent
            b.push_mass(portion, source, point, π)
    
    def update_difference(self):
        if not self.branches:
            return self.difference
        self.difference = sum(b.update_difference() for b in self.branches)
        return self.difference
    
    def push_mass_between(self, p1, p2, mass, π):
        deferred_pushes = []
        cost = self._collect_pushes(p1, p2, mass, π, deferred_pushes)

        # Perform all deferred pushes
        for a, b, m in deferred_pushes:
            if not a.branches:
                a.difference -= m
            else:
                a.push_mass(m, True, b, π)

            if not b.branches:
                b.difference += m
            else:
                b.push_mass(m, False, a, π)

        return cost

    def _collect_pushes(self, p1, p2, mass, π, deferred_pushes):
        if not p1.branches and not p2.branches:
            deferred_pushes.append((p1, p2, mass))
            return np.linalg.norm(π[list(p1.label)[0]] - π[list(p2.label)[0]]) * mass

        elif not p1.branches:
            eligible = [b for b in p2.branches if b.difference < 0]
            total = sum(-b.difference for b in eligible)
            cost = 0
            for b in eligible:
                t_prop = -b.difference / total if total != 0 else 0
                portion = mass * t_prop
                cost += self._collect_pushes(p1, b, portion, π, deferred_pushes)
            return cost

        elif not p2.branches:
            eligible = [b for b in p1.branches if b.difference > 0]
            total = sum(b.difference for b in eligible)
            cost = 0
            for b in eligible:
                s_prop = b.difference / total if total != 0 else 0
                portion = mass * s_prop
                cost += self._collect_pushes(b, p2, portion, π, deferred_pushes)
            return cost

        else:
            s_eligible = [b for b in p1.branches if b.difference > 0]
            t_eligible = [b for b in p2.branches if b.difference < 0]
            s_total = sum(b.difference for b in s_eligible)
            t_total = sum(-b.difference for b in t_eligible)
            cost = 0

            for s in s_eligible:
                s_prop = s.difference / s_total if s_total != 0 else 0
                for t in t_eligible:
                    t_prop = -t.difference / t_total if t_total != 0 else 0
                    portion = mass * s_prop * t_prop
                    cost += self._collect_pushes(s, t, portion, π, deferred_pushes)
            return cost

    def calculate_cost(self, π):
        if self.branches:
            tp = []
            sp = []
            for b in self.branches:
                b.calculate_cost(π)
                if b.difference > 0:
                    sp.append(b)
                elif b.difference < 0:
                    tp.append(b)

            source_weights = [s.difference for s in sp]
            target_weights = [-t.difference for t in tp]
            source_total = sum(source_weights)
            target_total = sum(target_weights)
            total_mass = min(source_total, target_total)

            deferred_pushes = []

            for p1 in sp:
                for p2 in tp:
                    src_prop = p1.difference / source_total
                    tgt_prop = -p2.difference / target_total
                    mass = total_mass * src_prop * tgt_prop

                    deferred_pushes.append((p1, p2, mass))

            for p1, p2, mass in deferred_pushes:
                if not p1.branches and not p2.branches:
                    self.cost += np.linalg.norm(π[list(p1.label)[0]] - π[list(p2.label)[0]]) * mass
                    p1.difference -= mass
                    p2.difference += mass
                elif p1.branches and not p2.branches:
                    p2.difference += mass
                    p1.push_mass(mass, True, p2, π)
                elif p2.branches and not p1.branches:
                    p1.difference -= mass
                    p2.push_mass(mass, False, p1, π)
                else:
                    cost = self.push_mass_between(p1, p2, mass, π)
                    self.cost += cost

            for b in self.branches:
                b.update_difference()

    def get_cost(self):
        total_cost = self.cost
        for b in self.branches:
            total_cost += b.get_cost()
        return total_cost
            
    def append(self, leaf_label, child, layer, top):
        if layer != top-1:
            for b in self.branches:
                b.append(leaf_label, child, layer+1, top)
            return
        try:
            if np.array_equal(self.label, leaf_label):
                self.branches.append(child)
                return
        except:
            if self.label == leaf_label:
                self.branches.append(child)
                return

    def __contains__(self, e):
        if self.label == e:
            return True
        for b in self.branches:
            if e in b:
                return True
        return False

    def __repr__(self):
        if self.branches:
            branch_str = ', ' + repr(self.branches)
        else:
            branch_str = ''
        return 'Tree({0}{1})'.format(self.label, branch_str)

    def __str__(self):
        def print_tree(t, indent=0):
            # tree_str = ' |   ' * indent + str(t.label) + f" -- {len(t.label)}" + " | d: " + str(t.difference) + " | p: " + str(t.flow_prop) + "\n"
            if t.is_leaf():
                tree_str = ' >---' * indent + str(t.label) + " | d: " + str(t.difference) + " | p: " + str(t.flow_prop) + "\n"
            else:
                tree_str = ' |   ' * indent + str(t.label) + " | d: " + str(t.difference) + " | p: " + str(t.flow_prop) + " | c: " + str(t.cost) + "\n"
            
            for b in t.branches:
                tree_str += print_tree(b, indent + 1)
            return tree_str
        return print_tree(self).rstrip()

Tree.display = display