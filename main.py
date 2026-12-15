import os
import sys
sys.setrecursionlimit(10000)


def mis_size(adj, verts):
    """Exact maximum independent set size for the induced subgraph on verts.

    adj[v] is a bitmask of neighbours.  Leaf/isolated reductions first, then
    a Tomita-style maximum-clique search on the complement graph with a
    greedy colouring bound.
    """
    # Reduction loop: an isolated vertex is always taken; a leaf can always
    # be taken instead of its only neighbour.
    taken = 0
    alive = verts
    while alive:
        reduced = False
        m = alive
        while m:
            lsb = m & -m
            m ^= lsb
            if not alive & lsb:
                continue
            v = lsb.bit_length() - 1
            nb = adj[v] & alive
            if nb == 0:
                taken += 1
                alive ^= lsb
                reduced = True
            elif nb & (nb - 1) == 0:
                taken += 1
                alive &= ~(lsb | nb)
                reduced = True
        if not reduced:
            break
    if not alive:
        return taken

    vs = []
    m = alive
    while m:
        lsb = m & -m
        vs.append(lsb.bit_length() - 1)
        m ^= lsb
    # Order by degree inside the remaining graph, sparsest first: those are
    # the densest vertices of the complement, which colours best.
    vs.sort(key=lambda v: (adj[v] & alive).bit_count())
    idx = {v: i for i, v in enumerate(vs)}
    n = len(vs)
    # Complement adjacency (excluding self), reindexed 0..n-1.
    cadj = [0] * n
    full = (1 << n) - 1
    for i, v in enumerate(vs):
        nb = adj[v] & alive
        mask = 0
        mm = nb
        while mm:
            lsb = mm & -mm
            mask |= 1 << idx[lsb.bit_length() - 1]
            mm ^= lsb
        cadj[i] = full & ~mask & ~(1 << i)

    best = 0
    # Greedy independent set for a starting incumbent.
    cand = full
    greedy = 0
    while cand:
        # pick the vertex of smallest original degree still available
        pick = -1
        pick_deg = 999
        mm = cand
        while mm:
            lsb = mm & -mm
            i = lsb.bit_length() - 1
            mm ^= lsb
            d = (adj[vs[i]] & alive).bit_count()
            if d < pick_deg:
                pick_deg = d
                pick = i
        greedy += 1
        cand &= cadj[pick]
    best = greedy

    def colour_sort(p):
        """Greedy colouring of complement graph on candidate mask p.

        Returns (order, bounds): vertices in order, bounds[i] = colour
        number of order[i] (an upper bound on clique growth from there).
        """
        order = []
        bounds = []
        colour = 0
        rest = p
        while rest:
            colour += 1
            avail = rest
            while avail:
                lsb = avail & -avail
                v = lsb.bit_length() - 1
                order.append(v)
                bounds.append(colour)
                rest ^= lsb
                avail ^= lsb
                avail &= ~cadj[v]
        return order, bounds

    def expand(size, p):
        nonlocal best
        order, bounds = colour_sort(p)
        for i in range(len(order) - 1, -1, -1):
            if size + bounds[i] <= best:
                return
            v = order[i]
            new_p = p & cadj[v]
            if new_p:
                expand(size + 1, new_p)
            elif size + 1 > best:
                best = size + 1
            p ^= 1 << v

    expand(0, full)
    return taken + best


def cover_size(n, adj):
    alive = 0
    total_vertices = 0
    for v in range(n):
        if adj[v]:
            alive |= 1 << v
            total_vertices += 1
    if not alive:
        return 0
    # Solve each connected component separately.
    mis = 0
    rest = alive
    while rest:
        seed = rest & -rest
        comp = 0
        frontier = seed
        while frontier:
            comp |= frontier
            nxt = 0
            mm = frontier
            while mm:
                lsb = mm & -mm
                nxt |= adj[lsb.bit_length() - 1]
                mm ^= lsb
            frontier = nxt & rest & ~comp
        rest &= ~comp
        mis += mis_size(adj, comp)
    return total_vertices - mis


def main():
    in_dir = os.environ.get("MAKEFUN_INPUT_DIR", "/input")
    out_dir = os.environ.get("MAKEFUN_OUTPUT_DIR", "/output")
    names = [f for f in os.listdir(in_dir) if f.endswith(".in")]
    names.sort()
    for name in names:
        with open(os.path.join(in_dir, name), "rb") as fh:
            data = list(map(int, fh.read().split()))
        pos = 0
        answers = []
        if data:
            t = data[0]
            pos = 1
            for _ in range(t):
                n = data[pos]
                m = data[pos + 1]
                pos += 2
                adj = [0] * n
                for _ in range(m):
                    u = data[pos]
                    v = data[pos + 1]
                    pos += 2
                    adj[u] |= 1 << v
                    adj[v] |= 1 << u
                answers.append(str(cover_size(n, adj)))
        os.makedirs(out_dir, exist_ok=True)
        out_name = name[:-3] + ".out"
        with open(os.path.join(out_dir, out_name), "w") as fh:
            fh.write("\n".join(answers))
            if answers:
                fh.write("\n")


if __name__ == "__main__":
    main()
