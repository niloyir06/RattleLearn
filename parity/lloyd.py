"""One round of k-means by the plainest code, as `renewed` in `cluster/specs/Lib.antt` and `weighed_means/specs/Lib.antt` say it."""

import numpy as np

from harness import plain_distance, plain_sum


def one_round(rows, centers, weights=None):
    """The new centers, and how many clusters had no rows. Without weights, each row weighs 1."""
    rows, centers = [list(map(float, row)) for row in rows], [list(map(float, center)) for center in centers]
    weights = [1.0] * len(rows) if weights is None else [float(weight) for weight in weights]
    owners = [int(np.argmin([plain_distance(row, center) for center in centers])) for row in rows]

    def means(size):
        """Each sum adds up so many rows at a time, and then these sums."""
        def total(cluster, of):
            return plain_sum(plain_sum(of(i) for i in range(at, min(at + size, len(rows))) if owners[i] == cluster) for at in range(0, len(rows), size))
        heavy = [total(c, lambda i: weights[i]) for c in range(len(centers))]
        moved = [[total(c, lambda i: weights[i] * rows[i][j]) / heavy[c] if 0 < heavy[c] else x for j, x in enumerate(center)] for c, center in enumerate(centers)]
        return moved, [c for c, weight in enumerate(heavy) if not 0 < weight]

    moved, bare = means(1024)
    if not bare:
        return moved, 0
    # The farthest row of all goes to the first cluster without rows, the next one to the second, and so on.
    far = [plain_distance(row, centers[owner]) if 0 < weight else 0.0 for row, owner, weight in zip(rows, owners, weights)]
    for cluster in bare:
        place = int(np.argmax(far))
        if not 0 < far[place]:
            break
        owners[place], far[place] = cluster, 0.0
    return means(len(rows))[0], len(bare)


def rounds_of(rows, centers, rounds, weights=None, limit=0.0):
    """The centers after so many rounds, or after the first that moves them by no more than `limit`."""
    for _ in range(rounds):
        before, (centers, _) = centers, one_round(rows, centers, weights)
        if plain_sum(plain_distance(new, old) for new, old in zip(centers, before)) <= limit:
            break
    return centers
