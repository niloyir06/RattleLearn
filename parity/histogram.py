"""A slow, plain version of binned trees, forests and boosting, straight from their definitions.

It is written in Python's whole numbers and floats, without looking at how the library does it: it goes through all samples
for each bin of each feature at each node. The library has to give the same bits.
"""

import bisect
import itertools
import math
import struct

import numpy as np

from harness import plain_dot

WORDS = 2**64


def bits(x):
    return struct.unpack(">Q", struct.pack(">d", x))[0]


def of_bits(word):
    return struct.unpack(">d", struct.pack(">Q", word))[0]


def divided(a, b):
    """A quotient as floats have it, where Python would raise an error."""
    with np.errstate(all="ignore"):
        return float(np.float64(a) / np.float64(b))


def mean(values):
    total = 0.0
    for value in values:
        total += value
    return divided(total, len(values))


def plain_total(values, start=0.0):
    for value in values:
        start += value
    return start


# ---- Bins


def between(low, high):
    middle = low * 0.5 + high * 0.5
    return middle if middle < high else low


def cuts_of(column, bins):
    """The column without -0."""
    order = sorted(column, key=lambda x: (math.isnan(x), 0.0 if math.isnan(x) else x))
    levels = [x for i, x in enumerate(order) if i == 0 or not (x == order[i - 1] or (math.isnan(x) and math.isnan(order[i - 1])))]
    if len(levels) <= bins:
        return [between(a, b) for a, b in zip(levels, levels[1:])]
    out = []
    for k in range(1, bins):
        whole, left = divmod((len(order) - 1) * k, bins)
        out.append(between(order[whole], order[whole + (left > 0)]))
    return out


def code_of(x, cuts):
    for bin, cut in enumerate(cuts):
        if x <= cut:
            return bin
    return len(cuts)


# ---- Whole numbers


def scale_for(size):
    if math.isnan(size):
        return 1.0
    exponent = (bits(size) % 2**63) >> 52
    return of_bits((2107 - exponent if 61 < exponent < 2108 else 2046) << 52)


def whole(x, scale):
    """Without what is behind the point, and between the least and the greatest signed word."""
    product = x * scale
    if math.isnan(product):
        return 0
    return max(-(2**63), min(int(max(-1e300, min(product, 1e300))), 2**63 - 1)) % WORDS


def value(word):
    return float(word - WORDS if word >= 2**63 else word)


def mix(x):
    x = (x ^ (x >> 30)) * 0xBF58476D1CE4E5B9 % WORDS
    x = (x ^ (x >> 27)) * 0x94D049BB133111EB % WORDS
    return x ^ (x >> 31)


def key_after(key, step):
    return mix((key + step) % WORDS)


# ---- Trees. A sample is (its codes, its slot, its pull, its weight, how many rows it counts as).


def totals(samples, slots):
    return [sum(pull for _, slot, pull, _, _ in samples if slot == one) % WORDS for one in range(slots)], (
        sum(weight for _, slot, _, weight, _ in samples if slot < slots) % WORDS
    )


def worth(samples, slots, ridge):
    pulls, weight = totals(samples, slots)
    squares = None
    for pull in pulls:
        square = value(pull) * value(pull)
        squares = square if squares is None else squares + square
    return divided(squares or 0.0, value(weight) + ridge)


def best_split(samples, slots, limits, width, key):
    order, base = list(range(width)), key_after(key, 3)
    best = (-math.inf, 0, 0)
    for i in range(width):
        if i >= limits["tries"] and best[0] > -math.inf:
            break
        if limits["mixed"] or limits["tries"] < width:
            j = i + key_after(base, i) % (width - i)
            order[i], order[j] = order[j], order[i]
        feature = order[i]
        here = (-math.inf, 0)
        for bin in sorted({codes[feature] for codes, slot, pull, weight, one in samples if slot < slots and (pull or weight or one)}):
            low = [sample for sample in samples if sample[0][feature] <= bin]
            high = [sample for sample in samples if sample[0][feature] > bin]
            heavy = min(totals(low, slots)[1], totals(high, slots)[1]) >= limits["least"]
            if heavy and min(sum(sample[4] for sample in side if sample[1] < slots) for side in (low, high)) >= limits["rows"]:
                score = worth(low, slots, limits["ridge"]) + worth(high, slots, limits["ridge"])
                if score > here[0]:
                    here = (score, bin)
        if here[0] > best[0]:
            best = (here[0], feature, here[1])
    return best


def share(sample):
    return divided(value(sample[2]), value(sample[3]))


def grow(samples, slots, limits, cuts, depth, key):
    pulls, weight = totals(samples, slots)
    below = value(weight) + limits["ridge"]
    leaf = [0.0 if below == 0 else divided(value(pull), below) * limits["rate"] for pull in pulls]
    is_pure = all(s[1] == samples[0][1] and share(s) == share(samples[0]) for s in samples)
    if depth == 0 or is_pure:
        return leaf
    score, feature, bin = best_split(samples, slots, limits, len(cuts), key)
    if not worth(samples, slots, limits["ridge"]) + limits["gain"] < score:
        return leaf
    low = [sample for sample in samples if sample[0][feature] <= bin]
    high = [sample for sample in samples if sample[0][feature] > bin]
    cut = cuts[feature][bin] if bin < len(cuts[feature]) else 0.0
    return (
        feature, cut,
        grow(low, slots, limits, cuts, depth - 1, key_after(key, 1)),
        grow(high, slots, limits, cuts, depth - 1, key_after(key, 2)),
    )


def leaf_of(tree, row):
    while isinstance(tree, tuple):
        tree = tree[2] if row[tree[0]] <= tree[1] else tree[3]
    return tree


def binned(x, bins):
    x = x + 0.0
    cuts = [cuts_of(list(map(float, column)), bins) for column in x.T]
    codes = [[code_of(row[j], cuts[j]) % 256 for j in range(x.shape[1])] for row in x]
    return cuts, codes


# ---- Forests


def tree_key(seed, i):
    return key_after(mix(seed), i)


def drawn(heavies, size, seed):
    """How often each row is drawn, by whole weights if there are any."""
    random = np.random.RandomState(seed)
    if not heavies:
        return np.bincount([random.randint(size) for _ in range(size)], minlength=size).tolist()
    sums, counts = list(itertools.accumulate(heavies)), [0] * size
    for _ in range(size):
        high, low = (int(word) for word in random.randint(0, 2**32, 2, dtype=np.uint32))
        counts[bisect.bisect_right(sums, (high * 2**32 + low) * sums[-1] // 2**64)] += 1
    return counts


def draw_weights(weights, plan):
    """What the rows weigh for the draws, which is nothing if all weigh the same."""
    heavies = [whole(w, scale_of(weights)) for w in weights]
    return heavies if plan["bootstrap"] and len(set(heavies)) > 1 else []


def forest(x, marks, slots, rate, plan, heavies=()):
    """`marks` has the slot, the pull and the weight of each row. A row counts once, however often it was drawn."""
    cuts, codes = binned(x, plan["bins"])
    limits = dict(least=1, rows=plan["least"], tries=plan["tries"], mixed=True, ridge=0.0, gain=-math.inf, rate=rate)
    trees = []
    for i in range(plan["trees"]):
        key, counts = tree_key(plan["seed"], i), [1] * len(x)
        if plan["bootstrap"]:
            counts = drawn(heavies, len(x), key % 2**32)
        samples = [
            (codes[row], slot, pull * n % WORDS, weight * n % WORDS, 1)
            for row, ((slot, pull, weight), n) in enumerate(zip(marks, counts)) if weight * n % WORDS
        ]
        trees.append(grow(samples, slots, limits, cuts, plan["depth"], key))
    return trees


def farthest(values):
    low, high = min(values), max(values)
    return low if low + high < 0 else high


def scale_of(values):
    return scale_for(float(len(values)) * farthest(values))


def even(weights, size):
    return [1.0] * size if weights is None else weights


def heavy(weights, unit, counted):
    """The weights as whole numbers. If rows are counted, as many digits stay free as the number of rows has."""
    room = 2 ** len(weights).bit_length() if counted else 1
    return [whole(weight, unit / room) * room % WORDS for weight in weights]


def weighed_mean(weights, values):
    return divided(plain_dot(weights, values), plain_total(weights))


def settled(weights, plan):
    """What the rows weigh for the draws, and what they weigh once they are drawn."""
    heavies = draw_weights(weights, plan)
    return heavies, [1.0] * len(weights) if heavies else weights


def tree_weights(weights, plan, i):
    """What each row weighs in tree `i`."""
    heavies, weights = settled(list(map(float, weights)), plan)
    counts = drawn(heavies, len(weights), tree_key(plan["seed"], i) % 2**32) if plan["bootstrap"] else [1] * len(weights)
    return np.array(counts) * np.array(weights)


def class_forest(x, labels, classes, plan, weights=None, make=forest):
    heavies, weights = settled(even(weights, len(x)), plan)
    marks = [(int(label), weight, weight) for label, weight in zip(labels, heavy(weights, scale_of(weights), plan["least"] > 1))]
    return make(x, marks, classes, 1.0, plan, heavies)


def number_forest(x, targets, plan, weights=None, make=forest):
    heavies, weights = settled(even(weights, len(x)), plan)
    base = weighed_mean(weights, targets)
    pulls = [weight * (target - base) for weight, target in zip(weights, targets)]
    scale, unit = scale_of(pulls), scale_of(weights)
    marks = [(0, whole(pull, scale), weight) for pull, weight in zip(pulls, heavy(weights, unit, plan["least"] > 1))]
    return base, make(x, marks, 1, unit / scale, plan, heavies)


# ---- Extremely randomized trees


def random_cut(samples, slots, limits, key, feature):
    """A value between the least and the greatest one, and how good it is to cut there."""
    seen = [sample[0][feature] for sample in samples if not math.isnan(sample[0][feature])]
    if not seen or min(seen) == max(seen):
        return -math.inf, feature, 0.0
    low, high = min(seen), max(seen)
    at = low + (high - low) * ((key_after(key, feature) >> 11) / 2**53)
    if not low <= at < high:
        at = low
    sides = [sample for sample in samples if sample[0][feature] <= at], [sample for sample in samples if not sample[0][feature] <= at]
    if any(totals(side, slots)[1] < 1 or sum(sample[4] for sample in side if sample[1] < slots) < limits["rows"] for side in sides):
        return -math.inf, feature, at
    return worth(sides[0], slots, 0.0) + worth(sides[1], slots, 0.0), feature, at


def grow_extra(samples, slots, limits, width, split, depth, key):
    pulls, weight = totals(samples, slots)
    leaf = [0.0 if value(weight) == 0 else divided(value(pull), value(weight)) * limits["rate"] for pull in pulls]
    is_pure = all(s[1] == samples[0][1] and share(s) == share(samples[0]) for s in samples)
    if depth == 0 or len(samples) < split or is_pure:
        return leaf
    order, best = list(range(width)), (-math.inf, 0, 0.0)
    for i in range(width):
        if i >= limits["tries"] and best[0] > -math.inf:
            break
        j = i + key_after(key_after(key, 3), i) % (width - i)
        order[i], order[j] = order[j], order[i]
        here = random_cut(samples, slots, limits, key_after(key, 4), order[i])
        if here[0] > best[0]:
            best = here
    if best[0] == -math.inf:
        return leaf
    _, feature, at = best
    low, high = [s for s in samples if s[0][feature] <= at], [s for s in samples if not s[0][feature] <= at]
    return (
        feature, at,
        grow_extra(low, slots, limits, width, split, depth - 1, key_after(key, 1)),
        grow_extra(high, slots, limits, width, split, depth - 1, key_after(key, 2)),
    )


def extra_trees(x, marks, slots, rate, plan, heavies=()):
    rows, trees = [list(map(float, row)) for row in x], []
    for i in range(plan["trees"]):
        key, counts = tree_key(plan["seed"], i), [1] * len(x)
        if plan["bootstrap"]:
            counts = drawn(heavies, len(x), key % 2**32)
        samples = [
            (row, slot, pull * n % WORDS, weight * n % WORDS, 1)
            for row, (slot, pull, weight), n in zip(rows, marks, counts) if weight * n % WORDS
        ]
        limits = dict(rows=plan["least"], tries=plan["tries"], rate=rate)
        trees.append(grow_extra(samples, slots, limits, x.shape[1], plan["split"], plan["depth"], key))
    return trees


# ---- Boosting


def next_tree(codes, cuts, pulls, weights, plan, key):
    """If the plan asks for a least number of rows, the weights leave as many digits free as the number of rows has."""
    scale, unit = scale_of(pulls), scale_for(plain_total(weights))
    room = 2 ** len(pulls).bit_length() if plan["rows"] else 1
    limits = dict(
        rows=plan["rows"],
        least=whole(plan["least"], unit) if plan["least"] > 0 else 0, tries=plan["tries"], mixed=False, ridge=plan["ridge"] * unit,
        gain=plan["gain"] * scale / unit * scale, rate=plan["rate"] * unit / scale,
    )
    samples = [
        (codes[i], 0, whole(pull, scale), whole(weight, unit / room) * room % WORDS, int(plan["rows"] > 0))
        for i, (pull, weight) in enumerate(zip(pulls, weights))
    ]
    return grow(samples, 1, limits, cuts, plan["depth"], key)


def boosted(x, targets, base, slopes, plan, shares=None):
    """`slopes` gives the pulls and the weights from the sums so far."""
    cuts, codes = binned(x, plan["bins"])
    sums, trees, shares = [base] * len(x), [], even(shares, len(x))
    for i in range(plan["rounds"]):
        pulls, weights = [[share * x for share, x in zip(shares, xs)] for xs in slopes(targets, sums)]
        trees.append(next_tree(codes, cuts, pulls, weights, plan, key_after(plan["seed"], i)))
        sums = [total + leaf_of(trees[-1], row)[0] for total, row in zip(sums, x)]
    return trees, sums


def many_boosted(x, labels, bases, softmax, plan, shares=None):
    """`softmax` gives the chances for some rows of sums."""
    cuts, codes = binned(x, plan["bins"])
    sums, rounds, shares = [list(bases) for _ in x], [], even(shares, len(x))
    for i in range(plan["rounds"]):
        chances, key = softmax(sums), key_after(plan["seed"], i)
        rounds.append([
            next_tree(codes, cuts, [share * (float(label == k) - p[k]) for share, label, p in zip(shares, labels, chances)],
                      [share * (p[k] * (1.0 - p[k])) for share, p in zip(shares, chances)], plan, key_after(key, k))
            for k in range(len(bases))
        ])
        sums = [[total + leaf_of(tree, row)[0] for total, tree in zip(totals, rounds[-1])] for totals, row in zip(sums, x)]
    return rounds, sums
