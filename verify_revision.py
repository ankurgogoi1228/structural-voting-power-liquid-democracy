#!/usr/bin/env python3
"""Structural Voting Power in Liquid Democracy. Exact numerical replication.

    python verify_revision.py             # examples, tables and network families
    python verify_revision.py --axioms    # also run the finite checks in Appendix A

Requires Python 3.10 or later and only the standard library. No input files.
Graph tuples use zero-based positions. A proxy of -1 means a direct voter.
For example, (1, 2, 3, -1) represents the paper's path 1 -> 2 -> 3 -> 4.
Bit i of a coalition mask represents position i. Printed labels match the paper.
The finite checks supplement the proofs. They do not prove the general results.
"""

import argparse
from fractions import Fraction
from functools import lru_cache
from itertools import combinations, permutations, product
from math import comb, factorial


def prune(graph, types):
    """Keep precisely the delegations between voters with opposite records."""
    if not graph or len(graph) != len(types):
        raise ValueError("Supply one recorded preference per voter.")
    if any(j < -1 or j >= len(graph) for j in graph):
        raise ValueError("A proxy must be a voter index or -1.")
    return tuple(j if j != -1 and types[i] != types[j] else -1
                 for i, j in enumerate(graph))


@lru_cache(maxsize=4096)
def terminal_paths(graph):
    """Return each complete path as a mask, or zero if it enters a cycle."""
    result = []
    if any(j < -1 or j >= len(graph) for j in graph):
        raise ValueError("A proxy must be a voter index or -1.")
    for start in range(len(graph)):
        seen = 0
        vertex = start
        while vertex != -1 and not seen & (1 << vertex):
            seen |= 1 << vertex
            vertex = graph[vertex]
        result.append(seen if vertex == -1 else 0)
    return tuple(result)


def weights_for(graph):
    """U_H(S) for every S. A ballot must reach a sink without leaving S."""
    paths = terminal_paths(tuple(graph))
    return tuple(sum(1 for path in paths if path and (s & path) == path)
                 for s in range(1 << len(graph)))


def ballot_counts(forest):
    """tau_H(j) counts paths through j, including j's own path."""
    paths = terminal_paths(tuple(forest))
    if 0 in paths:
        raise ValueError("Ballot counts here require a forest.")
    return tuple(sum(bool(path & (1 << j)) for path in paths)
                 for j in range(len(forest)))


def swing_predecessors(wins, voter):
    bit = 1 << voter
    return (s for s, won in enumerate(wins)
            if not s & bit and not won and wins[s | bit])


def swings_from_winners(n, wins):
    """Row i, column s counts voter i's swing coalitions of size s."""
    counts = [[0] * n for _ in range(n)]
    for i in range(n):
        for s in swing_predecessors(wins, i):
            counts[i][s.bit_count()] += 1
    return counts


def shares(counts):
    """Weight each individual predecessor set by s! (n-s-1)! / n!."""
    n = len(counts)
    probabilities = [Fraction(1, n * comb(n - 1, s)) for s in range(n)]
    return [sum(c * p for c, p in zip(row, probabilities)) for row in counts]


def game(graph, quota=None):
    """Compute all coalition weights, winning indicators, swings and shares."""
    n = len(graph)
    q = n // 2 + 1 if quota is None else quota
    if not 1 <= q <= n:
        raise ValueError("The quota must lie between 1 and n.")
    weights = weights_for(graph)
    wins = tuple(w >= q for w in weights)
    counts = swings_from_winners(n, wins)
    power = shares(counts)
    assert sum(power) == int(wins[-1])
    return weights, wins, counts, power


def order_check(graph, quota):
    """Independent check for small examples, using orders and sink-first delivery."""
    n = len(graph)
    delivered = []
    for s in range(1 << n):
        active = set()
        while True:
            before = len(active)
            for i, proxy in enumerate(graph):
                if s & (1 << i) and (proxy == -1 or proxy in active):
                    active.add(i)
            if len(active) == before:
                break
        delivered.append(len(active))
    pivots = [0] * n
    for order in permutations(range(n)):
        s = 0
        for i in order:
            s |= 1 << i
            if delivered[s] >= quota:
                pivots[i] += 1
                break
    return tuple(delivered), [Fraction(count, factorial(n)) for count in pivots]


def permission_shares(parents, quota):
    """Specialize the permission-value dividend formula to the quota game."""
    paths = terminal_paths(tuple(parents))
    if 0 in paths:
        raise ValueError("The permission formula requires a forest.")
    n = len(parents)
    authorizing_set = [0] * (1 << n)
    dividends = {}
    for coalition in range(1, 1 << n):
        bit = coalition & -coalition
        voter = bit.bit_length() - 1
        required = authorizing_set[coalition ^ bit] | paths[voter]
        authorizing_set[coalition] = required
        size = coalition.bit_count()
        if size >= quota:
            dividend = (-1) ** (size - quota) * comb(size - 1, quota - 1)
            dividends[required] = dividends.get(required, 0) + dividend
    result = [Fraction(0)] * n
    for required, dividend in dividends.items():
        share = Fraction(dividend, required.bit_count())
        for voter in range(n):
            if required & (1 << voter):
                result[voter] += share
    return result


def ordinary_share(required, ordinary, threshold):
    """Share of a non-veto voter in the two-class comparison in Appendix B."""
    if threshold == 0:
        return Fraction(0)
    swings = comb(ordinary - 1, threshold - 1)
    return Fraction(swings * factorial(required + threshold - 1) * factorial(ordinary - threshold),
                    factorial(required + ordinary))


def vector(values):
    return "(" + ", ".join(map(str, values)) + ")"


def examples():
    """Reproduce the worked examples and the tables in Appendices C to E."""
    star = (-1, 0, 0, 0, 0, 0)
    path = (1, 2, -1)
    chain = (1, 2, 3, -1)
    split = prune(chain, "YYNY")
    middle = (2, 2, 3, -1)
    double = (4, 4, 5, 5, -1, -1)
    tree = (4, 4, 5, 5, 6, 6, -1)
    networks = [
        ("Star", star), ("Alternating path", path), ("Split path", split),
        ("Middleman", middle), ("Two-component star", double),
        ("Two-level tree", tree),
    ]
    print("Section 3. Ballot counts and Shapley-Shubik shares")
    print("The star starts with voter 0. Other examples start with voter 1.")
    results = {}
    for name, graph in networks:
        q = len(graph) // 2 + 1
        weights, wins, counts, power = game(graph)
        assert (weights, power) == order_check(graph, q), name
        results[graph] = weights, wins, counts, power
        print(f"{name} (q={q})\n  tau = {vector(ballot_counts(graph))}"
              f"\n  phi = {vector(power)}")

    print("\nAppendix C. Four voters, quota 3")
    print("Coalition     Split path   Middleman   Outcome")
    left, wins, _, power = results[split]
    right, other_wins, _, other_power = results[middle]
    assert wins == other_wins and left != right
    assert power == other_power == [Fraction(1, 12)] * 2 + [Fraction(5, 12)] * 2
    assert {s for s, won in enumerate(wins) if won} == {0b1101, 0b1110, 0b1111}
    assert [set(swing_predecessors(wins, i)) for i in range(4)] == [
        {12}, {12}, {9, 10, 11}, {5, 6, 7}]
    for size in range(5):
        for voters in combinations(range(1, 5), size):
            s = sum(1 << (v - 1) for v in voters)
            label = "{" + ",".join(map(str, voters)) + "}"
            outcome = "Win" if wins[s] else "Lose"
            print(f"{label:13} {left[s]:>6} {right[s]:>11}       {outcome}")

    for appendix, graph, groups in [
        ("D. Two-component star", double, [
            ("Leaf", range(4), [0, 0, 0, 3, 0, 0]),
            ("Center", (4, 5), [0, 0, 0, 6, 4, 1])]),
        ("E. Two-level tree", tree, [
            ("Leaf", range(4), [0, 0, 0, 2, 2, 1, 0]),
            ("Internal", (4, 5), [0, 0, 0, 5, 7, 3, 0]),
            ("Root", (6,), [0, 0, 0, 6, 10, 6, 1])]),
    ]:
        _, _, counts, power = results[graph]
        print(f"\nAppendix {appendix}. Swing counts by predecessor-set size")
        print("Role       " + "".join(f"{s:4}" for s in range(len(graph))) + "     Share")
        for role, voters, expected in groups:
            assert all(counts[i] == expected for i in voters), role
            i = voters[0]
            print(f"{role:11}" + "".join(f"{x:4}" for x in counts[i])
                  + f"  {str(power[i]):>8}")


def comparisons():
    """Pruning, recall, cycles, fallback, communication and profile changes."""
    path = (1, 2, -1)
    assert prune((2, 2, -1), "YNY") == (-1, 2, -1)
    assert prune((1, -1), "YY") == (-1, -1)
    forest = prune((1, 2, -1, 1), "YNYN")
    assert forest == (1, 2, -1, -1)
    assert weights_for(forest)[0b0101] == 1 and weights_for(forest)[0b0111] == 3
    options = (path, prune(path, "YNN"), (-1, 2, -1))
    assert [weights_for(g)[0b011] for g in options] == [0, 2, 1]
    cycle = prune((1, 0, -1, -1, -1), "YNNNN")
    trapped = prune((1, 0, 0, 0, 0), "YNNNN")
    assert weights_for(cycle)[-1] == 3 and max(weights_for(trapped)) == 0

    star = (1, -1, 1)
    _, star_wins, _, star_power = game(star)
    _, path_wins, _, path_power = game(path)
    assert star_power == [Fraction(1, 6), Fraction(2, 3), Fraction(1, 6)]
    assert path_power == [0, Fraction(1, 2), Fraction(1, 2)]
    assert set(swing_predecessors(star_wins, 1)) == {1, 4, 5}
    assert set(swing_predecessors(path_wins, 1)) == {4, 5}
    fallback = tuple(s.bit_count() >= 2 for s in range(8))
    assert fallback[5] and not star_wins[5] and not path_wins[5]
    assert shares(swings_from_winners(3, fallback)) == [Fraction(1, 3)] * 3
    # For this undirected three-voter path a connected pair meets the quota.
    communication = tuple((s & 3) == 3 or (s & 6) == 6 for s in range(8))
    assert shares(swings_from_winners(3, communication)) == star_power

    print("\nSection 4. Changing only voter 1's record on the four-voter path")
    chain = (1, 2, 3, -1)
    for profile, tau, swings in [("NYNY", (1, 2, 3, 4), {6, 7}),
                                 ("YYNY", (1, 1, 2, 3), {5, 6, 7})]:
        forest = prune(chain, profile)
        weights, wins, _, power = game(forest)
        assert ballot_counts(forest) == tau
        assert set(swing_predecessors(wins, 3)) == swings
        assert weights[0b1101] == (2 if profile == "NYNY" else 3)
        print(f"{profile}   tau(4) = {tau[-1]}   phi = {vector(power)}")
    assert prune(chain, "NNYN") == prune(chain, "YYNY")
    assert game(prune(chain, "YYYY"))[-1] == [Fraction(1, 4)] * 4


def check_families():
    """Compare the six closed forms to two exact coalition-based calculations."""
    family_sizes = []

    def check_family(parents, expected):
        actual = game(tuple(parents))[-1]
        assert actual == expected, (parents, actual, expected)
        assert permission_shares(parents, len(parents) // 2 + 1) == expected
        family_sizes.append(len(parents))

    # Star, alternating path and upstream-split path.
    for n in range(3, 13):
        quota = n // 2 + 1
        center = Fraction(n - quota + 1, n)
        check_family([-1] + [0] * (n - 1),
                     [center] + [(1 - center) / (n - 1)] * (n - 1))
        assert ordinary_share(1, n - 1, quota - 1) == (1 - center) / (n - 1)
        path = list(range(1, n)) + [-1]
        check_family(path, [0] * (n - quota) + [Fraction(1, quota)] * quota)
        # Set the first two records equal, retaining an alternating tail.
        path = prune(path, [1] + [i % 2 for i in range(1, n)])
        substitute = Fraction(1, quota * (quota + 1))
        assert ordinary_share(quota - 1, 2, 1) == substitute
        expected = [substitute] + [0] * (n - quota - 1) + [substitute]
        check_family(path, expected + [substitute * (quota + 2)] * (quota - 1))

        # Section 4. All integer quotas on the star and alternating path.
        for q in range(1, n + 1):
            quota_star = game((-1,) + (0,) * (n - 1), q)[-1]
            quota_path = game(tuple(range(1, n)) + (-1,), q)[-1]
            assert quota_star == [Fraction(n - q + 1, n)] + [
                Fraction(q - 1, n * (n - 1))] * (n - 1)
            assert quota_path == [0] * (n - q) + [Fraction(1, q)] * q

    # Middleman network.
    for leaves in range(1, 10):
        t = leaves // 2
        leaf = Fraction(t * (t + 1), leaves * (leaves + 1) * (leaves + 2))
        assert ordinary_share(2, leaves, t) == leaf
        check_family([leaves] * leaves + [leaves + 1, -1],
                     [leaf] * leaves + [(1 - leaves * leaf) / 2] * 2)

    # Two-component star and two-level tree.
    for k in range(1, 7):
        internals = [2 * k] * k + [2 * k + 1] * k
        leaf = Fraction(1, 4 * (2 * k + 1))
        assert ordinary_share(2, 2 * k, k) == leaf
        check_family(internals + [-1, -1],
                     [leaf] * (2 * k) + [(3 * k + 2) * leaf] * 2)
        two_stars = tuple(internals) + (-1, -1)
        middleman = (2 * k,) * (2 * k) + (2 * k + 1, -1)
        assert game(two_stars)[1] == game(middleman)[1]
        a = (k + 2) * (k + 3)
        b = (2 * k + 1) * (2 * k + 3)
        leaf = Fraction(1, a) + Fraction(k - 1, 4 * b)
        internal = Fraction(1, 3) - Fraction(k * (k - 1), 6 * b) - Fraction(k + 1, a)
        root = internal + Fraction(1, k + 2)
        check_family(internals + [2 * k + 2, 2 * k + 2, -1],
                     [leaf] * (2 * k) + [internal, internal, root])

    print(f"\nVerified {len(family_sizes)} majority cases across six families "
          f"({sum(2**n for n in family_sizes):,} coalitions).")
    print("Star and both paths: n = 3 to 12. Middleman: 1 to 9 leaves.")
    print("Two-component star and two-level tree: 1 to 6 leaves per branch.")
    print("All quotas verified for stars and alternating paths with n = 3 to 12.")


def check_recalls(graph, retained, coalition, expected):
    """Compare all permitted choices on the reported graph, including cycles."""
    eligible = sum(1 << i for i, v in enumerate(graph)
                   if v != -1 and retained[i] == -1 and coalition & (1 << i))
    cuts = eligible
    best = 0
    while True:
        after_recall = tuple(-1 if cuts & (1 << i) else v for i, v in enumerate(graph))
        delivered = sum(bool(path) and (coalition & path) == path
                        for path in terminal_paths(after_recall))
        if cuts == eligible:
            assert delivered == expected, (graph, retained, coalition, cuts)
        best = max(best, delivered)
        if cuts == 0:
            break
        cuts = (cuts - 1) & eligible
    assert best == expected, (graph, retained, coalition, best, expected)


def turnout_tests(weights, paths):
    n = len(paths)
    full = (1 << n) - 1
    assert weights[0] == 0 and weights[full] == n
    assert all(weights[1 << i] >= 0 for i in range(n))
    # The elementary second differences suffice by adding other voters one at a time.
    voter_bits = [1 << i for i in range(n)]
    complementary = all(
        weights[s | i | j] - weights[s | j] >= weights[s | i] - weights[s]
        for i, j in combinations(voter_bits, 2)
        for s in range(full + 1) if not (s & (i | j))
    )
    chains = all(weights[path] == path.bit_count() for path in paths)
    absences = all(weights[full ^ (1 << j)] <= sum((path & (1 << j)) == 0 for path in paths)
                   for j in range(n))
    return complementary, chains, absences


def check_fixed_forests(n):
    full = (1 << n) - 1
    # Enumerate all integer functions with 0 <= x(S) <= |S|.
    limits = [range(s.bit_count() + 1) for s in range(full + 1)]
    forests = comparisons = 0
    for graph in product(range(-1, n), repeat=n):
        paths = terminal_paths(graph)
        if 0 in paths:
            continue
        forests += 1
        weight = tuple(sum((s & path) == path for path in paths) for s in range(full + 1))
        assert all(turnout_tests(weight, paths)), graph
        if n <= 3:
            for candidate in product(*limits):
                valid = candidate[full] == n and all(turnout_tests(candidate, paths))
                assert valid == (candidate == weight), (graph, candidate)
                comparisons += 1
        if graph == (1, -1, -1, -1):
            modified = list(weight)
            modified[0b1100] = 1
            assert turnout_tests(modified, paths) == (False, True, True)
            assert turnout_tests([0] * full + [n], paths) == (True, False, True)
            assert turnout_tests([s.bit_count() for s in range(full + 1)], paths) == (True, True, False)
    print(f"  Forests checked: {forests}", end="")
    if comparisons:
        print(f". Forest and weight-function pairs checked: {comparisons:,}", end="")
    print()


def check_singleton_domain():
    # Four reported instances: both types on the edgeless graph, then both on the self-loop.
    # Boundedness fixes the empty coalition's weight at zero in every instance.
    all_rules = list(product((0, 1), repeat=4))
    normalized = [rule for rule in all_rules if rule[:2] == (1, 1)]
    pruning_consistent = [rule for rule in all_rules if len(set(rule)) == 1]
    assert len(normalized) == 4 and len(pruning_consistent) == 2
    assert set(normalized).intersection(pruning_consistent) == {(1, 1, 1, 1)}
    assert (1, 1, 0, 0) in normalized and (1, 1, 0, 0) not in pruning_consistent
    print("Singleton domain: 16 bounded rules, 4 normalized, 2 pruning-consistent, 1 satisfying both.")


def check_axioms(n):
    full = (1 << n) - 1
    edgeless = (-1,) * n
    # Index 0 gives vote loss. Indices 1 to 6 give the six independence examples.
    # The remaining entries use normalized initial weights from the corollary.
    axioms = ("PC", "GCN", "ICA", "NMDI", "DPN", "LBS")
    violations = set()
    endowments = [w for w in product(range(n + 1), repeat=n) if sum(w) == n] if n <= 3 else []
    bounded_weights = set(endowments)

    @lru_cache(None)
    def values(reported, retained):
        paths = terminal_paths(retained)
        raw_paths = terminal_paths(reported)
        rows = []
        for coalition in range(full + 1):
            surviving = [i for i, path in enumerate(paths) if (coalition & path) == path]
            outside_targets = {v for u, v in enumerate(retained) if not coalition & (1 << u)}
            raw = sum(bool(path) and (coalition & path) == path for path in raw_paths)
            no_outside_proxy = sum(i not in outside_targets for i in surviving)
            sinks = sum(v == -1 and bool(coalition & (1 << i)) for i, v in enumerate(retained))
            row = (len(surviving), raw, 0, n * (coalition == full),
                   no_outside_proxy, sinks, coalition.bit_count())
            weighted = [sum(w[i] for i in surviving) for w in endowments]
            for w, weight in zip(endowments, weighted):
                if weight > coalition.bit_count():
                    bounded_weights.discard(w)
            assert all(0 <= x <= coalition.bit_count() for x in row)
            rows.append(row + tuple(weighted))
        return rows

    def compare(left, right, axiom):
        if left == right:
            return
        target = 1 + axioms.index(axiom)
        for col, (x, y) in enumerate(zip(left, right)):
            if x != y:
                assert col == target, (n, axiom, col, x, y)
                violations.add(axiom)

    pairs = cyclic = 0
    for graph in product(range(-1, n), repeat=n):
        for types in product("YN", repeat=n):
            retained = prune(graph, types)
            if 0 in terminal_paths(retained):
                # The recall identity extends to U on graphs with cycles.
                cyclic += 1
                for coalition, weight in enumerate(weights_for(retained)):
                    check_recalls(graph, retained, coalition, weight)
                continue
            pairs += 1
            table = values(graph, retained)
            # Reports with the same retained graph share this representative.
            canonical = values(retained, retained)
            if graph == edgeless:
                compare(table[full], (n,) * len(table[full]), "GCN")
            for coalition, row in enumerate(table):
                check_recalls(graph, retained, coalition, row[0])
                compare(row, canonical[coalition], "PC")
                for u, v in enumerate(graph):
                    if v == -1:
                        continue
                    bit = 1 << u
                    if not coalition & bit or (coalition & (1 << v) and graph[v] == -1):
                        cut = graph[:u] + (-1,) + graph[u + 1:]
                        cut_retained = retained[:u] + (-1,) + retained[u + 1:]
                        axiom = "NMDI" if not coalition & bit else "DPN"
                        compare(row, values(cut, cut_retained)[coalition], axiom)
                    if coalition & bit and retained[u] != -1 and not coalition & (1 << v):
                        compare(row, table[coalition ^ bit], "LBS")
                subset = coalition
                while True:
                    rest = coalition ^ subset
                    if subset >= rest:
                        linked = any(v != -1 and
                                     ((subset & (1 << u) and rest & (1 << v)) or
                                      (rest & (1 << u) and subset & (1 << v)))
                                     for u, v in enumerate(graph))
                        if not linked:
                            combined = tuple(x + y for x, y in zip(table[subset], table[rest]))
                            compare(row, combined, "ICA")
                    if subset == 0:
                        break
                    subset = (subset - 1) & coalition
    assert pairs + cyclic == (n + 1)**n * 2**n
    assert pairs == {1: 4, 2: 34, 3: 464, 4: 8800}[n]
    expected = set(axioms) if n >= 2 else {"PC", "GCN"}
    assert violations == expected, (n, violations)
    if endowments:
        assert bounded_weights == {(1,) * n}
    print(f"n={n}: {pairs:,} admissible instances, "
          f"{cyclic:,} additional cyclic instances checked for recall.")
    print("  Independent axiom violations verified: "
          + ", ".join(a for a in axioms if a in violations), end="")
    if endowments:
        print(f"\n  Normalized initial weight vectors: {len(endowments)}. "
              "Only unit weights meet the coalition bound.", end="")
    print()
    values.cache_clear()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--axioms", action="store_true", help="also enumerate all instances for n=1 through 4")
    args = parser.parse_args()
    if not __debug__:
        parser.error("Run Python without -O or -OO so all checks are active.")
    examples()
    comparisons()
    check_families()
    if args.axioms:
        print("\nAppendix A. Finite checks of recall, independence and forest weights")
        check_singleton_domain()
        for size in range(1, 5):
            check_axioms(size)
            check_fixed_forests(size)
    print("\nAll requested checks passed.")
