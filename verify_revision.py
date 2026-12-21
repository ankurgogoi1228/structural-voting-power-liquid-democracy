#!/usr/bin/env python3
"""Structural Voting Power in Liquid Democracy: Who Really Holds Power?

Run with Python 3.10 or later. No dependencies or input files are needed.

    python verify_revision.py
    python verify_revision.py --all-coalitions
    python verify_revision.py --output-dir my_results

The default run prints every example, the network and quota checks and the
finite tests of the characterizations. It also writes a text report and
CSV files in the results directory next to this script. Running it again
updates those files. Use --console-only to skip writing files.

Internally, voters are indexed from zero. A proxy of -1 means a direct
voter. A coalition is a bit mask. Printed voter labels follow the paper.
The finite checks supplement the proofs and do not establish general results.
"""

import argparse
import csv
import sys
from contextlib import ExitStack, redirect_stdout
from pathlib import Path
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


def sink_first_weights(graph):
    """Independently count ballots, starting at sinks and adding delegators."""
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
    return tuple(delivered)


def order_check(graph, quota):
    """Independent check for small examples by counting pivotal voters in all orders."""
    n = len(graph)
    delivered = sink_first_weights(graph)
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


def heading(title):
    print(f"\n{title}\n{'=' * len(title)}")


def members(mask, first=1):
    return "{" + ",".join(str(i + first) for i in range(mask.bit_length())
                          if mask & (1 << i)) + "}"


def edges(graph):
    return " ".join(f"{i+1}->{j+1}" for i, j in enumerate(graph) if j >= 0) or "none"


def check(label, actual, expected):
    """Print a result only after comparing the computed and expected values."""
    if actual != expected:
        raise AssertionError(f"{label}: obtained {actual}, expected {expected}")
    print(f"  PASS  {label}: {actual}")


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
    heading("Section 3 | Examples 6-11 | Ballot counts and Shapley-Shubik shares")
    print("The star starts with voter 0. Other examples start with voter 1.")
    results = {}
    for number, (name, graph) in enumerate(networks, start=6):
        q = len(graph) // 2 + 1
        weights, wins, counts, power = game(graph)
        assert (weights, power) == order_check(graph, q), name
        results[graph] = weights, wins, counts, power
        print(f"\nExample {number} | {name} | n={len(graph)}, q={q}")
        print(f"  tau = {vector(ballot_counts(graph))}")
        print(f"  phi = {vector(power)}")
        print(f"  PASS  {sum(wins)}/{len(wins)} coalitions win. "
              f"All {factorial(len(graph)):,} voter orders give the same shares.")
    heading("Table 2 | Middleman network")
    print("  Voter   Ballots   Delegated   Power")
    for i, (tau, phi) in enumerate(zip(ballot_counts(middle), results[middle][-1]), 1):
        print(f"  {i:>4}    {tau:>5}    {tau-1:>6}      {str(phi):>5}")

    heading("Appendix C | All four-voter coalitions, quota 3")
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

    print("  PASS  The weights differ, but the winning coalitions and shares coincide.")
    print("  Winning coalitions:", " ".join(members(s) for s, w in enumerate(wins) if w))
    for i, phi in enumerate(power):
        swings = list(swing_predecessors(wins, i))
        print(f"  Voter {i+1}: swings {' '.join(map(members, swings))}, share {phi}")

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
        heading(f"Appendix {appendix} | Swings by predecessor-set size")
        print("Role       " + "".join(f"{s:4}" for s in range(len(graph))) + "     Share")
        for role, voters, expected in groups:
            assert all(counts[i] == expected for i in voters), role
            i = voters[0]
            print(f"{role:11}" + "".join(f"{x:4}" for x in counts[i])
                  + f"  {str(power[i]):>8}  PASS")


def model_examples():
    """Print the coalitions, recall choices and outcomes in Sections 2.1-2.6."""
    heading("Section 2 | Pruning, recall and coalition weights")
    path = (1, 2, -1)
    graph = (1, 2, -1, 1)
    forest = prune(graph, "YNYN")
    print("Example 1 | YNYN | Reported edges:", edges(graph))
    check("Retained edges", edges(forest), "1->2 2->3")
    weights = weights_for(forest)
    check("W({1,3}), W({1,2,3})", (weights[5], weights[7]), (1, 3))

    print("Recall comparison | 1->2->3, YNN, S={1,2}, q=2")
    for name, g, expected in [
        ("No recall", path, 0),
        ("Recall on agreement", prune(path, "YNN"), 2),
        ("Recall on disagreement", (-1, 2, -1), 1),
    ]:
        value = weights_for(g)[3]
        check(f"{name}, {edges(g)}, {'win' if value >= 2 else 'lose'}, weight",
              value, expected)

    graph = (2, 2, -1)
    forest = prune(graph, "YNY")
    print("Example 2 | YNY | S={1,2}, q=2")
    check("Retained edges", edges(forest), "2->3")
    check("No recall, vote loss, fallback",
          (weights_for(graph)[3], weights_for(forest)[3], (3).bit_count()), (0, 1, 2))
    check("No recall and vote loss have identical winners", game(graph)[1] == game(forest)[1], True)

    print("Example 3 | 1->2->3, YNY")
    w = weights_for(prune(path, "YNY"))
    check("W({1,2}), W({3}), W(N)", (w[3], w[4], w[7]), (0, 1, 3))
    check("Boundary crossing violates unrestricted additivity", w[3]+w[4] < w[7], True)

    print("Cycles | n=5, q=3, YNNNN")
    for g, expected in [((1, 0, -1, -1, -1), 3), ((1, 0, 0, 0, 0), 0)]:
        retained = prune(g, "YNNNN")
        weights = weights_for(retained)
        check(f"{edges(retained)}, W(N), max W(S)", (weights[-1], max(weights)),
              (expected, expected))
        print("        Grand coalition:", "win" if weights[-1] >= 3 else "lose")

    print("Example 4 | Star with center 0, q=2")
    w = weights_for((-1, 0, 0))
    check("W({0,1}), W({1,2}), W(N)", (w[3], w[6], w[7]), (2, 0, 3))
    print("Example 5 | Delegation invariance, YY")
    forest = prune((1, -1), "YY")
    check("Retained edges", edges(forest), "none")
    check("Weights before and after deleting the reported same-type edge agree",
          weights_for(forest) == weights_for((-1, -1)), True)
    check("Only winning coalition", [members(s) for s, won in enumerate(game(forest)[1]) if won],
          ["{1,2}"])


def comparisons():
    """Network, fallback, communication and profile comparisons."""
    heading("Section 4 | Voting power across rules and networks")
    star, path = (1, -1, 1), (1, 2, -1)
    _, star_wins, _, star_power = game(star)
    _, path_wins, _, path_power = game(path)
    check("Star 1->2<-3", vector(star_power), "(1/6, 2/3, 1/6)")
    check("Path 1->2->3", vector(path_power), "(0, 1/2, 1/2)")
    for label, wins, expected in [("Star", star_wins, [1, 4, 5]), ("Path", path_wins, [4, 5])]:
        check(label + ", voter 2's swings",
              [members(x) for x in swing_predecessors(wins, 1)], list(map(members, expected)))
    fallback = tuple(s.bit_count() >= 2 for s in range(8))
    check("S={1,3} wins under fallback, star, path",
          (fallback[5], star_wins[5], path_wins[5]), (True, False, False))
    check("Direct-voting fallback", vector(shares(swings_from_winners(3, fallback))),
          "(1/3, 1/3, 1/3)")
    communication = tuple((s & 3) == 3 or (s & 6) == 6 for s in range(8))
    check("Myerson value on the undirected path",
          vector(shares(swings_from_winners(3, communication))), vector(star_power))

    heading("Table 3 | Change only voter 1's record, n=4, q=3")
    chain = (1, 2, 3, -1)
    for profile, tau, swings, weight, phi in [
        ("NYNY", (1, 2, 3, 4), [6, 7], 2, "(0, 1/3, 1/3, 1/3)"),
        ("YYNY", (1, 1, 2, 3), [5, 6, 7], 3, "(1/12, 1/12, 5/12, 5/12)"),
    ]:
        forest = prune(chain, profile)
        weights, wins, _, power = game(forest)
        print(f"  {profile} | edges {edges(forest)}")
        check("Ballots", ballot_counts(forest), tau)
        check("Power shares", vector(power), phi)
        check("Voter 4's swings", [members(s) for s in swing_predecessors(wins, 3)],
              list(map(members, swings)))
        check("W({1,3,4})", weights[13], weight)
    check("Reversing every type preserves the forest",
          prune(chain, "NNYN") == prune(chain, "YYNY"), True)
    check("Unanimous records", vector(game(prune(chain, "YYYY"))[-1]), "(1/4, 1/4, 1/4, 1/4)")


def majority_cases():
    """Yield the family, size parameter, retained graph and exact formula vector."""
    for n in range(3, 13):
        q = n // 2 + 1
        center = Fraction(n - q + 1, n)
        leaf = (1 - center) / (n - 1)
        assert ordinary_share(1, n - 1, q - 1) == leaf
        yield "Star", f"n={n}", (-1,) + (0,) * (n - 1), [center] + [leaf] * (n - 1)

    for n in range(3, 13):
        q = n // 2 + 1
        path = tuple(range(1, n)) + (-1,)
        yield "Alternating path", f"n={n}", path, [0] * (n - q) + [Fraction(1, q)] * q

    for n in range(3, 13):
        q = n // 2 + 1
        path = tuple(range(1, n)) + (-1,)
        split = prune(path, [1] + [i % 2 for i in range(1, n)])
        substitute = Fraction(1, q * (q + 1))
        assert ordinary_share(q - 1, 2, 1) == substitute
        expected = [substitute] + [0] * (n - q - 1) + [substitute]
        yield "Split path", f"n={n}", split, expected + [substitute * (q + 2)] * (q - 1)

    for leaves in range(1, 10):
        t = leaves // 2
        leaf = Fraction(t * (t + 1), leaves * (leaves + 1) * (leaves + 2))
        assert ordinary_share(2, leaves, t) == leaf
        graph = (leaves,) * leaves + (leaves + 1, -1)
        yield ("Middleman", f"leaves={leaves}", graph,
               [leaf] * leaves + [(1 - leaves * leaf) / 2] * 2)

    for r in range(1, 7):
        graph = (2*r,) * r + (2*r + 1,) * r + (-1, -1)
        leaf = Fraction(1, 4 * (2*r + 1))
        assert ordinary_share(2, 2*r, r) == leaf
        yield ("Two-component star", f"r={r}", graph,
               [leaf] * (2*r) + [(3*r + 2) * leaf] * 2)

    for k in range(1, 7):
        internals = (2*k,) * k + (2*k + 1,) * k
        a = (k + 2) * (k + 3)
        b = (2*k + 1) * (2*k + 3)
        leaf = Fraction(1, a) + Fraction(k - 1, 4*b)
        internal = Fraction(1, 3) - Fraction(k * (k - 1), 6*b) - Fraction(k + 1, a)
        root = internal + Fraction(1, k + 2)
        yield ("Two-level tree", f"k={k}", internals + (2*k + 2, 2*k + 2, -1),
               [leaf] * (2*k) + [internal, internal, root])


def check_families(coalitions=None, show_all=False):
    """Compare complete paths with sink-first delivery for each majority coalition."""
    heading("Section 3 and Appendix B | All majority cases, Propositions 2-7")
    print("Formula = closed form. Swings = coalition enumeration. Permission = dividend formula.")
    print("Each row gives the exact share of EACH listed voter. Voters are grouped only")
    print("when all three calculations agree. Star labels start at 0, other labels at 1.")
    print("For every coalition, two independent delivery calculations must also agree.")
    if coalitions is not None:
        coalitions.writerow(["case", "family", "parameter", "n", "quota", "coalition",
                             "size", "path_weight", "sink_first_weight", "outcome",
                             "voters_who_turn_loss_to_win", "weight_check"])
    totals = {}
    for case, (name, param, graph, expected) in enumerate(majority_cases(), 1):
        n = len(graph)
        q = n // 2 + 1
        first = 0 if name == "Star" else 1
        weights, wins, counts, actual = game(graph)
        other = sink_first_weights(graph)
        permission = permission_shares(graph, q)
        assert actual == expected == permission, (name, param, actual, expected, permission)
        assert weights == other, (name, param, "delivery mismatch")
        assert sum(actual) == 1 and len(weights) == 2**n
        if name == "Two-component star":
            middle = (n - 2,) * (n - 2) + (n - 1, -1)
            assert wins == game(middle)[1], (name, param, "middleman comparison")
        winning = sum(wins)
        print(f"\nCase {case:02} | {name} | {param}" + (f" | n={n}" if first and not param.startswith("n=") else "")
              + f" | q={q} | {len(wins):,} coalitions | {winning:,} win | {len(wins)-winning:,} lose")
        print("  Voters                                  Formula     Swings     Permission")
        rows = {}
        for voter, result in enumerate(zip(expected, actual, permission), first):
            rows.setdefault(result, []).append(voter)
        for (formula, swing, dividend), voters in rows.items():
            labels = ",".join(map(str, voters))
            print(f"  {labels:<37} {str(formula):>9} {str(swing):>10} {str(dividend):>14}   PASS")
        if name == "Two-component star":
            print(f"  PASS  All winners agree with the middleman network with {n-2} leaves.")
        if coalitions is not None or show_all:
            for s, (weight, second, won) in enumerate(zip(weights, other, wins)):
                label = members(s, first)
                outcome = "Win" if won else "Lose"
                pivotal = 0
                if not won:
                    for i in range(n):
                        if not (s & (1 << i)) and wins[s | (1 << i)]:
                            pivotal |= 1 << i
                entrants = members(pivotal, first)
                if coalitions is not None:
                    coalitions.writerow([case, name, param, n, q, label, s.bit_count(), weight,
                                         second, outcome, entrants, "PASS"])
                if show_all:
                    print(f"    S={label}  paths={weight}  sink-first={second}  "
                          f"{outcome}  swing entrants={entrants}  PASS")
        cases, count = totals.get(name, (0, 0))
        totals[name] = cases + 1, count + len(wins)
    heading("Majority checks by family")
    for name, (cases, count) in totals.items():
        print(f"  {name:21} {cases:2} cases  {count:>7,} coalitions  PASS")
    cases = sum(x[0] for x in totals.values())
    count = sum(x[1] for x in totals.values())
    assert (len(totals), cases, count) == (6, 51, 94160)
    return cases, count


def all_quotas():
    """Verify every integer quota on each star and alternating path."""
    heading("Section 4 | All quotas on the star and alternating path")
    print("Each row checks two entire voter vectors. Columns show exact shares per voter.")
    print(" n   q    Star center   Each leaf    Path first n-q   Path last q    Both formulas")
    checked = 0
    for n in range(3, 13):
        for q in range(1, n + 1):
            star = game((-1,) + (0,) * (n - 1), q)[-1]
            path = game(tuple(range(1, n)) + (-1,), q)[-1]
            assert star == [Fraction(n-q+1, n)] + [Fraction(q-1, n*(n-1))] * (n-1), (n, q, star)
            assert path == [0] * (n-q) + [Fraction(1, q)] * q, (n, q, path)
            prefix = str(path[0]) if n > q else "none"
            print(f"{n:2}  {q:2} {str(star[0]):>13} {str(star[1]):>11}"
                  f" {prefix:>17} {str(path[-1]):>13}    PASS")
            checked += 2
    assert checked == 150
    return checked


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
    return 1 << eligible.bit_count()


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


def check_fixed_forests(n, forest_rows):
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
        tested = 0
        if n <= 3:
            for candidate in product(*limits):
                valid = candidate[full] == n and all(turnout_tests(candidate, paths))
                assert valid == (candidate == weight), (graph, candidate)
                comparisons += 1
                tested += 1
        if forest_rows is not None:
            forest_rows.writerow([n, edges(graph), vector(weight), "PASS", "PASS", "PASS",
                                  tested, "PASS" if tested else "not enumerated"])
        if graph == (1, -1, -1, -1):
            modified = list(weight)
            modified[0b1100] = 1
            print("  Theorem 2 | Independence on the forest with sole edge 1->2")
            print("  Omitted condition       Complementarity   Chain   Absence   Expected pattern")
            tests = [
                ("Complementarity", modified),
                ("Turnout along a chain", [0] * full + [n]),
                ("Absence of one voter", [s.bit_count() for s in range(full+1)]),
            ]
            for j, (label, alternative) in enumerate(tests):
                passed = turnout_tests(alternative, paths)
                assert passed == tuple(i != j for i in range(3)), (label, passed)
                marks = ["yes" if ok else "no" for ok in passed]
                print(f"  {label:<23} {marks[0]:>11} {marks[1]:>11} {marks[2]:>9}      PASS")
    assert forests == (n+1)**(n-1)
    print(f"  PASS  Theorem 2: all three conditions on {forests:,} forests.")
    if comparisons:
        print(f"  PASS  Uniqueness among bounded integer functions: {comparisons:,} pairs.")
    else:
        print("  No exhaustive enumeration of candidate weight functions for n=4.")
    return forests, comparisons


def check_singleton_domain():
    # Four reported instances: both types on the edgeless graph, then both on the self-loop.
    # Boundedness fixes the empty coalition's weight at zero in every instance.
    all_rules = list(product((0, 1), repeat=4))
    normalized = [rule for rule in all_rules if rule[:2] == (1, 1)]
    pruning_consistent = [rule for rule in all_rules if len(set(rule)) == 1]
    assert len(normalized) == 4 and len(pruning_consistent) == 2
    assert set(normalized).intersection(pruning_consistent) == {(1, 1, 1, 1)}
    assert (1, 1, 0, 0) in normalized and (1, 1, 0, 0) not in pruning_consistent
    heading("Appendix A | Theorem 1, one voter")
    print("Weights for (no edge Y, no edge N, self-loop Y, self-loop N).")
    print("  Weight vector    PC     GCN    Both")
    for rule in all_rules:
        pc, gcn = rule in pruning_consistent, rule in normalized
        assert (pc and gcn) == (rule == (1, 1, 1, 1))
        marks = ["yes" if ok else "no" for ok in (pc, gcn, pc and gcn)]
        print(f"  {rule!s:<15} {marks[0]:<6} {marks[1]:<6} {marks[2]}")
    print("  PASS  16 bounded rules, 4 normalized, 2 pruning-consistent, 1 satisfying both.")


def check_axioms(n, instance_rows):
    full = (1 << n) - 1
    edgeless = (-1,) * n
    # Index 0 gives vote loss. Indices 1 to 6 give the six independence examples.
    # The remaining entries use normalized initial weights from the corollary.
    axioms = ("PC", "GCN", "ICA", "NMDI", "DPN", "LBS")
    violations = set()
    comparisons = dict.fromkeys(axioms, 0)
    counterexamples = dict.fromkeys(axioms, 0)
    witness = {}
    recall_choices = 0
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

    def compare(left, right, axiom, mask, detail=None):
        comparisons[axiom] += 1
        if left == right:
            return
        target = 1 + axioms.index(axiom)
        for col, (x, y) in enumerate(zip(left, right)):
            if x != y:
                assert col == target, (n, axiom, col, x, y)
                violations.add(axiom)
                counterexamples[axiom] += 1
                failures.add(axiom)
                if axiom not in witness:
                    extra = ""
                    if axiom == "ICA":
                        extra = f", split {members(detail)} + {members(mask ^ detail)}"
                    elif axiom in ("NMDI", "DPN"):
                        extra = f", delete {detail+1}->{graph[detail]+1}"
                    elif axiom == "LBS":
                        extra = f", remove voter {detail+1}"
                    witness[axiom] = (f"G: {edges(graph)}, records={''.join(types)}, "
                                      f"S={members(mask)}{extra}, {x} != {y}")

    pairs = cyclic = 0
    for graph in product(range(-1, n), repeat=n):
        for types in product("YN", repeat=n):
            retained = prune(graph, types)
            failures = set()
            choices = 0
            if 0 in terminal_paths(retained):
                # The recall identity extends to U on graphs with cycles.
                cyclic += 1
                for coalition, weight in enumerate(weights_for(retained)):
                    choices += check_recalls(graph, retained, coalition, weight)
                recall_choices += choices
                if instance_rows is not None:
                    instance_rows.writerow([n, edges(graph), "".join(types), edges(retained),
                                            "cyclic", full+1, choices, "PASS", "out of domain", ""])
                continue
            pairs += 1
            table = values(graph, retained)
            # Reports with the same retained graph share this representative.
            canonical = values(retained, retained)
            if graph == edgeless:
                compare(table[full], (n,) * len(table[full]), "GCN", full)
            for coalition, row in enumerate(table):
                choices += check_recalls(graph, retained, coalition, row[0])
                compare(row, canonical[coalition], "PC", coalition)
                for u, v in enumerate(graph):
                    if v == -1:
                        continue
                    bit = 1 << u
                    if not coalition & bit or (coalition & (1 << v) and graph[v] == -1):
                        cut = graph[:u] + (-1,) + graph[u + 1:]
                        cut_retained = retained[:u] + (-1,) + retained[u + 1:]
                        axiom = "NMDI" if not coalition & bit else "DPN"
                        compare(row, values(cut, cut_retained)[coalition], axiom, coalition, u)
                    if coalition & bit and retained[u] != -1 and not coalition & (1 << v):
                        compare(row, table[coalition ^ bit], "LBS", coalition, u)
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
                            compare(row, combined, "ICA", coalition, subset)
                    if subset == 0:
                        break
                    subset = (subset - 1) & coalition
            recall_choices += choices
            if instance_rows is not None:
                instance_rows.writerow([n, edges(graph), "".join(types), edges(retained),
                                        "forest", full+1, choices, "PASS", "PASS",
                                        " ".join(a for a in axioms if a in failures)])
    assert pairs + cyclic == (n + 1)**n * 2**n
    assert pairs == {1: 4, 2: 34, 3: 464, 4: 8800}[n]
    expected = set(axioms) if n >= 2 else {"PC", "GCN"}
    assert violations == expected, (n, violations)
    if endowments:
        assert bounded_weights == {(1,) * n}
    print(f"  PASS  {pairs:,} admissible graph/profile pairs and {cyclic:,} cyclic pairs.")
    print(f"  PASS  Maximum recall weight: {(pairs+cyclic)*(full+1):,} coalition tests, "
          f"{recall_choices:,} recall choices.")
    print("  Theorem 1 | Tests on admissible instances")
    print("  Only the named alternative rule may violate its designated axiom.")
    print("  Axiom    Comparisons    Vote loss    Violations by alternative    Alternative")
    alternatives = ["No recall", "Zero rule", "Grand coalition only",
                    "Exclude outside proxies", "Sinks only", "Direct-voting fallback"]
    for key, label in zip(axioms, alternatives):
        if n == 1 and key not in expected:
            continue
        print(f"  {key:5} {comparisons[key]:>14,}       PASS {counterexamples[key]:>18,}            {label}")
    print("  First counterexample for each alternative (expected violations):")
    for key in axioms:
        if key in witness:
            print(f"    {key:5} {witness[key]}")
    print("  PASS  Each alternative violates exactly the intended axiom.")
    if endowments:
        print("  Corollary 1 | All nonnegative integer vectors summing to n")
        print("  Initial weights     Six axioms    Coalition bound")
        for w in endowments:
            print(f"  {w!s:<18}     PASS       {'yes' if w in bounded_weights else 'no'}")
        print("  PASS  Only unit weights satisfy the bound on every coalition.")
    values.cache_clear()
    return pairs, cyclic, recall_choices


def run(coalitions=None, instances=None, forests=None, show_all=False):
    """Run the complete finite verification with exact integer and rational arithmetic."""
    if not __debug__:
        raise RuntimeError("Use Python without -O or -OO to keep every assertion active.")
    print("STRUCTURAL VOTING POWER IN LIQUID DEMOCRACY: WHO REALLY HOLDS POWER?")
    print("Full verification | Exact fractions | Python standard library")
    print("tau = ballot count including one's own ballot. phi = Shapley-Shubik share.")
    print("n = voters. q = quota. S = coalition. W = delivered ballots. {} = empty set.")
    print("These finite checks supplement the proofs of the general results.")
    model_examples()
    examples()
    comparisons()
    cases, count = check_families(coalitions, show_all)
    quotas = all_quotas()
    check_singleton_domain()
    if instances is not None:
        instances.writerow(["n", "reported_edges", "records", "retained_edges", "retained_graph",
                            "coalitions", "recall_choices", "recall_check", "vote_loss_check",
                            "expected_violations_by_alternatives"])
    if forests is not None:
        forests.writerow(["n", "edges", "weights_by_coalition_mask", "complementarity",
                          "turnout_along_one_chain", "absence_of_one_voter",
                          "bounded_integer_candidates", "finite_uniqueness_check"])
    print("\nPC = pruning consistency. GCN = grand-coalition normalization.")
    print("ICA = independent-coalition additivity. NMDI = non-member delegation independence.")
    print("DPN = direct-proxy neutrality. LBS = lost boundary severance.")
    print("A displayed counterexample is a required failure of the alternative rule.")
    print("The vote-loss rule must satisfy every applicable axiom.")
    admissible = cycles = options = total_forests = candidates = 0
    for n in range(1, 5):
        heading(f"Appendix A | Recall and characterizations | n={n}")
        a, c, r = check_axioms(n, instances)
        f, t = check_fixed_forests(n, forests)
        admissible += a
        cycles += c
        options += r
        total_forests += f
        candidates += t
    heading("Final verification results")
    print("  PASS  Examples 1-11, comparisons and swing tables")
    print(f"  PASS  {cases} majority cases across six families, {count:,} coalitions")
    print(f"  PASS  {quotas} quota checks on stars and alternating paths, including majority quotas")
    print(f"  PASS  {admissible:,} admissible instances and {cycles:,} additional cyclic instances")
    print(f"  PASS  {options:,} recall choices checked across all graph/profile pairs for n=1 to 4")
    print("  PASS  Theorem 1: vote loss and the independence examples for n=1 to 4")
    print("  PASS  Corollary 1: normalized initial weights for n=1 to 3")
    print(f"  PASS  Theorem 2: {total_forests:,} forests for n=1 to 4 and {candidates:,} bounded")
    print("        integer forest/function pairs for n=1 to 3, plus three independence examples")
    print("\nALL FINITE CHECKS PASSED.")


class Report:
    """Mirror the console output to an easily searchable text file."""
    def __init__(self, console, file):
        self.console = console
        self.file = file

    def write(self, text):
        if self.console is not None:
            self.console.write(text)
        return self.file.write(text)

    def flush(self):
        if self.console is not None:
            self.console.flush()
        self.file.flush()


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--axioms", action="store_true",
                        help="accepted for compatibility, all runs include the axiom checks")
    parser.add_argument("--all-coalitions", action="store_true",
                        help="also print all 94,160 majority coalition rows individually")
    output = parser.add_mutually_exclusive_group()
    output.add_argument("--output-dir", type=Path, help="directory to receive the four reports")
    output.add_argument("--console-only", action="store_true", help="print results without writing files")
    args = parser.parse_args(argv)
    if not __debug__:
        parser.error("Run Python without -O or -OO so all checks are active.")
    if args.console_only:
        run(show_all=args.all_coalitions)
        return
    here = Path(__file__).resolve().parent if "__file__" in globals() else Path.cwd()
    folder = args.output_dir or here / "results"
    with ExitStack() as stack:
        try:
            folder.mkdir(parents=True, exist_ok=True)
            def open_result(name):
                return stack.enter_context((folder / name).open("w", encoding="utf-8", newline=""))
            report = open_result("verification_results.txt")
            tables = [csv.writer(open_result(name)) for name in
                      ("coalitions.csv", "axiom_instances.csv", "fixed_forests.csv")]
        except OSError as error:
            print(f"Unable to open the reports: {error}. Showing results on screen.", file=sys.stderr)
            run(show_all=args.all_coalitions)
            return
        with redirect_stdout(Report(sys.stdout, report)):
            run(*tables, show_all=args.all_coalitions)
    print(f"\nReports saved in {folder.resolve()}")
    print("  verification_results.txt    Full console report")
    print("  coalitions.csv              Each majority coalition, weight, result and swing entrants")
    print("  axiom_instances.csv         Each graph and profile, with recall and axiom results")
    print("  fixed_forests.csv           Each forest and its coalition weights in binary mask order")


if __name__ == "__main__":
    main()
