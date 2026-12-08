"""Exact 0/1 knapsack solver for the make.fun Knapsack Blitz bounty.

Reads one batch file from /input/<id>.in and writes one answer per case
to /output/<id>.out.  Standard input is closed and standard output is
not read, so all I/O goes through those files.

Per case the solver picks the cheapest exact method the case's bounds
allow (n = usable items, weight <= W):

  * every usable item fits            -> sum of values
  * n * W <= 2,000,000                -> DP over capacity
  * n * sum(values) <= 2,000,000      -> DP over value (min weight)
  * n <= 30                           -> meet in the middle
  * otherwise                         -> Pareto frontier (safety net)

Only the Python 3.13 standard library is used.  No network, no
randomness, deterministic output.
"""

import os
from bisect import bisect_right

INF = 10 ** 19


def cap_dp(items, W):
    """DP over capacity: dp[c] = best value with weight at most c."""
    n = len(items)
    if n > 300 and W <= 5000:
        # Many items share a few small weights.  At most W // w items
        # of weight w can ever fit, and a solution would take the most
        # valuable ones, so keep only the top W // w values per weight.
        groups = {}
        for w, v in items:
            lst = groups.get(w)
            if lst is None:
                groups[w] = [v]
            else:
                lst.append(v)
        kept = []
        for w, vals in groups.items():
            vals.sort(reverse=True)
            lim = W // w
            if len(vals) > lim:
                vals = vals[:lim]
            kept.extend((w, v) for v in vals)
        items = kept
    dp = [0] * (W + 1)
    d = dp
    for w, v in items:
        # Slice assignment: the right-hand side is built entirely from
        # the old row before assignment, so each item is still used at
        # most once, but the comprehension runs faster than a reverse
        # range loop.  zip(d[w:], d) pairs d[c] with d[c - w].
        d[w:] = [a if a >= b + v else b + v for a, b in zip(d[w:], d)]
    return d[W]


def val_dp(items, W, total_v):
    """DP over value: dp[s] = lightest weight achieving value s."""
    dp = [INF] * (total_v + 1)
    dp[0] = 0
    d = dp
    for w, v in items:
        if v == 0:
            # A value-0 item never changes the answer; skip it so the
            # slice below never runs with v == 0.
            continue
        # As in cap_dp: the comprehension reads only the old row, so
        # each item is used at most once.  zip(d[v:], d) pairs d[s]
        # with d[s - v].
        d[v:] = [a if a <= b + w else b + w for a, b in zip(d[v:], d)]
    for s in range(total_v, -1, -1):
        if d[s] <= W:
            return s
    return 0


def _enumerate(items):
    """All subset (weight, value) pairs of a small item list."""
    pairs = [(0, 0)]
    for w, v in items:
        pairs += [(pw + w, pv + v) for pw, pv in pairs]
    return pairs


def _prune(pairs, W):
    """Sort by weight, drop overweight pairs and dominated pairs.

    The result has strictly increasing weights and strictly
    increasing values, so the best value for any remaining capacity
    is found by binary search.
    """
    pairs.sort()
    ws = []
    vs = []
    best = -1
    for w, v in pairs:
        if w > W:
            break
        if v > best:
            ws.append(w)
            vs.append(v)
            best = v
    return ws, vs


def mitm(items, W):
    """Meet in the middle: split, enumerate, prune, binary search."""
    half = len(items) // 2
    rws, rvs = _prune(_enumerate(items[half:]), W)
    lws, lvs = _prune(_enumerate(items[:half]), W)
    best = 0
    # The pairing is symmetric: iterate the smaller pruned list and
    # binary-search into the larger one, whichever side that is.
    if len(lws) <= len(rws):
        small_ws, small_vs, big_ws, big_vs = lws, lvs, rws, rvs
    else:
        small_ws, small_vs, big_ws, big_vs = rws, rvs, lws, lvs
    for w, v in zip(small_ws, small_vs):
        j = bisect_right(big_ws, W - w) - 1
        if j >= 0:
            tot = v + big_vs[j]
            if tot > best:
                best = tot
    return best


def pareto(items, W):
    """Pareto frontier: keep only weight/value pairs no other beats.

    Safety net for cases outside the four guaranteed bounds; the
    frontier stays small on the bounded cases this bounty promises.
    """
    ws = [0]
    vs = [0]
    for wi, vi in items:
        new = [(w + wi, v + vi) for w, v in zip(ws, vs) if w + wi <= W]
        merged = sorted(list(zip(ws, vs)) + new)
        nws = []
        nvs = []
        best = -1
        for w, v in merged:
            if v > best:
                nws.append(w)
                nvs.append(v)
                best = v
        ws, vs = nws, nvs
    return vs[-1] if vs else 0


def solve_case(items, W, sum_w, sum_v):
    """Pick the cheapest exact method for one case."""
    n = len(items)
    if n == 0:
        return 0
    if sum_w <= W:
        return sum_v
    cost_cap = n * W
    cost_val = n * sum_v
    if cost_cap <= 2000000 and cost_cap <= cost_val:
        return cap_dp(items, W)
    if cost_val <= 2000000:
        return val_dp(items, W, sum_v)
    if n <= 30:
        return mitm(items, W)
    return pareto(items, W)


def main():
    # The harness mounts the case under /input and /output in Docker;
    # under the process driver it hands the same directories through
    # MAKEFUN_INPUT_DIR / MAKEFUN_OUTPUT_DIR instead.  Honor both.
    in_dir = os.environ.get("MAKEFUN_INPUT_DIR", "/input")
    out_dir = os.environ.get("MAKEFUN_OUTPUT_DIR", "/output")
    name = None
    for entry in os.listdir(in_dir):
        if os.path.isfile(in_dir + "/" + entry):
            name = entry
            break
    if name is None:
        return
    with open(in_dir + "/" + name, "rb") as f:
        data = f.read()
    nums = list(map(int, data.split()))
    t = nums[0]
    pos = 1
    out = []
    append = out.append
    solve = solve_case
    for _ in range(t):
        n = nums[pos]
        W = nums[pos + 1]
        pos += 2
        items = []
        sum_w = 0
        sum_v = 0
        for _ in range(n):
            w = nums[pos]
            v = nums[pos + 1]
            pos += 2
            if v == 0 or w > W:
                continue
            items.append((w, v))
            sum_w += w
            sum_v += v
        append(str(solve(items, W, sum_w, sum_v)))
    if name.endswith(".in"):
        out_name = name[:-3] + ".out"
    else:
        out_name = name + ".out"
    os.makedirs(out_dir, exist_ok=True)
    with open(out_dir + "/" + out_name, "w") as f:
        f.write("\n".join(out))
        f.write("\n")


if __name__ == "__main__":
    main()
