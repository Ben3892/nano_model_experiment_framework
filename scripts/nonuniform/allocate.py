"""Exact integer-budget allocation with deterministic score and index ties."""
import math

SCALE = 10**12


def allocate(curves, target):
    """Return global and best nonuniform optima at exactly len(curves) * target.

    Each row maps retained width to signed single-layer delta NLL. Keep the
    best prefix separately for paths that have deviated from the uniform arm.
    """
    if not curves or any(target not in row for row in curves):
        raise ValueError("Need a uniform reference")
    budget = target * len(curves)
    states = {(0, False): (0, ())}
    for row in curves:
        next_states = {}
        for width, delta in row.items():
            if type(width) is not int or width <= 0 or not math.isfinite(delta):
                raise ValueError("Invalid width or NLL")
            for (used, changed), (cost, prefix) in states.items():
                if used + width > budget:
                    continue
                key = used + width, changed or width != target
                candidate = cost + round(delta * SCALE), prefix + (width,)
                if key not in next_states or candidate < next_states[key]:
                    next_states[key] = candidate
        states = next_states
    if (budget, True) not in states:
        raise ValueError("No nonuniform solution at this budget")
    a, b = states[budget, False], states[budget, True]
    return dict(A=list(a[1]), B=list(b[1]), objective_A=a[0] / SCALE, objective_B=b[0] / SCALE,
                uniform_global_optimum=a[0] <= b[0], global_widths=list(min(a, b)[1]))
