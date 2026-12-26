"""Local/global implicit mass-spring dynamics with a fixed support at the waist."""
import numpy as np
from scipy import sparse
from scipy.sparse.linalg import splu

from .body import Form, Settings
from .panels import Shell

DT = 1 / 60
STEPS = 90
ITERATIONS = 12


def norm(vec):
    return np.sqrt(np.einsum("ij,ij->i", vec, vec))


def area(rest):
    a, b = rest[:, 1] - rest[:, 0], rest[:, 2] - rest[:, 0]
    return .5 * np.abs(a[:, 0] * b[:, 1] - a[:, 1] * b[:, 0])


def _mat(rows, cols, weights, shape):
    return sparse.coo_matrix((weights.ravel(), (rows.ravel(), cols.ravel())), shape=shape).tocsr()


def _operators(shell: Shell):
    # Assemble separately for each incident triangle, preserving both rest
    # lengths at a sewn edge. Half stiffness per incidence.
    width = len(shell.drop)
    ids = np.vstack([np.roll(shell.faces, i, axis=1) for i in range(3)])
    flat = np.vstack([np.roll(shell.rest, i, axis=1) for i in range(3)])
    u, v = flat[:, 1] - flat[:, 0], flat[:, 2] - flat[:, 0]
    length = norm(u)
    if np.min(length) < .001:
        raise ValueError("An edge shorter than 1 mm makes the simulation unreliable")
    incidence = _mat(np.repeat(np.arange(len(ids)), 2), ids[:, :2],
                     np.tile([1., -1.], len(ids)), (len(ids), width))
    # For each shared edge ab, C and D are opposite corners on either
    # side. A height-weighted average of C,D lies on ab when unfolded.
    # Penalize departure from this rest position to resist out-of-plane folds.
    code = np.minimum(ids[:, 0], ids[:, 1]) * width + np.maximum(ids[:, 0], ids[:, 1])
    order = np.argsort(code)
    same = np.flatnonzero(np.diff(code[order]) == 0)
    i, j = order[same], order[same + 1]
    t = np.einsum("ij,ij->i", u, v) / length**2
    h = norm(v - t[:, None] * u)
    if h.min() < .0005:
        raise ValueError("A triangle is too thin for the cloth solver")
    wi = h[j] / (h[i] + h[j])
    foot = wi * t[i] + (1 - wi) * (1 - t[j])
    cols = np.c_[ids[i], ids[j, 2]]
    weights = np.c_[foot - 1, -foot, wi, 1 - wi]
    bend = _mat(np.repeat(np.arange(len(i)), 4), cols, weights, (len(i), width))
    return incidence, length, bend


def settle(shell: Shell, form: Form, initial, settings: Settings):
    springs, length, bends = _operators(shell)
    mass = np.bincount(shell.faces.ravel(), np.repeat(area(shell.rest), 3))
    inertia = mass * (settings.mass_g_m2 / 3000.) / DT**2
    kt = (springs.T * (.5 * settings.stretch_n_m)).tocsr()
    # Split contact from elastic response. The scaled dual accumulates the
    # collision correction so the next global solve can balance it, instead
    # of repeatedly pulling the cloth back through the form.
    rho = 1.6
    system = (sparse.diags(inertia + rho) + kt @ springs + settings.bend_n_m * (bends.T @ bends))
    # Exact Dirichlet boundary condition on the support ring.
    free = np.ones(len(initial), bool)
    free[shell.waist] = False
    solve = splu(system[free][:, free].tocsc()).solve
    fixed = system[free][:, ~free] @ initial[~free]
    xyz = initial.copy()
    velocity = np.zeros_like(xyz)
    frames = [xyz.copy()]
    dual = np.zeros_like(xyz)
    for _ in range(STEPS):
        previous = xyz.copy()
        velocity[:, 1] -= 9.81 * DT
        xyz[free] += velocity[free] * DT
        target = inertia[free, None] * xyz[free] - fixed
        for _ in range(ITERATIONS):
            diff = springs @ xyz
            diff *= (length / np.maximum(norm(diff), 1e-12))[:, None]
            xyz[free] = solve(target + (kt @ diff + rho * (xyz - dual))[free])
            trial = xyz + dual
            xyz[:] = trial
            form.project(xyz)
            dual = trial - xyz
            dual[~free] = 0.
            xyz[~free] = initial[~free]
        velocity = (xyz - previous) * (.93 / DT)
        if not np.isfinite(xyz).all() or np.max(np.abs(xyz)) > 4:
            raise ValueError("Unstable simulation")
        frames.append(xyz.copy())
    return np.stack(frames)
