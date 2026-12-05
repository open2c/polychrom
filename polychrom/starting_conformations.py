import itertools
import operator
import warnings
from math import cos, sin, sqrt
from typing import Callable, Tuple

import numpy as np


def create_spiral(r1, r2, N):
    """
    Creates a "propagating spiral", often used as an easy mitotic-like
    starting conformation.

    Run it with r1=10, r2 = 13, N=5000, and see what it does.
    """
    pi = 3.141592
    points = []
    finished = [False]

    def rad(phi):
        return phi / (2 * pi)

    def ang(radians):
        return 2 * pi * radians

    def coord(phi):
        r = rad(phi)
        return r * sin(phi), r * cos(phi)

    def fullcoord(phi, z):
        c = coord(phi)
        return [c[0], c[1], z]

    def dist(phi1, phi2):
        c1 = coord(phi1)
        c2 = coord(phi2)
        d = sqrt((c1[1] - c2[1]) ** 2 + (c1[0] - c2[0]) ** 2)
        return d

    def nextphi(phi):
        phi1 = phi
        phi2 = phi + 0.7 * pi
        mid = phi2
        while abs(dist(phi, mid) - 1) > 0.00001:
            mid = (phi1 + phi2) / 2.0
            if dist(phi, mid) > 1:
                phi2 = mid
            else:
                phi1 = mid
        return mid

    def prevphi(phi):

        phi1 = phi
        phi2 = phi - 0.7 * pi
        mid = phi2

        while abs(dist(phi, mid) - 1) > 0.00001:
            mid = (phi1 + phi2) / 2.0
            if dist(phi, mid) > 1:
                phi2 = mid
            else:
                phi1 = mid
        return mid

    def add_point(point, points=points, finished=finished):
        if (len(points) == N) or finished[0]:
            points = np.array(points)
            finished[0] = True
            print("finished!!!")
        else:
            points.append(point)

    z = 0
    forward = True
    curphi = ang(r1)
    add_point(fullcoord(curphi, z))
    while True:
        if finished[0]:
            return np.array(points)
        if forward:
            curphi = nextphi(curphi)
            add_point(fullcoord(curphi, z))
            if rad(curphi) > r2:
                forward = False
                z += 1
                add_point(fullcoord(curphi, z))
        else:
            curphi = prevphi(curphi)
            add_point(fullcoord(curphi, z))
            if rad(curphi) < r1:
                forward = True
                z += 1
                add_point(fullcoord(curphi, z))


def _random_points_sphere(N):
    theta = np.random.uniform(0.0, 1.0, N)
    theta = 2.0 * np.pi * theta

    u = np.random.uniform(0.0, 1.0, N)
    u = 2.0 * u - 1.0

    return np.vstack([theta, u]).T


def create_random_walk(step_size, N):
    """
    Creates a freely joined chain of length N with step step_size
    """

    theta, u = _random_points_sphere(N).T

    dx = step_size * np.sqrt(1.0 - u * u) * np.cos(theta)
    dy = step_size * np.sqrt(1.0 - u * u) * np.sin(theta)
    dz = step_size * u

    x, y, z = np.cumsum(dx), np.cumsum(dy), np.cumsum(dz)

    return np.vstack([x, y, z]).T


def create_constrained_random_walk(
    N: int,
    constraint_f: Callable[[Tuple[float, float, float]], bool],
    starting_point=(0, 0, 0),
    step_size=1.0,
    polar_fixed=None,
) -> np.ndarray:
    """
    Creates a constrained freely joined chain of length N with step step_size.
    Each step of a random walk is tested with the constraint function and is
    rejected if the tried step lies outside of the constraint.
    This function is much less efficient than create_random_walk().

    Parameters
    ----------
    N : int
        The number of steps
    constraint_f : callable
        The constraint function.
        Must accept a tuple of 3 floats with the tentative position of a particle
        and return True if the new position is accepted and False is it is forbidden.
    starting_point : a tuple of (float, float, float)
        The starting point of a random walk.
    step_size: float
        The size of a step of the random walk.
    polar_fixed: float, optional
        If specified, the random_walk is forced to fix the polar angle at polar_fixed.
        The implementation includes backtracking if no steps were possible, but if seriously overconstrained,
        the algorithm can get stuck in an infinite loop.
    """

    i = 1
    j = N
    n_reps = 0
    out = np.full((N, 3), np.nan)
    out[0] = starting_point

    while i < N:
        if j == N:
            theta, u = _random_points_sphere(N).T
            if polar_fixed is not None:
                # fixes the polar angle in uniform distribution on the sphere
                u = np.cos(polar_fixed) * np.ones(len(u))
            dx = step_size * np.sqrt(1.0 - u * u) * np.cos(theta)
            dy = step_size * np.sqrt(1.0 - u * u) * np.sin(theta)
            dz = step_size * u
            d = np.vstack([dx, dy, dz]).T
            n_reps += 1
            j = 0
        if polar_fixed is not None and i > 1:
            # Rotate the generated point to a coordinate system with the previous
            # displacement pointing along the z-axis

            past_displacement = out[i - 1] - out[i - 2]

            vec_to_rot = d[j]  # type: ignore
            rot_axis = np.cross(past_displacement, np.array([0, 0, 1]))
            rot_axis = rot_axis / np.linalg.norm(rot_axis)
            rot_angle = -np.arccos(np.dot(past_displacement, np.array([0, 0, 1])) / np.linalg.norm(past_displacement))
            # Rotating with the Rodriques' rotation formula
            # https://en.wikipedia.org/wiki/Rodrigues%27_rotation_formula
            next_displacement = (
                vec_to_rot * np.cos(rot_angle)
                + np.cross(rot_axis, vec_to_rot) * np.sin(rot_angle)
                + rot_axis * np.dot(rot_axis, vec_to_rot) * (1 - np.cos(rot_angle))
            )
            # Add the rotated point
            new_p = out[i - 1] + next_displacement
        else:
            new_p = out[i - 1] + d[j]  # type: ignore

        if constraint_f(new_p):
            out[i] = new_p
            i += 1

        j += 1
        if n_reps > 2:
            if i != 1:
                # Backtracking if no moves are possible
                i -= 1
                n_reps = 0
            else:
                # If the first point is reached, there is nothing to do
                raise RuntimeError(
                    "The walk-generation cannot take the first step! Have another look at the"
                    " constraints and initial condition"
                )

    return out


def _legacy_random_sampler():
    """
    Return functions ``randint(n)`` and ``random()`` that give the same numbers as
    ``np.random.randint(0, n)`` and ``np.random.random()``, and a function ``sync()`` that
    advances numpy's global random state to where these ``np.random`` calls would have left it.

    Every ``np.random`` call costs a few microseconds, which dominates loops that draw one
    number at a time. These functions take the 32-bit words of the global MT19937 generator
    in bulk and turn them into numbers the way numpy's legacy ``RandomState`` does; NEP 19
    keeps that stream fixed. If the global generator is not MT19937 (see
    ``np.random.set_bit_generator``), they fall back to the ``np.random`` functions.
    """
    state = np.random.get_state(legacy=False)
    if state["bit_generator"] != "MT19937":
        return (lambda n: np.random.randint(0, n)), np.random.random, lambda: None

    bitgen = np.random.MT19937()
    bitgen.state = state
    chunk_size = 1 << 16
    chunk = iter(())
    n_chunks = 0

    def chunks():
        nonlocal chunk, n_chunks
        while True:
            chunk = iter(bitgen.random_raw(chunk_size).tolist())
            n_chunks += 1
            yield chunk

    next_word = itertools.chain.from_iterable(chunks()).__next__

    def randint(n):
        # Masked rejection sampling, as numpy's random_bounded_uint64_fill
        high = n - 1
        if high > 0:
            mask = (1 << high.bit_length()) - 1
            value = next_word() & mask
            while value > high:
                value = next_word() & mask
            return value
        if high < 0:
            raise ValueError("high <= low")
        return 0  # numpy does not draw for a range of one

    def random():
        # 53-bit double, as numpy's mt19937_next_double
        return ((next_word() >> 5) * 67108864.0 + (next_word() >> 6)) / 9007199254740992.0

    def sync():
        bitgen.state = state
        bitgen.random_raw(n_chunks * chunk_size - operator.length_hint(chunk))
        state["state"] = bitgen.state["state"]
        np.random.set_state(state)

    return randint, random, sync


def grow_cubic(N, boxSize, method="standard"):
    """
    This function grows a ring or linear polymer on a cubic lattice
    in the cubic box of size boxSize.

    If method=="standard, grows a ring starting with a 4-monomer ring in the middle

    if method =="extended", it grows a ring starting with a long ring
    going from z=0, center of XY face, to z=boxSize center of XY face, and back.

    If method="linear", then it grows a linearly organized chain from 0 to size.
    The chain may stick out of the box by one, (N%2 != boxSize%2), or be flush with the box otherwise

    Parameters
    ----------
    N: chain length. Must be even for rings.
    boxSize: size of a box where polymer is generated.
    method: "standard", "linear" or "extended"


    """
    if N > boxSize**3:
        raise ValueError("Steps has to be less than size^3")
    if N > 0.9 * boxSize**3:
        warnings.warn("N > 0.9 * boxSize**3. It will be slow")
    if (N % 2 != 0) and (method != "linear"):
        raise ValueError("N has to be multiple of 2 for rings")

    t = boxSize // 2
    if method == "standard":
        a = [(t, t, t), (t, t, t + 1), (t, t + 1, t + 1), (t, t + 1, t)]

    elif method == "extended":
        a = []
        for i in range(1, boxSize):
            a.append((t, t, i))

        for i in range(boxSize - 1, 0, -1):
            a.append((t, t - 1, i))
        if len(a) > N:
            raise ValueError("polymer too short for the box size")

    elif method == "linear":
        a = []
        for i in range(0, boxSize + 1):
            a.append((t, t, i))
        if (len(a) % 2) != (N % 2):
            a = a[1:]
        if len(a) > N:
            raise ValueError("polymer too short for the box size")

    else:
        raise ValueError("method should be: standard, extended, or linear")

    # Store lattice sites as flat indices into a grid with a margin of two sites around the box: sites
    # of the chain have coordinates in [0, boxSize], and a move goes at most one step further.
    # `free` is 1 for sites inside the box [1, boxSize]^3 that are not yet taken by the chain.
    side = boxSize + 3
    stride = (side * side, side, 1)
    free = np.zeros((side, side, side), np.uint8)
    free[2:-1, 2:-1, 2:-1] = 1
    free = bytearray(free.tobytes())
    chain = [((x + 1) * side + y + 1) * side + z + 1 for x, y, z in a]
    for site in chain:
        free[site] = 0
    axis_of_step = {stride[0]: 0, stride[1]: 1, stride[2]: 2}

    # Bonds the chain can grow at; a linear chain has no bond from its last site back to its first
    n_bonds = len(chain) - 1 if method == "linear" else len(chain)
    randint, random, sync = _legacy_random_sampler()
    try:
        for i in range((N - len(chain)) // 2):
            while True:
                t = randint(n_bonds)
                t0 = chain[t]
                t1 = chain[t + 1] if t != len(chain) - 1 else chain[0]
                cur_direction = axis_of_step[abs(t1 - t0)]
                while True:
                    direction = randint(3)
                    if direction != cur_direction:
                        break
                shift = stride[direction] if random() > 0.5 else -stride[direction]
                t3 = t0 + shift
                t4 = t1 + shift
                if free[t3] and free[t4]:
                    chain[t + 1 : t + 1] = (t3, t4)
                    free[t3] = free[t4] = 0
                    n_bonds += 2
                    break
    finally:
        sync()

    if not chain:
        return np.array([]) - 1
    return np.stack(np.unravel_index(chain, (side, side, side)), axis=1) - 2
