"""Numerical audit of an already stored IVP. No fitting or solver selection."""

import numpy as np
from record import Payload
from scipy.integrate import solve_ivp


def high_accuracy(wire, q=None):
    """Independent RHS and adaptive high-order reference for verification."""
    data = Payload(wire)
    s = data.spec
    if s.kind != "flow":
        raise ValueError("Expected flow")
    a = data.weights(s.groups, s.m, s.m).transpose(0, 2, 1)
    w = data.weights(s.groups, s.m, s.p).transpose(0, 2, 1)
    bias = data.array(s.groups, s.m)[:, None, :]
    data.done()
    if s.groups == 1:
        from record import grid

        inp = grid(s.sites, s.p)
    else:
        inp = q.transpose(1, 0, 2)
    result = []
    step = inp.shape[1] if s.groups == 1 else 384
    for start in range(0, inp.shape[1], step):
        drive = inp[:, start : start + step] @ w + bias
        axis = int(s.groups == 1)

        def rhs(_time, y, drive=drive, axis=axis):
            state = y.reshape(drive.shape)
            first = np.take(state, [-1], axis=axis)
            last = np.take(state, [0], axis=axis)
            minus = np.concatenate((first, state[:, :-1] if axis else state[:-1]), axis=axis)
            plus = np.concatenate((state[:, 1:] if axis else state[1:], last), axis=axis)
            backward = np.concatenate((state[..., -1:], state[..., :-1]), axis=2)
            forward = np.concatenate((state[..., 1:], state[..., :1]), axis=2)
            z = np.tanh(state + minus / 4 - plus / 8) @ a
            z += 0.09 * (minus - plus) + 0.17 * (backward - forward)
            z -= 0.7 * state
            z += drive
            return z.ravel()

        solution = solve_ivp(
            rhs, (0, 1), np.zeros(drive.size), method="DOP853", t_eval=[1.0], rtol=2e-9, atol=1e-10
        )
        if not solution.success:
            raise ArithmeticError(solution.message)
        result.append(solution.y[:, 0].reshape(drive.shape)[..., : s.d].copy())
    z = np.concatenate(result, axis=1)
    return z[0] if s.groups == 1 else z.transpose(1, 0, 2)


def compare(main, ref):
    diff = main - ref
    return {
        "max_abs": float(np.abs(diff).max()),
        "relative_l2": float(np.linalg.norm(diff.ravel()) / np.linalg.norm(ref.ravel())),
    }
