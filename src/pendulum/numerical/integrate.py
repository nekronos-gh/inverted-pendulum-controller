import numpy as np
import numpy.typing as npt

from pendulum.numerical.types import Derivative, Method, State


def rk4(f: Derivative, t: float, s: State, h: float) -> tuple[float, State]:
    """Runga-Kutta method for approximately solving a function trhough its differential function"""
    k1 = f(t, s)
    k2 = f(t + h / 2, s + k1 * h / 2)
    k3 = f(t + h / 2, s + k2 * h / 2)
    k4 = f(t + h, s + k3 * h)
    return (t + h, s + (k1 + 2 * k2 + 2 * k3 + k4) / 6 * h)


def integrate(
    method: Method,
    function: Derivative,
    s0: npt.NDArray[np.float64],
    a: float,
    b: float,
    h: float,
) -> tuple[State, State]:
    """Integrate function from a to b using iterative numerical methods"""
    steps = int((b - a) / h)
    states = np.zeros((steps, s0.size))
    times = np.zeros(steps)

    s = s0  # initial state
    t = a  # initial time
    for idx in range(steps):
        times[idx] = t
        states[idx] = s
        t, s = method(function, t, s, h)
    return times, states
