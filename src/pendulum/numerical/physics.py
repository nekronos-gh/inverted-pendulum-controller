import numpy as np

from pendulum.numerical.types import State


# Acceleration of a system given:
# w0: Characteristic angular frequency
# g: Dampening coefficient
# x: Angular displacement from the upright position
# v: Angular velocity
def angular_acceleration(t: float, x: float, v: float, u: float) -> float:
    w0 = 1
    gamma = 0.2
    return w0**2 * x - gamma * v + u


def pendulum(t: float, s: State) -> State:
    x, v = s
    return np.array([v, angular_acceleration(t, x, v, 0)])
