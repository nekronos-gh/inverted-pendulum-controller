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


# Controler of the pendulum
# w1: corrects angular displacement
# w2: corrects angular velocity with dampening
def controller(t, w1, w2, x, v):
    return -w1 * x - w2 * v


# F(t, S)
# Governs the physical behaviour of our pendulum
def pendulum(t: float, s: State) -> State:
    x, v, w1, w2 = s
    eta = 0.1
    return np.array(
        [
            v,
            angular_acceleration(t, x, v, controller(t, w1, w2, x, v)),
            eta * x**2,
            eta * x * v,
        ]
    )
