import numpy as np

from pendulum.numerical.types import (DelayedDerivative, Derivative,
                                      FloatArray, Simulation, State,
                                      StepMethod, StepResult)


def rk4(f: Derivative, t: float, s: State, h: float) -> StepResult:
    """Advance one state by one step using the fourth-order Runge-Kutta method"""
    k1 = f(t, s)
    k2 = f(t + h / 2, s + k1 * h / 2)
    k3 = f(t + h / 2, s + k2 * h / 2)
    k4 = f(t + h, s + k3 * h)
    return (t + h, s + (k1 + 2 * k2 + 2 * k3 + k4) / 6 * h)


class _StateHistory:
    """Provide interpolation over the portion of a trajectory computed so far"""

    def __init__(
        self,
        times: FloatArray,
        states: FloatArray,
        initial_state: State,
    ) -> None:
        self.times = times
        self.states = states
        self.initial_state = initial_state
        self.count = 0

    def append(self, time: float, state: State) -> None:
        """Record one computed state for subsequent delayed lookups"""
        self.times[self.count] = time
        self.states[self.count] = state
        self.count += 1

    def interpolate(self, time: float) -> State:
        """Linearly interpolate history, clamping outside recorded times"""
        if self.count == 0:
            return self.initial_state

        times = self.times[: self.count]
        states = self.states[: self.count]
        upper = int(np.searchsorted(times, time, side="right"))

        if upper == 0:
            return states[0]
        if upper == self.count:
            return states[-1]

        lower = upper - 1
        alpha = (time - times[lower]) / (times[upper] - times[lower])
        return states[lower] + alpha * (states[upper] - states[lower])


def integrate(
    method: StepMethod,
    function: DelayedDerivative,
    initial_state: State,
    initial_time: float,
    final_time: float,
    step_size: float,
) -> Simulation:
    """Integrate a delayed differential equation and return its trajectory

    The derivative receives a history lookup for states computed up to the
    current integration step
    """
    steps = int((final_time - initial_time) / step_size)
    times = np.empty(steps, dtype=np.float64)
    states = np.empty((steps, initial_state.size), dtype=np.float64)
    history = _StateHistory(times, states, initial_state)

    def derivative(time: float, state: State) -> State:
        return function(time, state, history.interpolate)

    state = initial_state
    time = initial_time
    for _ in range(steps):
        history.append(time, state)
        time, state = method(derivative, time, state, step_size)

    return Simulation(times=times, states=states)
