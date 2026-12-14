import numpy as np

from .numerical.integrate import integrate, rk4
from .numerical.types import HistoryLookup, Simulation, State


class Pendulum:
    """Model a pendulum with delayed feedback and controller parameters"""

    def __init__(
        self,
        angle: float,
        velocity: float,
        w1: float = 0.001,
        w2: float = 0.001,
        *,
        tau: float = 0.0,
        eta: float = 0.01,
    ) -> None:
        """Initialize the pendulum's state and model parameters

        Args:
            angle: Initial angular displacement
            velocity: Initial angular velocity
            w1: Initial value for the third state component
            w2: Initial value for the fourth state component
            tau: Delay used by the feedback controller
            eta: Adaptation rate for the controller weights
        """
        # State layout: position, velocity, and the two controller weights
        self.initial_state: State = np.array([angle, velocity, w1, w2])
        self.simulation: Simulation | None = None
        self.tau = tau  # Feedback delay
        self.eta = eta  # Controller adaptation rate
        self.w0 = 1.0  # Natural frequency
        self.gamma = 0.2  # Damping coefficient

    def _controller(self, w1: float, w2: float, x: float, v: float) -> float:
        """Return the control input from position and velocity feedback"""
        return -w1 * x - w2 * v

    def _angular_acceleration(self, x: float, v: float, u: float) -> float:
        """Calculate angular acceleration from state and control input"""
        return self.w0**2 * x - self.gamma * v + u

    def _dde(self, t: float, s: State, history: HistoryLookup) -> State:
        """Evaluate the delayed differential equation using prior state history"""
        position, velocity, w1, w2 = s
        delayed_position, delayed_velocity = history(t - self.tau)[:2]
        return np.array(
            [
                velocity,  # Derivative of position
                self._angular_acceleration(
                    position,
                    velocity,
                    self._controller(w1, w2, delayed_position, delayed_velocity),
                ),  # Derivative of velocity
                self.eta * position * delayed_position,  # Derivative of w1
                self.eta * position * delayed_velocity,  # Derivative of w2
            ]
        )

    def simulate(
        self,
        initial_time: float,
        final_time: float,
        step_size: float,
    ) -> Simulation:
        """Run the pendulum simulation and store its resulting trajectory

        Args:
            initial_time: Start time of the integration
            final_time: End time of the integration
            step_size: Time increment used by the numerical method

        Returns:
            The sampled times and corresponding state vectors
        """
        self.simulation = integrate(
            rk4,
            self._dde,
            self.initial_state,
            initial_time,
            final_time,
            step_size,
        )
        return self.simulation
