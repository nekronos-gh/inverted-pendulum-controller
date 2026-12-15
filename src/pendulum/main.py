import marimo

__generated_with = "0.26.1"
app = marimo.App(width="medium")


@app.cell
def _():
    import matplotlib.pyplot as plt
    import numpy as np
    from matplotlib.animation import FuncAnimation

    from pendulum.model import Pendulum

    return FuncAnimation, Pendulum, np, plt


@app.cell
def _(Pendulum, np, plt):
    def is_stable(eta, tau):
        """True if the swing is still shrinking at the end of a 100 s run"""
        WINDOW = 500
        TIME_RANGE = (0, 100)
        S0 = (0.1, 0.0)  # Small perturbation in initial state
        STEP_SIZE = 0.02

        with np.errstate(all="ignore"):
            x = (
                Pendulum(*S0, eta=eta, tau=tau)
                .simulate(*TIME_RANGE, STEP_SIZE)
                .states[:, 0]
            )
        before = np.abs(x[-WINDOW * 2 : -WINDOW]).max()  # largest swing, t = 80-90
        after = np.abs(x[-WINDOW:]).max()  # largest swing, t = 90-100
        # Overflowed runs give NaN, and NaN comparisons are False: unstable
        # Euristic for cheking if its stabilizing
        return after == 0 or after < before

    def critical_delay(eta, low, high, steps):
        """Bisect for the delay where the system stops being stable

        Assumes stable at `low`, unstable at `high`, and a single switch between
        """
        for _ in range(steps):
            middle = (low + high) / 2
            if is_stable(eta, middle):
                low = middle
            else:
                high = middle
        return (low + high) / 2

    def run(eta, tau, final_time=200.0):
        """Simulate one pendulum and return it; its trajectory is in .simulation"""
        pendulum = Pendulum(0.1, 0.0, eta=eta, tau=tau)
        with np.errstate(all="ignore"):
            pendulum.simulate(0.0, final_time, 0.02)
        return pendulum

    def is_limit_cycle(pendulum, windows=5, window=500):
        """True if the swing settles to a steady, nonzero size

        Looks at the largest swing in each of the last `windows` 10 s windows
        """
        x = pendulum.simulation.states[:, 0]
        swings = np.abs(x[-windows * window :]).reshape(windows, window).max(axis=1)
        return bool(
            np.all(np.isfinite(swings))  # didn't blow up
            and swings.min() > 1e-6  # didn't die out
            and swings.max() < 1.1 * swings.min()  # same size in every window
        )

    def plot_critical():
        """Plot critial Tau values where it moves from stable to unstable"""
        TAU_RANGE = (0, 0.4)
        SAMPLING_SIZE = 10
        eta_values = np.logspace(0, 4, 20)
        tau_c = np.array(
            [critical_delay(eta, *TAU_RANGE, SAMPLING_SIZE) for eta in eta_values]
        )

        fig, ax = plt.subplots(figsize=(8, 5))
        ax.plot(eta_values, tau_c, "ko-")
        ax.fill_between(
            eta_values, TAU_RANGE[0], tau_c, color="green", alpha=0.2, label="stable"
        )
        ax.fill_between(
            eta_values, tau_c, TAU_RANGE[1], color="red", alpha=0.2, label="unstable"
        )
        ax.set_xscale("log")

        ax.set_ylim(*TAU_RANGE)
        ax.set_xlabel(r"Learning rate $\eta$")
        ax.set_ylabel(r"Sensor delay $\tau$")
        ax.set_title(r"Critical delay $\tau_c(\eta)$")
        ax.legend()
        plt.show()

    plot_critical()


@app.cell
def _(Pendulum, plt):
    TAU = 0.1
    ETA = 0.5

    def visualize():
        pendulum = Pendulum(0.1, 0.0, tau=TAU, eta=ETA)
        simulation = pendulum.simulate(0.0, 100.0, 0.1)
        times = simulation.times
        states = simulation.states

        fig, ((ax1, ax2), (ax3, ax4)) = plt.subplots(2, 2, figsize=(10, 7))
        fig.suptitle("Pendulum and controller dynamics")

        ax1.plot(states[:, 0], states[:, 1])
        ax1.set_title("Pendulum phase space")
        ax1.set_xlabel("Angular position")
        ax1.set_ylabel("Angular velocity")
        ax1.grid(True, alpha=0.3)

        ax2.plot(states[:, 2], states[:, 3])
        ax2.set_title("Controller parameter space")
        ax2.set_xlabel("Position weight ($w_1$)")
        ax2.set_ylabel("Velocity weight ($w_2$)")
        ax2.grid(True, alpha=0.3)

        ax3.plot(times, states[:, 2])
        ax3.set_title("Position weight over time")
        ax3.set_xlabel("Time")
        ax3.set_ylabel("$w_1$")
        ax3.grid(True, alpha=0.3)

        ax4.plot(times, states[:, 3])
        ax4.set_title("Velocity weight over time")
        ax4.set_xlabel("Time")
        ax4.set_ylabel("$w_2$")
        ax4.grid(True, alpha=0.3)

        fig.tight_layout()
        plt.show()

    visualize()


@app.cell
def _(FuncAnimation, Pendulum, np, plt):
    def to_cartesian(angle, length):
        return np.sin(angle) * length, np.cos(angle) * length

    def animate():
        length = 1.0
        initial_time, final_time = 0.0, 10.0
        step_size = 0.001
        pendulum = Pendulum(angle=0.1, velocity=0.0, w1=0.1, w2=0.1)
        simulation = pendulum.simulate(initial_time, final_time, step_size)
        times = simulation.times
        states = simulation.states

        fig, ax = plt.subplots()
        ax.set_xlim(-1.2 * length, 1.2 * length)
        ax.set_ylim(-1.2 * length, 1.2 * length)
        ax.set_aspect("equal")

        x, y = to_cartesian(states[:, 0], length)
        (rod,) = ax.plot([0, x[0]], [0, y[0]], "o-")

        def update(frame: int):
            rod.set_data([0, x[frame]], [0, y[frame]])
            return (rod,)

        animation = FuncAnimation(
            fig,
            update,
            frames=range(0, len(times), 4),
            interval=step_size * 4 * 1000,
            blit=True,
            repeat=False,
        )
        return animation

    animation = animate()


if __name__ == "__main__":
    app.run()
