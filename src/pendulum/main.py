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
def _():
    return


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
        rod, = ax.plot([0, x[0]], [0, y[0]], "o-")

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
