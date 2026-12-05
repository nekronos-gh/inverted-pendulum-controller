import marimo

__generated_with = "0.26.1"
app = marimo.App(width="medium")


@app.cell
def _():
    import marimo as mo
    import matplotlib.pyplot as plt
    import numpy as np

    return mo, np, plt


@app.cell(hide_code=True)
def _(np, plt):
    from pendulum.numerical.physics import pendulum
    from pendulum.numerical.integrate import integrate, rk4

    def visualize():
        s0 = np.array([0.1, 0.0, 0.001, 0.0001])

        times, states = integrate(
            rk4, pendulum, s0, 0, 100, 0.01
        )

        plt.plot(states[:, 0], states[:, 1])

        plt.show()

    visualize()
    return integrate, pendulum, rk4


@app.cell
def _(integrate, mo, np, pendulum, plt, rk4):
    from matplotlib.animation import FuncAnimation

    def to_cartesian(angle, L):
        return np.sin(angle)*L, np.cos(angle)*L


    def animate():
        # Rod length
        L = 1
        # Initial state
        t0, tf = 0, 30
        s0 = np.array([0.1, 0.0, 0.1, 0.1])
        h = 0.001

        times, states = integrate(
            rk4, pendulum, s0, t0, tf, h
        )
        fig, ax = plt.subplots()

        ax.set_xlim(-1.2 * L, 1.2 * L)
        ax.set_ylim(-1.2 * L, 1.2 * L)
        ax.set_aspect("equal")

        x, y = to_cartesian(states[:, 0], L)
        rod, = ax.plot([0, x[0]], [0, y[0]], "o-")


        def update(frame: int):
            rod.set_data([0, x[frame]], [0, y[frame]])
            return (rod,)

        animation = FuncAnimation(
            fig,
            update,
            frames=range(0, len(times), 4),
            interval=h * 4 * 1000,
            blit=True,
            repeat=False,
        )
        animation.save("pendulum.mp4", writer="ffmpeg")
        with open("pendulum.mp4", "rb") as f:
            return mo.video(f.read())



    animate()


if __name__ == "__main__":
    app.run()
