import marimo

__generated_with = "0.26.1"
app = marimo.App(width="medium")


@app.cell
def _():
    import matplotlib.pyplot as plt
    import numpy as np
    from matplotlib.animation import FuncAnimation

    from pendulum.model import Pendulum

    return Pendulum, np, plt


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

        # The point used by the next cell
        CHOSEN = 3
        chosen_eta, chosen_tau = eta_values[CHOSEN], tau_c[CHOSEN]
        ax.plot(chosen_eta, chosen_tau, "o", ms=5, color="gold",
                markeredgecolor="black", zorder=3)
        ax.annotate(
            f"$\\eta$ = {chosen_eta:.3f}\n$\\tau_c$ = {chosen_tau:.4f}",
            xy=(chosen_eta, chosen_tau),
            xytext=(chosen_eta * 4, chosen_tau - 0.12),
            arrowprops=dict(arrowstyle="->", color="black"),
            bbox=dict(boxstyle="round", fc="white", ec="black"),
        )

        ax.set_ylim(*TAU_RANGE)
        ax.set_xlabel(r"Learning rate $\eta$")
        ax.set_ylabel(r"Sensor delay $\tau$")
        ax.set_title(r"Critical delay $\tau_c(\eta)$")
        ax.legend()
        plt.show()
        return chosen_eta, chosen_tau

    critical_eta, critical_tau = plot_critical()
    return critical_eta, critical_tau


@app.cell
def _(Pendulum, critical_eta, critical_tau, np, plt):
    def plot_regimes():
        """Phase portraits (x vs v) and weight trajectories (w1 vs w2) per regime"""
        ETA = critical_eta  # chosen point from the previous cell
        STEP_SIZE = 0.02
        CUTOFF = 3.0  # stop plotting a run once |x| passes this (it is blowing up)
        regimes = {
            "Overdamped/Stable": critical_tau - 0.08,
            # Critical delay: swings slowly, never a true cycle
            "Limit Cycle": critical_tau,
            "Chaotic/Divergent": critical_tau + 0.03,
        }

        fig, axes = plt.subplots(2, 3, figsize=(14, 8))
        for column, (name, tau) in enumerate(regimes.items()):
            with np.errstate(all="ignore"):
                states = (
                    Pendulum(0.1, 0.0, eta=ETA, tau=tau)
                    .simulate(0.0, 300.0, STEP_SIZE)
                    .states
                )
            blown_up = ~(np.abs(states[:, 0]) < CUTOFF)  # NaN counts as blown up
            if blown_up.any():
                states = states[: np.argmax(blown_up)]
            x, v, w1, w2 = states.T

            phase, weights = axes[:, column]
            phase.plot(x, v, lw=0.8)
            phase.plot(x[0], v[0], "go", label="start")
            phase.plot(x[-1], v[-1], "rx", label="end")
            phase.set_title(f"{name}\n$\\eta$ = {ETA:.3f}, $\\tau$ = {tau:.4f}")
            phase.set_xlabel("Angle $x$")
            phase.set_ylabel("Angular velocity $v$")

            weights.plot(w1, w2, lw=0.8)
            weights.plot(w1[0], w2[0], "go", label="start")
            weights.plot(w1[-1], w2[-1], "rx", label="end")
            weights.set_xlabel("$w_1$")
            weights.set_ylabel("$w_2$")

            for ax in (phase, weights):
                ax.grid(True, alpha=0.3)
                ax.legend(loc="best")

        fig.suptitle("Phase portraits (top) and weight trajectories (bottom)")
        fig.tight_layout()
        plt.show()

    plot_regimes()


if __name__ == "__main__":
    app.run()
