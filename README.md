# Pendulum: adaptive control of an inverted pendulum with delay

An inverted pendulum is held upright by a simple learning controller that reads
its sensors with a delay τ and adapts its weights at a learning rate η. The
project simulates it with a hand-written RK4 solver, finds the critical delay
where the controller stops working, and looks at the stable, critical and
divergent regimes (phase portraits and Lyapunov exponent).

## Running the notebook

Requires Python 3.13+ and [uv](https://docs.astral.sh/uv/).

```sh
uv sync
uv run marimo edit src/pendulum/main.py
```

This opens the notebook in the browser. Running all cells takes about 40 seconds.
