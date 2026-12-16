#set document(title: "Adaptive control of an inverted pendulum with sensor delay")
#set page(paper: "a4", margin: 2.2cm, numbering: "1")
#set text(size: 11pt)
#set par(justify: true)
#set heading(numbering: "1.")
#set figure(gap: 0.8em)
#show figure.caption: set text(size: 9.5pt)

#align(center)[
  HPC Master program 2026-2027 \
  Course: Computational Physics \
  Lecturer: Dr. Ana Proykova, Prof. Doctor Habil \
  #v(0.6em)
  Interim Project: \
  #text(size: 15pt, weight: "bold")[Adaptive control of an inverted pendulum with sensor delay] \
  #v(0.4em)
  Student: Eduardo Rodríguez Sánchez, fac \# ........, Sofia University \
  #link(
    "https://github.com/nekronos-gh/inverted-pendulum-controller",
  )[github.com/nekronos-gh/inverted-pendulum-controller] \
  2026
]

#v(1em)

= Introduction

An inverted pendulum falls over on its own, so something has to keep pushing it back up. A person balancing a stick on their finger does exactly this, and so does a robot. We will call this balancing agent a *controller*.

Since we are working with a real system, we have to account for external factors (e.g. sensor speed, cable latency or processing speed), which make the controller read the states of the system with a delay of $tau$. If the delay is small the pendulum can be held up, and if it is too large the corrections of the controller arrive too late and they push the pendulum the wrong way.

In this project the controller is not tuned by hand: it _learns_ its two gains while it is working, with a learning rate $eta$. So there are two things that can go wrong, the delay and learning too fast, and the goal is to find for which pairs $(eta, tau)$ the pendulum stays up.

The classical work on this problem is by Stépán @stepan1989, who studied how delays change the stability of mechanical systems, and the adaptive rule we use is in the spirit of the old Widrow-Hoff learning rule @widrow1960.
More recent work has moved from machines to people and to learning systems: experiments on human stick balancing measure how the reaction delay limits what we can balance @cabrera2002 @stepan2009 @insperger2013, and adaptive control is now studied together with modern machine learning @annaswamy2021.

== Why is research in the field of interest?

+ *Human balance.* Experiments where people balance a stick show that the reaction delay sets a limit on what can be balanced, and that near this limit the motion becomes intermittent: long quiet periods broken by sudden corrections @cabrera2002 @stepan2009. Insperger, Milton and Stépán showed that adding extra information to the feedback can push this limit further @insperger2013.
+ *Delay as a tool.* Delay is not always the enemy: Pyragas @pyragas1992 showed that feeding back a delayed copy of a signal can be used to _control_ chaos. So knowing where delay stabilises and where it destabilises is useful in both directions.
+ *Learning controllers with latency.* Controllers that adapt while they work (or are trained, as in reinforcement learning) are now common in robotics, and they always run with some latency. Annaswamy and Fradkov @annaswamy2021 review how adaptive control and learning grew together. A small model like ours shows in a simple way how learning speed and delay interact.


== The model

The pendulum has an angle $x(t)$ and an angular velocity $v(t)$:

$ (dif x) / (dif t) = v(t) $
$ (dif v) / (dif t) = w_0^2 x(t) - gamma v(t) + u(t) $

where $w_0^2 x(t)$ is gravity (pulling the pendulum away from upright), $gamma v(t)$ is friction, and $u(t)$ is the controller, which only sees the delayed state:

$ u(t) = -w_1(t) x(t - tau) - w_2(t) v(t - tau) $

The weights learn by gradient descent:

$ (dif w_1) / (dif t) = eta x(t)x(t- tau) $
$ (dif w_2) / (dif t) = eta x(t)v(t- tau) $

so the full state has four variables $S = mat(x; v; w_1; w_2)$. Throughout this project we use $w_0 = 1$ and $gamma = 0.2$ as the selected parameters.

#pagebreak()

= My contribution

- A small simulation library written from scratch: an RK4 solver and a delayed-equation integrator that keeps a history of the past states.
- A sweep over the learning rate $eta$ that finds the critical delay $tau_c(eta)$ with a binary search.
- Phase portraits of the three regimes (stable, critical, divergent) and an estimate of the largest Lyapunov exponent as an independent check of $tau_c$.

= Implementation

== Numerical method

The equations cannot be solved analytically, because the weights and the state feed into each other, so we use RK4. It takes four slopes inside one step of size $h$ and averages them:

$ k_1 = F(t, S_n) $
$ k_2 = F(t + h/2, S_n + k_1 h/2 ) $
$ k_3 = F(t + h/2, S_n + k_2 h/2 ) $
$ k_4 = F(t + h, S_n + k_3 h ) $
$ S_(n+1) = S_n + (k_1 + 2k_2 + 2k_3 + k_4) /6 h $

Since the weights are part of the state vector $S$, RK4 integrates the pendulum and the learning together, with the same accuracy, and we do not need a separate update for the weights. For the analysis we use $h = 0.02$.

== Calling the derivative step by step

RK4 only needs a function that, given a time and a state, returns the derivative. With the delay, the derivative also needs to look at the past, so we give it a third argument: the history $H$ of all the states computed so far. For our pendulum:

#block(fill: luma(245), inset: 10pt, radius: 4pt, width: 100%, breakable: false)[
  *Function* $F(t, S, H)$ \
  #h(1em) $(x, v, w_1, w_2) <- S$ \
  #h(1em) $(x_d, v_d) <- H(t - tau)$ \
  #h(1em) $u <- -w_1 x_d - w_2 v_d$ \
  #h(1em) *return* $display(mat(v; w_0^2 x - gamma v + u; eta x x_d; eta x v_d))$
]

The integrator then calls this function over and over, four times per step, saving every new state in the history before taking the next step.

#pagebreak()
== The history

The history is just two tables that grow by one row every step: the times $t_0, t_1, ..., t_n$ and the states $S_0, S_1, ..., S_n$. At the end of the run the history _is_ the result of the simulation, so nothing has to be copied.

When $F$ asks for the state at a time $t^*$ there are three cases:

- $t^* < t_0$: the time is before the start of the simulation. We have no past, so we assume the pendulum was resting at its initial state, $S_0$.
- $t^*$ is between two stored times: we *interpolate*.
- $t^* > t_n$: the time is newer than the last stored state. This can happen inside an RK4 step when $tau$ is smaller than $h$. We use the last stored state $S_n$, so in practice the delay can never be smaller than about one step ($h = 0.02$).

== Interpolation

The time $t - tau$ almost never falls exactly on a stored time: $tau$ does not have to be a multiple of $h$, and RK4 also evaluates at half steps. So we look for the two stored times around it, $t_i lt.eq t^* < t_(i+1)$, and draw a straight line between their states:

$ alpha = (t^* - t_i) / (t_(i+1) - t_i) $
$ S(t^*) approx S_i + alpha (S_(i+1) - S_i) $

When $t^*$ is right at $t_i$, $alpha = 0$ and we get $S_i$; when it is at $t_(i+1)$, $alpha = 1$ and we get $S_(i+1)$. Since the stored times are always in increasing order, the pair $t_i, t_(i+1)$ is found with a binary search.

A straight line is less accurate than RK4 itself, so the interpolation is the weakest point of the method. With $h = 0.02$ the states barely change between two stored points, so the error is small.

#pagebreak()

= Results

== Baseline: no delay

#figure(
  image("figures/baseline.png", width: 100%),
  caption: [Without delay ($tau = 0$, $eta = 1$) and starting from tiny random weights, the controller learns to hold the pendulum up. Left: angle and velocity go to zero. Right: the weights settle.],
) <baseline>

@baseline shows that the learning rule works. The pendulum first swings quite a lot while the weights are still small, and then it settles. The weights end at $w_1 approx 5.1$ and $w_2 approx 0.07$.


== Critical delay

To decide if a run is stable, we simulate 100 time units and compare the largest swing between $t = 80$ and $90$ with the largest swing between $t = 90$ and $100$. If it is still shrinking the run is stable. This is a heuristic, but it is cheap and robust. Then, for each $eta$, we bisect $tau$ between $0$ and $0.4$ ten times, which narrows $tau_c$ down to about $0.0004$.

#figure(
  image("figures/critical_delay.png", width: 75%),
  caption: [Critical delay $tau_c$ for each learning rate $eta$. Below the curve the pendulum is held up, above it the pendulum falls.],
) <critical>

For slow learning ($eta lt.eq 10$) the critical delay is about $tau_c approx 0.33$ and barely depends on $eta$ (@critical). Faster learning makes the system more fragile: $tau_c approx 0.29$ at $eta = 100$, $approx 0.12$ at $eta = 1000$ and almost zero at $eta = 10^4$. Learning fast means reacting strongly to old information, which is exactly what the delay punishes.

== The three regimes

#figure(
  image("figures/regimes.png", width: 100%),
  caption: [Phase portraits ($x$ against $v$, top) and weight trajectories ($w_1$ against $w_2$, bottom) at $eta = 4.281$ for a delay below, at and above $tau_c = 0.3275$.],
) <regimes>

@regimes shows the three cases. Below $tau_c$ the pendulum spirals quickly to the upright position. At $tau_c$ it also spirals in, but very slowly, almost keeping a fixed swing. Above $tau_c$ the swing grows and the pendulum falls, while the weights keep growing (bottom right).

We expected a real limit cycle (a swing that stays the same forever) at $tau_c$, but every run either settles or blows up. The reason is the learning rule: while the pendulum swings, the weights keep changing, and with the delay this makes the swing grow instead of staying the same. To get a steady swing something would have to stop the weights from growing forever, for example making them slowly shrink back (weight decay). So the labels "limit cycle" and "chaotic" in the figure are the names of the expected regimes; what we actually see is "very slow settling" and "divergence".


== Lyapunov exponent

#figure(
  image("figures/lyapunov.png", width: 70%),
  caption: [Largest Lyapunov exponent against the delay, at $eta = 4.281$. It crosses zero at $tau_c$.],
) <lyapunov>

As an independent check, we run two simulations that start a tiny distance apart ($10^(-8)$) and measure how fast they separate (only $x$ and $v$, since the weights can rest at many values). If they come together the exponent is negative (stable), if they fly apart it is positive (unstable) @wolf1985 @strogatz2015. @lyapunov shows that it crosses zero right at the $tau_c$ found by bisection, so both methods agree. It also shows something the bisection does not: the pendulum settles _fastest_ at $tau approx 0.28$, not at small delays, so a bit of delay actually helps damp the swing before it starts to hurt.

= Conclusion

We built a small delayed-equation simulator from scratch (RK4 plus an interpolated history) and used it to study an inverted pendulum held up by a learning controller with a sensor delay. Without delay the controller learns gains that make the pendulum stable. With delay there is a critical value $tau_c$, around $0.33$ for slow learning, that drops quickly when the learning rate goes above about $100$. Two independent methods, bisection on the swing size and the Lyapunov exponent, give the same $tau_c$. We did not find a true limit cycle: with this learning rule the system either settles or falls, and a weight decay term would be the natural next step to look for one.


= Acknowledgement

The code is written in Python with NumPy and Matplotlib, organised as a marimo notebook, and the report is written in Typst. Thanks to the lecturer, Prof. Ana Proykova, for the idea of the project. An AI assistant (Claude, Anthropic) was used to help with drafting this report and creating the plots for it.

#pagebreak()
#bibliography("refs.yml", title: "References", style: "ieee")
