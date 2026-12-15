= Physical pendulum

The ecuation of motion is governed by Newtons second law:

- Angular velocity: $(dif x) / (dif t) = v(t)$
- Angular acceleration: $(dif v) / (dif t) = w_0^2x(t) - gamma v(t) + u(t)$

Where $x(t)$ is the angle of displacement, $w_0^2x(t)$ is the gravitational force, $gamma v(t)$ is the friction force. In the angular acceleration, the $u(t)$ would be the AI control input, defined as:

$ u(t) = -w_1(t) x(t - tau) - w_2(t) v(t - tau) $

Where $tau$ is the delay between the system and the controller. And since the controler is adapatative, its weithgts evolve via gradient descent:

- $(dif w_1) / (dif t) = eta x(t)x(t- tau)$
- $(dif w_2) / (dif t) = eta x(t)v(t- tau)$

Therefore our simulation has only four variables $S = mat(x(t); v(t); w_1(t); w_2(t))$

Mathematically, an equilibrium point is where the system stops evoling. Given $(dif x) / (dif t) = f(x)$, then our equilibrium point is $x^*$ where $f(x^*) = 0$. The equilibrium can be asymtotically stable, if intial conditions of the funtion converge to a value, or unstable if the diverge.

If we add a small perturbation near the equilibrium point to understand what is happening $x(t) = x^* - epsilon(t)$, and since the equilibrium is constant $(dif epsilon) / (dif t) = f(x^* + epsilon)$. Using a first-order taylor expansion, around the equilibrium $f(x^* + epsilon ) approx f(x^*) + f'(x^*) epsilon = f'(x^*) epsilon$.

Since $(dif epsilon) / (dif t) approx f'(x^*) epsilon$, then $epsilon(t) approx epsilon(0)e^(f'(x*)t)$, and therefore we can distinguish three cases:
- $f'(x*) < 0$: Unstable, the error does not sonverge
- $f'(x*) = 0$: Inconclusive
- $f'(x*) > 0$: Locally asymtotically stable

For now, lets imagine there is no conroler ($u(t) = 0$). We can express the system as linear dynamic system:

$ dif / (dif t) mat(x; v;) = mat(0, 1; w_0^2, - gamma) mat(x; v) $
$ A = mat(0, 1; w_0^2, - gamma) $

Lets calcualte the eigenvalues of the matrix:

$ A X = lambda X $
Form some $X != 0$
$ (A - lambda I) X = 0 $
$ A - lambda I = mat(- lambda, 1; w_0^2, - gamma - lambda) $
$ det mat(- lambda, 1; w_0^2, - gamma - lambda) = 0 $
$ -lambda(-gamma-lambda) - w_o^2 = lambda^2 + gamma lambda -w_0^2 =0 $
$ (-gamma plus.minus sqrt(gamma^2 + 4w_0^2)) / 2 = lambda $

== Approximating x(t), v(t)

=== Building RK4

We are given a diferential equation for the angular acceleration of the system:
$ (dif v) / (dif t) = w_0^2x(t) - gamma v(t) + u(t) $

By integrating this formula analtically, we would obtain the angular velocity $v(t)$, and by integrating the result, we would obtian the position $x(t)$. But, since the controller introduces nonlinear interactions between the physical state and the evolving weithgs, we cannot solve analtically.

Using some approximation methods would allow us to approximate both functions, by defining an initial state $(x_0, v_0)$.

One such method is Euler's method, in which we use the information given by the differential ecuation to predict the shape of the unknown function. If we imagine that the derivative is the slope of the tangent $k$ in a point in our funciton, then we can take a sep of size $h$ with that amount of slope. The by iteratively doing this we would approximate the following $n$ points of the unknown funtion starting from an initial state. But as you can imagine, the error keeps building up over time, and its direclty proportional to the step size.

$ k = f(t, x) $
$ x_(n+1) = x_n + k h $

In fact, Euler is a first-order method, which means the error of the predictions is proportional to the squared step size, and the global error is proportional to the step size. this makes it impractical since we would need to select a very small $h$ and evaluate many times.

A way to reduce the error of this approach would be taking the value of the derivative in the middle of the step, instead of just at the beginning. We would take the initial slope, take half a step with that slope, measure the slope again, and use that slope to take the actual step. This is called RK2, which leads to smaller relative errors.

$ k_1 = f(t, x) $
$ x_("mid") = x_n + k_1 h/2 $
$ k_"mid" = f(t + h /2, x_"mid") $
$ x_(n+1) = x_n + k_("mid") h $


Increating in complexity, RK4 builds on RK2, by staimating the average slope. The first slope and the second one are computed just as in RK2, but for a thir slope we estimate it taking half a step witht the previous slope and evaluating. The last slope will be calucated by estimating the end point using the previous slope. Then the actual slope for the final estimation will be the weighted average with specific coeficients, to cancel lower order errors.

$ k_1 = f(t, x) $
$ x_"m1" = x_n + k_1 h/2 $
$ k_2 = f(t + h/2, x_"m1") $
$ x_"m2" = x_n + k_2 h/2 $
$ k_3 = f(t + h/2, x_"m2") $
$ x_"end" = x_n + k_3 h $
$ k_4 = f(t + h, x_"end") $
$ x_(n+1) = x_n + (k_1 + 2k_2 + 2k_3 + k_4) /6 h $

Where $k_2$ is in the midpoint, $k_3$ is in $x = x_n + k_2 h/2$ and $k_4$ is in $x = x_n + k_3 h$.

=== Coupled differential equations

Since our problem is composed of two coupled differential equations, we need to be able to operate on them at the same time.
$ dot(x) = v $
$ dot(v) = omega_0^2 x - gamma v + u(t) $

We can define a state vector as $S = mat(x; v; w_1; w_2)$, together with its derivative

$ dot(S) = mat(v; omega_0^2 x - gamma v + u(t)) = F(t, S) $

Thankfully, the RK4 algorithm operates in the same way as before:
$ k_1 = F(t, S_n) $
$ k_2 = F(t + h/2, S_n + k_1 h/2 ) $
$ k_3 = F(t + h/2, S_n + k_2 h/2 ) $
$ k_4 = F(t + h, S_n + k_3 h ) $
$ S_(n+1) = S_n + (k_1 + 2k_2 + 2k_3 + k_4) /6 h $

== Just the pendulum

Without the adaptive controler, our pendulum is defined by the following state vector

$ dot(S) = mat(v; omega_0^2 x - gamma v) = F(t, S) $

Therefore given an initial condition $S_0$, we can employ RK4 to approximate the angular displacement and angular velocity of our system.

$ S_0 = mat(0.1; 0), w_0 = 1 $
$ k_1 = F(t, S_0) = mat(v_0; w_0^2 x_0 - gamma v_0) = mat(0; 0.1) $
$ k_2 = F(t + h/2, mat(0.1; 0) + mat(0; 0.1) dot 0.5 ) ... $

And we calculate $S_1$

== Now adding the controller
We now add the controler with delay zero:

$ dot(S) = mat(v; omega_0^2 x - gamma v + u) = F(t, S) $
$ u(t) = -w_1 x - w_2 v $
$ F(t, S) = mat(v; (w_0^2 -w_1)x -(w_2+gamma)v) $
$ (dif w_1) / (dif t) = eta x^2 $
$ (dif w_2) / (dif t) = eta x v $
$ F(t, S) = mat(v; (w_0^2 -w_1)x -(w_2+gamma)v; eta x^2; eta x v) $

=== Proof of convergence

Somewhow proof that the derivatives of this weights update make the pendulum stable.

Our corresponding system matrix is:
$ A mat(x; v) = mat(0, 1; w_0^2 - w_1, -(w_2 + gamma)) mat(x; v) $

The stability condition of such system is that $tr(A) < 0$ and $det(A) >0$. Without the controler, this conditions are not met, so its unstable. But we can make it stable with the controller if we manage to makw the weights modify the system so it meets the conditions.

$ - w_2 - gamma < 0, w_2 > - gamma $
$ -w_0^2 + w_1 > 0 , w_1 > w_0^2 $

== Introducing the delay

To solve the ecuation programatically, we implement a history, when reading $t -tau$, we take the closes left and right values from the simulation and interpolate them.

== Parameter sweep, systematically

Systematically vary the learning rate η and sensor delay τ. Identify the critical boundary \((\eta_c, \tau_c)\) where negative feedback flips into positive feedback (a Hopf bifurcation), causing the system to enter a limit cycle or diverge exponentially


// ROUGH DRAFT: to be expanded once the code is finished.

=== What the sweep shows

For each learning rate $eta$ we look for the critical delay $tau_c$: below it the pendulum settles upright, above it the pendulum falls over (the simulation blows up). For slow learning ($eta lt.eq 1$) the critical delay is about $tau_c approx 0.33$. Faster learning makes the system more fragile: $tau_c approx 0.29$ at $eta = 100$ and $tau_c approx 0.12$ at $eta = 1000$.

=== The simulations settle or blow up, but never keep oscillating

We expected that just past $tau_c$ the pendulum might keep swinging forever with a fixed size (a limit cycle). It does not: every run either settles or blows up. Runs very close to $tau_c$ can swing at an almost constant size for a long time, but eventually they go one way or the other.

The reason is the learning rule. While the pendulum swings, the controller keeps changing its weights, and with the delay this makes things worse, so the swing grows instead of staying the same. To get a steady swing, something would have to stop the weights from changing forever, for example making them slowly shrink back (weight decay).

=== Finding the exact critical delay

The simulation can only narrow $tau_c$ down: runs just below it settle and runs just above it blow up, but no run sits exactly on it. The exact value has to be calculated by hand (stability analysis), using the weights that the simulation reaches at the boundary. For $eta = 3.16$ the calculation gives $tau_c approx 0.3279$ and the simulation gives $0.3281$, so they agree.
