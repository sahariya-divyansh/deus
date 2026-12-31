# deus

Take the last frame of a stirred fluid and reconstruct what was drawn in it before it was mixed.

[![ci](https://github.com/sahariya-divyansh/deus/actions/workflows/ci.yml/badge.svg)](https://github.com/sahariya-divyansh/deus/actions/workflows/ci.yml)

![The mixed frame, the naive reversal, Forest's blurred answer, three of Lyndon's sharp worlds, a map of where the worlds disagree, and the cross that was really drawn](assets/hero.png)

Someone drew a cross in dye and stirred the water for six time units. The machines get the panel on the left, a record of the stirring, and whatever they know about pictures in general. The three worlds are the first three that were drawn, not the best three.

![The mixed fluid running backwards into each machine's picture](assets/cross.gif)

## The fiction

In Alex Garland's *Devs* (2020) a company called Amaya hides a machine that can play back any moment of the past, badly. Everything it shows is buried in noise. Forest, who runs the project, wants one deterministic history, the de Broglie-Bohm view of quantum mechanics. Lyndon, a young engineer on the team, swaps that assumption for Everett's many worlds and gets clear audio of Jesus speaking Aramaic. Forest fires Lyndon for it: this is *a* Jesus, not necessarily ours. Katie later extends the method from sound to light, and the picture clears too. In the finale we learn the project was never called Devs. The V is a Roman U.

## What this is

Forest and Lyndon are having an argument about inverse problems, and it has an exact answer. When a process destroys information, many pasts lead to the same present. The answer with the smallest expected squared error is their average, and an average of sharp pictures is blurred. A sharp answer has to be one of those pasts, and then it is probably not the one that happened. Its expected squared error is exactly twice that of the average.

This repository builds a small universe in which both machines exist and can be scored. It has a two-dimensional fluid with dye in it, a sensor with noise, and three machines that try to look back:

| Machine | Assumption | Answer |
|---|---|---|
| Naive reversal | the equations run both ways | integrates the fluid backwards |
| Forest | there is one past | the posterior mean under a Gaussian prior, solved exactly |
| Lyndon | there are many | samples from the posterior under a learned prior |

What is real: the fluid mechanics, the inference, the error bars. What is not: the water is simulated, it has two dimensions, and the machines are told how it was stirred. Recovering an unknown stirring is much harder and is still on the [roadmap](#limitations-and-roadmap).

## Quickstart

```bash
git clone https://github.com/sahariya-divyansh/deus
cd deus
python -m venv .venv && source .venv/bin/activate
pip install -e .
deus watch --world cross --back 6.0
```

```text
error against what happened (0 perfect, 1 blind guess)
  naive reversal         7.64e+31
  Forest, one past       0.209
  Lyndon, one world      0.044
  Lyndon, average world  0.026
wrote cross.gif
```

That takes about a minute on one processor core, half of it spent writing the whole history of the fluid down as a matrix.

Ask for more pasts, or for the limits of looking back at all:

```bash
deus worlds --world hand --samples 10
```

```text
error against what happened (0 perfect, 1 blind guess)
  naive reversal         7.63e+31
  Forest, one past       0.251
  Lyndon, one world      0.111
  Lyndon, average world  0.087
wrote hand-worlds.png
```

It writes a sheet like the one below, which adds `--back 10` to look further into the past. The worlds agree about the palm and the thumb, disagree about the fingers, and say so. Sharp is not the same as right, though: on this hand Forest's blur is closest, with an error of 0.315 against 0.397 for one world and 0.333 for their average. That is the exception. At this distance the average of 32 worlds beat Forest in all twelve [scored worlds](#one-past-or-many), and a single world in eleven.

![Ten worlds that all fit the same mixed frame of a hand, ten time units back](assets/worlds.png)

```bash
deus horizon
```

```text
diffusivity 0.008, sensor noise 0.05, seed 0
        finest ripple half recovered (cycles per box)      share of the
  back      spectrum alone, bound       Forest           picture recovered
   0.6             12.5                 14.2                    98%
   1.2             10.9                 12.1                    96%
   1.8              9.9                 10.5                    93%
   2.4              9.1                  9.3                    89%
   3.0              8.5                  8.5                    86%
   3.6              8.0                  7.9                    84%
   4.2              7.6                  7.5                    81%
   4.8              7.4                  7.2                    79%
   5.4              7.1                  7.0                    77%
   6.0              6.9                  6.7                    75%
```

There are twelve kinds of picture the priors know (`ankh`, `cross`, `eye`, `figure`, `fish`, `hand`, `house`, `moon`, `ring`, `star`, `sun`, `tree`) and three they have never seen (`key`, `mouse`, `spiral`). `--seed` picks the deformation, the flow and the noise.

## How it works

### The world

The velocity obeys the incompressible Navier-Stokes equations and the dye $\theta$ rides along while it diffuses:

$$\partial_t \mathbf{u} + \mathbf{u}\cdot\nabla\mathbf{u} = -\nabla p + \nu\nabla^2\mathbf{u}, \qquad \partial_t \theta + \mathbf{u}\cdot\nabla\theta = \kappa\nabla^2\theta .$$

The solver is pseudo-spectral on a periodic box, with fourth-order Runge-Kutta steps and an integrating factor that treats diffusion exactly. Given the velocity, the dye equation is linear. Write $x$ for the picture, $A$ for everything the fluid does to it, and the last frame is

$$y = A x + \sigma n, \qquad n \sim \mathcal N(0, I).$$

Running the solver on a set of basis pictures writes $A$ down once and for all. The basis is made of plain ripples, because the fading law [below](#the-horizon) says in advance which of them never reach the sensor: of the 2,209 that fit on the 48 x 48 canvas, 665 are left to simulate at the default settings. The data come from a different simulation: a 144 x 144 grid with half the time step, fed a picture with more detail than the canvas can hold. The machines think on a 72 x 72 grid. Inverting a simulation with itself is the classic way to fool yourself in this subject.

### One operator, three uses

On the resolved band the discrete advection operator is exactly skew-symmetric, and the Runge-Kutta scheme inherits a neat property from that: transposing a run gives the same scheme with the velocity film reversed and negated. So one function does all of this:

| Call | Meaning |
|---|---|
| `carry(x, film, +kappa)` | what the fluid does |
| `carry(x, film.reversed(), +kappa)` | the exact adjoint $A^\top$: un-stir, keep blurring |
| `carry(x, film.reversed(), -kappa)` | the naive reversal: un-stir, un-blur |

The adjoint and the disaster differ by one sign. Un-stirring is harmless, because a known flow only moves dye around. Un-blurring multiplies every ripple by a factor that grows exponentially with time, fastest for the finest ones, and noise contains every ripple.

### Forest

Forest assumes pictures are Gaussian with the mean and covariance that pictures really have, estimated from 8,192 of them. (It keeps the 400 main directions of that covariance, which hold 99.5% of the variance.) The posterior is then Gaussian too, and its mean solves a linear system. That mean is also the best linear estimate for pictures that are not Gaussian. There is no regularisation knob: the noise level is known and the covariance is measured.

### Lyndon

Lyndon needs a prior that knows what pictures look like. It is a small denoising network, 1.7 million parameters, trained for 20 minutes on one processor core. Every batch is drawn afresh from the picture generator, used at two noise levels and thrown away, so there is no training set to memorise.

Turning a denoiser into a sampler of $p(x \mid y)$ is the delicate part. This one works on a pair, the picture $x$ and a noisy copy $z = x + \rho n$. Given $z$, drawing $x$ is a reverse diffusion from noise level $\rho$. Given $x$ and $y$, drawing $z$ is exact arithmetic in the singular basis of $A$.

The usual version of this idea, the split Gibbs sampler, blurs the data by an extra $\rho$ and is only right as $\rho \to 0$. That bias is avoidable. The sensor noise is itself a sum, $\sigma^2 I = \rho^2 A A^\top + \text{(the rest)}$, as long as $\rho s \le \sigma$ for every singular value $s$ of $A$. Charge the first part to $z$ and the marginal of $x$ is exactly $p(x \mid y)$ at a finite $\rho$. Stirring never amplifies dye, so $s \le 1$ and there is always room.

Starting at that small $\rho$ would leave every chain stuck in the first past it finds, so $\rho$ comes down from a large value in twenty steps. Three things happen at each:

1. A Gibbs step draws $z$.
2. A few steps of underdamped Langevin dynamics let $z$ coast through whatever the sensor cannot see. The denoiser supplies the gradient.
3. A reverse diffusion draws $x$, and $x$ is weighed by how well it explains the data as the blur comes off. When the weights grow uneven, worlds that no longer fit are replaced by copies of worlds that do.

Steps 2 and 3 need each other. Without weights, chains commit to pasts that the sharp data rule out. Without the coasting, the copies stay too alike. Both effects are measured [below](#how-exact-is-the-sampler-itself).

### The horizon

Label every parcel of fluid by where it started and advection disappears from the equation (Thiffeault, 2003). What remains is diffusion with a tensor set by the deformation gradient $F$ of the flow. A ripple $e^{i k \cdot a}$ in the picture fades by

$$\exp\left(-\kappa\, k^\top M(a)\, k\right), \qquad M(a) = \int_0^T F^{-1} F^{-\top}\, dt .$$

Without stirring $M = T$ and this is ordinary diffusion. Shear makes $M$ grow like $T^3$ and chaotic stretching makes it grow exponentially, which is why stirred milk disappears so much faster than still milk. Un-stirring is free when the flow is known. This blur is what is lost.

A ripple with power $S(k)$ is out of reach once the average of what is left of it falls below the noise:

$$S(k)\, \left\langle e^{-2\kappa\, k^\top M(a)\, k} \right\rangle_a < \sigma^2 .$$

That is the predicted cut-off, and it needs nothing but parcel trajectories.

## Results

Every number below comes from a script in this repository; the raw output is in [`results/`](results). Errors are squared errors as a share of the variance of pictures: 0 is perfect, 1 is what you get by always answering with the average picture.

### One past or many

| | error, 6 units back | blur | error, 10 units back | blur |
|---|---|---|---|---|
| Naive reversal | 1.4 x 10^32 (median) | | 1.1 x 10^57 (median) | |
| Forest, one past | 0.249 [0.225, 0.272] | 1.91 | 0.331 [0.296, 0.367] | 2.06 |
| Lyndon, one world | 0.094 [0.076, 0.113] | 0.99 | 0.200 [0.144, 0.259] | 0.97 |
| Lyndon, average of 32 | 0.065 [0.050, 0.080] | 1.03 | 0.141 [0.097, 0.190] | 1.07 |
| What happened | 0 | 1 | 0 | 1 |

![Error against blur: averaging more worlds moves left and slightly up, Forest sits far above with twice the blur](assets/tradeoff.png)

The median for the naive reversal and means for the rest, over 24 random worlds six units back and 12 worlds ten units back, with 95% bootstrap intervals. Blur counts the grey in a picture, whatever is neither dye nor clear water, relative to the true picture of the same world. A real picture is grey only along its edges, so 1 means as sharp as the truth.

- **Forest loses on both counts.** The best linear answer is 3.8 times as wrong as the average of Lyndon's worlds six units back and 2.4 times as wrong ten units back, and it has twice the grey of a real picture. Knowing what pictures look like is worth more than any amount of care with the linear algebra.
- **The argument is about N.** One world is as sharp as the truth and the least accurate of Lyndon's answers. Average more of them and the error falls, from 0.200 for one to 0.141 for 32 at ten units, while the picture gets greyer. The difference in blur between 32 worlds and one, taken world by world, is 0.044 [0.033, 0.056] at six units and 0.105 [0.072, 0.140] at ten. If Forest wants the single most faithful past, the way to get it is to average many of Lyndon's and accept the blur.
- **A second opinion.** A sliced Wasserstein distance between 7 x 7 windows of the answers and windows of 2,000 unseen pictures (times 1000) puts Forest at 114 and 116, where a set of real pictures of the same size scores 13. It cannot tell Lyndon's answers from real pictures: averaging changes it by 9 at ten units, with an interval from -5 to 14.
- **Lyndon is not reciting.** Suppose a machine had memorised all 76,800 training pictures and an oracle picked the one nearest to the truth. Its error would be 0.125 on average. One of Lyndon's worlds, drawn without any oracle, is 0.094 off, and beats the oracle's pick in 17 cases of 24.

### Is the ensemble honest?

![How often bands that claim 50, 80 and 90 percent hold the truth: both curves run below the diagonal](assets/calibration.png)

Not quite. The span from the lowest to the highest of 19 worlds should hold the truth 90% of the time. For the dye in a 4 x 4 square of the canvas it does so 82% (95% interval 80 to 84), and along the twenty main directions in which pictures differ 75% (95% interval 70 to 80). The ensemble is too sure of itself. The same fact seen from another side: a perfect sampler would make one world 1.94 times as wrong as the average of 32, and here the ratio is 1.45.

There are two suspects, the sampler and the prior, and the next section clears most of the charge against the sampler. That leaves the network. Look at the crosses at the top of this page: the real one has straight arms, and Lyndon's are slightly bent, all in similar ways. Twenty minutes of training taught the network what a cross is, but not quite how straight.

### A picture it has never seen

The priors know twelve kinds of picture. Nobody told them about keys, mice or spirals. Here are twelve worlds of those three kinds, under the same four stirrings and six units back:

| | kinds it knows | kinds it has never seen |
|---|---|---|
| Forest, one past | 0.249 | 0.332 |
| Lyndon, one world | 0.094 | 0.483 |
| Lyndon, average of 32 | 0.065 | 0.451 |
| How much the worlds differ | 0.029 | 0.032 |
| 90% bands that hold the truth, dye in a square | 82% | 63% |
| 90% bands that hold the truth, main directions | 75% | 36% |

![Ten sharp worlds that all agree on a bent loop with a stem. What was really drawn is a key with two teeth](assets/stranger.png)

*`deus worlds --world key --samples 10`, with the default seed.*

Now Forest wins, in 9 worlds of 12. Lyndon's pasts are as sharp as ever and as sure of each other as ever, and they are wrong together: ten loops with a stem, and not one with a key's teeth. A mouse still comes out tolerably (0.172, against 0.189 for Forest). A spiral does not (0.967, which is as good as a blind guess). The prior supplies the sharpness, and it does so whether or not it applies.

Could the machine at least notice? The last frame is there to check against. In units of the sensor noise, where the true picture scores about 1, worlds of a known kind miss the frame by 0.96 to 1.05. For the strangers it is 0.95 to 1.11, and only 4 of the 12 stand out from everything known. The other eight wrong pasts explain the water as well as the truth does. Forest's blur is at least honest about that.

### How exact is the sampler itself?

Give Lyndon a prior whose posterior is known in closed form and the sampler can be graded alone. The prior here is a mixture of twelve Gaussians, one per kind of picture, each fitted to pictures of that kind; the stirring is the same as above. Over 12 worlds with 32 draws each:

| Variant | Worlds of a wrong kind | Spread / exact spread | Offset of the centre / exact spread |
|---|---|---|---|
| Annealed Gibbs sweeps | 5% | 1.45 | 0.31 |
| + weights and resampling | 0% | 0.41 | 0.53 |
| + Langevin steps (what `deus` uses) | 0% | 0.91 | 0.08 |
| 32 independent exact draws | 0% | 1.00 | 0.03 |

The final sampler is close to exact and still a little too confident. In this setting the variance of the worlds is 0.85 of the squared error of their mean, where 1 would be perfect. With the learned prior on real pictures the same ratio is 0.45, so most of the overconfidence comes from what the network believes about pictures.

### Why time does not run backwards

![Error of the naive reversal growing exponentially for four sensors](assets/explosion.png)

Run backwards, the cross is buried in amplified noise after 0.5 time units. A sensor a thousand times better holds out until 1.55, a million times better until 2.6. Even without any sensor noise it fails at 2.75, because finite time steps are not perfectly reversible and their tiny errors explode as well. Nothing is wrong with the arithmetic. The information is gone, and running the equations backwards cannot put it back.

### The horizon

![Left: ripple fading predicted from trajectories matches the solver over four decades. Right: the finest recoverable ripple falls with time, more slowly for Forest than for an observer who knows only the spectrum](assets/horizon.png)

The left panel tests the fading law. Lines come from parcel trajectories, dots from the dye solver, and neither knows about the other. Over 162 combinations of flow, time and ripple the median disagreement is 1.5%.

The right panel asks what can still be seen. Take an observer who knows the spectrum of pictures and nothing else. In a Gaussian posterior the variance of one ripple cannot drop below what it would be if all the others were known, so a ripple is lost once its remains are weaker than the noise. That bound (dashed) needs only the trajectories, the spectrum and the noise level. Dense linear algebra for the same observer (dots) gives 60% to 87% of it. Forest (solid) knows more than the spectrum, because one stroke explains many ripples at once, and that knowledge matters more the further back you look.

Better sensors do pay, slowly. Six units back, Forest half recovers ripples of 6.6 cycles per box. Sensors ten, a hundred and a thousand times better reach 8.5, 10.8 and 12.8, so each factor of ten adds about two cycles. Put as time: ripples of 8 cycles are within reach for 3.5 units with the default sensor and 7.0 with one ten times better.

### Is the fluid right?

| Check against an exact solution | Largest error |
|---|---|
| Taylor-Green vortex, standing still | 2.0 x 10^-15 |
| Taylor-Green vortex riding on a wind, 4, 8, 16, 32 steps | 6.1 x 10^-5, 3.8 x 10^-6, 2.4 x 10^-7, 1.5 x 10^-8 |
| One mode of dye diffusing | 1.3 x 10^-15 |
| Dye in a round vortex, 40 and 80 steps | 6.8 x 10^-5, 4.4 x 10^-6 |
| The same on 24, 36, 48 and 64 points a side | 1.9 x 10^-1, 1.7 x 10^-2, 6.8 x 10^-4, 2.4 x 10^-5 |
| $\langle Ax, y\rangle - \langle x, A^\top y\rangle$, relative, single-precision film | 6.5 x 10^-11 |

Halving the step divides the error by sixteen, as fourth order should, and refining the grid makes it fall faster than any power. The two grids disagree about the last frame by 0.00038 of full dye (rms), two hundred times less than the sensor noise of 0.05, so the machines are not being tripped up by their coarser solver.

## Command line

| Command | What it does |
|---|---|
| `deus watch` | makes a GIF of the mixed fluid running backwards into each machine's picture |
| `deus worlds --samples N` | draws a sheet with Forest's answer, N worlds in the order they were drawn, their average and a map of where they disagree |
| `deus horizon` | prints how fine a detail can be recovered, against time |

Options shared by all three: `--back T` (time to undo, default 6), `--seed` (which flow, picture and noise), `--diffusivity` (default 0.008), `--noise` (sensor noise as a share of full dye, default 0.05). `watch` and `worlds` also take `--world NAME` and `--out FILE`. `deus --threads N <command>` limits the processor threads.

From Python:

```python
from deus.machines import look_back
from deus.world import Physics

sight = look_back("hand", seed=3, physics=Physics(duration=4.0), samples=24)
sight.forest  # one past, 48 x 48
sight.worlds  # 24 of them, in the order they were drawn
sight.disagreement  # standard deviation across worlds
sight.world.truth  # what happened
```

## Reproducing the numbers

```bash
pip install -e ".[dev]"
python scripts/experiments.py solver                        # seconds
python scripts/experiments.py ripples                       # seconds
python scripts/experiments.py horizon                       # 10 minutes
python scripts/experiments.py spectral                      # 6 minutes
python scripts/experiments.py worlds --back 6 --flows 4     # 20 minutes
python scripts/experiments.py worlds --back 10 --flows 2    # 15 minutes
python scripts/experiments.py summary --back 6              # 3 minutes, needs the worlds
python scripts/experiments.py summary --back 10
python scripts/experiments.py memory                        # 4 minutes, needs the worlds
python scripts/experiments.py strangers                     # 10 minutes
python scripts/experiments.py misfit                        # seconds, needs both
python scripts/experiments.py sampler --flows 2             # 5 minutes
python scripts/figures.py                                   # charts, under a minute
python scripts/figures.py --worlds                          # hero strip and sheet, 5 minutes
python scripts/fit_gaussian.py                              # Forest's prior, seconds
python scripts/train_prior.py                               # Lyndon's prior, 20 minutes
```

Times are for one busy 2.3 GHz server core with bfloat16 matrix units. The network runs at about half the speed without them. Long runs append each finished row to a file and carry on from there when started again. Seeds fix everything on a given machine. Across processors, rounding can change which world survives a resampling step, so individual worlds may differ while the statistics do not.

## Layout

```
src/deus/
  fluid.py      Navier-Stokes, dye, and the film of velocities that links them
  exact.py      solutions in closed form, for checking the solver
  pictures.py   the pictograms and their deformations
  world.py      pictures, stirrings and last frames, made on a finer grid
  history.py    a whole stirring as one matrix, from the ripples that matter
  forest.py     Gaussian prior and posterior
  prior.py      the denoising network
  prior.pt      its weights (3.4 MB), and gaussian.pt, Forest's covariance (1.8 MB)
  lyndon.py     the many-worlds sampler
  mixture.py    a prior whose posterior is known exactly, to check that sampler
  horizon.py    the fading law from parcel trajectories
  machines.py   one world, all three machines
  metrics.py    distortion, blur, patch distance, coverage
  render.py     colours, sheets and GIFs
  cli.py        the command line
scripts/        training, experiments, figures
tests/          closed forms, invariants, known failure modes, the command line
```

## Design decisions

- **A matrix instead of an adjoint loop.** The adjoint exists and is exact, but on this canvas it is cheaper to run the solver once per visible ripple than to iterate for every chain at every noise level. Much larger canvases would need the adjoint and conjugate gradients.
- **A denoiser instead of a conditional network.** A network trained to undo one kind of stirring would be faster and could not be trusted elsewhere. Here the network only knows pictures; the fluid enters through the matrix, so a new flow needs no training.
- **No guidance heuristics.** Diffusion posterior sampling (Chung et al., 2023) and its relatives push samples towards the data with a tuned step size. They can make fine pictures, but nothing guarantees that their spread is that of the posterior, and the spread is the point here.
- **Generated pictures instead of a dataset.** Test worlds, training pictures, the classifier's pictures and the reference set for the patch distance come from disjoint seeds of one generator, so the network has never seen a test picture.
- **A closed-form judge.** Whether a world shows a cross is decided by a Gaussian mixture classifier fitted to separate pictures, not by anything Lyndon was trained with.

## Limitations and roadmap

- **The ensemble is overconfident**, mostly because of the learned prior. The numbers are above. The disagreement map understates the doubt.
- **The stirring is given.** The machines know the velocity at every moment exactly. An unknown stirring turns a linear problem into a nonlinear one.
- **It does not know what it does not know.** Outside the twelve kinds of picture it was taught, Lyndon is confidently wrong and Forest is the better guide.
- **The universe of pictures is small.** Twelve kinds of pictogram, made by a program. A prior for photographs would need a far larger network, and its mistakes would be harder to spot.
- **Few flows.** The runs have 24 worlds over four stirrings and 12 over two. The intervals resample worlds as if they were independent, which ignores that six of them share each flow.
- **Worlds are not strictly independent.** Those drawn in one call share a population. The reverse diffusion also stops at a noise level of 0.02, so texture finer than that is averaged away.
- **Two dimensions, periodic walls, one dye.**

What comes next, in order:

1. A better prior, trained until a straight stroke is straight, and the calibration run again.
2. Unknown stirring: recover the flow from a last frame that also records the velocity. O'Connor et al. (2024) report that plain adjoint looping does badly at running 2D Navier-Stokes backwards and that simple backward integration and a quasi-reversible method do better, so both belong in that comparison.
3. Pictures of your own as worlds, and priors that notice when a picture is unlike anything they know.
4. Larger canvases, with the adjoint and conjugate gradients in place of the matrix.

## References

- Y. Blau and T. Michaeli, [The perception-distortion tradeoff](https://arxiv.org/abs/1711.06077), CVPR 2018. The theorem behind the argument.
- M. Vono, N. Dobigeon and P. Chainais, [Split-and-augmented Gibbs sampler](https://arxiv.org/abs/1804.05809), 2018.
- Z. Wu et al., [Principled probabilistic imaging using diffusion models as plug-and-play priors](https://arxiv.org/abs/2405.18782), 2024. Split Gibbs with a diffusion prior.
- P. Del Moral, A. Doucet and A. Jasra, [Sequential Monte Carlo samplers](https://doi.org/10.1111/j.1467-9868.2006.00553.x), JRSS B, 2006.
- B. Leimkuhler and C. Matthews, [Robust and efficient configurational molecular sampling via Langevin dynamics](https://arxiv.org/abs/1304.3269), J. Chem. Phys. 138, 2013.
- T. Karras et al., [Elucidating the design space of diffusion-based generative models](https://arxiv.org/abs/2206.00364), 2022.
- C. Lu et al., [DPM-Solver++](https://arxiv.org/abs/2211.01095), 2022.
- H. Chung et al., [Diffusion posterior sampling for general noisy inverse problems](https://arxiv.org/abs/2209.14687), ICLR 2023.
- J.-L. Thiffeault, [Advection-diffusion in Lagrangian coordinates](https://arxiv.org/abs/nlin/0105026), Phys. Lett. A 309, 2003.
- L. O'Connor et al., [Iterative methods for Navier-Stokes inverse problems](https://arxiv.org/abs/2403.00937), 2024.
- The [fluid example in autograd](https://github.com/HIPS/autograd/blob/master/examples/fluidsim/fluidsim.py), which optimises a starting velocity until smoke lands on a target image, is an ancestor of this kind of toy.

## Licence

MIT, see [LICENSE](LICENSE). This is an unofficial fan project, not affiliated with or endorsed by the makers of *Devs*.
