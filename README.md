# Reinforcement Learning of Variable Admittance Control for Human-Robot Co-Manipulation

Authors: Mason Smith, Neeraj Chandratre, Vikramaditya Nanhai, Yousef Soltanian

**▶ Video:** watch the RL agent training on a real UR5 robot at [https://youtu.be/Tp1SyK3Iteo](https://youtu.be/Tp1SyK3Iteo).
**Technical report:** [Reinforcement_in_robotics_project.pdf](https://github.com/user-attachments/files/19172852/Reinforcement_in_robotics_project.pdf)

![Fig_ExperimentalSetup](https://github.com/user-attachments/assets/8f899f5d-80fa-4c23-940d-7726737fc59f)

**Fig 1:** Experimental setup with a UR5 robot and human partner attempting to jointly move the end effector to the goal position (shaded red).

<p align="center">
  <a href="https://youtu.be/Tp1SyK3Iteo" title="Watch the training video on YouTube">
    <img src="https://img.youtube.com/vi/Tp1SyK3Iteo/hqdefault.jpg" width="60%" alt="Training video: Fuzzy Q-Learning variable admittance control on a UR5 robot">
  </a><br>
  <em>Click to play the training video on YouTube.</em>
</p>

![Python](https://img.shields.io/badge/python-3.7%2B-blue)
![NumPy](https://img.shields.io/badge/numpy-✓-013243)
![SciPy](https://img.shields.io/badge/scipy-✓-8CAAE6)
![ROS](https://img.shields.io/badge/ROS-UR5-22314E)

## Abstract

In this project, a Fuzzy Q-Learning (FQL) algorithm is used to dynamically change the damping values in a variable admittance controller for human robot co-manipulation tasks. The controller is used on a real UR5 robot that is physically coupled with a human participant during a co-manipulation target tracking task. The end effector is moved by the human from the start to the goal position, while the reinforcement learning (RL) algorithm learns to adapt the damping value based on the force applied by the human. Four subjects each perform 50 iterations of the experiment. The goal of the robotic FQL-agent is to reduce jerk and achieve a smooth trajectory while moving towards a target with an unknown position. The UR5 robot arm is unaware of the goal position during training but observes higher order dynamics and interaction forces. The results are promising, with a significant reduction in the amount of effort required by humans.

## Project overview

The work was built in two stages, and both live in this repository:

| Stage | Folder | What it contains |
|---|---|---|
| 1. Prerequisite: FQL in simulation | [`fuzzy-q-learning/`](fuzzy-q-learning) | A from-scratch FQL implementation (fuzzy inference system, per-rule Q-tables, eligibility traces, directed and undirected exploration), a simulated 1-DoF admittance environment with a spring-damper human model, a minimum-jerk trajectory optimiser and human impedance model, and recorded data from 4 human participants with plotting scripts. |
| 2. Full project: UR5 co-manipulation | [`ur5-comanipulation/`](ur5-comanipulation) | The ROS workspace that runs the variable admittance controller and the online FQL agent on a real UR5 arm, plus a simulation of the same learning setup. |

---

## Table of contents

- [Introduction](#introduction)
- [Method](#method)
  - [Admittance control](#admittance-control)
  - [System architecture](#system-architecture)
  - [Fuzzy inference system](#fuzzy-inference-system-fis)
  - [Fuzzy Q-Learning](#fuzzy-q-learning)
  - [Simulated admittance environment](#simulated-admittance-environment)
  - [Minimum-jerk reference and human model](#minimum-jerk-reference-and-human-model)
- [Results](#results)
- [Conclusion](#conclusion)
- [Repository structure](#repository-structure)
- [Running the code](#running-the-code)
- [Configuration](#configuration)
- [Tools and libraries](#tools-and-libraries)
- [Known issues](#known-issues)
- [References](#references)
- [License](#license)

---

## Introduction

Human-robot co-manipulation has been a major contributor over the past few years. Earlier, during the industrial revolution, man and machine interacted without much intelligence aspects, and humans mainly relied on operating the machines and trying to get the best from them. Since the beginning of development in robotics and intelligent machines, the concept of human-robot interaction has evolved, and today it is an essential part of our lives. It involves the use of robots for doing complex tasks by humans, and also it includes doing tasks with humans. The former term is helpful in rehabilitation, critical, harsh, mentally and physically challenging, and in complex environments. The latter term includes all of these, along with robots interacting with humans for entertainment and doing normal daily life tasks which are doable by humans. In this project, the robot can help humans to do complex tasks like lifting heavy objects, doing precise co-manipulation in assembly, or robot surgery. The project includes making the robot follow a 1 Dimensional path, which has start and end points known to the human but unknown to the robot. The robot has to learn to traverse this path with minimum jerks and by providing damping so that the motion is smooth.

In physical human-robot interaction (pHRI) the robot is often run under admittance control: it measures the force a person applies and moves as if it were a virtual mass-damper. The damping coefficient sets the trade-off:

| Damping $C_d$ | Feel for the human | Downside |
|---|---|---|
| Low | Light and responsive | Overshoot, oscillation, jerky motion |
| High | Stable and precise | Sluggish; the human must push harder |

No single fixed value suits every phase of a reach, or every person. Here the damping is the action of an RL agent, and the agent learns when to stiffen and when to relax. Because the state is continuous and noisy, the agent uses a fuzzy state representation rather than a discretised grid. Each fuzzy rule learns its own Q-values, and the rules' outputs blend into a smooth, continuous damping command.

---

## Method

### Admittance control

For the task we have considered, the end effector is the point of contact between the human and robot arm, where the human is the leader, and the robot is a follower. The motion of the end effector is restricted to a single dimension to perform the task of moving it from one point to the other. In this task, no information about the target position is available to the robot. The controller's goal is to adjust the velocity of the end effector by varying the damping value. This task is divided into two sections:

1. High velocity and low precision when the target is far, requiring a low damping value.
2. Low velocity and high precision when the target is near, requiring a high damping value.

The admittance controller can be represented in the Cartesian frame of the end effector as:
$\mathbf{M}_d \dot{\mathbf{V}}_{ref} + \mathbf{C}_d \mathbf{V}_{ref} = \mathbf{F}_H$, where $\mathbf{M}_d$ and $\mathbf{C}_d$ are admittance controller gains, positive diagonal matrices and represent the desired inertia and the damping. $\mathbf{V}_{ref}$ is the reference Cartesian velocity of the end effector and $\mathbf{F}_H$ is the measured external force by the operator. Due to the effectiveness of the damping parameter on human-robot co-operation, it is considered for further calculations and training.

### System architecture

The controller runs two nested loops at different rates. The admittance loop integrates the dynamics at 100 Hz. The learning loop updates the fuzzy Q-function and picks a new damping every 10 admittance steps (10 Hz).

```mermaid
flowchart TB
    HUMAN(["Human operator<br/>applies force F_H to the end-effector<br/>(simulated: spring-damper pulling to the goal)"])

    subgraph ADM["Admittance loop · 100 Hz"]
        direction LR
        DYN["Virtual dynamics<br/>m·a = F_H − C_d·v"]
        INT["Integrate a → v → x<br/>differentiate → jerk, dF_H/dt"]
        MEM["Buffer jerk samples<br/>for 10 steps"]
        DYN --> INT --> MEM
    end

    subgraph FQL["Learning loop · 10 Hz"]
        direction LR
        X["State X_t<br/>[v, a, F_H, dF_H/dt]"]
        FIS["Fuzzify<br/>3 triangular sets × 4 inputs<br/>→ 81 rules, strengths φ_i"]
        SEL["Choose action per rule<br/>argmax_j q[i,j] + η + ρ"]
        U["Blend into one action<br/>C_d = Σ φ_i · A[a_i]"]
        R["Reward from<br/>buffered jerk"]
        UPD["TD error + eligibility trace<br/>q ← q + α·δ·e"]
        X --> FIS --> SEL --> U
        R --> UPD
        UPD -. "updated Q-table" .-> SEL
    end

    HUMAN -- "force F_H" --> ADM
    ADM -- "robot motion x, v" --> HUMAN
    ADM == "every 10 steps: state X_t + jerk buffer" ==> FQL
    FQL == "damping C_d, held for 10 steps" ==> ADM
```

Per learning step, the agent:

1. reads the continuous state $X_t$ and fuzzifies it into normalised rule strengths $\phi_i(X_t)$;
2. picks one crisp action $a_i$ for each rule from the set $A = \lbrace 10,\ 22.5,\ 50 \rbrace$;
3. blends the rule actions into one damping command $C_d = \sum_i \phi_i A[a_i]$;
4. holds $C_d$ for 10 admittance steps while the jerk samples are buffered;
5. turns that buffer into a reward, then updates the eligibility trace and the Q-table.

### Fuzzy inference system (FIS)

Each input is split evenly into $k$ triangular membership functions. The two outer sets are open-shouldered, so their membership stays at 1 beyond their centres. The rule base is the Cartesian product of the input sets ($3^4 = 81$ rules). Each rule's firing strength is the product t-norm of its memberships, normalised over all rules:

$$
\phi_i(X) = \frac{\prod_{n} \mu_{i,n}(x_n)}{\sum_{r}\prod_{n} \mu_{r,n}(x_n)}, \qquad \sum_i \phi_i = 1 .
$$

<p align="center">
  <img src="fuzzy-q-learning/docs/figures/fis_membership.png" width="100%" alt="FIS membership functions"><br>
  <em>Membership functions: negative (N), zero (Z) and positive (P) sets for each state variable.</em>
</p>

### Fuzzy Q-Learning

Instead of using discrete sets that would yield the problem intractable, FQL realizes state representation using fuzzy states, constituted by the fuzzy set $S$. The agent can visit a state partially, in the sense that the real-valued input variables $X = [V, F_h, \dot{V}, \dot{F_h}]$ may belong up to a degree to the membership functions of the fuzzy sets. All combinations of the input membership functions form the rule base, but unlike the standard fuzzy systems, the actions are selected and not combined. In FQL, the conclusion of each rule $R_i, i = 1, ..., n$, where $n$ is the number of rules, is a crisp action $a_i'$ selected from the set of discrete actions $A$, according to the policy $\pi$. The action set $A$ consists of a discrete number of crisp damping values. The selected action by each rule $R_i$ contributes to a continuous global action $U_t$, which is the damping value $C_d$ provided to the admittance controller, according to the premise strength $\phi_i$ of that rule. The Fuzzy Inference System (FIS) is implicitly used as a function approximation of the Q value functions.

Crisp actions $a_i'$ are selected from the following hybrid directed-undirected exploration strategy in [1,2]:

| Term | Expression |
|---|---|
| Rule action | $a_i = \arg\max_j \big(q[i,j] + \eta_{ij} + \rho_{ij}\big)$ |
| Undirected noise | $\eta_{ij} \sim \text{Exp}(1)$, scaled by $s_p \cdot \text{range}(q[i,:])$ |
| Directed bonus | $\rho_{ij} = \theta / e^{\,n_{ij}}$, where $n_{ij}$ counts how often the action was chosen |

The selected damping is the global action $U_t$ given by the following equation:

$U_t(X_t)=\sum\limits_{i=1}^n a_i'\phi_i$

A Q-function quantifies the quality of a given action with respect to the current state and is given by:

$Q_t(X_t,U_t)=\sum\limits_{i=1}^n q_t(S_i,a_j)'\phi_i$

The optimal action for a rule is given by the Q*-function:

$Q_t(X_t)=\sum\limits_{i=1}^n max(q_t(S_i,a_j)'\phi_i)$

The q-values are updated at each iteration of the algorithm according to:

$q_{t+1}=q_t(S_i,a_j)+\beta \epsilon_{t+1} e_t(S_i,a_j)$

where $\beta$ is the learning rate, $e_t$ the eligibility trace of the past visited rules ($e \leftarrow \gamma\lambda e$, then $e[i, a_i] \mathrel{+}= \phi_i(X_t)$) and $\epsilon_{t+1}$ is the Temporal Difference (TD) error given by:

$\epsilon_{t+1}=r_{t+1}+\gamma Q_t^*(X_t)-Q_t(X_t,U_t)$

The term $r_{t+1}$ is the reward received at time $t + 1$ and $\gamma$ is a discount factor that weights the effect of the future rewards. The goal of the FQL agent is to regulate the damping accordingly, so as to maximise the reward $r_{tot}$, which is the opposite of the non-negative jerk $J$ throughout the movement:

$r_{tot}=\sum\limits_{i=1}^{t_f} r_i=-\sum\limits_{i=1}^{t_f} \dddot{x}^2=-J^2$

Smooth human reaching follows a minimum-jerk profile [4], which is why jerk is the quantity penalised. The reward to the agent is provided at a frequency 10 times slower than the frequency that the admittance control is being done. This frequency is experimentally found to allow an accumulated reward signal that is more robust to the noise generated by the numeric differentiation for $\dddot{x}$.

**Exploration schedule.** Training runs for 50 episodes. The first 5 are warm-up with maximum exploration ($s_p = 5$). Over the middle 40, $s_p$ decays linearly to 0.1, and the last 5 run nearly greedily. An ε-greedy selector (`get_Ut_Xt_EPSILON_GREEDY`) is also provided as an alternative.

### Simulated admittance environment

Before running on the robot, the agent is trained against a simulated 1-DoF end-effector of mass $m = 1.3$ moving from $x_0 = 0$ to the goal $x_g = 5$ (`fuzzy-q-learning/Environment.py`). The action is the robot's damping $C_d$:

$$
F_H = K_H\,(x_g - x) - D_H\,\dot x \qquad
F_R = -C_d\,\dot x \qquad
m\,\ddot x = F_H + F_R
$$

The simulated human is a spring-damper pulling toward the goal ($K_H = 10$, $D_H = 1$). The states are integrated with forward Euler at $\Delta t = 0.01$ s. Jerk and $\dot F_H$ come from finite differences. An episode ends when every state is within 0.01 of the goal, or after 30 s. The interface follows the familiar Gym pattern: `reset()`, `step(action) → (obs, reward, done, info)` and `render()`.

<p align="center">
  <img src="fuzzy-q-learning/docs/figures/sim_episode.png" width="90%" alt="Simulated episode"><br>
  <em>One simulated episode: the agent's damping (bottom right) moves between the crisp actions as the reach progresses.</em>
</p>

### Minimum-jerk reference and human model

`fuzzy-q-learning/HC.py` provides two pieces:

- **`MinJerkOptimization`** solves for the jerk input $u(t)$ of a triple integrator ($\dddot x = u$) that minimises $\lVert u \rVert_2$ and still reaches the target state, using `scipy.optimize.minimize`. Two bias terms model imperfect human planning:
  - `myopia` discounts future jerk;
  - `rushed` penalises time spent far from the goal.
- **`ImpedanceController`** models a human tracking that planned trajectory with stiffness, damping and a look-ahead horizon `tauf`.

`Environment.render()` overlays the minimum-jerk reference on every simulated episode. The earlier environment in `fuzzy-q-learning/BU1/` used these two classes as the human model.

---

## Results

![1951cc321c6af1028176c54a4f8fed9215836130](https://github.com/user-attachments/assets/a3dfb720-6847-4000-90ad-b9f9adeab196)

**Fig 2:** Results of the learning algorithm converging for each subject over 50 episodes. The top plot shows the cumulative jerk for each episode while the bottom plot shows decreasing episode duration in seconds. The line in each plot shows the mean value while the shaded region shows $\pm$ one standard deviation.

The episode reward (negative peak jerk) has a positive linear trend for all four subjects. Averaged over the first five and last five episodes:

| Subject | Mean reward, first 5 | Mean reward, last 5 | Mean length, first 5 → last 5 |
|---|---|---|---|
| 1 | −946 | −693 | 10.6 s → 8.6 s |
| 2 | −1063 | −583 | 11.5 s → 9.0 s |
| 3 | −1184 | −439 | 13.2 s → 13.2 s |
| 4 | −1375 | −780 | 11.5 s → 8.6 s |

The rewards are noisy from one episode to the next, as expected with a human in the loop and a single session per subject. More participants and repeated sessions would be needed to make a statistical claim.

![Fig_Dynamics](https://github.com/user-attachments/assets/5530618b-4b35-4404-8392-0615598bf26c)

**Fig 3:** Results from physical experiments. The top plot shows the observed end effector velocity $\dot{x}$ and the optimal MJT velocity $\dot{x}_{MJT}$ profile for comparison. The middle plot the continuous robot damping action applied over the course of the episode. The bottom plot shows the sensed human force $F_H$, the robot damping force $F_R$ and the net force $F_{net}$ applied to the end effector. The solid line for each plot represents the mean value over the final three episodes of all four participants (12 total episodes) while the shaded region shows $\pm$ one standard deviation. Here, all data were compared on a normalized time index to account for trials with different durations.

## Conclusion

The project gives us insight that the cumulative reward obtained is highest when the human subject gives consistent force, followed by maintaining proper stopping positions (by not applying force when under goal position). We find that the damping values are high during the start or end of the trajectory and are smaller during the times of high velocity movements.

The final experiments for 4 trials with 2 subjects resulted in a much better minimum jerk trajectory. The policy converged to the optimal between 35-40 iterations. The last 5 iterations required minimum effort from the human, and the time required to complete the episode also decreased. However, no trend in energy exerted was observed over the 50 episodes.

This project provided promising results for practical human-robot cooperative tasks with minimum efforts for day-to-day tasks. The algorithm was considered successful when the damping was regulated to get the minimum jerk, and cooperation became smooth. Fig. 2 shows an improvement to the human's trajectory in terms of the defined jerk-based cost function.

---

## Repository structure

```
fuzzyRL-comanipulation/
├── fuzzy-q-learning/            # Stage 1: FQL agent developed and trained in simulation
│   ├── run_FQL.py               # Entry point: FQL agent (FQLhandler), config, training loop
│   ├── FIS.py                   # Triangular fuzzy sets and the fuzzy inference system
│   ├── Environment.py           # 1-DoF admittance environment with simulated human
│   ├── HC.py                    # Minimum-jerk optimiser + human impedance controller
│   ├── Data/                    # Recorded human-subject sessions (4 subjects), view_data.py, plts/
│   ├── docs/                    # make_figures.py and README figures
│   ├── BU1/                     # Earlier object-oriented FQL version
│   └── run_FQL_BU*.py, Environment_BU11_29.py, testing.py   # Earlier snapshots and scratch tests
└── ur5-comanipulation/          # Stage 2: variable admittance FQL on a real UR5
    ├── Simulation/              # run.py + modules/ (FQL, FIS, Environment, HC) and figures
    └── UR5_ROS_workspace/
        └── src/Compliant-Control-and-Application/
            └── control_algorithms/admittance/src/Admittance/   # Admittance controller + online FQL agent
```

## Running the code

### Install

```bash
git clone https://github.com/mosmith3asu/fuzzyRL-comanipulation.git
cd fuzzyRL-comanipulation
pip install numpy scipy matplotlib
```

### Stage 1: train the agent in simulation

```bash
cd fuzzy-q-learning
python run_FQL.py
```

The script first renders a baseline episode with zero robot damping. It then trains for `FQL_Config.num_episodes`, printing the reward, damping and Q-range at every learning step. After each episode it opens a window with the states, the damping profile and the minimum-jerk reference; close the window to continue.

Other entry points in `fuzzy-q-learning/`:

```bash
python FIS.py                  # prints rule count / firing strengths and saves Fig_FIS_Demo.png
cd Data && python view_data.py # writes plts/Fig_Subject{1..4}_{LearnResults,TrajResults}.png
python docs/make_figures.py    # regenerates the simulation and FIS figures in this README
```

To use the agent on a new task, it only needs an environment that exposes `reset()` and `step(action)` and returns a continuous state vector:

1. define the fuzzy partition with `FIS.add_fuzzy_set(name, [lo, hi], k)` for each state variable, then call `FIS.generate_rules()`;
2. set the crisp action set `self.A` in `FQLhandler`;
3. replace `memory2reward()` with your own reward over the buffered step samples.

### Stage 2: UR5 co-manipulation

To view the simulation, run the `Simulation/run.py` script from the `ur5-comanipulation/` folder:

```bash
cd ur5-comanipulation
python -m Simulation.run
```

The controller and online learning algorithm can be found in the `ur5-comanipulation/UR5_ROS_workspace` directory. The custom implementation of the learning algorithm can be found in `ur5-comanipulation/UR5_ROS_workspace/src/Compliant-Control-and-Application/control_algorithms/admittance/src/Admittance/`. The workspace builds on the [Compliant-Control-and-Application](https://github.com/MingshanHe/Compliant-Control-and-Application) ROS package for the Universal Robots arm; see its README in the workspace for build steps (`install_dependencies.sh`, then `catkin build`).

## Configuration

The main settings are in `FQL_Config` and `FQLhandler` in `fuzzy-q-learning/run_FQL.py`:

| Parameter | Value | Meaning |
|---|---|---|
| `num_episodes` | 50 | Training episodes |
| `max_epi_duration` | 30 s | Episode time limit |
| `fs_admittance` / `fs_learning` | 100 Hz / 10 Hz | Admittance and learning rates |
| `alpha` | 0.05 | Learning rate |
| `gamma` | 0.8 | Discount factor γ |
| `lam` | 0.5 | Eligibility-trace decay λ |
| `w_undir_explore` ($s_p$) | 5 → 0.1 | Undirected exploration scale (scheduled) |
| `w_dir_explore` (θ) | 10 | Directed exploration bonus |
| `A` | {10, 22.5, 50} | Crisp damping actions |
| FIS inputs | v ∈ [−10, 10], a ∈ [−5, 5], F ∈ [−5, 5], dF/dt ∈ [−5, 5]; 3 sets each | Fuzzy partition (81 rules) |
| `mass`, `K_human`, `D_human` | 1.3, 10, 1 | Simulated plant and human |

## Tools and libraries

| Tool | Used for |
|---|---|
| **Python 3.7+** | FQL agent, simulation, data analysis |
| **NumPy** | Rule base, Q-tables, eligibility traces, dynamics integration |
| **SciPy** (`optimize.minimize`) | Minimum-jerk trajectory optimisation |
| **Matplotlib** | Live training plots, episode rendering, figures |
| **ROS, C++** | Admittance controller and UR5 interface |
| **UR5 + force/torque sensor** | Physical co-manipulation experiments with 4 participants |

## Known issues

- In `FQLhandler.get_Qt_XtUt(..., Ut='optimal')` (`fuzzy-q-learning/run_FQL.py`) the greedy value is computed with `np.argmax` (action indices) rather than `np.max` (q-values). The [Fuzzy Q-Learning](#fuzzy-q-learning) section shows the intended $Q^*$.
- `get_Ut_Xt` sets `action_frequency[:, ai] = phi_i` rather than incrementing a count for each rule, so the directed-exploration bonus does not track the cumulative counts $n_{ij}$ exactly.
- Training scripts open interactive Matplotlib windows and block until they are closed.

## References

[1] M. J. Er and C. Deng, "Online tuning of fuzzy inference systems using dynamic fuzzy q-learning," *IEEE Transactions on Systems, Man, and Cybernetics, Part B (Cybernetics)*, vol. 34, no. 3, pp. 1478–1489, 2004.

[2] L. Jouffe, "Fuzzy inference system learning by reinforcement methods," *IEEE Transactions on Systems, Man, and Cybernetics, Part C (Applications and Reviews)*, vol. 28, no. 3, pp. 338–355, 1998.

[3] S. S. Masoumzadeh, H. Hlavacs, L. Tomás, "A Self-Adaptive Performance-Aware Capacity Controller in Overbooked Datacenters," *ICCAC*, pp. 12–23, IEEE, 2016. The early code in `fuzzy-q-learning/BU1/` started from the authors' [Fuzzy-Q-Learning](https://github.com/seyedsaeidmasoumzadeh/Fuzzy-Q-Learning) implementation.

[4] T. Flash, N. Hogan, "The coordination of arm movements: an experimentally confirmed mathematical model," *Journal of Neuroscience*, 5(7):1688–1703, 1985.

## License

The `fuzzy-q-learning` code is released under the MIT License. The UR5 workspace includes [Compliant-Control-and-Application](https://github.com/MingshanHe/Compliant-Control-and-Application) (MIT License, © 2021 MingshanHe).

Contact: mosmith3@asu.edu
