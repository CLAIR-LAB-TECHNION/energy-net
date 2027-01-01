# The exact decision problems in the code (stage 1)

Everything here describes what the code does today, not what is planned. Money has no real unit. $\gamma=1$ everywhere, because all days count equally.

## 1. The whole game: a partially observable stochastic game

$$\mathcal G=\langle\mathcal I,\ \mathcal S,\ \{\mathcal A_i\},\ P,\ \{r_i\},\ \{\Omega_i\},\ \{O_i\},\ \gamma\rangle ,\qquad \gamma=1 .$$

It is not a Dec-POMDP, because the agents do not share one reward. The simulator plays this game. **It is not solved with MARL.** Sections 2 and 3 say which problems are solved, and how.

**Agents.** $\mathcal I=\{0,1,\dots,N\}$: the ISO is agent 0 and leads, the $N$ prosumers follow.

**State** at half hour $t\in\{0,\dots,47\}$ (step 0 starts at 07:00):

| Part | Values | Meaning |
|---|---|---|
| $t$ | 0 to 47 | half hour of the day |
| $x$ | $[0.05,1]$ | weather of the day: share of clear-sky production |
| $u$ | real number | shortage signal, seen only by the ISO: one random number that says how much more energy than usual is needed now. $\text{shock}(u)=\text{peak}\cdot a\,(e^{0.25u}-1)/0.25$ is this energy (kWh), cut at $-50\%$ and $+60\%$ of the peak. The peak is the highest usual demand. The scale $a$ is set so that 0.002% of all energy is not served when everybody is on the base tariff. For $a=0.03$: $u=1,2,3,4$ mean 3%, 8%, 13%, 21% of the peak |
| $e_i$ | $[0,\text{cap}_i]$ | energy in the battery (kWh) |
| $q_i$ | $[0,10]$ | energy that the car still needs tonight (kWh) |
| $\theta_i$ | fixed | consumption in each half hour, first estimate of the hours $\sigma_{i,t}$, panels $\text{kW}_i$, battery $\text{cap}_i$, car or not |
| $(L_i,K_i)$ | two numbers | the ISO's fit of the daily sums of all past readings: usual consumption (kWh per day) and estimated panels (kW, zero for homes known to have none) |
| $j_i$ | contract | new tariff or base tariff |

**Actions**

| Agent | Action | When |
|---|---|---|
| ISO | what it charges, $\lambda(t,x,u)$, and what it pays, $\mu(t,x,u)$, with a gap $0.02\le\lambda-\mu\le0.16$ that it chooses. Curvature $c>0$, flat discount $m$, generation plan $D(t,x)$ | once, before everything else. Both prices are given at $48\times5\times6$ points and are interpolated in between |
| prosumer $i$ | $b_i\in[-\bar b_i,\bar b_i]$: battery energy at the meter, with $\bar b_i=\tfrac12\min(\text{cap}_i/2,5)$ kWh | every step |
| | $a_i\in[0,3.5]$: car charging in kWh, only from 18:00 to 07:00 | every step |
| | $j_i\in\{\text{new tariff},\text{base tariff}\}$: a contract, not a price. Both contain the quadratic penalty, so no choice allows herding | once, in the change experiment once a month |

**Transitions**
- Weather: drawn anew every day from Beta(5, 1.5).
- Shortage signal: $u'=0.95\,u+\sqrt{1-0.95^2}\;\varepsilon$ with $\varepsilon$ standard normal.
- Battery: $e'=e+0.95\,b$ if $b>0$, and $e'=e+b/0.95$ if $b<0$.
- Car: $q=10$ at 18:00, $q'=q-a$, and $q=0$ is required at 07:00.
- Net load: $n_{i,t}=\text{consumption}_{i,t}-\text{kW}_i\cdot\text{sun}_t\cdot x\cdot\max(1+0.15\,\xi,0)$ with $\xi$ standard normal, drawn in each step. The meter shows $g_{i,t}=n_{i,t}+b_{i,t}+a_{i,t}$.

**Observations**

| Agent | Sees |
|---|---|
| ISO | $t$, $x$, $u$, all meter readings $g_{i,t}$, who has panels, first estimates $\sigma_i$. Not $e_i,q_i,\text{cap}_i,\text{kW}_i$, cars, or real production |
| prosumer $i$ | $t$, $x$, the prices, its own $n_{i,t},e_i,q_i,\theta_i$, and the rule for its baseline. **Not $u$.** It knows how likely future prices are, given the weather and the prices so far |

**Rewards** in one step. The baseline is $\hat n_{i,t}=L_i\,\sigma_{i,t}-K_i\,\text{sun}_t\,x$. For prices $(\lambda,\mu)$ let $T_{\lambda,\mu}(y)=\lambda y$ for $y>0$ (the prosumer buys) and $\mu y$ for $y\le0$ (it sells).
$$\text{new tariff:}\quad\text{bill}_i=T_{0.64,\,0.48}(\hat n_i)+T_{\lambda,\mu}(g_i)-T_{\lambda,\mu}(\hat n_i)+\tfrac c2(g_i-\hat n_i)^2-\tfrac m{48}$$
$$\text{base tariff:}\quad\text{bill}_i=T_{0.64,\,0.48}(g_i)+\tfrac{0.2}2(g_i-\hat n_i)^2$$
$$r_i=-\text{bill}_i-0.06\,|b_i|\quad(i\ge1),\qquad r_0=\sum_{i\ge1}\text{bill}_i-\text{fuel}(D)-1.8\,R-25.6\,Z .$$
$\text{need}=\text{other customers}-\text{large solar plants}\cdot x+\text{shock}(u)+\sum_ig_i$. Reserves $R=\min\{(\text{need}-D)^+,\,0.1\,F\}$. Unserved energy $Z=(\text{need}-D-0.1\,F)^+$. $F$ is the size of the power plants (kWh per half hour).

**Where the numbers come from**

| Number | Meaning | Source |
|---|---|---|
| 0.64, 0.48 | base prices | free parameters |
| 25.6 | cost of one kWh not served, 40 home prices | the user's decision. Studies give about 20 home prices (median of European homes) to 200 (Texas) |
| 0.06 | battery wear per kWh charged and per kWh discharged | low end of rough estimates of 0.03 to 0.08 dollars per stored kWh. One test uses 0.15 |
| 1.8 | cost of one kWh of reserves, twice the most expensive generator | our choice, no usable data found |

**Constraint of the ISO.** At most 0.002% of all energy may stay unserved. The weight of unserved energy in the generation plan is not fixed. It starts at 25.6 and **rises while the limit is broken**, up to 100,000:
- In a design, it is raised in a long simulation until at most 90% of the limit is unserved (`iso.weight`).
- In the change experiment, the ISO sees after each month how much was not served. The weight is multiplied by (unserved energy / limit), at most by 100. With 5% unserved it becomes 100 times as large at once. After months below the limit it falls slowly, by up to a factor 0.8 per month, but never below 25.6 (`changes.raised`).

**Power plants** grow with the real demand and never shrink. $F$ starts at the first peak. If the base tariff breaks the limit, $F$ becomes the smallest size that meets it, computed from average behaviour (`game.grow`). All generators together can produce $1.1\,F$, plus $0.1\,F$ of reserves. Nobody tells the ISO who bought a car or a battery. It makes its plan $D$ from the meter readings of the month before. In the month of a change, a new prosumer is still on the base tariff, and a new car is not yet in the baseline.

## 2. The problem of one prosumer: an average-cost MDP

For a fixed tariff, prosumer $i$ solves
$$\mathcal M_i=\langle\mathcal S_i,\mathcal A_i,P_i,r_i,\gamma\rangle,\qquad \gamma=1,\qquad \max\ \lim_{D\to\infty}\frac1D\,\mathbb E\sum_{\text{days }1..D}\ \sum_{t=0}^{47}r_i .$$
- **State** $(t,x,u,e_i,q_i)$, all observed by the prosumer. **Action** $(b_i,a_i)$. Prices are a function of the state, so one prosumer cannot change them.
- **What is not standard:** the baseline $(L_i,K_i)$ depends on the prosumer's own average behaviour. By Theorem 4 (THEORY.md), the best plan also solves an MDP with a fixed baseline and the reward $r_i-\varphi(x)\,(b_i+a_i)$, where $\varphi(x)=\varphi_0+\varphi_1x$ is the value of one more kWh for later bills. The code starts with a guess for $(L_i,K_i,\varphi_0,\varphi_1)$, computes the best plan, sees which four numbers this plan causes, and moves the guess towards them. It repeats this 12 times and keeps the cheapest plan.
- **Solved by** dynamic programming over days until the values settle (`prosumers.solve`), not by RL. The random part of its own production is replaced by its mean when planning, and is real when acting.
- The choice $j_i$ compares the two average costs. The base tariff is solved in the same way, because it also has a baseline and a penalty.

## 3. The learning problem of the ISO: one decision per episode

`learn.py` trains PPO on a POMDP with a single step, which is a contextual bandit:
$$\langle\mathcal S,\mathcal A,P,r,\Omega,O,\gamma\rangle,\qquad\gamma=1,\qquad\text{horizon }1 .$$
- **State:** the population $\theta=(\theta_1,\dots,\theta_N)$, drawn at random for each episode from 128 populations that are drawn once ($N=60$, up to 40% with a constrained appliance, batteries times 0.5 to 2). Each comes with its own year of weather and shortages.
- **Observation** (4 numbers), from the fit of the meter readings on the base tariff: consumption per prosumer, estimated panels per prosumer, share of new prosumers, growth of the consumption per prosumer.
- **Action** in $[-3,3]^{25}$: change of a given tariff. 1 number scales its price differences, 16 are waves over the day (8 of them grow with the weather), 6 change how prices follow the shortage, 1 changes $\log c$ (never below $c=0.05$), 1 changes the gap. The flat amount $m$ is not learned: the ISO takes the most profitable one for these prices (`iso.fee`). **Only in stage 1.** In stage 2 a network sets both prices in every time interval.
- **Transition:** none. All prosumers compute their best response (Section 2), and the episode ends.
- **Reward, one number:** $\frac1N\big(\text{ISO profit per day}-\text{ISO profit per day with the fixed tariff}\big)$, for the same population, weather and shortages. The second part does not depend on the action. It changes no best policy and only removes noise. Bills are averages over 365 random days, supply over the same 5 years in every episode. Before the reward is computed, the generation plan is made cautious enough to meet the limit. The cost of this plan is part of the profit.

**Final test.** The trained policy is used unchanged on new groups of $N=1000$ prosumers, in a market of that size. This is possible because observation and reward are counted per prosumer.

**There is no reward vector in the code.** Prosumer savings, the share that takes part and unserved energy are only reported.

**First run (30 and 31 December 2026).** It had 26 numbers ($m$ was learned), a new population in every episode, the true sizes of the panels, and the profit above the base tariff as reward.

**Relation to Gerstgrasser and Parkes (2023).** Their leader's POMDP has one step for each question of the followers, and then the steps of the game. Ours puts all answers into one action, because the 25 numbers fix the price in every situation. So a response never depends on prices that the ISO has not chosen yet, and the failure that they describe cannot occur. Stage 2 needs their method.

## 4. What our present tariff comes from

It is not the solution of an MDP. A planner that controls all batteries solves an MDP like the one in Section 2 with one large battery (`planner.py`). Prices are then moved until the prosumers' best responses follow the planner on average (`iso.track`). The gap and the discount $m$ with the highest ISO profit are chosen (`iso.design`).
