# H5. The anchored tariff when prosumers plan many days ahead

**Question.** Each prosumer, or coalition, minimizes its own cost over a long horizon with an optimizer or a learned policy. Which of the five guarantees survive, and what do they cost each other?

The five guarantees are (a) protection of prosumers, (b) ISO revenue, (c) reliability, (d) efficiency and (e) robustness of (a) to (d) to long-horizon planning.

Code: [core.py](core.py), [run.py](run.py), [test_strategic.py](test_strategic.py). Results: [results/summary.md](results/summary.md).

**Notation.** This note uses the symbols planned for the new proposal. Every prosumer has its own vectors, and no matrix appears. [../README.md](../README.md#notation) maps them to the other notes.

## 1. Setting

The program lasts $R$ days, $d=1,\dots,R$. A day has 24 hours, and every vector has one entry per hour.

| Symbol | Meaning | Units |
|---|---|---|
| $n_i^d$ | net load of prosumer $i$ on day $d$: consumption minus solar | kWh per hour |
| $b_i^d$ | its battery schedule, charging positive | kWh per hour |
| $q_i^d=n_i^d+b_i^d$ | its usage, the only thing the meter shows | kWh per hour |
| $h_i(b_i)$ | private cost of its schedule over all days, $+\infty$ if the battery cannot do it. $h_i(0)=0$ and $h_i\ge0$ | cu |
| $\hat n_i^d$, $e_i^d=\hat n_i^d-n_i^d$ | the ISO's baseline and its error | kWh per hour |
| $p^0$ | old flat price, one number | cu/kWh |
| $v^d$ | new price minus old price | cu/kWh |
| $a\in(0,1]$ | power: the part of the value that is passed on to the prosumer | none |
| $c>0$ | curvature | cu/kWh² |
| $m\ge0$ | flat discount | cu per day |
| $\ell^d$, $G^d(\ell^d)$ | total load of the system, and the expected cost of serving it | kWh per hour, cu |
| $\Pi-\Pi^0$ | ISO profit over the program, minus the same under the old tariff | cu |

The sum of the entries of a vector $x$ is written $\mathbf 1^\top x$.

**The tariff.** On a program day,
$$\text{bill}_i^d(q)=p^0\,\mathbf 1^\top q+a\Big[v^{d\top}(q-\hat n_i^d)+\tfrac c2\lVert q-\hat n_i^d\rVert^2\Big]-m .\tag{1}$$
With $a=1$ and $m=0$ this is the anchored tariff of [H0](../h0_idle_anchor/THEORY.md). A battery at rest with a correct baseline pays the old bill minus $m$.

**Measuring days.** On some days a prosumer is back on the old tariff. The ISO uses these readings to correct the baseline. All other days are program days.

**Standing assumptions.**
- **(S1)** Resting is optimal under the old tariff: $h_i(b)+p^0\sum_d\mathbf 1^\top b^d\ge0$ for every feasible schedule. It holds for a lossy battery that must end the program with at least its starting energy. So the old total cost of prosumer $i$ is $p^0\sum_d\mathbf 1^\top n_i^d$.
- **(S2)** Where we use convexity of $h_i$, the battery may charge and discharge in the same hour. This relaxation makes the set of schedules convex, and it is the model in the code. A real battery cannot do it, and doing it only wastes energy.

**Prosumers.** A prosumer's policy may depend on everything it has seen. It may be optimal, approximate or learned, and a coalition may choose it jointly. We say so when a result needs more.

## 2. What holds against every policy

**Theorem H5.1.** Consider the tariff (1) on the program days.

**(a) Safe option.** Suppose the baseline of prosumer $i$ does not depend on other prosumers' readings. Let $\bar e_i^d$ and $\bar v^d$ be its baseline error and the prices that result when it leaves its battery at rest on every day. Then resting costs it, compared with the old tariff,
$$\sum_{d\text{ program}}\Big(a\big[\tfrac c2\lVert\bar e_i^d\rVert^2-\bar v^{d\top}\bar e_i^d\big]-m\Big).$$
Take any policy whose cost is within $\eta$ of the least cost that prosumer $i$ can reach, counting how prices react to it. It costs at most this amount plus $\eta$. If prices are random, the statement holds for expected costs.

**(b) Revenue.** Let every $G^d$ be convex. For any schedules, chosen in any way, and any marginal costs $g^d\in\partial G^d(\ell^d)$,
$$\Pi-\Pi^0\ \ge\ \sum_d\sum_i(p_i^d-g^d)^\top b_i^d\ +\sum_{d\text{ program}}\sum_i\Big(-a\,v^{d\top}e_i^d+\tfrac{ac}2\lVert b_i^d-e_i^d\rVert^2-m\Big),$$
where $p_i^d=p^0+a\,v^d$ on the program days of prosumer $i$ and $p_i^d=p^0$ on its measuring days.

*Proof of (a).* With $b_i=0$ the usage is $n_i^d$, so $q-\hat n_i^d=-\bar e_i^d$ in (1). The bill exceeds $p^0\,\mathbf 1^\top n_i^d$ by the stated bracket minus $m$, and the battery costs nothing. $\blacksquare$

*Proof of (b).*
1. Insert $q=n_i^d+b_i^d$ and $q-\hat n_i^d=b_i^d-e_i^d$ in (1). On a program day the bill exceeds the old bill by $p^0\,\mathbf 1^\top b_i^d+a\,v^{d\top}(b_i^d-e_i^d)+\frac{ac}2\lVert b_i^d-e_i^d\rVert^2-m$. On a measuring day it exceeds it by $p^0\,\mathbf 1^\top b_i^d$.
2. By convexity, the grid cost rises by at most $g^{d\top}\sum_ib_i^d$.
3. Subtract step 2 from step 1 and sum over days and prosumers. $\blacksquare$

**What it says.**
- Part (b) never asks how the schedules were chosen. It covers planners, learned policies and coalitions of any size.
- The ISO can lose through three terms only: a price that differs from the marginal cost, the baseline error $e_i$, and the discount.
- Prosumers influence two of them. They can move their baseline error $e_i$, and they can move energy when the price differs from the marginal cost, $(p_i^d-g^d)^\top b_i^d$. A large coalition can also move the marginal cost itself.
- A coalition gets the bound of part (a) for its summed cost, not for each member.
- Part (a) needs a baseline that others cannot move. Section 5 returns to this.

**What it does not say.** Part (b) says nothing about efficiency. An arbitrary policy may waste energy.

**Proposition H5.2 (efficiency of planners).** Let $a=1$, let every $G^d$ and $h_i$ be convex, and let no baseline depend on any reading after the program starts. Let prices and net loads be known in advance, and let each prosumer minimize its total cost over the whole program exactly, taking prices as given. Let $W$ be the social cost (grid cost plus battery costs over all days), with a minimizer $b^\star$. Then
$$W-W^\star\ \le\ \sum_{d,i}(g^d-p_i^d)^\top(b_i^d-b_i^{\star d})+\tfrac c4\sum_{d,i}\lVert b_i^{\star d}-e_i^d\rVert^2 .$$

*Proof.* This is the proof of [Theorem H0.1(c)](../h0_idle_anchor/THEORY.md) with schedules over the whole program in place of one day. The cost $h_i$ then includes energy carried from day to day. The deviation charge is centred at $e_i$, which is a constant here, as in [Proposition H3.2(c)](../h3_unknown_baseline/THEORY.md). $\blacksquare$

This result does not cover learned or approximate policies, and it does not cover planners that face random prices.

**Reliability.** The grid cost is fuel cost plus the value of lost load times unserved energy. Rearranging the social cost gives an identity:
$$\text{value of lost load}\times\text{change in unserved energy}=\text{fuel saved}-\text{battery costs}-\text{welfare gain}.$$
So unserved energy does not rise exactly when the welfare gain is at least the fuel saved minus the battery costs. This is a check after the fact. We have no guarantee before the day.

## 3. Same readings, same bill

A rule is **meter-only** if the total bill of a prosumer depends on that prosumer only through its readings, before and during the program. The rule may be adaptive, learned or random, and it may use prices and other prosumers' readings.

**Theorem H5.3 (a protected rule pays for movement that did not happen).** Let prosumer $A$ have net loads $n$ and choose schedule $b$ under a meter-only rule. Suppose $A$ pays no more in total than under the old tariff. Let prosumer $M$ have net loads $n'$ and a feasible schedule $b'$ with the same readings, $n'^d+b'^d=n^d+b^d$ on every day, and the same readings before the program. Write $r_A=h_A(b)+p^0\sum_d\mathbf 1^\top b^d$ for what $A$'s schedule would cost it under the old tariff, and $r_M$ in the same way for $b'$. If $M$ follows $b'$, it pays at least $r_A-r_M$ less in total than under the old tariff.

*Proof.*
1. Let $B$ be the total bill for these readings. Protection of $A$ says $B+h_A(b)\le p^0\sum_d\mathbf 1^\top n^d$.
2. $M$ has the same readings, so it pays the same $B$.
3. Its total cost minus its old cost is $B+h_M(b')-p^0\sum_d\mathbf 1^\top n'^d$. Use step 1 and $n'^d=n^d+b^d-b'^d$. This gives at most $-h_A(b)-p^0\sum_d\mathbf 1^\top b^d+p^0\sum_d\mathbf 1^\top b'^d+h_M(b')=r_M-r_A$. $\blacksquare$

**The simplest case.** Let $M$ rest on every day, with a net load equal to the readings of $A$. Then $r_M=0$, and $M$ is paid $r_A$ although nothing moved. Under a flat price every battery cycle has $r>0$, because it wears the battery and loses energy. So the payment grows with every program day on which $A$ is active.

**The case of a planner.** Let the net load of $M$ on program days be what $A$ shows after moving its battery. On measuring days $M$ uses its own battery to look like $A$, if its battery can do that. It then pays $r_M$ on the few measuring days and receives $r_A$ on the many program days.

**What it says.** Two prosumers with equal readings are identical to every rule that sees only the meter, however clever the rule is. If every prosumer must be protected for certain, more data does not remove this payment.

**What it does not say.**
- It does not say that the loss is large. The amount is the wear and energy loss of the schedule.
- It says nothing about protection on average. Better data can reduce the expected loss.
- It is a mimicking argument from the theory of hidden information. The principle is known.
- It is the multi-day form of [Theorem H3.1](../h3_unknown_baseline/THEORY.md).

## 4. When planning ahead distorts the baseline

Now fix the baseline rule. The ISO starts from an estimate made before the program was announced and adds $w/M$ times the sum of the surprises on the prosumer's last $M$ measuring days, where surprise means reading minus old estimate. While fewer than $M$ days exist, the missing ones count as zero. The weight $w\in[0,1]$ is the weight of the prosumer's own readings.

**Assumptions.**
- **(P1)** Prices and net loads are known in advance. The prosumer minimizes its total cost and takes prices as given.
- **(P2)** The battery returns to its starting level at the end of each day. Charging $x$ kWh then allows discharging $\eta x$ kWh, where $\eta<1$ is the round-trip efficiency. Wear costs $\omega$ per kWh charged or discharged.

For a measuring day $j$, let $D_j$ be the set of program days whose baseline uses it. Days with empty $D_j$ do not matter and are left out. Let $z^d=q^d-\hat n^d$ be the deviation on day $d$ under the best program-day schedules when the battery rests on all measuring days. Define
$$y_j=\frac1{|D_j|}\sum_{d\in D_j}\big(v^d+c\,z^d\big),\qquad \kappa_j=\frac{w\,|D_j|}M .$$
Here $y_j$ (cu/kWh per hour of the day) is the average value of one more kWh of baseline, and $\kappa_j$ is the number of full days on which one kWh shown on day $j$ is counted. If a prosumer is measured once every $K$ days, $\kappa_j\le w(K-1)$.

**Theorem H5.4 (threshold).** Assume (P1) and (P2). If for every measuring day $j$
$$a\,\kappa_j\,\big(\max_ty_{j,t}-\eta\min_ty_{j,t}\big)\ \le\ p^0(1-\eta)+\omega(1+\eta),\tag{2}$$
then resting on every measuring day is optimal, and the baseline is not distorted. If (2) fails for at least one $j$ and the battery starts that day strictly between empty and full, then resting on all measuring days is not optimal, so the baseline is distorted.

*Proof.*
1. **Cost of moving on day $j$.** Let the battery charge $x$ kWh in total. By (P2) it discharges $\eta x$. Under the old tariff this costs $p^0(x-\eta x)+\omega(x+\eta x)$, which is $x$ times the right side of (2).
2. **Later costs are convex in the shift.** Let $V$ be the least total cost of all program days as a function of the measuring-day schedules. The bill (1) is jointly convex in the schedules and in the baseline, and the baseline is linear in the measuring-day schedules. So $V$ is convex.
3. **Slope at rest.** One kWh in hour $t$ of day $j$ raises the baseline by $w/M$ on each day of $D_j$. By (1), this changes the cost of day $d$ at the rate $-a(v_t^d+c\,z_t^d)$ per kWh of baseline. So $-a\kappa_jy_j$ is a subgradient of $V$ at rest.
4. **Best reward.** By step 2, moving saves at most $\sum_ja\kappa_j\,y_j^\top b^j$ later. For day $j$ this is at most $a\kappa_j(\max_ty_{j,t}\,x-\min_ty_{j,t}\,\eta x)$. Under (2) it never exceeds step 1.
5. **Converse.** Start from rest on all measuring days and keep all program-day schedules fixed. Shift $x$ small kWh into the hour with the largest $y_j$ and take $\eta x$ out in the hour with the smallest. The battery can do both orders because it is neither empty nor full. The later saving is $a\kappa_j(\max y_j-\eta\min y_j)x$ minus a term of order $x^2$, which beats the cost for small $x$. $\blacksquare$

**What it says.** Distortion depends on one comparison: days counted times price spread, against the cost of one cycle. The converse does not say on which day the prosumer moves. A move on one day can remove the reason to move on another.

**Limits.** The planner in the experiment may also carry energy from day to day, which (P2) excludes. For it, (2) is a guide and not a theorem.

**What limits the damage.** A battery with power limit $\bar b$ (kWh per hour) moves its baseline by at most $w\bar b$ in each hour. In Theorem H5.1(b), the term that is linear in the baseline then changes by at most $a\,w\,\bar b\sum_t|v_t^d|$ per program day. The curvature terms come on top.

## 5. Baselines from similar prosumers

Let the baseline of prosumer $i$ use the average surprise of the other $k_g-1$ members of its group, of equal size, and no own readings ($w=0$). One prosumer alone then has no effect on its own baseline.

**Proposition H5.5 (coalitions).** Assume (P1), (P2), prosumers of equal size with equal batteries, and equal measuring frequency. Let a coalition of $k$ members of the same group minimize its summed cost. Then Theorem H5.4 holds for the coalition with $\kappa_j$ replaced by
$$\kappa_j^{\rm coal}=\frac{k-1}{k_g-1}\cdot\frac{|D_j|}M ,$$
if $y_j$ averages over the other coalition members and the days that use the reading of day $j$ in their baselines, and $|D_j|$ is the average number of such days per member.

*Proof.* A reading of one member enters the baselines of the other $k-1$ members with weight $1/\big(M(k_g-1)\big)$ each. The summed cost of the coalition is again jointly convex, so steps 1 to 5 hold with this weight. $\blacksquare$

- A group resists coalitions of size $k$ if $k_g-1$ is at least $(k-1)$ times a constant that depends on the market.
- An outsider in the same group is affected. The coalition moves its baseline by up to $\frac{k}{k_g-1}\bar b$ in each hour. Part (a) of Theorem H5.1 covers no peer baseline, because others can always move it.
- Peers can show changes that are common to the group. They cannot show that one prosumer bought an electric car. That error stays, and protection pays for it.

## 6. The trade-off in one table

Entries marked (T) follow from a statement above. The others are what we expect, and the experiment tests them.

| ISO's choice | Helps | Hurts |
|---|---|---|
| frozen baseline | (e), nobody can move it (T) | (a), because it goes stale |
| own readings, weight $w$ | (a), it tracks changes | (b), (d), (e), once condition (2) fails (T for the distortion) |
| peer readings | (e) for one prosumer alone (T) | (a) for prosumers that change in their own way, (e) for coalitions (T) |
| lower power $a$ | (a), the cost of a baseline error scales with $a$ (T) | (d), cycles of small value are no longer worth it |
| discount $m$ | (a) (T) | (b), a pure transfer (T) |
| more measuring days | (a), and (e) through a smaller $\kappa_j$ (T) | (d), no price signal on those days |

## 7. Many prosumers

A market has thousands of prosumers. This section asks which conclusions survive when their number $N$ grows. Averages are per prosumer and day.

**Assumptions.**
- **(M1) Public rules.** Baselines and prices use only public information $C$: readings from before the announcement, registered batteries, weather, outages and the load of everybody else. No reading taken during the program enters. The discount is fixed before the program.
- **(M2) Independent prosumers.** Given $C$, the private data of different prosumers (future net loads, wear) and their random draws are independent. Prosumers may differ from each other in any way. A shock that hits everyone, such as a cold winter, belongs to $C$.
- **(M3) Bounded influence.** Replacing one prosumer by another changes the sum over all prosumers of the quantity $X$, per day, by at most a constant $K_X$ that does not depend on $N$. This holds when net loads, baselines, prices, batteries and wear costs are bounded, because one more kWh of load costs the grid at most the value of lost load. Our simulated drift is not bounded, so there (M3) is an approximation.

Four averages decide the first four guarantees:

| Average over the $N$ prosumers | Meaning | Guarantee holds if |
|---|---|---|
| $S_N$ | share of prosumers worse off | $S_N\le 0.05$ |
| $P_N$ | ISO profit change (cu) | $P_N\ge0$ |
| $U_N$ | change in unserved energy (kWh) | $U_N\le0$ |
| $W_N-0.9\,w^{\rm ref}$ | welfare gain, minus 90% of the expected reference gain $w^{\rm ref}$, a fixed number given $C$ (cu) | it is $\ge0$ |

### 7.1 A frozen baseline

**Theorem H5.6.** Assume (M1), so the baseline is frozen.

**(a) Coalitions gain nothing.** Let net loads be known in advance, or let (M2) hold. Prosumers share no battery and no other constraint. Then the least expected summed cost of any group equals the sum of the separate least expected costs, for every $N$ and every group.

**(b) The averages settle.** Assume also (M2) and (M3), and let each prosumer's plan depend only on $C$, its own data and its own random draws. For each average $X_N$ in the table and every $s>0$,
$$\Pr\big(X_N\ge \mathbb E[X_N\mid C]+s\ \big|\ C\big)\ \le\ \exp\!\big(-2Ns^2/K_X^2\big),$$
and the same bound holds for $X_N\le\mathbb E[X_N\mid C]-s$. For the share $S_N$, $K_X=1$.

*Proof of (a).* By (M1), neither prices nor baselines depend on usage during the program. The cost of a prosumer then depends on its own schedule only, and so do its battery limits. A sum of functions of separate variables is minimized by minimizing each one. With random net loads, the data of other members could still help a prosumer to predict its own. Under (M2) they carry no such information. $\blacksquare$

*Proof of (b).*
1. Given $C$, prices and baselines are fixed. So $X_N$ is a function of $N$ independent inputs, the private data and random draws of each prosumer.
2. By (M3), changing one input changes $X_N$ by at most $K_X/N$. For $S_N$ it changes by at most $1/N$, because the other prosumers' costs do not change.
3. McDiarmid's inequality gives $\exp(-2s^2/\sum_i(K_X/N)^2)$, which is the stated bound. $\blacksquare$

**Corollary (the verdict in a large market).** Call the distance between the expected value of an average, given $C$, and its limit in the table its **margin**, positive on the good side.
- If all four margins are at least $s>0$, the first four guarantees hold together with probability at least $1-\sum_X\exp(-2Ns^2/K_X^2)$. This covers planners of any horizon, which is guarantee (e). It covers a coalition if each member follows a plan that it could also follow alone. By part (a), a coalition has no reason to do anything else.
- If one margin is at most $-s$, the design fails with probability at least $1-\exp(-2Ns^2/K_X^2)$ for that $X$.

**What it says.** In a large market, chance among prosumers no longer decides. The four expected values do, unless one of them is close to its limit. Neither planning ahead nor coalitions can change prices or baselines.

**What it does not say.**
- It does not say that the margins are positive. Proposition H5.7 shows that no proof can say this for every population. The experiment has to measure them.
- It gives no protection against common shocks, because they belong to $C$ and do not average out.
- $K_X$ for profit is large in the worst case, where every hour is priced at the value of lost load. The rate $1/\sqrt N$ is then informative, but the constant is not. For the share worse off the constant is 1: with a margin of 2 percentage points, 4,612 prosumers suffice for a probability of 97.5% that this one guarantee holds.

**Proposition H5.7 (when a flat discount can protect).** Assume (M1), and let every day be a program day. Look back at the end of the program, so that savings are known. Let $Y_i$ be the saving of prosumer $i$ before the discount (cu per day), $\bar Y$ the mean saving, and $y$ the $(\lfloor0.05N\rfloor+1)$-th smallest saving. A discount with at most 5% worse off and no loss for the ISO exists if and only if
$$W_N\ \ge\ \bar Y+\max(0,-y).$$

*Proof.*
1. The discount does not change behaviour. With a discount $m\ge0$, prosumer $i$ is worse off if $Y_i+m<0$. At most 5% are worse off exactly when $m\ge-y$.
2. The welfare gain is shared between the ISO and the prosumers, so the ISO's profit is $W_N-\bar Y-m$.
3. The smallest allowed discount $\max(0,-y)$ is therefore the best one for the ISO, and its profit is not negative exactly under the stated condition. $\blacksquare$

**What it says.** The welfare gain must cover the distance between the average saving and the savings of the least lucky prosumers. For prosumers that minimize cost, a negative saving can only come from an error in the baseline (Theorem H5.1(a)). The ISO has to choose the discount before the program, which can only be harder.

**Why no proof can hold for every population.** Take prosumers without batteries. Let one half have a baseline that is $x$ kWh too high in one hour, and the other half one that is $x$ kWh too low, with $v>0$ in that hour. Nothing moves, so $W_N=0$. The mean saving is $-\frac{ac}2x^2$ and the low savings are $-avx-\frac{ac}2x^2$. The condition reads $0\ge avx$, which is false. So a statement that this tariff always works with some flat discount needs facts about the population.

### 7.2 Prices that react to usage

A real ISO corrects its forecasts with what it observes. Prices then depend on usage, and (M1) fails.

**Theorem H5.8 (influence on prices vanishes).** Let baselines be frozen, and let the price of day $d$ be $v^d=\varphi^d(\bar q^{\,1},\dots,\bar q^{\,d-1})$, where $\bar q^{\,s}$ is the average usage per prosumer on day $s$. Assume:
- changing every earlier hourly average by at most $\varepsilon$ kWh changes every hourly price by at most $\Lambda\varepsilon$
- a battery charges or discharges at most $\bar b$ kWh per hour
- $\lVert q_i^d-\hat n_i^d\rVert_1\le D$ on every day, for every plan considered
- $\Lambda$, $\bar b$ and $D$ do not depend on $N$
- net loads and the price rule are known in advance
- prosumers outside the coalition keep their schedules.

Let the $k$ members of a coalition follow plans that are each optimal at the prices $\hat v$ that result. Then no joint plan lowers the summed cost of the coalition by more than
$$2a\,\Lambda\,\bar b\,D\,\frac kN\quad\text{per member and day.}$$

*Proof.*
1. Two joint plans of the coalition differ by at most $2\bar b$ per member and hour, so the averages differ by at most $2\bar bk/N$, and prices by at most $\varepsilon_k=2\Lambda\bar bk/N$.
2. Take any joint plan, with prices $v$. Evaluate it at $\hat v$ instead. By (1), the bill of a member changes by $a(\hat v^d-v^d)^\top(q_i^d-\hat n_i^d)$ on day $d$, which is at most $a\,\varepsilon_kD$.
3. At the fixed prices $\hat v$ no joint plan beats the members' own optimal plans, by Theorem H5.6(a). So the joint plan costs at least as much as those plans, minus $a\,\varepsilon_kD$ per member and day. $\blacksquare$

**What it says.** For a coalition of fixed size, the bound on its advantage falls like $1/N$. For 100 prosumers out of 10,000, it is 1% of the bound for a coalition of everyone.

**What it does not say.** A coalition that keeps a fixed share of the market keeps its influence. For an aggregator with half of all prosumers, the bound does not shrink. The theorem also does not extend Theorem H5.6(b) to prices that react, because such prices link the prosumers. The constant $\Lambda$ is an assumption, because the marginal cost of a grid with few power plants jumps.

### 7.3 Baselines that are updated from own readings

**Theorem H5.9 (the reward for moving the own baseline does not depend on $N$).** Use the setting of Theorem H5.4, with given prices $v$ and no peer readings in any baseline. Let $\Delta_i\ge0$ be the amount that prosumer $i$ saves, per day, by choosing freely instead of resting on its measuring days.

**(a)** $\Delta_i$ depends on the prosumer's own data and on $v$ only, and not on $N$. It is positive whenever condition (2) fails for one of its measuring days and the battery, with positive power, starts that day strictly between empty and full.

**(b)** Compare the market in which all prosumers choose freely with the one in which all rest on measuring days, at the same prices and discount. The ISO's profit per prosumer and day differs by
$$P_N^{\rm free}-P_N^{\rm rest}=\big(W_N^{\rm free}-W_N^{\rm rest}\big)-\frac1N\sum_i\Delta_i .$$

*Proof.* (a) At given prices, the costs and constraints of prosumer $i$ contain no quantity of another prosumer. Theorem H5.4 gives the sign. (b) The welfare gain is shared between the ISO and the prosumers in both markets. Subtract the two identities. The discount cancels. $\blacksquare$

**What it says.** With the same mix of prosumers and the same prices, the average reward $\frac1N\sum_i\Delta_i$ has the same size in a market of any size. The ISO loses this reward minus any rise in welfare. It loses nothing only if welfare rises by at least the reward.

### 7.4 What a large market changes

| Source of influence | Coalition of $k$ prosumers when $N$ grows | Coalition with a fixed share | Result |
|---|---|---|---|
| frozen baseline, prices from forecasts | none | none | H5.6 |
| prices that react to usage | bound falls like $k/N$ | bound does not fall | H5.8 |
| own baseline, updated from readings | reward does not depend on $N$, positive when (2) fails | the same | H5.9 |
| baseline from a group of $k_g$ similar prosumers | falls only if the group grows: the weight is $(k-1)/(k_g-1)$ | weight does not fall | H5.5 |

**In one sentence:** a large market limits what a small coalition can do to prices, but it does not change the reward of a prosumer for moving its own baseline.

## 8. Status of the statements

An independent agent refereed Sections 1 to 6 once. Its corrections are included. A second agent refereed Section 7. Its corrections are included.

| Statement | Status |
|---|---|
| H5.1 | proved, elementary |
| H5.2 | proved, standard welfare bound with inexact prices |
| H5.3 | proved, known mimicking principle |
| H5.4 | proved under (P1) and (P2), elementary first-order condition |
| H5.5 | proved, corollary of H5.4 |
| H5.6 | proved, separability and McDiarmid's inequality |
| H5.7 | proved, accounting. The counterexample shows that a population condition is necessary |
| H5.8 | proved for fixed outsiders and an assumed price sensitivity, known principle (large markets) |
| H5.9 | proved at given prices, follows from H5.4 |

**None of these is new mathematics.** What may be new is their use together for storage behind one meter.
