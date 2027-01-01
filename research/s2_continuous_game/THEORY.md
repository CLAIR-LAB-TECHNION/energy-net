# S2: what can be guaranteed in the continuous price game

> Copied from the proof of concept and changed for the continuous game. Changed: the words of the public state, the estimate of the ISO, Section 5 (panels are estimated), Proposition 1. New: Lemma 3. All other results hold without change, because their proofs never used fixed levels.

The parts follow the "Formal Analysis" section of the CLAIR template: is there always a valid policy, is every policy safe, how far is it from the best one, and how much work does it take.

**What is new and what is not.** The arguments are short, and most of the ideas are known. Section 8 says for each result what we found in earlier work.

**Words.**
- The **base tariff** has fixed prices, 0.64 per kWh that a prosumer buys and 0.48 per kWh that it sells, and the same quadratic penalty as every other tariff. So a prosumer that chooses it cannot take part in herding. We compare everything with it.
- A policy is **safe in expectation** if no rational prosumer has a higher expected cost than on the base tariff, and at most 0.002% of all energy is expected to stay unserved.
- The **public state** is what everybody sees: the half hour of the day and the weather of the day. Prices are public too. The shortage is seen only by the ISO. Prosumers notice it only through prices.
- The **shortage** says how much more energy than usual is needed right now, because power plants fail or because customers outside our program use more. It can take any value, in percent of the highest usual demand (the peak). It is usually within 3% of zero, and rarely above 10%. *Example:* the peak is 100 kWh per half hour. A plant that delivers 12 kWh fails. The shortage is 12%, and the ISO has to find 12 kWh elsewhere: from its spare plan, from reserves, or from batteries. What is still missing is not served.
- A **slope** of a function is its change per extra unit. At a corner, where the left and the right slope differ, we call every number between them a slope. In the literature this is a subgradient.

An independent check of a first draft found several missing conditions. They are now stated. A second check, after the change to a base tariff with penalty, found more of them. They are stated too.

## 1. The game and its symbols

Time runs in steps of half an hour, $t=1,\dots,48$ per day. Money is in units without a real counterpart.

| Symbol | Meaning | Unit |
|---|---|---|
| $i=1,\dots,N$ | prosumers | |
| $g_i$ | trade of prosumer $i$ in one step: positive when it buys, negative when it sells | kWh |
| $w_i$ | wear cost of its battery | money |
| $p_0,\ \mu_0$ | prices of the base tariff: 0.64 for a kWh that a prosumer buys, 0.48 for one that it sells | money per kWh |
| $T_{\text{old}}(x)$ | price part of the base bill for a trade $x$: $p_0x$ if $x>0$, and $\mu_0x$ if $x\le0$ | money |
| $\lambda,\ \mu$ | posted prices of a step: what the ISO charges and what it pays. It always pays less, $\mu<\lambda$ | money per kWh |
| $T_{\text{new}}(x)$ | the same with the posted prices: $\lambda x$ if $x>0$, and $\mu x$ if $x\le0$ | money |
| $\hat n_i$ | baseline of the step, the usual trade | kWh |
| $c>0$ | curvature of the penalty, never zero | money per kWh² |
| $m$ | flat discount of a tariff (a fee if it is negative) | money per day |
| $G$ | expected cost of supply for the total trade, with the ISO's generation plan: fuel, reserves and unserved energy | money |
| $\pi$ | policy of the ISO: posted prices as a function of the public state and the shortage, the menu of $(c,m)$, and the generation plan | |
| $\theta$ | the population: what every prosumer owns and consumes | |

**The bill of one step** under the program is
$$T_{\text{old}}(\hat n)+T_{\text{new}}(g)-T_{\text{new}}(\hat n)+\tfrac c2(g-\hat n)^2 ,\tag{1}$$
minus $m$ once per day. On the **base tariff**, the bill of one step is
$$T_{\text{old}}(g)+\tfrac{c_0}2(g-\hat n)^2 ,\qquad c_0=0.2 .\tag{1b}$$
This is (1) with the base prices as posted prices, $c=c_0$ and $m=0$. Every prosumer chooses once a month between the new tariff and the base tariff. This is a choice of contract. Both contracts contain the penalty.

**Averages.** All costs, bills and profits below are expected values per day over the whole program. The policy $\pi$ is fixed for the whole program, and every prosumer knows it from the start. Two costs matter for prosumer $i$:
- $C_i(\pi)$: its cost (bills plus wear) with its best response to $\pi$,
- $C_i^{\text{old}}$: its cost with its best response to the base tariff.

**The ISO's profit** is $V(\pi)=\sum_i\text{bill}_i-G$. Bills of other customers do not depend on $\pi$, so they are left out.

## 2. Protection: no rational prosumer has a higher expected cost than on the base tariff

**In words.** Whatever prices the ISO posts, even random or untrained ones, a prosumer can keep the base tariff. So its best plan never costs more than its best plan on the base tariff.

**Example.** Prices are posted that would cost a prosumer 9 per day at best. On the base tariff it pays 7. It stays there and pays 7.

**Theorem 1.** Let the base tariff be available in every month, at no cost for choosing it. Then for every policy $\pi$, every baseline, and every prosumer $i$: $C_i(\pi)\le C_i^{\text{old}}$. If a prosumer's plan costs at most $\varepsilon$ more than its best plan, it pays at most $C_i^{\text{old}}+\varepsilon$.

**Proof.**
1. Consider the plan "choose the base tariff in every month, and use the battery and the car as is best there". The prosumer can always do this.
2. On the base tariff, the bill (1b) depends on fixed prices and on the baseline. The baseline is a fit of the prosumer's own readings. Neither depends on the posted prices or on $\pi$. So this plan costs exactly $C_i^{\text{old}}$.
3. The best plan costs at most as much as this plan. This is the first claim.
4. A plan that costs at most $\varepsilon$ more than the best one costs at most $C_i^{\text{old}}+\varepsilon$. $\blacksquare$

**The baseline comes along.** The proof uses a prosumer that is on the base tariff from the start. A prosumer that spends months on the new tariff changes its readings, and with them its baseline. If it then returns to the base tariff, its old baseline can make the base tariff more expensive for a while. In a test this was up to 0.10 per day. For a fixed policy this is no problem, because the prosumer knows it before it joins. **But if the ISO changes its tariff later, protection holds only again from a fresh start.** One way to repair this is to fit the baseline of the base tariff only to months on the base tariff.

**What it does not say.** It speaks about expected cost (bills plus wear). In a single unlucky month, a prosumer on the new tariff can pay more than it would have paid on the base tariff. It does not protect a prosumer that plans badly by more than $\varepsilon$. And it says nothing about unserved energy. This is the second half of safety:

### Reliability: more planned generation repairs it, if the power plants are large enough

**Why this is needed.** Our tariff makes the load flatter. The cheapest generation plan then keeps less spare capacity, and in the first experiments much more energy went unserved than before, in one market more than ten times as much. The prices were not the problem. The plan was.

**In words.** The ISO chooses its plan by weighing costs against unserved energy. If it gives unserved energy a higher weight, it plans more, and never less energy is served. So for any prices, the ISO can raise this weight until the limit is met, provided that the power plants are large enough to meet it at all.

**Setting.** Fix the prices, and with them the distribution of the load. A plan $D$ costs $f(D)$ (fuel and reserves) and leaves $u(D)$ kWh unserved on average. With the **caution** $\gamma$ (money per kWh), the ISO chooses a plan $D_\gamma$ that minimizes $f(D)+\gamma\,u(D)$.

**Lemma 2.** If $\gamma_2>\gamma_1$, then $u(D_{\gamma_2})\le u(D_{\gamma_1})$. When $\gamma$ grows, $u(D_\gamma)$ falls to $u_{\min}$, the smallest value that any plan reaches.

**Example.** Plan 1 costs 100 and leaves 2 kWh unserved. Plan 2 costs 130 and leaves 0.5. With $\gamma=10$, plan 1 is better ($120$ against $135$). With $\gamma=40$, plan 2 is better ($180$ against $150$).

**Proof.** Write $D_1,D_2$ for the two plans.
1. $D_1$ is best for $\gamma_1$: $f(D_1)+\gamma_1u(D_1)\le f(D_2)+\gamma_1u(D_2)$.
2. $D_2$ is best for $\gamma_2$: $f(D_2)+\gamma_2u(D_2)\le f(D_1)+\gamma_2u(D_1)$.
3. Add the two lines. The costs $f$ cancel, and $(\gamma_2-\gamma_1)\,u(D_2)\le(\gamma_2-\gamma_1)\,u(D_1)$. Divide by $\gamma_2-\gamma_1>0$. This is the first claim.
4. Let $\bar D$ be a plan with $u(\bar D)=u_{\min}$. Because $D_\gamma$ is best for $\gamma$: $f(D_\gamma)+\gamma\,u(D_\gamma)\le f(\bar D)+\gamma\,u_{\min}$.
5. Costs are not negative, so $\gamma\,\big(u(D_\gamma)-u_{\min}\big)\le f(\bar D)$. Divide by $\gamma$. The distance to $u_{\min}$ is at most $f(\bar D)/\gamma$, which goes to 0. $\blacksquare$

**So the limit can be met exactly if $u_{\min}$ is below it.** This depends on the size of the power plants, not on the weight. The code stops at a weight of 100,000 and reports what is left.

**What it does not say.** The ISO finds the caution on simulated days. On other days, or with other prosumers than expected, unserved energy can still be higher. We aim at 90% of the limit on the ISO's days, and measure it on other days.

## 3. A valid policy always exists

**In words.** The ISO can always leave everybody on the base tariff. So the best policy earns it at least the profit of the base tariff.

**Power plants** grow with the real demand: they are large enough that the limit of 0.002% holds when everybody is on the base tariff.

**Allowed policies.** From here on, a policy is allowed if it keeps the base tariff open and if at most 0.002% of all energy is expected to stay unserved. Let $V^\star$ be the highest profit of all allowed policies.

**Theorem 2.** $V^\star\ge V^{\text{old}}$, the profit when everybody is on the base tariff.

**Proof.**
1. The policy that offers nothing new leaves only the base tariff. (If a prosumer has several equally good plans, we assume that it uses the same one as in the comparison.)
2. The power plants are large enough for this case, so the limit holds and the policy is allowed. Its profit is $V^{\text{old}}$.
3. The best allowed policy earns at least as much. $\blacksquare$

## 4. How far is a policy from the best one? The certificate

**In words.** Nobody pays more than on the base tariff, and nobody can supply the same energy more cheaply than the best planner. So the ISO's profit has a ceiling: the costs of all prosumers on the base tariff minus the cheapest cost of supply. A policy falls below this ceiling for two reasons only: prosumers save money, or energy is supplied more expensively than necessary. Both can be computed without knowing the best policy.

**Example.** Two prosumers pay 7 and 5 per day on the base tariff, 12 in total. The cheapest supply, with ideal use of all batteries, costs 8 per day including wear. So no policy can earn the ISO more than $12-8=4$. Under the policy we test, prosumers pay 6.5 and 5, including 0.2 of wear in total, and supply costs 8.9. The profit is $11.5-0.2-8.9=2.4$. The distance from the ceiling is 1.6. It consists of 0.5 that prosumers save and $8.9+0.2-8=1.1$ of waste.

**Definition.** Let $S$ be the lowest value of "cost of supply plus wear of all batteries" over all ways to use the batteries and cars and all generation plans.

**Theorem 3.** Let prosumers be rational. Then for every allowed policy $\pi$,
$$0\ \le\ V^\star-V(\pi)\ \le\ \underbrace{\sum_i\big(C_i^{\text{old}}-C_i(\pi)\big)}_{\text{what prosumers save}}\ +\ \underbrace{\Big(G+\sum_iw_i-S\Big)}_{\text{waste in supply}} .\tag{2}$$

We call the right side the **certificate** of $\pi$.

**Proof.** Take any policy $\pi'$ that keeps the base tariff open, with bills, wear $w_i'$ and supply cost $G'$.
1. A prosumer's cost is its bill plus its wear. So $\text{bill}'_i=C_i(\pi')-w'_i$.
2. By Theorem 1, $C_i(\pi')\le C_i^{\text{old}}$. So $\text{bill}'_i\le C_i^{\text{old}}-w'_i$.
3. Add up all bills and subtract the cost of supply: $V(\pi')\le\sum_iC_i^{\text{old}}-\big(G'+\sum_iw'_i\big)$.
4. The bracket is at least $S$ by definition. So $V(\pi')\le U:=\sum_iC_i^{\text{old}}-S$. This ceiling $U$ is the same for all of them, so $V^\star\le U$.
5. For our policy $\pi$, step 1 gives $V(\pi)=\sum_i\big(C_i(\pi)-w_i\big)-G$. Subtract this from $U$. The result is the right side of (2). The left side holds because $V^\star$ is the highest profit of the allowed policies and $\pi$ is one of them. $\blacksquare$

**What it does not cover.** A policy that closes the base tariff can earn more than $U$, because it can charge captive customers any price.

**What it tells the ISO.** If prosumers save nothing and supply is as cheap as possible, the policy is the best one for the ISO. Less waste is good for everybody. Less savings is good only for the ISO: the first term is the part of the gain that prosumers keep.

**If the ISO also cares about prosumers.** Let its goal be $V+\alpha\cdot(\text{savings})$ with a weight $0\le\alpha\le1$. Then the distance from the best policy is at most $(1-\alpha)\cdot(\text{savings})+\text{waste}$. With $\alpha=1$ (total welfare) only the waste remains.
*Proof.* Savings are $C_i^{\text{old}}-C_i$. By step 3 with equality, $V+\sum_i\text{savings}=\sum_iC_i^{\text{old}}-(G+\sum_iw_i)\le U$. Savings are not negative, so $V+\alpha\sum_i\text{savings}\le U$ for every policy. Subtract the value of $\pi$ from $U$. $\blacksquare$

**How we compute it, and who can.** The certificate needs all batteries and cars, so it can be computed **in a simulator**, not from meters.
- $C_i^{\text{old}}$ and $C_i(\pi)$ come from dynamic programming.
- For $S$ we use a lower bound: one linear program with all batteries pooled and known weather. A smaller $S$ makes the certificate larger, so this is on the safe side. It then also contains the value of knowing the future, which no real policy can have.
- $G$ and $S$ are averages over random days, so the computed number is an estimate with a sampling error.

**What the ISO can see.** Of the two parts of the certificate, meters bound only the first.

**Lemma 1.** Let $\text{base}_i$ be the bill (1b) of the base tariff for the readings that the meter shows, with the baseline that is fitted to these same readings. The savings of prosumer $i$ are at most the average of $\text{base}_i-\text{bill}_i$.

**Proof.**
1. On the base tariff, the prosumer could use its battery and car in the same way. It would then have the same readings, the same wear, and also the same baseline, because the baseline is a fit of the readings.
2. This would cost it $\text{base}_i+w_i$, and its best plan on the base tariff costs at most this: $C_i^{\text{old}}\le\text{base}_i+w_i$.
3. Its cost now is $C_i(\pi)=\text{bill}_i+w_i$. Subtract. The wear cancels. $\blacksquare$

**The waste cannot be bounded from meters alone,** because it depends on batteries that the ISO does not know. We looked for a bound that assumes the largest battery on the market for everybody. It also needs the consumption of each hour, which a battery hides. We dropped it. The ISO uses an **estimate** instead: savings from Lemma 1, and waste for typical batteries. Theorem 5(c) says what an error of this estimate costs.

## 5. What a prosumer does: the adjusted price with buying and selling

**In words.** A kWh that is used today has two effects. It is on today's bill, and it changes the baseline, and with it the bills of other days. With two prices, the old result still holds: the best plan is also the best plan at changed prices without any baseline. The condition is that the gap between what the ISO charges and what it pays is at most the gap of the base tariff.

**Why the condition is needed.** A higher baseline costs $T_{\text{old}}(\hat n)-T_{\text{new}}(\hat n)$. As a function of $\hat n$, this has slope $\mu_0-\mu$ below zero and $p_0-\lambda$ above zero. The function is convex only if the slope does not fall at zero, so $p_0-\lambda\ge\mu_0-\mu$. This says $\lambda-\mu\le p_0-\mu_0$.

**Example.** The gap of the base tariff is $0.64-0.48=0.16$. With posted prices 1.00 and 0.90, the slopes are $0.48-0.90=-0.42$ and $0.64-1.00=-0.36$. The slope rises, so the function is convex. With 1.00 and 0.70, they are $-0.22$ and $-0.36$. The slope falls, and a prosumer can gain by jumping between two very different baselines.

**Setting.** The prosumer is on one tariff of the program for days $j=1,\dots,R$, and knows prices in advance. $g^j$ and $\hat n^j$ are vectors with one entry per step. Every baseline depends linearly on earlier readings, plus a part that the prosumer cannot influence:
$$\hat n^d=f^d+\sum_{j<d}B^d_j\,g^j .\tag{3}$$
The matrix $B^d_j$ has $48\times48$ entries: how much the baseline of one step rises when the reading of another step rises by 1 kWh. The prosumer cannot influence prices. A plan $b$ lists charging, discharging and car charging of every step separately. Charging and discharging in the same step is possible, but wastes energy. With this list, the set of possible plans is convex. $h(b)$ is the wear of a plan, convex, and infinite for impossible plans.

**Slopes.** For a plan with readings $g$ and baselines $\hat n$, let
- $\alpha^j$ be the slopes of $T_{\text{new}}$ at $g^j$, one per step: $\lambda$ where the prosumer buys, $\mu$ where it sells, and any value from $\mu$ to $\lambda$ where the trade is zero,
- $\beta^d$ be the slopes of $T_{\text{old}}-T_{\text{new}}$ at $\hat n^d$: $p_0-\lambda$ where $\hat n>0$, $\mu_0-\mu$ where $\hat n<0$, and any value between them at zero,
- $z^d=g^d-\hat n^d$ be the change.

The **adjusted price** of day $j$ is
$$\tilde p^{\,j}=\alpha^j+c\,z^j+\sum_{d>j}(B^d_j)^\top\big(\beta^d-c\,z^d\big).\tag{4}$$

**Theorem 4.** Let $0\le\lambda-\mu\le p_0-\mu_0$ in every step. A plan $b$ has the lowest total cost of all plans if and only if slopes $\alpha$ and $\beta$ exist for which $b$ also minimizes $\sum_j\tilde p^{\,j\top}g'^j+h(b')$ over all plans $b'$ with readings $g'$, with the adjusted prices held fixed.

**Proof.** Let $F(b)$ be the sum of all bills.
1. **Each bill is convex in the pair $(g,\hat n)$.** It is the sum of three convex functions. $T_{\text{new}}(g)$ is convex because its slope rises from $\mu$ to $\lambda\ge\mu$ at zero. $T_{\text{old}}(\hat n)-T_{\text{new}}(\hat n)$ is convex by the condition, as shown above. $\frac c2(g-\hat n)^2$ is the square of a linear function.
2. **$F$ is convex in the plan.** Readings are the plan plus a constant. By (3), baselines are linear in the plan plus a constant. A convex function of linear functions is convex.
3. **Slopes of one bill.** One more kWh in $g^j$ changes the bill of day $j$ at the rate $\alpha^j+c\,z^j$. One more kWh in $\hat n^d$ changes the bill of day $d$ at the rate $\beta^d-c\,z^d$.
4. **Slopes of all bills.** One more kWh on day $j$ changes the reading of day $j$ and, through $B^d_j$, the baselines of later days. Adding these effects gives (4). For convex functions that are finite everywhere, two rules hold also at the corners: the slopes of a sum are the sums of slopes, and the slopes of a function of $Ab$ are $A^\top$ times its slopes (Rockafellar, Convex Analysis, Theorems 23.8 and 23.9). So all slopes of $F$ are obtained in this way, with the same $\alpha$ and $\beta$ in all places where they appear.
5. **Best plan.** For a convex function plus a convex function, $b$ is a minimum exactly if some slope $s$ of $F$ at $b$ satisfies: $b$ minimizes $s^\top b'+h(b')$. The same theorem gives this, because $F$ is finite everywhere. By step 4, the slopes of $F$ are exactly the adjusted prices. $\blacksquare$

**With random weather and prices** the theorem holds for policies that use only what is known at the time, with every price replaced by its average given this knowledge. The two extra steps are in `h8_learning_prosumers/THEORY.md`. They need that the prosumer knows the rule, and that what it can observe does not depend on its own actions.

**In our simulation** all amounts are continuous, so the plans form a convex set, as the theorem needs. We use the theorem to find best responses: dynamic programming at the adjusted prices, repeated in smaller and smaller steps. The solver interpolates between points of a grid, so its answers have a small error. `check_solver.py` compares them with an exact bound.

### What this means for our baseline rule

**The rule.** The ISO knows the weather $x$ of every day (the share of clear-sky production) and the meter. It never sees what panels really produce. For each prosumer with panels, it fits the daily sums of the meter over a long fixed period by
$$\text{daily sum}\approx L-K\,G\,x ,$$
where $G$ is what 1 kW of panels produces on a clear day (kWh). The fit gives the usual consumption $L$ (kWh per day) and the estimated panel size $K$ (kW). For homes that are known to have no panels, $K=0$. The period contains all days, also today and later ones, so in (4) the sum runs over all days $d$ of the period. The proof of Theorem 4 stays the same. The baseline of step $t$ is then $L\,\sigma_t-K\,\text{sun}_t\,x$. Here $\sigma_t$ is the share of step $t$ in the first estimate of the hours (the shares add up to 1), and $\text{sun}_t$ is the clear-sky production of 1 kW in step $t$.

**A battery can change both numbers.** The fit uses only daily sums. A battery that charges on cloudy days and discharges on sunny days makes sunny sums smaller, so the prosumer looks as if it had larger panels. The other way round, it looks as if it had smaller ones.

*Example.* A prosumer uses 12 kWh per day and has 3 kW of panels, with $G=5.8$ kWh. On a cloudy day ($x=0.5$) its sum is $12-8.7=3.3$. On a clear day ($x=1$) it is $12-17.4=-5.4$. Its battery now stores 2 kWh on each cloudy day and gives them back on the next clear day. The sums become 5.3 and $-7.4$. Their difference is 12.7 instead of 8.7, and the ISO estimates $12.7/(0.5\cdot5.8)=4.4$ kW of panels. The estimate of the consumption rises too, from 12 to $5.3+4.4\cdot5.8\cdot0.5=18$ kWh per day.

**In the language of Theorem 4,** one more kWh on a day with weather $x$ moves later bills by a value $\varphi(x)$ that is linear in $x$, and the same for all steps of the day. The prosumer adds $\varphi(x)$ to all prices of this day.

**Corollary 1 (kept for our notes, not for the proposal).** Consider a prosumer without panels, and let the ISO **know** that it has none, so that it sets $K=0$. Let the battery have no losses and end each day where it started. Then the prosumer cannot move its baseline.

*Proof.*
1. With $K=0$, the fit is the average of the daily sums.
2. A battery without losses that ends each day where it started does not change any daily sum.
3. So the average, and with it the baseline, stays the same. $\blacksquare$

**The condition matters.** If the ISO does not know who has panels, it fits $K$ for everybody. A home with only a battery can then imitate panels as in the example. We compute both cases.

**If the battery carries energy between days,** the average still stays the same in the long run (without losses), but $K$ does not. So with $K=0$ known, only losses can move the baseline. This pays only if a higher baseline is worth more than the wasted energy.

## 6. When must the ISO recompute its policy?

Prosumers change: they buy a car, install panels, move in or out. The ISO checks once a month whether its policy is still good enough.

**The rule.** Let $\pi_k$ be the policy after the $k$-th training and $\theta_k$ the population at that time. Let $\text{cert}(\pi,\theta)$ be the certificate (2). Posted prices depend only on the public state and the shortage, not on the population. At each check with the current population $\theta$:
$$\text{recompute if}\quad\text{cert}(\pi_k,\theta)>\text{cert}(\pi_k,\theta_k)+\tau .\tag{5}$$

**Theorem 5.** Let $D$ be a number such that one change of one prosumer moves the certificate of every policy by at most $D$ (money per day, for the whole market).
- **(a) Quality.** After every check, the policy in force is at most $\text{cert}(\pi_k,\theta_k)+\tau$ away from the best profit for the current population.
- **(b) Few trainings.** Between two trainings, more than $\tau/D$ changes happen (one prosumer can count twice). With $K$ changes in total, the ISO recomputes at most $KD/\tau$ times.
- **(c) With an estimate.** Let the ISO use an estimate instead of the certificate in (5), and let the certificate never exceed the estimate by more than $e$. Then (a) holds with the estimate in place of the certificate, plus $e$.

**Example.** One change moves the certificate by at most 5 per day. With 1,000 prosumers and $\tau=50$ per day (0.05 per prosumer), more than 10 changes must happen before the next training. With 100 changes per year, the ISO recomputes at most 10 times a year.

**Proof.**
1. *(a), no training at this check.* Then (5) is false, so $\text{cert}(\pi_k,\theta)\le\text{cert}(\pi_k,\theta_k)+\tau$. By Theorem 3, the distance from the best profit is at most $\text{cert}(\pi_k,\theta)$.
2. *(a), training at this check.* The new policy $\pi_{k+1}$ was trained for $\theta_{k+1}=\theta$. Its distance is at most $\text{cert}(\pi_{k+1},\theta_{k+1})$, and the claim holds with $k+1$ in place of $k$.
3. *(b).* Suppose $q$ changes happened since the last training. Each of them moves $\text{cert}(\pi_k,\cdot)$ by at most $D$, so $\text{cert}(\pi_k,\theta)\le\text{cert}(\pi_k,\theta_k)+qD$.
4. If the ISO recomputes, (5) holds, so $qD>\tau$ and $q>\tau/D$.
5. Each training uses up more than $\tau/D$ changes, and no change is counted twice. So there are fewer than $K/(\tau/D)=KD/\tau$ trainings.
6. *(c).* After every check, the policy in force has an estimate of at most $\text{est}(\pi_k,\theta_k)+\tau$, by steps 1 and 2 with the estimate. Its certificate is at most $e$ higher, and its distance from the best profit is at most its certificate. $\blacksquare$

**What it does not say.**
- It does not promise that a training lowers the certificate. After a bad training, the bound in (a) is large. The ISO should therefore keep the old policy if the new one is not better, and continue from its present certificate.
- It says nothing about the time between two checks.
- The number $D$ exists if prices, penalties and the size of a prosumer are bounded, but the worst case is large: a kWh that is not served costs 25.6 . We measure how much one change moves the certificate in practice.

### Why an old tariff often stays good

**New, written on 30 December 2026. Nobody else has checked this proof yet.** In experiment 2, never computing a new tariff was as good as a new one every month. This section explains when that has to happen.

**In words.** A change of the population moves the ISO's profit. This alone is no reason for a new tariff. A new tariff helps only if the change moves the profit of the new tariff *more* than the profit of the old one.

**Example.** The old tariff earns 0.76 per prosumer and day. Then many prosumers buy cars. The old tariff now earns 1.02, which is 0.26 more. A tariff designed for the cars would have gained 0.28 from the same change. So the old tariff loses at most $0.28-0.26=0.02$, although profits moved by 0.26.

**Definition.** Let $\theta_0$ be the old population and $\theta_1$ the new one. For a policy $\pi$ let
$$\text{shift}(\pi)=V(\pi,\theta_1)-V(\pi,\theta_0)$$
be how much the change of the population moves its profit (money per day).

**Theorem 7.** Let $\pi_0$ earn at most $\varepsilon$ less than every allowed policy for $\theta_0$. Let $\pi_1$ be any policy that is allowed for both populations. Then
$$V(\pi_1,\theta_1)-V(\pi_0,\theta_1)\ \le\ \text{shift}(\pi_1)-\text{shift}(\pi_0)+\varepsilon .$$

**Proof.**
1. By the definition, $V(\pi_1,\theta_1)=V(\pi_1,\theta_0)+\text{shift}(\pi_1)$ and $V(\pi_0,\theta_1)=V(\pi_0,\theta_0)+\text{shift}(\pi_0)$.
2. Subtract the second equation from the first. The left side is what the old policy loses. The right side is $\big[V(\pi_1,\theta_0)-V(\pi_0,\theta_0)\big]+\text{shift}(\pi_1)-\text{shift}(\pi_0)$.
3. The bracket compares both policies on the *old* population. There, $\pi_0$ is at most $\varepsilon$ worse than any allowed policy, so the bracket is at most $\varepsilon$. $\blacksquare$

**What follows for our three kinds of change**
- **Moving.** A prosumer is replaced by a similar one. The averages of a large population stay almost the same, so the shift of every policy is close to zero.
- **Cars and panels.** They change what the ISO earns, but experiment 2 suggests that they change it by almost the same amount for the old and the new tariff.
- **Larger batteries.** The same prices now move more energy. How much this helps or harms depends on the prices, so the shifts differ, and a new tariff can pay.

**Small changes cost very little.** Describe a policy by a list of numbers $x$, and let $x_0$ be the old one. Assume:
- The profit is smooth in $x$. For $\theta_0$ it is highest at $x_0$, and $x_0$ does not lie at the edge of the allowed set.
- For $\theta_1$ the profit bends down in every direction at a rate of at least $\kappa>0$: for every $x$ it is at most (value at $x_0$) + (slope at $x_0$)$\cdot(x-x_0)-\frac\kappa2\lVert x-x_0\rVert^2$.
- The change of the population changes the slope of the profit at $x_0$ by at most $s\,h$, where $s$ is the share of prosumers that changed, and $h$ is the change of the slope if all of them changed.

**Corollary 2.** Then the old policy loses at most $s^2h^2/(2\kappa)$. With half as many changes, the bound is a quarter as large.

**Example.** If a change of all prosumers could cost 0.40, a change of 10% of them costs at most $0.1^2\cdot0.40=0.004$.

**Proof.**
1. For $\theta_0$, the profit is highest at $x_0$ inside the allowed set, so its slope there is zero.
2. So for $\theta_1$, the length of the slope at $x_0$ is at most $sh$.
3. Let $d=\lVert x-x_0\rVert$. By the second assumption, any other policy earns at most $s\,h\,d-\frac\kappa2d^2$ more than $x_0$ on $\theta_1$.
4. This expression is largest at $d=sh/\kappa$. Its value there is $s^2h^2/(2\kappa)$. $\blacksquare$

**What it does not say.**
- Theorem 7 needs the new policy to compute the bound. So it explains why the old one is still good, but it is not a test that the ISO can run in advance.
- We have not proved the assumptions of Corollary 2 for our game. Prosumers that leave or join make the profit jump, and our design is not exactly the best tariff.
- Batteries in experiment 2 do not follow the square law: 1.5 times as large costs 0.30, 0.5 times as large costs nothing, and 2 times as large costs 0.57 and not four times 0.30. These are large changes, where the corollary promises nothing.
- The argument is a standard one from sensitivity analysis. Only the application is ours.

**A small check** (one market, expected values, ISO profit per prosumer and day). 30% of 30 prosumers buy a car: the old tariff earns 0.884 before and 1.307 after, the new one 0.851 and 1.379. The old tariff loses 0.072, and the bound is 0.105. Batteries of 60 prosumers twice as large: 1.108 and 1.074 for the old tariff, 0.821 and 1.080 for the new one. It loses 0.006, and the bound is 0.294.

**What it means for protection.** Theorem 1 holds as long as the ISO keeps its policy. As long as an old policy is good enough, there is no switch, and the problem of old baselines does not appear.

### Set aside: a rule for the best moment to train

**We do not use this result.** It is correct, but it does not choose $\tau$. It needs the true loss of profit at every moment, which the ISO cannot see. It also needs losses that add up over prosumers, which our game does not guarantee. With monthly checks the loss can jump far above $M$ between two checks, and then the factor 2 is lost. We keep it here because the plan promised to try it.

**In words.** Training costs something: computing time, and customers who must get used to new prices. If the ISO trains too often, it pays this cost too often. If it waits too long, it loses profit. A simple rule is never worse than twice the best schedule in hindsight: train when the profit lost since the last training equals the cost of one training.

**Setting.** Each change $a$ happens at a time $t_a$. From then on it causes a loss of $\ell_a\ge0$ per day, until the next training. Losses of different changes **add up**. One training costs $M$ and takes no time. The loss is known at every moment.

**Theorem 6.** Consider the rule "train as soon as the loss collected since the last training reaches $M$". Over any period that ends with a training of this rule, its total cost (losses plus trainings) is at most twice the total cost of any other schedule.

**Example.** A training costs 300 . A new car causes a loss of 10 per day. The rule trains after 30 days and has then paid $300+300=600$. The best schedule trains at once and pays 300.

**Proof.** Let the rule train at times $s_1<s_2<\dots<s_q$, and let $s_0$ be the start.
1. **Cost of the rule.** Between $s_{k-1}$ and $s_k$ it collects a loss of exactly $M$, and then pays $M$ for the training. So its total cost is $2qM$.
2. **Any other schedule pays at least $M$ in each interval $(s_{k-1},s_k]$.** Either it trains in this interval. Then it pays $M$.
3. Or it does not train in this interval. Look at the changes that happen after $s_{k-1}$. The other schedule has not repaired them before $s_k$, so it collects all their losses.
4. The rule trained at $s_{k-1}$. So its own loss in the interval comes only from changes after $s_{k-1}$, and it equals $M$. The other schedule collects at least the same loss, because losses add up. So it pays at least $M$.
5. The intervals do not overlap. So the other schedule pays at least $qM$ in total. The rule pays $2qM$. $\blacksquare$

**Where the assumption matters.** Step 4 needs that a policy trained later never loses more than one trained earlier, and that losses add up. We have not checked how well this holds for real profits, because we do not use the rule.

## 7. Learning against best responses when the game changes

**The earlier result.** Gerstgrasser and Parkes (2023, Theorem 1) study a leader that learns against followers that always give their best response. A **query oracle** is a way to compute this best response only by asking the leader questions of the form "what would you do in this situation?". They show: if the followers use a query oracle, then the leader's learning problem is a POMDP, a decision problem in which one agent sees only a part of the state. One episode first contains all questions, without any reward, and then one play of the game. The leader must answer the questions exactly as it would act in the game.

**What changes with continuous states.** The weather and the shortage can take infinitely many values. A prosumer cannot ask the ISO infinitely many questions. Our ISO therefore posts price functions of a simple form: for each half hour, the price is given at 5 weather points and 6 shortage points, and is interpolated between them.

**Proposition 1.** Assume:
- For each half hour, prices are interpolated between a fixed, known set of points.
- There are finitely many places in the market, and each place can be empty. In each month, a place changes what it owns with known probabilities that depend only on what it owns now.
- Prosumers respond as if the present public signal about the population stayed the same.
- The ISO's prices and menu depend only on the public state, the shortage, and a public signal about the population with finitely many values. They do not depend on earlier readings in any other way.
- Prosumers know how likely shortages are, but do not see the present one. They give exact best responses to the prices that they have seen and expect.

Then the theorem applies to the changing game: the ISO's problem is a POMDP, with what all places own, their contracts and their past readings as a part of its hidden state.

**Proof.**
1. Add to the state of the game what all places own, their contracts, and the sums of past readings from which the baselines are fitted. By the second assumption, the next state depends only on the present state and the decisions. So the larger game is again a Markov game.
2. By the first assumption, the whole price function follows from its values at $48\cdot5\cdot6=1{,}440$ points. So a prosumer knows the prices in all situations after 1,440 questions, plus the menu, for each value of the public signal.
3. With these answers it can compute its best response without further questions. All questions can be asked before the first month, and the answers are kept in the state. This is a query oracle.
4. During the questions there is no reward, and by the third assumption the ISO answers as it acts later. So the conditions of their Theorem 1 hold. $\blacksquare$

**If prices are not of this simple form,** for example the output of a neural network, a prosumer can still ask at the points and interpolate. The next lemma says what this costs it.

**Lemma 3.** Let a prosumer plan with prices that are wrong by at most $\delta$ in every situation. Let its trade differ from its baseline by at most $E$ kWh per day in total, for every plan it considers. Then its plan costs at most $2\delta E$ per day more than its best plan.

**Example.** Prices are wrong by at most 0.01. The trade of a prosumer differs from its baseline by at most 15 kWh per day, added up over all half hours. It loses at most $2\cdot0.01\cdot15=0.30$ per day.

**Proof.** Let $C(b)$ be the true cost of a plan $b$ and $\tilde C(b)$ its cost at the wrong prices. Let $b^\star$ be the best plan, and $\tilde b$ the plan that is best at the wrong prices.
1. The posted prices enter the bill only through $T_{\text{new}}(g)-T_{\text{new}}(\hat n)$.
2. If both prices are wrong by at most $\delta$, then each kWh between $\hat n$ and $g$ is billed wrongly by at most $\delta$. So in one step this term is wrong by at most $\delta\,|g-\hat n|$. This also holds if the trade changes from buying to selling, because each kWh then has either the buying or the selling price.
3. Add up over the day: $|C(b)-\tilde C(b)|\le\delta E$ for every plan $b$.
4. So $C(\tilde b)\le\tilde C(\tilde b)+\delta E\le\tilde C(b^\star)+\delta E\le C(b^\star)+2\delta E$. The middle step holds because $\tilde b$ is best at the wrong prices. $\blacksquare$

**Together with Theorem 1:** such a prosumer pays at most $2\delta E$ per day more than on the base tariff.

**What follows.** One policy can be trained for many populations. In a simulator, the certificate tells how much is lost when the real population has moved away from what the policy was trained for. **What does not follow:** that a learning algorithm finds the best policy.

## 8. Relation to earlier work

| Result | Earlier work | What we add |
|---|---|---|
| Theorems 1 and 2 | Individual rationality through an outside option, standard in economics | Nothing new. We use it to make every policy safe, also while it learns |
| Theorem 3 | The ceiling is known: [Labbé, Marcotte and Savard (1998)](https://arxiv.org/html/cs.GT/0409054) use the same bound for road tolls (we read it in Roch, Savard and Marcotte). [Hesamzadeh et al. (2026)](https://arxiv.org/pdf/2611.27571) use a two-part tariff for heating networks with a fee tied to an outside alternative, and keep every building at least at this alternative | The split into savings and waste as a measure of the distance from the best policy, and the version from the meter alone (Lemma 1) |
| Theorem 4 | One number per day: [Ellman and Xiao](https://arxiv.org/abs/1909.12349) | Many steps per day, a battery, and the condition on buying and selling prices, which we did not find elsewhere |
| Theorem 5 | Follows directly from the rule | The bound on the distance as the trigger, and the cost of using an estimate (c). We found no such rule for pricing games |
| Theorem 6 (set aside) | The rule for [acknowledging packets](https://arxiv.org/abs/2604.13428) of Dooly, Goldman and Scott, a form of "rent or buy" | Only the application |
| Proposition 1 | [Gerstgrasser and Parkes (2023)](https://arxiv.org/abs/2210.11942) | Changing populations. A routine extension |
| Lemma 2 | Standard argument for weighted objectives | Only the application |
| Lemma 3 | Standard argument for approximate models | Only the application |

**So the contribution is the combination:** a tariff under which no rational prosumer loses whatever the ISO learns, a bound on the distance from the best policy that needs no knowledge of this policy, and a rule for recomputing when prosumers change. No single theorem here is deep, and the bound needs a simulator in which all batteries are known.
