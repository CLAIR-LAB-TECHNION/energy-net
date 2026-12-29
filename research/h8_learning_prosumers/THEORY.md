# H8: what a prosumer that looks ahead does to its baseline

**Question.** The ISO pays for the distance between a prosumer's usage and its baseline. It learns the baseline from the prosumer's own readings. What will a prosumer do that plans ahead, or that learns from its bills? And what can the ISO still find out?

Theorems 1 to 3 are the ones of the proposal (`Research proposal/`). Each has a claim in words, an example, the exact statement, and numbered steps.

## 1. Symbols

Days are numbered $d=1,\dots,R$. Every vector has 24 entries, one per hour. $\mathbf 1$ is the vector of 24 ones, so $\mathbf 1^\top x$ is the sum of the entries of $x$.

| Symbol | Meaning | Unit |
|---|---|---|
| $n^d$ | net load of the prosumer on day $d$: consumption minus solar production | kWh per hour |
| $b^d$ | battery schedule, positive when charging | kWh per hour |
| $q^d=n^d+b^d$ | usage, the reading of the meter | kWh per hour |
| $\hat n^d$ | baseline: the ISO's estimate of $n^d$ | kWh per hour |
| $e^d=\hat n^d-n^d$ | baseline error | kWh per hour |
| $p^0$ | old flat price, one number | cu per kWh |
| $v^d$ | new price minus old price in each hour | cu per kWh |
| $c\ge0$, $m\ge0$ | curvature, flat discount | cu per kWh², cu per day |
| $h(b)\ge0$ | cost of battery wear over the program, infinite if the battery cannot do $b$, and $h(0)=0$. The wear of day $d$ has the same weight $\gamma^{\,d-1}$ as the bill of day $d$ | cu |
| $\gamma\in[0,1]$ | patience: what a cost of tomorrow counts today | none |

**The bill.** A *program day* is billed by
$$\text{bill}^d(q)=p^0\,\mathbf 1^\top q+v^{d\top}(q-\hat n^d)+\tfrac c2\lVert q-\hat n^d\rVert^2-m .\tag{1}$$
Any other day is billed at the old tariff, $p^0\,\mathbf 1^\top q$.

**The prosumer** chooses its battery schedule to make its total cost small:
$$C(b)=\sum_{d=1}^R\gamma^{\,d-1}\,\text{bill}^d(n^d+b^d)+h(b).\tag{2}$$
A planner has $\gamma=1$. A learner with a discount factor has $\gamma<1$.

## 2. Theorem 1: the adjusted price

### In words

Today's reading does two things. It is billed today, and it moves the baselines of later days, which changes later bills. A prosumer that looks ahead adds the two up. So its best plan is also a best plan for a prosumer that knows nothing about baselines and simply sees another price in each hour:

> adjusted price = today's price − what one more kWh in today's reading earns on later days.

### Example

The old price is 4 cu. In the evening, the new price is 2 cu higher. We leave out the quadratic charge.
- **One announced day sets the baseline of the next 29 days.** That day itself has the old price, 4 cu. One more kWh in its evening reading raises 29 later evening baselines by 1 kWh. Each of them pays 2 cu. The adjusted price is $4-29\cdot2=-54$ cu. The prosumer is paid to use energy in the evening.
- **The average of all days, with trust 0.37.** The evening price is 6 cu. One more kWh today raises later baselines by 0.37 kWh in total, counted over all later days. This earns $0.37\cdot2=0.74$ cu. The adjusted price is $6-0.74=5.26$ cu. The evening is still 1.26 cu more expensive than the old price. This is 63% of the 2 cu.

### Which rules are covered

**Definition.** A baseline rule is **linear** if
$$\hat n^d=f^d+\sum_{j<d}B_j^d\,q^j .\tag{3}$$
- $f^d$ (24 numbers) is the part that does not depend on the readings of this prosumer during the program.
- $B_j^d$ is a table of $24\times24$ numbers. The entry in row $t$ and column $s$ says how much the baseline of hour $t$ on day $d$ rises when the reading of hour $s$ on day $j$ rises by 1 kWh.
- Both may depend on dates, weather, prices and other prosumers. They may not depend on this prosumer's own usage. The same holds for the choice of the days that are billed at the old tariff.

Announced days, averages of all days, daily totals, the combined rule and the regression on prices are all linear.

### Statement

For a schedule $b$ with usage $q$, define two vectors.
- **Value of the baseline.** $y^d=v^d+c\,(q^d-\hat n^d)$ on a program day, and $y^d=0$ on any other day. It is what one more kWh in the baseline of day $d$ earns in each hour (cu per kWh).
- **Adjusted price.** $\tilde p^{\,j}=p^0\,\mathbf 1+y^j-\sum_{d>j}\gamma^{\,d-j}\,(B_j^d)^\top y^d$ (cu per kWh).

**Theorem 1.** Suppose that the baseline rule is linear, that the prosumer knows prices and net loads in advance, and that it does not expect to change prices. Let $h$ be convex. Then a schedule $b$ has the lowest total cost if and only if it also minimizes
$$\sum_{j=1}^R\gamma^{\,j-1}\,\tilde p^{\,j\top}b'^j+h(b')\tag{4}$$
over all schedules $b'$, where the adjusted prices are computed for $b$ and then held fixed.

### Proof

The idea: the adjusted price is the slope of the total cost in today's reading. For a convex cost, a schedule is best exactly when no small step helps, and small steps see only the slope.

Write $F(b)=\sum_d\gamma^{\,d-1}\text{bill}^d(n^d+b^d)$ for all bills together, so $C=F+h$.

1. **The bills are convex in the schedule.** The usage $q^d=n^d+b^d$ is the schedule plus a constant. By (3), the baseline $\hat n^d$ is a constant plus a linear function of the schedule. So the distance $z^d=q^d-\hat n^d$ is also a constant plus a linear function of the schedule. The bill (1) consists of linear terms and of $\frac c2\lVert z^d\rVert^2$, a sum of squares with $c\ge0$. A sum of squares of such functions is convex, so $F$ is convex.
2. **What one more kWh on day $j$ changes on day $j$.** Let the usage of one hour of day $j$ rise by a small amount. The baseline of day $j$ uses earlier days only, so it stays. By (1), the bill changes at the rate $p^0$ plus the entry of $v^j+c\,z^j$ for this hour. This is the entry of $p^0\mathbf 1+y^j$. On a day at the old tariff it is $p^0$, which agrees because $y^j=0$.
3. **What it changes on a later day $d$.** The usage of day $d$ stays. Its baseline rises by the matching column of $B_j^d$, so the distance $z^d$ falls by this column. By (1), the bill of day $d$ falls at the rate (column of $B_j^d$)$^\top y^d$. For all 24 hours of day $j$ together, these rates are the entries of $(B_j^d)^\top y^d$.
4. **Add up.** Day $j$ has the weight $\gamma^{\,j-1}$ in $F$, and day $d$ has $\gamma^{\,d-1}=\gamma^{\,j-1}\gamma^{\,d-j}$. Steps 2 and 3 together give the slope of $F$ in the schedule of day $j$: it is $\gamma^{\,j-1}\,\tilde p^{\,j}$. So (4) is the slope of $F$ at $b$, applied to $b'$, plus the wear.
5. **If $b$ minimizes (4), it is best.** Take any other schedule $b'$.
   - A convex function lies above its tangent: $F(b')\ge F(b)+\sum_j\gamma^{\,j-1}\tilde p^{\,j\top}(b'^j-b^j)$.
   - Because $b$ minimizes (4), $\sum_j\gamma^{\,j-1}\tilde p^{\,j\top}(b'^j-b^j)+h(b')-h(b)\ge0$.
   - Adding the two lines gives $F(b')+h(b')\ge F(b)+h(b)$. So $b'$ is not cheaper.
6. **If $b$ is best, it minimizes (4).** Take any other schedule $b'$ with finite wear, and go only a small part $\varepsilon$ of the way: $b_\varepsilon=b+\varepsilon(b'-b)$.
   - Because $h$ is convex, $h(b_\varepsilon)-h(b)\le\varepsilon\,(h(b')-h(b))$.
   - Because $b$ is best, $F(b_\varepsilon)-F(b)+h(b_\varepsilon)-h(b)\ge0$.
   - Together, $\frac1\varepsilon\big(F(b_\varepsilon)-F(b)\big)+h(b')-h(b)\ge0$.
   - When $\varepsilon$ goes to 0, the first term becomes the slope of $F$ in the direction $b'-b$. By step 4 this is $\sum_j\gamma^{\,j-1}\tilde p^{\,j\top}(b'^j-b^j)$.
   - So (4) is not smaller at $b'$ than at $b$. $\blacksquare$

**Where each assumption is used.** Linear rule: steps 1 and 3. Knowing prices and not changing them: steps 2 and 3, where $v^d$ is a fixed number. Convex wear: step 6 only. In the model, a battery may charge and discharge in the same hour. This makes the set of possible schedules convex, and it only wastes energy.

### With random weather and prices

A learner does not know tomorrow's weather. Its policy decides in every hour with what it has seen so far. Suppose that weather, prices and net loads are random and that the prosumer cannot influence them. Suppose also that the entries of $B_j^d$ are bounded, that $f^d$, $v^d$ and $n^d$ have finite variance, and that we compare only policies with finite variance (every battery with limited power has it).

**Theorem 1 then holds for policies,** with the total cost replaced by its average, and with the adjusted price of hour $t$ of day $j$ replaced by its average, given what the prosumer knows in that hour.

*What changes in the proof.*
1. **Mixing policies is allowed.** What the prosumer can observe beyond its own actions does not depend on these actions. So if two policies use only what is known at the time, a mixture $b+\varepsilon(b'-b)$ does so too. Steps 1, 5 and 6 then work for averages, because an average of convex functions is convex.
2. **The slope.** By steps 2 to 4, the average cost changes at the rate $\mathbb E\big[\sum_j\gamma^{\,j-1}\,\tilde p^{\,j\top}(b'^j-b^j)\big]$. In each hour, $b'-b$ is known when the decision is made. So the price in front of it can be replaced by its average given what is known in that hour, and the total does not change. (This is the law of iterated expectations.) $\blacksquare$

### What it says about each rule

In the following, a battery returns $\eta<1$ kWh for each kWh that it stores, and wear costs $\omega$ cu for each kWh charged or discharged.

Let $w_j^d\ge0$ be the weight of the reading of day $j$ in the baseline of day $d$. Then
$$\kappa_j=\sum_{d>j}\gamma^{\,d-j}\,w_j^d$$
is the number of **full days** for which the reading of day $j$ counts. The sum covers program days. A day far in the future counts less for an impatient prosumer.

**Corollary 1a (announced days).** Let the days $j$ of a set $J$ be billed at the old tariff and announced in advance. Only they set later baselines, hour by hour: $B_j^d=w_j^d\,I$ for $j$ in $J$, where $I$ is the identity matrix, and $B_j^d=0$ for all other $j$. Let the battery end every day with the energy it had at its start. Take the best schedule among those that rest on all days of $J$, and compute $y^d$ for it. Let $\bar y_j$ be the average of $y^d$ over the program days after $j$, with the weights $\gamma^{\,d-j}w_j^d$. (If $\kappa_j=0$, the reading has no influence and the left side of (5) is 0.)
- **Resting is best.** This schedule is the best of all schedules if, for every day $j$ in $J$,
$$\kappa_j\,\big(\max_t\bar y_{j,t}-\eta\min_t\bar y_{j,t}\big)\le p^0(1-\eta)+\omega(1+\eta).\tag{5}$$
- **Moving pays.** If (5) fails for some day $j$ in $J$, and the battery starts this day neither empty nor full and can charge and discharge in every hour, then no schedule that rests on all days of $J$ is best.

*Example.* With the numbers above, $\kappa_j=29$ and $\bar y_j$ is 2 cu in the evening and 0 at noon. The left side is $29\cdot2=58$ cu. With $\eta=0.9$ and no wear, the right side is $4\cdot0.1=0.4$ cu. Moving pays.

*Proof.*
1. **One day at a time.** The battery ends each day where it started, and wear adds up over the days. So (4) is a sum of one part per day, and each day can be judged on its own.
2. **The adjusted price of an announced day.** There $y^j=0$, so $\tilde p^{\,j}=p^0\mathbf 1-\kappa_j\,\bar y_j$.
3. **One pair of hours.** Charge 1 kWh in hour $s$ of day $j$ and give back $\eta$ kWh in hour $t$. In (4) this costs $\tilde p^{\,j}_s-\eta\,\tilde p^{\,j}_t+\omega(1+\eta)$. Insert step 2: $p^0(1-\eta)+\omega(1+\eta)-\kappa_j(\bar y_{j,s}-\eta\,\bar y_{j,t})$.
4. **All schedules of a day are made of such pairs.** The battery gives back $\eta$ times what it charges. So every kWh charged can be matched with $\eta$ kWh given back, and the cost of the day is the sum over the pairs.
   The weight $\gamma^{\,j-1}$ of the day multiplies both the price and the wear, so it changes no comparison.
5. **First part.** The cheapest pair charges where $\bar y_j$ is largest and gives back where it is smallest. Under (5) even this pair costs at least 0. So no schedule of an announced day costs less than 0, which is what resting costs. On the other days, the schedule minimizes its part of (4): this is Theorem 1, used for schedules that rest on $J$. So it minimizes (4) as a whole, and by Theorem 1 it is the best of all schedules.
6. **Second part.** If (5) fails for day $j$, the cheapest pair costs less than 0. A battery that is neither empty nor full can do a small amount of it, in either order of the two hours. So the schedule does not minimize (4), and by Theorem 1 it is not best. Every other schedule that rests on $J$ costs at least as much, so it is not best either. $\blacksquare$

**Corollary 1b (average of all days).** Let every day be a program day with the same price difference $v$, let $c=0$, and let $B_j^d=w_j^d\,I$. Then the adjusted price of day $j$ is
$$\tilde p^{\,j}=p^0\,\mathbf 1+(1-\kappa_j)\,v .$$
So the difference between any two hours keeps its sign as long as $\kappa_j<1$, and it shrinks to the share $1-\kappa_j$.

*Proof.* With $c=0$ and equal prices, $y^d=v$ on every day. The later days subtract $\sum_{d>j}\gamma^{\,d-j}w_j^d\,v=\kappa_j\,v$. $\blacksquare$

*What $\kappa_j$ is.* Let the baseline of every day trust the earlier readings with the share $\rho$ in total: $\sum_{j<d}w_j^d\le\rho$. Add up all $\kappa_j$: this gives at most $\rho$ times the number of days. So the total influence is fixed by the trust, and the rule only decides who carries it. With one announced day per month, a single reading carries the influence of a month. If all days are used, the average reading carries at most $\rho$.

*The first readings carry more.* At the start few readings share the weight. Cut the program into blocks of equal length. Let every day be read and be a program day, let the baseline of a block use the averages of all earlier blocks, and let a block that is $a$ blocks older weigh $\lambda^a$ times as much. For a planner, a reading of the first block then counts
$$\rho\sum_{k\ge0}\frac{\lambda^k}{1+\lambda+\dots+\lambda^k}$$
full days in a long program. For $\lambda=0.65$ this is $1.91\,\rho$. It is below 1 only if $\rho<0.52$.

**Corollary 1c (daily totals).** Suppose that the readings of day $j$ enter later baselines only through the daily total $\mathbf 1^\top q^j$. Then they add the same amount to the adjusted price of all 24 hours of day $j$.

*What follows.* The differences between the hours of a day do not change. So a battery without losses that ends every day where it started gains nothing from the rule. Two effects remain. A battery that carries energy from one day to the next can move a daily total once, by at most its capacity. A battery with losses changes the total by the lost energy.

*Proof.* If only the total enters, one more kWh has the same effect on later baselines in every hour. So all columns of $B_j^d$ are the same vector, say $u_j^d$. Then every entry of $(B_j^d)^\top y^d$ is the same number, $u_j^{d\top}y^d$. $\blacksquare$

**Corollary 1d (the combined rule).** Let the baseline take the amount from daily totals, and the hours from the average of all days with weights $w_j^d$. That is, $B_j^d=w_j^d\,I+$ a matrix whose 24 columns are equal. For the same $y$, the daily totals then change no difference between the hours of a day. Under the assumptions of Corollary 1b, these differences are therefore multiplied by $1-\kappa_j$, as in Corollary 1b.

*Proof.* Add the two effects. By Corollary 1c, the matrix with equal columns moves the prices of all hours by the same amount, so it changes no difference. $\blacksquare$

**Corollary 1e (wasting energy).** Let $\gamma>0$. Suppose that a prosumer can also use some extra energy in every hour, although it is worth nothing to it. Take the best schedule $b$ without waste, and its adjusted prices. Then wasting nothing remains best if and only if none of these prices is negative.

*Proof.*
1. Let $x^j\ge0$ be the wasted energy (kWh per hour). It enters the reading like battery use, $q^j=n^j+b^j+x^j$, and has no other cost or benefit. So Theorem 1 holds for the pair $(b,x)$, and (4) gets the extra term $\sum_j\gamma^{\,j-1}\,\tilde p^{\,j\top}x^j$.
2. *No negative price.* The extra term is at least 0, and $x=0$ makes it 0. The schedule $b$ minimizes the rest of (4) by Theorem 1. So $(b,0)$ minimizes (4), and it is best.
3. *A negative price.* A little waste in this hour makes the extra term negative, because $\gamma^{\,j-1}>0$. So $(b,0)$ does not minimize (4), and by Theorem 1 it is not best. $\blacksquare$

Switching off solar panels is the same thing in the hours with sun: it raises the reading without any benefit. There, only the prices of these hours matter.

**What is new and what is not.**
- **The idea is known.** For one number per day it is published twice.
  - Weitzman (1980), the ratchet principle: a bonus $b$ acts like $b/(1+\lambda/r)$ when the target moves by the share $\lambda$ towards the last performance and $r$ is the discount rate. This is Corollary 1b with $\rho=1$.
  - Ellman and Xiao, Proposition 1: on a non-event day a customer solves a problem of one day, with an extra term for the expected effect of its load on later baselines. This is Theorem 1 for one number per day, equal weights and no patience parameter, also with random event days.
  - Rosendahl (2008) has the same effect for emission permits that are updated with past emissions.
- **The proof** is the usual optimality condition of convex optimization.
- **Not found** (about 25 searches, 26 December 2026): the statement for whole days of 24 hours, a battery, every linear rule and every patience, the threshold (5) with battery losses, and Corollaries 1c to 1e. So the theorem is a generalization, and not a new principle.

## 3. Theorem 2: what a meter cannot show

### In words

A battery and a change of habits can produce the same readings. Then every rule gives both prosumers the same baseline, and it must be wrong for at least one of them. The two errors together are at least as large as the change.

### Example

The first estimate says 4 kWh in the evening. The meter shows 2 kWh every evening.
- **Prosumer A** still needs 4 kWh, and its battery supplies 2 of them. The right baseline is 4.
- **Prosumer B** now needs only 2 kWh, and its battery rests. The right baseline is 2.
- A baseline of 4 is wrong by 2 for B. A baseline of 2 is wrong by 2 for A. A baseline of 3.26 is wrong by 0.74 for A and by 1.26 for B. The errors always add up to at least 2.

### Statement

**Theorem 2.** Let prosumer A have net loads $n^d$ and battery schedules $b^d$. Let prosumer B have net loads $n^d+b^d$ and a resting battery. Let these be possible net loads, and let both have the same readings before the program.

**(a) No rule is right for both.** Take any rule that computes a prosumer's baseline from its readings and from information that is the same for A and B, such as dates, weather and prices. The rule may be learned, and it may use any number of days. On every day, the errors satisfy
$$\lVert e_A^d\rVert+\lVert e_B^d\rVert\ \ge\ \lVert b^d\rVert .$$

**(b) Among weighted sums of a day's readings, only the daily total escapes.** Consider a battery without losses that ends each day where it started, starts it neither empty nor full, and can charge and discharge in every hour. A weighted sum of the 24 readings of a day is the same for every such battery schedule if and only if all 24 weights are equal.

**(c) The combined rule reaches the limit.** The *combined rule* with trust $0\le\rho\le1$ first corrects the amount: it scales the first estimate until its daily totals fit the readings, and changes nothing if they already fit. Call the result $\bar n^d$. It then adds a weighted average of what earlier readings show beyond it: $\hat n^d=\bar n^d+\sum_{j<d}w_j^d(q^j-\bar n^j)$, with $w_j^d\ge0$. Let the battery of A have no losses and do the same on every day, $b^d=b$ with $\mathbf 1^\top b=0$. Let the first estimate be right for A on every day. Then the errors are
$$e_A^d=\theta^d\,b,\qquad e_B^d=-(1-\theta^d)\,b,$$
where $\theta^d=\sum_{j<d}w_j^d$ is the total weight on day $d$. It is 0 until the first readings are used, and $\rho$ afterwards. So the two errors add up to exactly $\lVert b\rVert$, and by (a) no rule has a smaller sum.

### Proof

**(a)**
1. *Same readings.* The meter of A shows $n^d+b^d$. The meter of B shows its net load, because its battery rests. This is also $n^d+b^d$.
2. *Same baseline.* The rule sees the same input for both, so it gives both the same baseline $\hat n^d$. If the rule draws random numbers, we compare the two for the same draw.
3. *The errors differ by $b^d$.* The error of A is $\hat n^d-n^d$. The error of B is $\hat n^d-n^d-b^d$. Their difference is $e_A^d-e_B^d=b^d$.
4. *Triangle inequality.* The length of a difference is at most the sum of the lengths: $\lVert b^d\rVert=\lVert e_A^d-e_B^d\rVert\le\lVert e_A^d\rVert+\lVert e_B^d\rVert$. $\blacksquare$

**(b)**
1. *Equal weights.* If every weight is $\alpha$, the sum is $\alpha$ times the daily total. The battery gives back what it takes, so the total does not change.
2. *Unequal weights.* Let hours $s$ and $t$ have different weights $a_s$ and $a_t$. Move a small amount $\varepsilon$ of energy from hour $s$ to hour $t$. This is possible because the battery is neither empty nor full and can act in both hours. The sum changes by $\varepsilon(a_t-a_s)$, which is not 0. $\blacksquare$

**(c)**
1. *The amount.* The daily totals of A are those of its net load, because $\mathbf 1^\top b=0$. The first estimate is right for A, so it already fits them, and the daily totals change nothing.
2. *The hours.* What each reading shows beyond the first estimate is $n^d+b-n^d=b$. The rule adds an average of these surprises, with total weight $\theta^d$. All of them are equal to $b$, so it adds $\theta^d b$.
3. *The baseline* is therefore $\hat n^d=n^d+\theta^d b$. Subtract the net load of each prosumer: $e_A^d=\theta^d b$ and $e_B^d=n^d+\theta^d b-n^d-b=-(1-\theta^d)b$.
4. *The sum* of the lengths is $\theta^d\lVert b\rVert+(1-\theta^d)\lVert b\rVert=\lVert b\rVert$, because $0\le\theta^d\le1$. $\blacksquare$

### What it says

- **Amount and hours are different problems.** A battery without losses that ends each day where it started cannot hide how much a prosumer uses. It can hide in which hours. More days of data do not change this.
- **The trust $\rho$ is a choice between two errors.** A low trust is right for A, a high trust is right for B. The best choice depends on which of the two is more likely for this prosumer. **The meter cannot show this either,** not even with many prosumers: a population with many A's and one with many B's can have the same readings. The ISO needs something beyond the meter. For example, a prosumer without a battery cannot be A, a new prosumer has a poor first estimate, and a simulator knows who is A and who is B.
- **What it does not say.** It compares two prosumers that behave as described. It does not say how often such pairs appear, or that they lose money.

### What is known

- The step from "same data" to "the errors add up" is standard. In information-based complexity it is called the radius of information.
- Zhang, Cheng and Conitzer (NeurIPS 2019), Theorem 1(ii): if a bad type can imitate a good type, no policy separates them, with any number of samples. Their policies accept or reject, and they do not estimate a number.
- Allen (1985), as described by Cole and Kocherlakota (2001, p. 524): if a person can borrow and save in secret, the total value of the payments to it cannot depend on what it reports. Part (b) is the counterpart for a battery.
- Muthirayan and Khargonekar (2023) learn the baseline from the response to price changes. This works if habits never follow prices and consumers have no battery. Part (a) still holds, because B could be a prosumer whose habits do follow prices.
- We found no earlier statement of (a) to (c) for baselines (13 searches, 26 December 2026). This is not proof that none exists.

## 4. Theorem 3: costs and profit under any behaviour

### In words

A prosumer can always leave its battery alone. Then only the error of its baseline can hurt it. For a prosumer that uses its battery, we add the cost of its policy relative to an idle battery. This is negative if the policy does better, and positive while a learner still makes mistakes. The ISO can lose money in three ways only, and nobody's behaviour can add a fourth.

### Example

The prosumer of the Introduction has an idle battery. Its baseline is 1 kWh too high in the evening ($v=2$) and 0.9 kWh too low at noon ($v=0$), and $c=1$. The ISO pays it 2 cu for a reduction that did not happen. The quadratic charge returns $\frac12(1^2+0.9^2)$, about 0.9 cu. The error costs the ISO about 1.1 cu, and the prosumer gains as much.

### Statement

**Regret.** For a policy of a prosumer, let $\mathrm{Reg}$ (cu) be its total cost minus the total cost with an idle battery, under the same rule. It is negative if the policy does better than an idle battery. In this section $\gamma=1$.

**Theorem 3.** Let program days be billed by (1) and all other days at the old tariff. Assume that the new tariff does not change the net loads, and that an idle battery is best under the old tariff, where all batteries are idle.

**(a) Protection.** Compared with the old tariff, the total cost of a prosumer changes by exactly
$$\sum_d\Big(\tfrac c2\lVert e^d\rVert^2-v^{d\top}e^d-m\Big)+\mathrm{Reg}.$$
The sum covers its program days, with the errors and prices that result when its battery is idle. If prices are random, this holds for averages.

**(b) Revenue.** Let the grid cost $G^d$ be convex, and let $g^d$ be its marginal cost at the new total load. Write $p_i^d$ for $p^0\mathbf 1+v^d$ on a program day and $p^0\mathbf 1$ on any other day. Let $e_i^d$ be the errors that result from the schedules that are really used. For any battery schedules, chosen in any way, the profit of the ISO changes by at least $A_{\rm price}+A_{\rm base}-A_{\rm disc}$, with
- $A_{\rm price}=\sum_{d,i}(p_i^d-g^d)^\top b_i^d$, the effect of prices that differ from the marginal cost,
- $A_{\rm base}=\sum_{d,i}\big(\frac c2\lVert b_i^d-e_i^d\rVert^2-v^{d\top}e_i^d\big)$ over program days, the effect of baseline errors,
- $A_{\rm disc}$, all discounts paid.

### Proof

**(a)**
1. *Old tariff.* An idle battery is best there, so the old total cost is $p^0\sum_d\mathbf 1^\top n^d$.
2. *New tariff, idle battery.* The usage is $n^d$. Its distance from the baseline is $n^d-\hat n^d=-e^d$. By (1), the bill of a program day is $p^0\mathbf 1^\top n^d-v^{d\top}e^d+\frac c2\lVert e^d\rVert^2-m$. On any other day it is the old bill. An idle battery has no wear.
3. *Difference.* Step 2 minus step 1 gives the sum in the statement.
4. *Any policy.* By the definition of regret, its cost is that of the idle battery plus $\mathrm{Reg}$. $\blacksquare$

**(b)**
1. *Bills.* On a program day the usage is $n_i^d+b_i^d$ and its distance from the baseline is $b_i^d-e_i^d$. By (1), the bill exceeds the old bill by $(p_i^d)^\top b_i^d-v^{d\top}e_i^d+\frac c2\lVert b_i^d-e_i^d\rVert^2-m$. On any other day it exceeds it by $(p_i^d)^\top b_i^d$.
2. *Grid cost.* The total load of day $d$ changes by $\sum_ib_i^d$. A convex function lies above its tangent, so the grid cost rises by at most $g^{d\top}\sum_ib_i^d$.
3. *Profit* is bills minus grid cost. Subtract step 2 from step 1 and add up over days and prosumers. $\blacksquare$

### What it says

- Part (a) separates what the ISO sets (the baseline and the discount) from what the prosumer decides (its regret). A learner whose regret is at most $\varepsilon$ pays at most $\varepsilon$ more than an idle prosumer.
- Part (b) never asks how the schedules were chosen. It covers planners, learners in the middle of training, and coalitions.

This is Theorem H5.1 of [h5_strategic](../h5_strategic/THEORY.md) with the regret written out.

## 5. Status

| Statement | Checked by |
|---|---|
| Theorem 1, Corollaries 1b to 1d, Theorem 2 | [test_theory.py](test_theory.py) on the simulator, five rules, three levels of patience |
| All statements | two independent checks: a referee, and random small cases written without our code (300 to 3,000 per statement). Both found the same two wrong corollaries (1a without discounted wear, 1e with $\gamma=0$) and missing assumptions. All are corrected above, and no counterexample is left |
