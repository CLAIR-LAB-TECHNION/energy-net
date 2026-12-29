# H7: announced measuring days, secret checks and a fine

**Question.** Announced days set the baseline. Secret days check it, and a prosumer pays a fine when the two disagree. Which chance of a check and which fine stop prosumers from moving their baseline, still pay for real flexibility, and leave honest prosumers alone although their usage slowly changes?

Nothing outside this folder is changed. `h5_strategic` is only imported.

## 1. Symbols

| Symbol | Meaning | Value here (flexible share 0.3 / 0.6) |
|---|---|---|
| $L$ | days in a block, with one announced day (old tariff) and $L-1$ program days | 30 (new prosumers: 10) |
| $N$, $\pi=N/(L-1)$ | secret days per block, chance that a program day is checked | 4, 14% |
| $\Delta$ | value of moving 1 kWh for one day: highest hourly price difference minus $\eta$ times the lowest, monthly average (cu/kWh) | 0.25 / 0.16 |
| $C$ | cost of one battery cycle per kWh, $p^0(1-\eta)+\omega(1+\eta)$ (cu/kWh) | 0.053 |
| $\kappa$ | number of full days for which a reading counts | up to 29 for one announced day |
| $\rho$, $\lambda$ | trust and decay factor (per reading) of the proposal | |
| $\varphi$ | fine rate, $\tau$ tolerance (cu per day) | see 3 |
| $q$, $n$, $b$ | usage on the meter, net load without the battery, battery use (charging is positive), kWh in each hour, $q=n+b$ | |
| $v$ | new price minus old price in each hour (cu/kWh) | mostly $-0.30$ to $0.03$ |
| $\tilde n$, $s$, $\hat n$ | baseline from daily totals only, part added by announced days, full baseline $\hat n=\tilde n+s$ (kWh in each hour) | |
| $c$, $m$ | curvature (cu/kWh²), flat discount (cu per day) | 0.1, chosen afterwards |

**The bill of a program day** has four parts: $p^0\times$ (total usage) $+$ (price difference $\times$ distance from the baseline, added over the hours) $+$ (a charge that grows with the square of the distance) $-\,m$. In symbols: $p^0\,\mathbf 1^\top q+v^\top(q-\hat n)+\frac c2\lVert q-\hat n\rVert^2-m$. Here $\mathbf 1^\top q$ is the sum of $q$ over the 24 hours, and $v^\top x$ is the sum of $v_tx_t$ over the hours. The **old bill** is $p^0\times$ (total usage).

$\eta=0.90$ is the round-trip efficiency, $\omega$ the wear cost, $p^0=0.30$ cu/kWh the old price. $\Delta$ and $C$ were measured in 3 markets.

## 2. What theory says about the simple versions

These are estimates and not theorems. They use the payment $v^\top(q-\hat n)$ only, without the quadratic charge, and one average value $\Delta$ for all days.

**Announced days: when does it pay to raise the baseline by 1 kWh?**
1. *Cost.* The prosumer uses its battery once, on the announced day. This costs $C=0.053$ cu.
2. *Reward.* The baseline is 1 kWh higher afterwards. A baseline that is 1 kWh higher earns $\Delta$ on a full day. The reading counts for $\kappa$ full days in total, so it earns $\kappa\Delta$.
3. *Comparison.* It does not pay only if $\kappa\Delta\le C$, that is, if $\kappa\le C/\Delta$. This is $0.053/0.25=0.2$ full days at share 0.3, and $0.053/0.16=0.3$ at share 0.6.
4. *What trust would be needed.* With one announced day in 30, a reading counts for up to $29\rho$ full days. So $29\rho\le0.3$, which means a trust of about 1%.

**Secret days: does raising the baseline pay?**
1. *Cost.* The prosumer does not know which day is read, so it must use 1 kWh more on every program day. Each time it pays the high price for it, which costs $\Delta$ (and the battery cost).
2. *Reward.* The baseline follows with trust $\rho$, so later days earn about $\rho\Delta$ each.
3. *Comparison.* $\rho$ is at most 1, so the reward is never larger than the cost. It does not pay.

**Secret days: does real flexibility still pay?**
1. *Reward of the day.* Moving 1 kWh out of the expensive hour earns $\Delta$.
2. *Later loss.* The ISO sees less usage in that hour and lowers the baseline by $\rho$ kWh. This takes back about $\rho\Delta$.
3. *What is left.* $(1-\rho)\Delta$ per day, and the battery costs $C$ per day.
4. *Comparison.* It pays only if $(1-\rho)\Delta>C$, that is, if $\rho<1-C/\Delta$. This is 0.79 at share 0.3 and 0.66 at share 0.6. It explains H6: trust 1 failed and trust 0.5 passed.

**Growing trust** $\rho\,k/(k+3)$ after $k$ readings does two things.
- *It lowers trust on average:* 0.61 instead of 1 over the 11 blocks that have an earlier reading.
- *It spreads trust more evenly.* With decay factor 0.65, each of the first readings counts for about 20 full days. With constant trust 1, the first reading counts for 55 and the tenth for 17. The reason is that in the second block the first reading is the only one, so it has all the weight.
- *What it does not do.* 20 full days is still far above the limit of 0.2 to 0.3. (This limit left out the quadratic charge. The exact test in [h8](../h8_learning_prosumers/README.md) gives 0.5 full days in the median, 0.1 to 2.3 for the middle 90%. The conclusion is the same.) So growing trust makes raising the baseline less attractive, but does not stop it. The fair comparison is constant trust with the same average, 0.61.

### Proposition 1: a fine on the hourly distance cannot work

**In words.** Suppose the fine grows with the distance between usage and baseline, added over the hours. If it is high enough to stop prosumers from raising their baseline, it also stops real flexibility.

**The two behaviours.** A battery that charges 1 kWh gives back $\eta=0.9$ kWh. Let $v_h$ be the price difference in the most expensive hour, and $v_l$ in the cheapest hour.

| | Raising the baseline | Real flexibility |
|---|---|---|
| What the battery does | on the announced day only: charges 1 kWh in the expensive hour, gives back $\eta$ in the cheap hour | every program day: charges 1 kWh in the cheap hour, gives back $\eta$ in the expensive hour |
| Distance on every program day | 1 kWh below the baseline in the expensive hour, $\eta$ above in the cheap hour. Together $1+\eta$ | $\eta$ kWh below in the expensive hour, 1 above in the cheap hour. Together $1+\eta$ |
| Reward per program day | $\Delta=v_h-\eta v_l$ | $\Delta'=\eta v_h-v_l$ |
| Battery cost | $C$, once | $C$, every program day |

**Statement.** Let $f$ be the expected fine per kWh of distance on a program day. Suppose raising the baseline does not pay. Then real flexibility earns at most $(\Delta'-\Delta)-C\big(1-\frac1{L-1}\big)$ per program day. For a battery without losses this is negative, so real flexibility loses money.

**Example** (share 0.6, $L=30$, $v_h=-0.116$, $v_l=-0.299$, $C=0.050$).
- Rewards: $\Delta=-0.116+0.9\cdot0.299=0.1531$ and $\Delta'=-0.9\cdot0.116+0.299=0.1946$ cu.
- To stop raising, the fine on 1.9 kWh of distance must be at least $0.1531-0.050/29=0.1514$ cu a day.
- Real flexibility then earns $0.1946-0.1514-0.050=-0.0068$ cu a day. It stops too.

*Proof.*
1. **Raising the baseline.** On each of the $L-1$ program days it earns $\Delta$ and pays the fine $f(1+\eta)$. The battery cost $C$ is paid once. The total is $(L-1)\big(\Delta-f(1+\eta)\big)-C$.
2. **It does not pay** if this total is at most 0. Divide by $L-1$ and solve for the fine: $f(1+\eta)\ge\Delta-\frac C{L-1}$.
3. **Real flexibility** earns $\Delta'$ on each program day, pays the same fine $f(1+\eta)$, because the distance is the same, and pays $C$ every day. Per day this is $\Delta'-f(1+\eta)-C$.
4. **Combine.** By step 2 the fine is at least $\Delta-\frac C{L-1}$. Put this into step 3: real flexibility earns at most $\Delta'-\Delta+\frac C{L-1}-C$. This is the amount in the statement.
5. **Without losses,** $\eta=1$, so $\Delta'=\Delta$. What remains is $-C\big(1-\frac1{L-1}\big)$, which is negative when $L>2$. $\blacksquare$

**With losses.** $\Delta'-\Delta=-(1-\eta)(v_h+v_l)$ is 0.03 to 0.04 cu here, a little less than the battery cost. On some days at share 0.6 (14% to 29% of days in four markets, almost none at share 0.3) it is a little more. Real flexibility could then still earn at most 0.008 cu per kWh, compared with about 0.14 without a fine. So almost all flexibility is lost.

**Assumptions.** Prices are the same on all days of the block, and the quadratic charge is left out.

**What follows.** The meter shows the same distance in both cases. A fine needs evidence that a battery cannot create.

### Proposition 2: what a battery can do to the daily totals

**In words.** A battery only moves energy between hours. It can carry at most one full battery out of a period or into it, and it loses some energy on the way. It cannot do more to the total.

**Statement.** Over any number of consecutive days, the battery changes the sum of the daily totals by at most its capacity divided by the charging efficiency, up or down, plus the energy that it loses.

*Proof.* Let $G$ be all energy the battery takes from the meter in these days, and $H$ all energy it gives back (kWh). Let $e_0$ and $e_1$ be the energy in the battery at the start and at the end. $\eta_c$ and $\eta_d$ are the charging and discharging efficiencies, with $\eta=\eta_c\eta_d$.
1. **Energy in the battery.** Charging $G$ stores $\eta_cG$. Giving back $H$ takes $H/\eta_d$ out. So $e_1-e_0=\eta_cG-H/\eta_d$.
2. **Effect on the meter.** The battery adds $G$ and takes away $H$, so the sum of the daily totals changes by $G-H$.
3. **Solve step 1 for $G$:** $G=(e_1-e_0)/\eta_c+H/\eta$.
4. **Put it into step 2:** $G-H=(e_1-e_0)/\eta_c+H\big(\frac1\eta-1\big)$.
5. **Read the two parts.** The energy in the battery is between 0 and its capacity, so $e_1-e_0$ is at most the capacity, up or down. The second part is the energy lost by giving back $H$. $\blacksquare$

**In numbers.** The average battery holds 10.2 kWh, and $\eta_c=0.95$. The first part is at most $10.2/0.95=10.7$ kWh for the whole block, which is $10.7/29=0.4$ kWh per day. Normal battery use (3.3 kWh given back per day) loses another 0.4 kWh per day. Average consumption is 12 kWh per day.

**Why only $N$ days must be secret.** If the ISO uses only $N$ days and the prosumer knows them, it can carry a full battery into exactly these days. This changes their average by up to $10/N$ kWh, which is 2.5 kWh for $N=4$. If the ISO uses all days, there is nothing to hide.

## 3. The proposed rule

1. **Drift.** Scale the first estimate so that its daily totals fit the checked days. Call it $\tilde n^d$.
2. **Announced days** may change the hourly profile further. The part of the baseline that they add is $s^d$, so $\hat n^d=\tilde n^d+s^d$.
3. **Unexplained reward** of day $d$: $U^d=v^{d\top}s^d$ (cu). It is what the announced readings earn the prosumer beyond what its ordinary days explain.
4. **Fine** on a checked day: $\varphi\,(U^d-\tau)$ if $U^d>\tau$, and nothing otherwise. We write this as $\varphi\,(U^d-\tau)_+$. The rate $\varphi$ is at least $1/\pi$.

The day index $d$ is left out below when only one day is meant.

### Proposition 3: what the fine guarantees

**In words.** With this fine, announced days can lower the bill of a program day by at most $\tau$ on average, whatever the prosumer does.

**Example.** Two hours, with $v=+0.15$ in the evening and $-0.10$ at night. On announced days the prosumer shows 4 kWh more in the evening and 4 less at night, so $s=(4,-4)$.
- It earns $U=0.15\cdot4+(-0.10)\cdot(-4)=1.0$ cu on every program day.
- On a checked day the fine is $7.25\cdot(1.0-0.2)=5.8$ cu. A day is checked with chance $4/29$, so the fine costs $5.8\cdot4/29=0.8$ cu on average.
- It keeps $1.0-0.8=0.2$ cu, which is exactly $\tau$.

**Statement.** Let every program day be checked with chance $\pi$, whatever the prosumer does, and let $\pi\varphi\ge1$. Then the expected bill of a program day is at least
$$p^0\mathbf 1^\top q+v^\top(q-\tilde n)-\tau-m .$$

*Proof.*
1. **Split the payment.** The baseline is $\hat n=\tilde n+s$. So $v^\top(q-\hat n)=v^\top(q-\tilde n)-v^\top s=v^\top(q-\tilde n)-U$. The announced part lowers the bill by $U$.
2. **Expected fine.** The day is checked with chance $\pi$. The fine is then $\varphi(U-\tau)$ if $U>\tau$, and 0 otherwise. We write $(U-\tau)_+$ for "$U-\tau$ if positive, otherwise 0". The expected fine is $\pi\varphi(U-\tau)_+$. This uses that $U$ is fixed before the day begins, because $s$ depends on earlier blocks only.
3. **It is at least $(U-\tau)_+$,** because $\pi\varphi\ge1$.
4. **Reward and fine together** change the bill by at least $-U+(U-\tau)_+$.
   - If $U\le\tau$, there is no fine, and this is $-U\ge-\tau$.
   - If $U>\tau$, this is $-U+U-\tau=-\tau$.
   - In both cases it is at least $-\tau$.
5. **The quadratic charge** $\frac c2\lVert q-\hat n\rVert^2$ is never negative. Leaving it out can only make the bill smaller.
6. **Add up.** The old price, step 1, step 4, step 5 and the discount give the bound in the statement. $\blacksquare$

Real flexibility on program days does not enter $U$ (except through daily totals), so it is not fined.

**What Proposition 3 leaves open.** Step 5 throws the quadratic charge away. But this charge is what keeps batteries from all charging in the same hour, and it is measured from $\hat n$, which contains $s$. Take a prosumer that moves $b=(4,-4)$ every day. Its charge is $\frac{0.1}2(4^2+4^2)=1.6$ cu. If its announced days also show $s=(4,-4)$, then usage equals the baseline and the charge is 0. The planners in the first market found such baselines (Section 5). So the rule needs one more line:

5. **Split.** The quadratic charge and the ISO's forecast use $\tilde n$, not $\hat n$. The announced part $s$ counts only in the linear payment: $v^\top(q-\hat n)+\frac c2\lVert q-\tilde n\rVert^2$.

### Proposition 4: the split closes this gap

**In words.** With the split, announced days can still lower a bill by at most $\tau$, and they no longer change how the battery is best used on a program day.

**Statement.** Let $\pi\varphi\ge1$ as before. Let $A(q)$ be the bill of a program day without announced days:
$$A(q)=p^0\mathbf 1^\top q+v^\top(q-\tilde n)+\tfrac c2\lVert q-\tilde n\rVert^2-m .$$
- The expected bill with announced days, the split and the fine is at least $A(q)-\tau$.
- For given $\tilde n$ and prices, the same usage $q$ is best with and without announced days.

*Proof.*
1. **Write the bill.** With the split, the quadratic charge uses $\tilde n$. Only the payment contains $s$. By step 1 of Proposition 3, this payment is $v^\top(q-\tilde n)-U$. So the bill before the fine is $A(q)-U$.
2. **Add the expected fine** $\pi\varphi(U-\tau)_+$. The expected bill is $A(q)+E$ with $E=\pi\varphi(U-\tau)_+-U$.
3. **First claim.** Step 4 of Proposition 3 shows $E\ge-\tau$. So the expected bill is at least $A(q)-\tau$.
4. **Second claim.** $E$ depends on $U=v^\top s$ only. Both $v$ and $s$ are fixed before the day begins, so $E$ is the same number for every $q$. Adding a fixed number to all options does not change which option is cheapest. $\blacksquare$

**What it does not cover.** The energy in the battery links one day to the next, and today's daily total changes later $\tilde n$ a little (Proposition 2).

The price of this safety: announced days can then only correct a bill by about $\tau$ in the prosumer's favour. Ordinary days do the real work.

### Is the fine needed? What a meter can and cannot show

Take a lossless battery that ends each day where it started. $L$ and $K$ below are days per block and the cost of one battery use (cu).

### Proposition 5: only the daily total is safe

The ISO sums up a day in one number, a weighted sum of the 24 hourly readings: $a_1q_1+\dots+a_{24}q_{24}$. Here $q_t$ (kWh) is the usage in hour $t$, and $a_t$ is the weight the ISO gives to that hour. The battery starts the day neither full nor empty. Then the battery cannot change this number if and only if all 24 weights are equal, that is, if the number is the daily total times a constant.

*Example with two hours.* Usage is 4 kWh in the evening and 4 at night. The battery moves 1 kWh into the evening, so the meter shows 5 and 3.
- Weights 1 and 1: $4+4=8$ before, $5+3=8$ after. No change.
- Weights 2 and 1: $2\cdot4+4=12$ before, $2\cdot5+3=13$ after. The battery changed the number.

*Proof.*
1. **Equal weights are safe.** Let every weight be $\alpha$. The number is then $\alpha$ times the daily total. The battery takes out as much as it puts in, so the total stays the same, and so does the number.
2. **Unequal weights are not safe.** Let two hours $s$ and $t$ have different weights. The battery moves a small amount $\varepsilon$ (kWh) from hour $s$ to hour $t$. This is possible because it is neither full nor empty. Usage rises by $\varepsilon$ in hour $t$ and falls by $\varepsilon$ in hour $s$, so the number changes by $\varepsilon a_t-\varepsilon a_s=\varepsilon(a_t-a_s)$. This is not zero. $\blacksquare$

### Proposition 6: no fine can tell these two prosumers apart

**The two prosumers.** Both have the same readings before the program and the same first estimate. Usage is (evening, night) in kWh.

| | Net load without battery | Battery on the announced day | Battery on program days | Meter, announced day | Meter, program days |
|---|---|---|---|---|---|
| Planner $P$ | 4, 4 | moves 4 kWh into the evening | rests | 8, 0 | 4, 4 |
| Honest $H$, whose habits changed | 8, 0 | rests | moves 4 kWh out of the evening, which is real flexibility | 8, 0 | 4, 4 |

In general, $P$ has net load $n$ and $H$ has net load $n+g$. The change $g$ moves usage between hours and adds up to zero over the day, so both have the same daily total.

**Statement.** Take any rule that uses only meter readings and dates, with any random checks and any fine. It charges both prosumers the same. So in each block of $L$ days, one of these is true:
- flexibility leaves $H$ worse off than under the old tariff,
- or $P$ gains at least $(L-2)K$ against the old tariff, although it never helps the grid.

**In numbers.** Moving 4 kWh costs $K=4\cdot0.053=0.21$ cu, and $L=30$. $H$ needs at least $29\cdot0.21=6.1$ cu a month to cover its battery. Then $P$ also receives 6.1, pays 0.21 once, and keeps 5.9 cu.

*Proof.*
1. **Same readings.** On announced days $P$ shows its net load plus the battery, $n+g$. $H$ rests and shows its net load, also $n+g$. On program days $P$ rests and shows $n$. $H$ shows $n+g-g=n$.
2. **Same bills.** The rule sees only readings and dates, and these are equal. The random checks are drawn without knowing who is who. So both pay the same bills and fines on average.
3. **Same old bill.** The old bill is $p^0$ times the total net load. The totals are equal because $g$ adds up to zero.
4. **Same saving.** By steps 2 and 3, both save the same amount against their old bill. Call it $X$ (cu per block, on average, before battery costs).
5. **What $H$ needs.** $H$ uses its battery on $L-1$ days and pays $(L-1)K$ for it. It is not worse off than under the old tariff only if $X\ge(L-1)K$.
6. **What $P$ then gets.** $P$ uses its battery once and pays $K$. It keeps $X-K$. If $X\ge(L-1)K$, this is at least $(L-1)K-K=(L-2)K$. $\blacksquare$

This is Theorem H5.3 (same readings, same bill) with random checks and fines added. A test confirms equal bills for every rule in the code.

### Proposition 7: what announced days with a fine can add

**What is compared.** Rule 1 uses daily totals only. Rule 2 adds announced days, the split and the fine with $\pi\varphi=1$. Prices, daily totals and battery use are the same, and bills are averages over the random checks.

**One fact for all four parts.** By Proposition 4, the bill under rule 2 is the bill under rule 1 plus $E=(U-\tau)_+-U$.
- If $U\le\tau$, there is no fine and $E=-U$.
- If $U>\tau$, then $E=U-\tau-U=-\tau$.

**(a) Nothing for the grid.** Welfare and unserved energy on program days are the same under both rules.
- *Proof.* By Proposition 4, the same battery use is best under both rules. Welfare and unserved energy depend only on battery use and net load, not on who pays whom. $\blacksquare$

**(b) At most $\tau$ for protection.** The discount is the smallest flat amount that leaves at least a given share of prosumers (here 95%) no worse off. Rule 2 lowers it by at most $\tau$.
- *Proof.*
  1. Let $x_i$ be what prosumer $i$ pays more than its old bill under rule 1, before the discount. Under rule 2 this is at least $x_i-\tau$, because $E\ge-\tau$.
  2. Let $m_2$ be the discount of rule 2. For at least 95% of prosumers it covers the extra cost, so $x_i-\tau\le m_2$.
  3. For the same prosumers $x_i\le m_2+\tau$. So the discount $m_2+\tau$ is enough under rule 1.
  4. The discount of rule 1 is the smallest one that is enough, so it is at most $m_2+\tau$. $\blacksquare$

**(c) Any other extra ISO profit is paid by prosumers.** Rule 2 raises a bill only if $U<0$, that is, if the announced readings speak against this prosumer.
- *Proof.* A bill rises only if $E>0$. If $U>\tau$, then $E=-\tau$ is not positive. If $U\le\tau$, then $E=-U$ is positive only if $U<0$. $\blacksquare$

**(d) Nothing against planners.** Suppose every prosumer gets the full tolerance, $E=-\tau$, and the discount of rule 1 was at least $\tau$. Then ISO profit after the discount is the same under both rules.
- *Proof.*
  1. Every bill falls by $\tau$, so the ISO receives $\tau$ less from each prosumer.
  2. Every extra cost $x_i$ also falls by exactly $\tau$, so a discount that is smaller by $\tau$ protects the same prosumers.
  3. The ISO receives $\tau$ less and gives $\tau$ less. The two cancel. $\blacksquare$

**Answer.** The fine is needed only if announced hourly readings may move the baseline. They should not, because Proposition 6 says that no fine can make them trustworthy beyond a small tolerance, and Proposition 7 says that they then add nothing for the grid. The daily totals of ordinary days are the only linear information that a battery cannot change, and they need neither secrecy nor a fine.

**Check against the runs** (split and fine, checked every day, against daily totals only, 12 comparisons): the largest saving of any prosumer is 0.194 cu per day ($\tau=0.2$). With day-by-day prosumers the welfare gain is equal up to 0.01 cu. For new prosumers at share 0.3, the ISO's extra profit of 0.41 cu splits into 0.16 of lower discount (b) and 0.25 paid by prosumers (c).

**What this does not say.**
- *Losses.* A real battery loses about 10%. Then the daily totals of $P$ and $H$ differ by 0.4 to 0.8 kWh when 4 kWh are moved, below the daily spread of 1.6 kWh. Many announced days could show it.
- *Other devices.* A prosumer that wastes energy or switches off solar panels can change its daily total.
- *Not the best tariff.* Daily totals are safe, not optimal. An honest change of habits between hours is not followed, and the discount must cover it. By Proposition 6, only more measurement (for example a separate battery meter) can solve this.
- *Planning effects.* (a) is exact for the same daily totals. New prosumers who plan ahead also use their battery on announced days and between days, and there the gain fell by 0.05 to 0.12 cu.

**Prior work.** The principle is known, its use for battery baselines was not found (about ten searches, so this is not proof of novelty).
- Green and Laffont (1986) study contracts when each type can pass only certain reports. Here the battery decides which net loads a prosumer can imitate.
- Zhang, Cheng and Conitzer (NeurIPS 2019), Theorem 1: if the bad type can imitate the good one perfectly, no policy separates them, with any number of samples. If not, enough samples do. This is Proposition 6 for general data.
- Frankel and Kartik (2022), Proposition 2: a decision maker should commit to use data that can be manipulated less than would be best afterwards. This supports low trust in announced readings in general. In our case the limit is about 1%.
- Li, Khisti and Mahajan (arXiv 1510.07170) study the mirror image: how well a battery can hide a home's real load from its meter.
- Muthirayan et al. (2019) and Vuelvas et al. (2018) do need a penalty, because their baseline is *reported* by the consumer. A baseline from daily totals has no report to punish.

**Chance of a check.** Only $\pi\varphi$ matters for a prosumer that minimizes its expected cost (Becker's argument, and the condition of Muthirayan et al., Theorem 3: marginal fine × chance of a check = marginal reward × chance of being paid).
- The meter is read every day at no cost, so $\pi=1$ and $\varphi=1$ is best in theory: same incentive, less risk, better estimate of drift. No secrecy is needed then.
- If only some days may be used, their average must be precise enough to show one month of real change.
  1. Daily totals vary by $\sigma=1.6$ kWh between days (standard deviation).
  2. The average of $N$ random days then varies by about $\sigma/\sqrt N$. For $N=4$ this is 0.8 kWh.
  3. Real consumption drifts by about $\delta=0.82$ kWh in one month.
  4. We ask that chance is not larger than drift: $\sigma/\sqrt N\le\delta$, so $N\ge(\sigma/\delta)^2=3.8$. This gives $N=4$ of 29 days, $\pi=14\%$.
- Draw exactly $N$ days per block, uniformly. Results are shown only at the end of the block, so nothing is learned during it, and Poisson draws would only add blocks without a check ($e^{-4}=2\%$). If prosumers learn at once that they were checked, Poisson or independent daily draws are better.

**Fine in money.** The smallest rate that works is $\varphi=1/\pi=7.25$ times the unexplained reward above $\tau$. At exactly this rate a planner does not mind passing the tolerance, so we use 25% more, $\varphi=1.25/\pi=9.1$. One unexplained kWh then costs $9.1\times0.25=2.3$ cu on a checked day, 7.5 times the old price (share 0.6: 1.5 cu, 5 times). If every day is checked, $\varphi=1.25$ and one unexplained kWh costs 0.31 cu (0.20).

**Tolerance.** $\tau=0.2$ cu per day, about two standard deviations of $U^d$ for a prosumer that leaves its battery alone on announced days (0.24 cu for one reading, 0.11 for the decayed average).

**Decay factor.** For a random walk observed with noise, the best weights decay geometrically, and the factor follows from the ratio of monthly drift variance to noise variance. This gives 0.65 for one announced day and about 0.3 for daily totals.

**What theory does not cover.** Prop. 3 bounds what announced readings add, not the error of $\tilde n$. Gradual changes of the *shape* of the day are only followed up to $\tau$. The planner takes prices as given.

## 4. Experiment (fixed before the first run, except the rules marked in `run.py`)

- **Market:** that of H5, 20 prosumers, tight grid. On average 60% have solar and 80% a battery.
- **Drift:** consumption drifts by 25% in one year, as in H5. New here: the profile drifts too. Each hour's load is multiplied by a smooth daily curve that random-walks to a standard deviation of 25% after one year.
- **Settings:** `year` (360 days, own history of 28 days) and `new` (120 days, blocks of 10, start from the class average).
- **Prosumers:** day by day, or planning the whole program once with prices, net loads and announced days known, but not the secret days. Three rounds of repricing.
- **Rules:** see `RULES` in [run.py](run.py). Main comparison: fine on hourly distance, daily totals only, daily totals + announced days without a fine, with 4 secret checks, and with a check every day.
- **Trust:** constant against growing ($\rho\,k/(k+3)$ after $k$ readings), for announced and for secret days.
- **Pass rule:** that of H5, for both behaviours: gain at least 90% of a separate battery meter, profit after protection at least 0, unserved energy not higher. The discount leaves 5% of prosumers worse off and is chosen with hindsight.

**One approximation.** With 4 secret days, the planner uses the expected daily totals instead of the distribution over draws. With all days checked, and for all rules without daily totals, its expected cost is exact (tested).

**Expected** (written before the first run, except that one timing case of rule 1, without a changing profile, had been seen)
1. Announced days fail against planners with constant and with growing trust.
2. The fine on hourly distance lowers the gain below 90%.
3. Daily totals alone pass in the `year` setting, but follow a changing profile poorly.
4. Announced days + totals fail without the fine and pass with it.
5. Four secret checks and a check every day give about the same profit, with a larger discount for the four.
6. For new prosumers the fine also hits honest prosumers whose profile differs from the class average.

## 5. Cluster results (26 December 2026)

10 markets per setting, 20 prosumers each, 3,440 cases. All numbers, also without profile drift: [results/cluster_2026-12-26/summary.md](results/cluster_2026-12-26/summary.md). They replace the first local results from three markets, which the cluster reproduced to within 0.001 cu.

ISO profit after protecting prosumers (cu per prosumer and day), day by day / planning ahead, both drifts at 25%. **Bold: passes all goals under both behaviours.**

| Rule | One year, share 0.3 | One year, 0.6 | New, 0.3 | New, 0.6 |
|---|---|---|---|---|
| never updated | **2.00 / 2.11** | **1.22 / 1.24** | −2.39 / −2.34 | −4.02 / −4.00 |
| announced, constant trust 1 | 2.13 / 0.25 | 1.48 / −0.59 | 1.66 / −0.92 | 0.89 / −1.00 |
| announced, growing trust (mean 0.61) | 2.10 / 0.91 | 1.41 / 0.07 | 0.36 / −0.96 | −0.62 / −1.87 |
| announced, constant trust 0.61 * | 2.09 / 0.90 | 1.39 / 0.04 | 0.39 / −0.89 | −0.58 / −1.83 |
| secret, constant trust 0.6 | **2.62 / 2.38** | **1.72 / 1.25** | **0.40 / 0.07** | −0.74 / −1.07 |
| secret, growing trust (mean 0.37) | **2.39 / 2.40** | **1.54 / 1.37** | −0.45 / −0.52 | −1.85 / −2.00 |
| secret, constant trust 0.37 * | **2.39 / 2.39** | **1.53 / 1.34** | −0.44 / −0.51 | −1.83 / −1.98 |
| announced + fine on hourly distance | 1.10 / −1.08 | 0.72 / −1.20 | 0.72 / −3.17 | 0.30 / −1.53 |
| daily totals only | **2.14 / 2.19** | **1.52 / 1.45** | **0.91 / 0.54** | 0.35 / −0.00 |
| + announced days, no fine | 2.15 / 0.26 | 1.49 / −0.59 | 1.74 / −1.05 | 0.98 / −0.99 |
| + fine, 4 secret checks | 2.16 / 0.99 | 1.50 / −12.21 | 1.22 / 0.46 | 0.41 / −5.61 |
| + fine, checked daily | 2.16 / 0.95 | 1.51 / −11.51 | 1.35 / 0.51 | 0.63 / −5.29 |
| + split, no fine * | 2.15 / −0.87 | 1.48 / −1.15 | 1.66 / −1.67 | 0.92 / −2.67 |
| + split + fine, 4 secret checks * | **2.16 / 2.08** | **1.48 / 1.30** | **1.16 / 0.63** | 0.65 / 0.13 |
| + split + fine, checked daily * | **2.15 / 2.08** | **1.50 / 1.32** | 1.30 / 0.53 | 0.69 / −0.02 |
| + split + fine × 1.25, 4 secret checks * | **2.15 / 2.10** | **1.49 / 1.33** | **1.13 / 0.58** | 0.51 / −0.02 |
| + split + fine × 1.25, checked daily * | **2.15 / 2.08** | **1.51 / 1.32** | **1.27 / 0.49** | 0.67 / −0.05 |

\* Added after the first one-year market was seen. With only the 8 markets that were never run locally (seeds 2 to 9), every pass and fail is the same.

**Without profile drift**, one result changes: secret days with constant trust 0.6 then fail in the one-year market at share 0.6 (gain 88%).

**What we learned**
1. **Daily totals alone pass every case that any rule with a fine passes**, and with about the same profit against planners, as Proposition 7 explains. These are both one-year cases and new prosumers at share 0.3.
   - One year: announced days with split and fine change the profit by −0.16 to +0.02 cu.
   - New prosumers: they add 0.1 to 0.4 cu if prosumers do not plan. If prosumers plan, the change is −0.08 to +0.14 cu.
2. **Announced days without a fine fail everywhere** against planners, with constant trust 1 or 0.61 and with growing trust.
3. **Growing trust is only lower trust.** Against constant trust with the same mean, it changes the profit by at most 0.06 cu in 30 of 32 comparisons (0.08 and 0.10 in the other two). For new prosumers who do not plan, both are worse than constant trust 1, because they stay longer on a wrong start.
4. **A fine on the hourly distance fails everywhere**, as Proposition 1 says. It halves the gain of day-by-day prosumers.
5. **The fine without the split fails everywhere.** In the one-year market with share 0.6, planners use 21 kWh of battery per day instead of 7, and the ISO loses about 12 cu per prosumer and day on average. The losses differ a lot between markets (from −34.8 to +0.8 cu). The first local market showed the reason: announced readings earned only 0.23 cu per day, as Proposition 3 promises, but planners paid 0.15 cu of quadratic charge instead of 3.28. Their batteries ran together again.
6. **With the split, the fine works**, and without the fine the split does not. Against planners the ISO earns 0.9 to 1.9 cu more than with the same readings and no fine.
7. **A rate slightly above $1/\pi$ keeps planners inside the tolerance.** In the one-year market their fines fall from 0.21–0.70 cu per day to 0.03 or less, at about the same ISO profit. For new prosumers it lowers the profit by up to 0.15 cu, because it also raises the fines of point 9.
8. **Four secret checks or a check every day.** In the one-year market they are about equal. For new prosumers the daily check needs a smaller discount (0.95 against 1.18 at share 0.3, 0.86 against 0.99 at share 0.6), but planners reach less of the gain (90% against 95%, and 80% against 87%). At share 0.3 the daily check at rate 1 therefore fails narrowly, with 89.6%.
9. **The fine also hits new prosumers who plan nothing.** About 54% of them pay one, on average 0.2 to 0.4 cu per day, because their real profile differs from the class average.
10. **Open case:** nothing passes for new prosumers at share 0.6. Daily totals leave the ISO with about zero profit and 84% of the gain. Split and fine reach 79% to 87%.

**Changed against the first three markets.** Three passes did not hold, each with a gain just below 90%: announced days with growing trust and with constant trust 0.61 (one year, share 0.3), and the fine without the split with 4 secret checks (new prosumers, share 0.3). Secret days with constant trust 0.6 now pass for new prosumers at share 0.3, with only 0.07 cu to spare.

**Extra rules** (cluster only)
- Tolerance 0.1 or 0.4 instead of 0.2 changes no pass or fail of the daily check at rate 1.
- Announced days with trust 0.25 pass only in the one-year market at share 0.3.
- Secret days with trust 0.3 pass and fail like trust 0.37.

**Against the expectations of Section 4:** 1 held. 2 held. 3 held for passing, but totals followed the changing profile better than expected (error 2.9 kWh, never updated 3.3). **4 failed**, and led to the split. 5 held for one year. For new prosumers, planners reach more of the gain with four checks. 6 held.

**Limits**
- 20 prosumers per market, and only the tight grid. In H5, frozen baselines passed on the tight grid and failed on a grid with few shortages, so daily totals still have to be tested there.
- The discount is chosen with hindsight.
- Prosumers can only use their battery. They cannot switch off solar panels or waste energy, so Proposition 2 is strongest here.
- Planners know prices and net loads in advance.

### With planners as the reference (used in Section 6.1 of the proposal)

The table above divides the welfare gain by the gain of a separate battery meter with **day-by-day** prosumers. The proposal no longer has day-by-day prosumers, so its reference is the separate meter with **planners** (`run.py --reference`, `results/runs_reference.jsonl`, 80 cases). A planner may carry energy from one day to the next, and a day-by-day prosumer may not, so this reference gain is higher (cu per prosumer and day, both drifts at 25%):

| Reference gain | One year, 0.3 | One year, 0.6 | New, 0.3 | New, 0.6 |
|---|---|---|---|---|
| day by day | 2.73 | 1.85 | 2.51 | 1.59 |
| planners | 2.96 | 1.90 | 2.73 | 1.64 |

- **One year:** daily totals, the never updated baseline, and the split with the fine still pass at both shares.
- **New prosumers:** no rule passes any more, also not at share 0.3. Daily totals reach 2.34 cu, which is 93% of 2.51 but 85% of 2.73. The best rule with a profit reaches 88% (split + fine × 1.25, 4 secret checks).

`Research proposal/figures/make_strategic_figure.py` prints these numbers.

## 5b. Nothing to hide: the average of all program days

**Idea.** The meter is read every day. If a prosumer cannot tell which day counts, one random day in a block of $L$ days affects its plan like a weight of $1/L$ on every day. So the ISO can say openly: "your baseline follows the average of all your program days, with trust $\rho$". No day is secret, no day is announced, and no day has to be billed at the old tariff.

**Rule.** For block $m$, with $\hat n$ the baseline and $\bar n$ the first estimate (kWh per hour):
$$\hat n^d=\bar n^d+\rho\sum_{k<m}w_{m,k}\,\frac1L\sum_{j\in\text{block }k}(q^j-\bar n^j),\qquad w_{m,k}\propto 0.65^{\,m-1-k},\quad \sum_{k<m}w_{m,k}=1 .$$
In code: `Rule(source="secret", trust=rho, checks=0, rest=False)`.

**Example.** A prosumer uses 4 kWh in the evening and its battery supplies 2 of them every day, so every reading is 2 kWh. The surprise is $2-4=-2$. With $\rho=0.37$ the baseline falls to $4-0.37\cdot2=3.26$ kWh. The prosumer is paid for $3.26-2=1.26$ kWh, which is 63% of what it moved.

**Why it is the same as a secret day.** The payment $v^\top(q-\hat n)$ is linear in the reading. The expected reading of a random day is the average of all days. So the expected payment is the same for every battery schedule (`test_all_days_have_the_same_linear_value_as_one_random_day`). Only the quadratic charge differs: with a random day it also contains the variance of the drawn reading, and with the average it does not.

**A handicap in Section 5.** Every rule there has one day per block at the old tariff, also the rules that do not need it (secret days, daily totals). This is 1 day in 30 for one year and **1 day in 10 for new prosumers**. The reference has no such day. So these rules can lose up to 3% and 10% of the gain only because of this day. The rules below drop it (`rest=False`).

**What the literature says** (search of 26 December 2026, each point checked by three independent readers)
- **Nobody was found who tests or models secret measuring days, or an open average of all program days with low trust.** In [Wang and Tang](https://arxiv.org/pdf/2011.10681) (Sec. II-D) and [Ellman and Xiao](https://arxiv.org/pdf/1909.12349) (Sec. III-A) future event days are random, but the customer knows today's status before it chooses its consumption. This covers only the papers that were read.
- **Known days are really influenced.** In the [Anaheim experiment](https://web.stanford.edu/group/fwolak/cgi-bin/sites/default/files/files/Residential%20Customer%20Response%20to%20Real-Time%20Pricing,%20The%20Anaheim%20Critical-Peak%20Pricing%20Experiment_May%202006_Wolak.pdf) (Wolak 2006), customers used about 7% more at peak on the days that set their baseline.
- **Randomness makes the inflation smaller, not zero.** [Vuelvas and Ruiz](https://arxiv.org/pdf/1802.08604) (Theorem 3) and [Muthirayan et al.](https://arxiv.org/html/1901.02923) (Theorem 3), for baselines that customers report themselves.
- **Readings from days with a response are too low.** In a [trial in Sacramento](https://escholarship.org/content/qt79d4k640/qt79d4k640.pdf) (Todd et al. 2019) such a baseline showed only 39% to 46% of the true reduction. This is the reason for low trust.
- **What CAISO's working group recommends instead** is a random [control group](https://www.caiso.com/Documents/2017BaselineAccuracyWorkGroupFinalProposalNexant.pdf): some customers are held back from an event and serve as the baseline of the others.
- **Not found:** a documented reason why programs keep their baseline rules public.

**Second search, on novelty of the two open rules** (26 December 2026)
- **Average of all days: partly known.**
  - [Muthirayan and Khargonekar](https://arxiv.org/abs/2303.15617) (read in full) already learn the baseline openly from all program days, with customers who look several days ahead. They remove the response by a regression on the price, trust all readings fully and equally, and prove a regret of $(\log T)^2$ (Theorem 1). They have no drift, hours, battery or partial trust.
  - [Weitzman's ratchet model](https://archive.org/stream/ratchetprinciple00weit/ratchetprinciple00weit_djvu.txt) (1979, Eqs. 3, 8, 9) already has the decaying average: the next target moves by a share $\lambda$ towards the last performance, and a bonus $b$ then acts like $b/(1+\lambda/r)$, with $r$ the discount rate of the agent.
  - *Our difference:* the first estimate stays in the rule forever. With an average that moves by a share $\eta$ per period, the payment acts like $b\,\bigl(1-\frac{\rho\eta}{r+\eta}\bigr)$ (own derivation, equal to Weitzman's for $\rho=1$). For a very patient prosumer ($r\to0$) this is $(1-\rho)b$, which is 63% for $\rho=0.37$. In Weitzman's rule it falls to zero.
  - *The price of this:* a wrong first estimate is never corrected by more than the share $\rho$, however long the program runs.
- **Combined rule: no prior work found, but the evidence is weak.** No checked source separates the daily amount from the hours for incentive reasons. No checked source came from the literature on load profiles or energy-neutral baselines. A [2018 research primer](https://gridworks.org/wp-content/uploads/2018/02/Shift-Demand-Response-Primer_Final_180227.pdf) calls the baseline for frequent shifting an open question.
- **Not checked:** accounting studies of target revision, updating of emission permits, price caps, and PJM, NYISO, ERCOT, UK and Australian rules.
- **A weak point of daily totals:** a prosumer cannot move them with a battery, but it can by really using more energy.

**Runs.** 10 markets, both settings, both shares, both drifts at 25%, all prosumers plan the whole program. The pass rule is the one of Section 6.1 of the proposal: gain at least 90% of the separate meter with planners, profit after protection at least 0, unserved energy not higher.

**Expected before the first run**
1. All days and secret days with the same trust and the same days off differ by less than 0.1 cu in profit after protection.
2. All days with trust 0.3 and 0.37 pass for one year at both shares.
3. They fail for new prosumers, because low trust corrects a wrong first estimate slowly.
4. Dropping the day off raises the gain by about 3% (one year) and 10% (new prosumers). Then daily totals may pass for new prosumers at share 0.3. This would change Section 6.1 of the proposal.

**Local pilot (26 December 2026, markets 0 to 2, two rules).** Full table: `results/summary_open.md`. Each cell is the profit after protection (cu per prosumer and day) and the share of the reference gain. **Bold: passes.** The cluster job `slurm/open.sbatch` repeats it with 10 markets and all rules, and adds the combined rule below.

| Rule | One year, 0.3 | One year, 0.6 | New, 0.3 | New, 0.6 |
|---|---|---|---|---|
| all days, trust 0.37 | **2.38 (101%)** | **1.31 (98%)** | −0.57 (97%) | −2.00 (98%) |
| secret, trust 0.37 (one day off) | **2.33 (99%)** | **1.29 (96%)** | −0.46 (91%) | −1.66 (91%) |
| daily totals, no day off | **2.16 (98%)** | **1.44 (95%)** | 1.25 (88%) | 0.42 (84%) |
| daily totals (one day off) | **2.14 (97%)** | **1.42 (94%)** | 1.27 (86%) | 0.45 (81%) |

- **Expectation 1** held in the one case that was run (market 0, one year, share 0.3, no day off): profit 2.946 for all days and 2.952 for secret days. The cluster run has to confirm it.
- **Expectation 2** held. All days pass for one year at both shares.
- **Expectation 3** held. For new prosumers, all days keep 97% to 98% of the gain, but need a discount of 3.0 to 3.6 cu, because the baseline stays wrong by about 12 kWh.
- **Expectation 4** did not hold for daily totals. Dropping the day off raises their gain by 1 point for one year and by 2 to 3 points for new prosumers, not by 10. They still fail for new prosumers, at share 0.3 only narrowly (88%, single markets 85% to 91%).

**Combined rule (added after the pilot was seen, so it is exploratory).** The two open rules fail for new prosumers for opposite reasons. Daily totals learn *how much* a prosumer uses, need a small discount and reach 84% to 88% of the gain. The average of all days learns *in which hours*, keeps 97% to 98% of the gain and needs a large discount. The combined rule takes the amount from daily totals with full trust, and the hours from the average of all days with trust $\rho$:
$$\hat n^d=\tilde n^d+\rho\sum_{k<m}w_{m,k}\,\frac1L\sum_{j\in\text{block }k}(q^j-\tilde n^{j}),$$
where $\tilde n$ (kWh per hour) is the first estimate after scaling with the daily totals. In code: `Rule(source="secret", level=True, trust=rho, checks=0, rest=False)`, with $\rho=0.37$ and $0.6$.

*Example.* The first estimate is 2 kWh at noon and 2 in the evening. The meter shows 2 and 6 on every day. The totals say 8 instead of 4 kWh, so $\tilde n=(4,4)$. The remaining surprise is $(-2,+2)$. With $\rho=0.37$ the baseline is $(3.26,\,4.74)$. Daily totals alone would stay at $(4,4)$.

**Expected before its first run:** the discount for new prosumers lies near the one of daily totals and far below 3 cu, and the gain lies above daily totals (88% and 84%). Whether it reaches 90% is open.

**First trial of the combined rule (26 December 2026, markets 0 to 2, new prosumers only, trust 0.37).**

| New prosumers | Discount, 0.3 / 0.6 | Profit after protection | Gain | Baseline error (kWh) | Pass |
|---|---|---|---|---|---|
| daily totals, no day off | 0.26 / 0.54 | 1.25 / 0.42 | 88.1% / 83.8% | 8.8 / 8.4 | no / no |
| all days, trust 0.37 | 2.96 / 3.60 | −0.57 / −2.00 | 97.0% / 97.8% | 11.9 / 11.5 | no / no |
| daily totals + all days, trust 0.37 | 0.40 / 0.75 | 1.55 / 0.38 | 90.8% / 81.7% | 7.8 / 7.0 | **yes** / no |

- The discount is as expected. The gain rises at share 0.3 but falls at share 0.6, which was not expected.
- The pass at share 0.3 is narrow. Single markets reach 85.3%, 93.4% and 95.1%, so the cluster run decides.
- Open: why daily totals lower the use of the battery at share 0.6 (8.9 kWh with all days alone, 6.8 with totals alone, 6.4 combined).

**Cluster results (26 December 2026, 10 markets, 8 rules, without the regression).** Full table: `results/summary_open.md`. They replace the pilot, whose cases the cluster reproduced exactly. Profit after protection (cu per prosumer and day) and share of the reference gain. **Bold: passes.** No rule here has a day off.

| Rule | One year, 0.3 | One year, 0.6 | New, 0.3 | New, 0.6 |
|---|---|---|---|---|
| daily totals | **2.21 (98%)** | **1.47 (95%)** | 0.42 (88%) | −0.09 (84%) |
| all days, trust 0.37 | **2.47 (101%)** | **1.43 (97%)** | −0.48 (96%) | −2.16 (94%) |
| all days, trust 0.6 | **2.48 (96%)** | 1.39 (89.7%) | **0.23 (90.7%)** | −1.09 (89%) |
| secret, trust 0.37 | **2.47 (101%)** | **1.41 (97%)** | −0.51 (96%) | −2.11 (94%) |
| daily totals + all days, trust 0.37 | **2.51 (99%)** | **1.55 (92%)** | 1.21 (89.7%) | 0.43 (83%) |
| daily totals + all days, trust 0.6 | **2.49 (94%)** | 1.45 (85%) | 1.36 (84%) | 0.44 (78%) |

1. **Secrecy adds nothing.** With the same trust and the same days off, the open average and secret days differ by at most 0.05 cu.
2. **The combined rule earns the ISO the most** of all 29 tested rules in every case (with trust 0.37 for one year, 0.6 for new prosumers, where 0.37 is close). Its discount is small: 0.08 cu for one year and 0.67 to 0.85 cu for new prosumers.
3. **New prosumers at share 0.3 are now a borderline case.** One of 29 rules passes, all days with trust 0.6, with 90.7% of the gain and 0.23 cu. The combined rule with trust 0.37 misses by 0.3 points, with a profit of 1.21 cu. If the 10 markets are drawn again with replacement, these two pass in 56% and 38% of the draws. So neither the pass nor the fail is reliable.
4. **New prosumers at share 0.6 stay open.** No rule comes close: those with a profit reach 77% to 85% of the gain.
5. **The pilot was too optimistic** on the combined rule at share 0.3 (90.8% in three markets, 89.7% in ten).
6. The trusts were chosen before the run and not tuned. A trust near 0.3 in the combined rule might pass at share 0.3, but this would have to be tested on new markets.

**Competitor: regression on the price** (Muthirayan and Khargonekar, tariff (7) of the proposal). It does not distrust the readings but corrects them. For every hour $t$ it fits usage by least squares on all past program days $j$, with equal weight and full trust:
$$q^j_t\approx \theta_0+\theta_1\,\text{sun}^j+\theta_2\,v^j_t ,\qquad\text{baseline}\ \hat n^d_t=\theta_0+\theta_1\,\text{sun}^d .$$
The baseline is the prediction for a price difference of $v=0$. In code: `Rule(source="regression", checks=0, rest=False)`.

*Example.* A prosumer needs 4 kWh in the evening. On days with $v=0.1$ cu its meter shows 3, on days with $v=0.2$ it shows 2. The line through both points gives 4 kWh at $v=0$, which is the true baseline.

What we changed against the paper, and why:
- **24 hours** instead of one number per day, each with its own line. **Sunshine** is added, because most of our prosumers have solar panels.
- **Start.** The paper starts from an arbitrary baseline. We use the readings from before the program as days with $v=0$. New prosumers have none, so the class average counts like one day (as in daily totals).
- **No artificial price changes.** The paper adds small ones to learn the slope. Our prices differ from day to day anyway.
- The baseline is updated once per block, as for all rules, and the discount takes the place of their upfront payment.
- The planner is exact: for given prices the baseline is linear in the readings, so its problem stays a convex QP.

**Local trial (26 December 2026, markets 0 to 2, 8 of 12 cases).**
- *New prosumers (6 cases):* the baselines move by 31 to 41 kWh per prosumer and day, and the ISO loses 4 to 16 cu before any rebate. The method assumes that usage follows the price in a fixed way, and a planner can break this pattern on purpose. New prosumers have no earlier readings that would hold the regression in place.
- *One year, share 0.3 (markets 0 and 1):* the profit is 1.6 and 1.9 cu before the rebate of 0.2 to 0.3 cu, and the baselines move by 6 to 8 kWh. The 28 days before the program help here.
- *One year, share 0.6 (3 cases) and share 0.3, market 2:* the solver stops with a numerical error. **These cases still have to be solved another way.**
- The running sums in the planner are now divided by the number of days, which repaired most cases, and a case that fails no longer stops the others.

**Expected before its first run:** (1) For new prosumers the discount is far below 3 cu, because all of a wrong first estimate can be corrected. (2) In the one-year program the baseline error is larger than with daily totals (2.7 kWh), because old readings count like new ones. (3) Batteries follow price *differences* between hours and not the price of one hour, and planners can bend the line, so the correction is incomplete. Whether it passes is open.

## 6. Run

```
python -m pytest research/h7_checked_days                                # 78 tests, 1 minute
python -m research.h7_checked_days.run --settings year --seeds 0         # local
mkdir -p logs && sbatch research/h7_checked_days/slurm/run.sbatch        # cluster, 10 markets
mkdir -p logs && sbatch research/h7_checked_days/slurm/open.sbatch       # cluster, README 5b
python -m research.h7_checked_days.open_table                            # table of README 5b
python -m research.h7_checked_days.run --table                           # after the cluster job
python -m research.h7_checked_days.run --reference                       # separate meter with planners
```
