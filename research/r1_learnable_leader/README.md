# R1: the mechanism makes the leader's value robust to near-optimal followers

**Claim** (THEORY.md, Proposition 1).
- **Setting.** Under personal-reference tariffs with curvature $c \ge c_{\min}$, every $\varepsilon$-optimal prosumer response lies within $\sqrt{2\varepsilon/c}$ of the unique best response.
- **Gap bound.** The leader's pessimistic value is therefore within $L N\sqrt{2\varepsilon/c_{\min}}$ of its exact value, so the $\varepsilon$-gap of Bai et al. (2021) vanishes with the followers' suboptimality. Here $L$ (cu per kWh) is the Lipschitz constant of the ISO's cost.
- **Contrast.** Under uniform linear prices, a two-battery example stays 2 cu below the first best for every price, even against exact responders. That is the price class's suboptimality (proposal Proposition 1(b)), not Bai's gap.

**Files.**
- `gap.py`: checks Lemma 1 and Proposition 1 on random instances, using exact cone programs for extreme $\varepsilon$-optimal points, and runs the two-battery contrast. Output goes to `results/gap_*.md`.
- `bandit.py`: grid-UCB leader over (curvature, price shrink) against $\eta$-optimal followers, for the PRT family and the uniform-price family. It reports the average regret against the best PRT arm next to the floor $L N\sqrt{2\eta/c_{\min}}$. The regret bound itself is a thesis goal.
- `test_gap.py`: the fast checks.
- `THEORY.md`: proofs, every assumption, and the relation to prior work. It notes that Gan et al. (EC 2023) is the closest prior result and is not cited in the proposal.

**Run on gipdeep** (from the `energy-net` repo root):

```bash
mkdir -p logs
sbatch research/r1_learnable_leader/slurm/bandit.sbatch   # 5 seeds x N in {5, 10, 20}; 20k pulls
```

Each task takes a few minutes on one CPU.

**Local** (under 30 s):

```bash
python -m pytest research/r1_learnable_leader -q
python -m research.r1_learnable_leader.gap --quick
python -m research.r1_learnable_leader.bandit --quick
```

**Delete:** remove this folder.
