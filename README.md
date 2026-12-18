![Durak AI](durak-banner.png)

# Durak AI | Decision-Making Under Uncertainty

## Project overview

I built a two-player Durak engine in Python and trained eight specialised PyTorch networks to score legal moves. In the final evaluation, the agent won **14,111 of 20,000 games (70.56%)** against a mix of heuristic, frozen neural, simple and random opponents. Exploration and solver assistance were disabled.

This repository contains the evaluation data, Python analysis and tests. [Reproduce the figures](#reproducibility) without access to the private game engine or trained weights.

## Key results

| Training session | Starting win rate | Retained win rate | Improvement | Paired 95% CI |
| --- | ---: | ---: | ---: | ---: |
| 14 November 2026 | 64.610% | 67.960% | +3.35 pp | +2.16 to +4.54 pp |
| 19 November 2026 | 67.365% | 70.555% | +3.19 pp | +2.40 to +3.98 pp |

Each row compares the team before and after training on the same deals and opponents. Gains and approximate 95% confidence intervals (CI) are in percentage points (pp). The second session continued from the first and reused its test deals.

## Game mechanics and imperfect information

Durak is a turn-based attacking and defending card game. The defender beats attacking cards with higher cards of the same suit or suitable trumps, or takes the cards. Successful defences discard the table; legal additional attacks depend on ranks already in play. Players replenish their hands while the draw pile remains. The objective is to shed all cards.

Opponents' hands and future draws are hidden under the game rules. Decision quality depends on legal actions, visible history, the trump suit and changing game phase. This numerical study does not independently audit the private observation encoding or establish performance across all Durak variants.

## Model architecture

The game phase and draw pile select **one of eight networks**. That network scores every legal action for the current state. The highest score determines the move.

```mermaid
flowchart TD
    S[Game state] --> P[Identify decision phase]
    S --> A[Generate legal actions]
    P --> D{Draw pile empty?}
    D -->|No| E[Select early or midgame model for this phase]
    D -->|Yes| L[Select endgame model for this phase]
    E --> M[Selected model and encoder]
    L --> M
    M --> V[Score each encoded state-action pair]
    A --> V
    V --> B[Play the highest-scoring legal move]
```

| Decision | Cards left in pile | Empty pile |
| --- | --- | --- |
| Choose an opening card | `ear_mid_attack` | `end_attack` |
| Defend or take the cards | `ear_mid_hit_take` | `end_hit_take` |
| Add a card or stop after a defence | `ear_mid_throw_hit` | `end_throw_hit` |
| Add a card or stop after a take | `ear_mid_throw_take` | `end_throw_take` |

The default feed-forward architecture has two hidden layers of 512 and 256 units with ReLU activations. A linear output gives a scalar action value. This score is not a calibrated win probability.

## Training methodology

I simulated 100,000 training games in the first session and 200,000 in the second. Training targets include discounted game outcomes and labels from a memoised minimax solver for small endgames. The discount factor rises as the draw pile shrinks and reaches 1 when it is empty.

Each session has ten runs, each collecting a fresh batch of game experience. The learner may reuse that batch for up to three epochs; progress persists across unsuccessful epochs and runs. A promotion begins the next fresh-batch run. The two saved sessions contain 21 and 19 observed epochs respectively.

The configured collection mixture is 50% heuristic opponents, 30% frozen model teams, 15% simple opponents and 5% random opponents. Realised proportions vary. Training uses exploration; evaluation disables exploration and solver assistance. Training MSE and MAE measure prediction error on the current collected batch.

![Training prediction error](figures/training_loss.png)

Lines connect observations within one batch only. Run boundaries and promotions are marked; changes between batches must not be interpreted as direct evidence of convergence.

## Evaluation methodology

Training, retained-team validation monitoring, stage selection and final held-out testing have distinct roles. Stage championships select models; retained-team validation monitors their behaviour and does not veto a qualified promotion. Final tests do not select checkpoints.

Each test deal is played twice with initial hands swapped and draw order preserved. Both focal teams face the same within-session schedule. A win is 1 and a draw or loss is 0 for win-rate analysis. The saved test records contain no unfinished games.

## Experimental results

The first held-out comparison covers 5,000 deals and 10,000 games per team. The second covers 10,000 deals and 20,000 games per team. Retained teams record 335 and 638 additional wins respectively.

![Starting and retained team win rates](figures/win_rate_comparison.png)

The retained team from 14 November initialises the 19 November session. The [saved schedule comparison](data/schedule_overlap.json) indicates that the first 5,000 second-session deals match the entire first test schedule, including draw piles, opponent-type labels, model-slot labels and game seeds. Matching frozen-opponent labels point to different saved teams across sessions. The 84.6% positional outcome agreement is therefore not a test of independent replication. Some residual differences remain unexplained by the available as-run records.

## Performance by opponent type

The largest gain on 19 November came against frozen neural opponents. Across 6,012 games per team, the win rate rose from **50.10% to 55.79%**. That accounts for 342 of the 638 additional wins. These subgroup comparisons are descriptive.

![Win-rate improvement by opponent type](figures/opponent_improvement.png)

See [opponent improvement results](reports/opponent_improvements.csv). Contributions are descriptive; no subgroup paired confidence intervals are estimated because the public outcome rows do not include opponent assignments.

## Statistical confidence

For each deal, average the two retained-minus-starting win-indicator differences. Confidence intervals use the sample standard deviation across deals, with SE = SD / sqrt(number of deals) and mean ± 1.96 × SE.

![Paired improvement confidence intervals](figures/confidence_intervals.png)

These intervals concern paired improvements, not absolute win rates. Their interpretation assumes independent sampled deals within a session, conditional on fixed teams and opponents. They omit training-seed and selection uncertainty. The second interval is narrower because its sample size and observed variability differ; this does not establish a superior training procedure. Cross-session independence is explicitly rejected.

## Model selection

A candidate stage qualifies when its approximate paired-reward interval is positive. At most one qualified stage is promoted per event, leaving the other retained slots unchanged. Qualification and promotion are different events. Stage rewards reflect changing teammate contexts and must not be read as standalone full-game network performance. Repeated comparisons can create selection optimism.

[The statistical report](reports/statistical_analysis.md) contains promotion counts, readable stage heatmaps, validation curves, decision-error diagnostics, schedule-overlap findings and the supported-analysis inventory.

## Technical stack

The private learning project uses Python, PyTorch and scikit-learn. The independent public analysis requires Python 3.11+, NumPy, pandas and Matplotlib; pytest verifies extraction consistency, statistical calculations, invalid-data handling and complete pipeline execution.

## Reproducibility

From this directory:

```bash
python -m venv .venv
# Windows: .venv\Scripts\activate
# Linux/macOS: source .venv/bin/activate
python -m pip install -r requirements.txt
python -m analysis.run_analysis
python -m pytest -q
```

The pipeline reads sanitised CSVs and regenerates statistical reports, result tables and figures in 300-DPI PNG and SVG formats. It does not rewrite this README or the banner. Installed versions are recorded in [environment.json](reports/environment.json); input definitions and missing-value conventions are in the [data dictionary](data/DATA_DICTIONARY.md).

## Limitations

Two dependent sessions and one seed per session cannot quantify independent training variability. The complete shared schedule prefix prevents treating the session comparisons as independent replications. Frozen opponents change across sessions, while the available evidence cannot explain every outcome difference. Increasing fresh-game volume and championship budgets together does not isolate a causal data-volume effect.

Solver-covered collection mistakes are not held-out errors. Validation losses, per-network mistake attribution and wall-clock training times were not recorded. Fixed opponent mixtures, repeated selection and unrecorded prior experiments limit generalisation. Independent deal sampling within each session is an assumption, not a proof of independence across all possible training and evaluation data.

## Source code availability

The public package contains sanitised experimental observations, analysis code and tests. The original game engine, neural network implementation, training implementation, frozen opponents and trained weights are not distributed. Reproduction here means regenerating analysis of saved observations, not replaying private training or games.

## Author

**Semion Zubov** · [LinkedIn](https://www.linkedin.com/in/semion-zubov/) · [GitHub](https://github.com/semion-zubov)
