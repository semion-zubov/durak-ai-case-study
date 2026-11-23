# Durak AI case study

I built a two-player Durak engine in Python and trained a PyTorch agent to choose legal moves. Durak starts with a hidden draw pile and opponent hand. Once the pile is empty, the opponent's remaining cards can be deduced from the cards you hold and the cards that have been played or discarded.

## Model and training

The agent uses eight feed-forward models, one for each combination of four decision phases and two draw-pile states. Each model scores legal state and action pairs using features such as card strength, the table, and known opponent cards.

I collected games against heuristic, simple, random, and frozen PyTorch opponents. A memoized minimax solver supplied training labels for small endgames. To evaluate a candidate stage model, I swapped it into eight teammate lineups and compared it with the current version of that stage. Each matchup held the other stage models fixed.

## Paired evaluation

In each training session, the starting and retained teams faced the same held-out deals and opponent assignments. I played each deal twice, swapping which player controlled each initial hand while preserving draw order. During the final tests, the models chose their highest-scoring legal moves with exploration and solver assistance disabled. The held-out games were separate from stage selection.

## Results

| Training session | Games per team | Starting team | Retained team | Win rate gain |
| --- | ---: | ---: | ---: | ---: |
| 14 November 2026 | 10,000 | 6,461 wins (64.61%) | 6,796 wins (67.96%) | +3.35 percentage points |
| 19 November 2026 | 20,000 | 13,473 wins (67.365%) | 14,111 wins (70.555%) | +3.19 percentage points |

The approximate paired 95% confidence intervals for the gains were +2.16 to +4.54 percentage points and +2.40 to +3.98 percentage points, respectively. Each deal contributes one comparison across its two hand assignments.

I used the 14 November retained checkpoints to initialize the 19 November session. In the second session I doubled fresh training games per round from 10,000 to 20,000 and increased the stage matchup size from 100 to 150 games. Each gain compares a retained team with its own starting team on that session's held-out schedule.

Source code available on request.
