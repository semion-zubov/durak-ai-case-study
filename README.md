![Durak AI](./durak-banner.png)

# Durak AI | Decision-Making Under Uncertainty

A two-player card game AI combining neural networks, game tree search and simulation-based training to make decisions under imperfect information.

**Python · PyTorch · Neural Networks · Minimax · Statistical Evaluation**

---

## Key Results

| Metric | Result |
|---|---:|
| Final win rate | **70.56%** |
| Held-out evaluation games | 20,000 |
| Simulated training games | 300,000 |
| Specialised neural networks | 8 |
| Final session improvement | +3.19 percentage points |
| 95% confidence interval for improvement | +2.40 to +3.98 pp |
| Solver assistance during evaluation | Disabled |

---

## Overview

I built a two-player Durak game engine in Python and trained a PyTorch agent to evaluate legal moves across different phases of the game.

Durak presents an interesting machine learning challenge because the available information changes throughout the game.

Initially, both the opponent's hand and the draw pile are hidden. Once the draw pile is exhausted, the opponent's remaining cards can be deduced from the cards held, played and discarded.

This creates a transition from imperfect to perfect information within a single game.

---

## Model Architecture

The agent consists of eight specialised feed-forward neural networks, corresponding to four decision phases and two draw-pile states.

| Decision phase | Draw pile available | Draw pile empty |
|---|:---:|:---:|
| Phase 1 | Model 1 | Model 2 |
| Phase 2 | Model 3 | Model 4 |
| Phase 3 | Model 5 | Model 6 |
| Phase 4 | Model 7 | Model 8 |

Each model evaluates legal state-action pairs using features such as:

- Card strength
- Current table configuration
- Known opponent cards
- Available game information

During evaluation, the agent selects the highest-scoring legal move.

---

## Training Methodology

Training data was generated through simulated games against a mixture of opponents:

- Heuristic agents
- Simple rule-based agents
- Random agents
- Frozen PyTorch agents

A memoised minimax solver supplied training labels for small endgames.

To evaluate a candidate stage model, I integrated it into eight different teammate lineups and compared its performance with the current version of that stage.

All other stage models remained fixed within each matchup, allowing the contribution of an individual model to be evaluated under controlled conditions.

---

## Evaluation Methodology

I used a paired evaluation approach to reduce the influence of initial card distribution and opponent selection.

- Identical held-out deals for both model teams
- Identical opponent assignments
- Each deal played twice with initial hands swapped
- Preserved draw order
- Exploration disabled
- Minimax solver disabled
- Evaluation games kept separate from model selection

Each deal contributed one paired comparison across its two hand assignments.

---

## Experimental Results

| Training session | Games per team | Starting team | Retained team | Improvement |
|---|---:|---:|---:|---:|
| 14 Nov 2026 | 10,000 | 64.61% | 67.96% | +3.35 pp |
| 19 Nov 2026 | 20,000 | 67.365% | 70.555% | +3.19 pp |

### Statistical Confidence

| Training session | Win rate gain | Paired 95% confidence interval |
|---|---:|---:|
| 14 Nov 2026 | +3.35 pp | +2.16 to +4.54 pp |
| 19 Nov 2026 | +3.19 pp | +2.40 to +3.98 pp |

*pp = percentage points. Confidence intervals are approximate.*

The retained checkpoints from 14 November were used to initialise the training session on 19 November.

During the second session, I increased:

- Fresh training games per round from 10,000 to 20,000
- Stage matchup size from 100 to 150 games

Each improvement compares the retained team with its own starting team on the same held-out evaluation schedule.

---

## Technical Challenges

- Decision-making under imperfect information
- State-action feature engineering
- Training specialised neural networks across multiple game phases
- Generating accurate endgame labels using minimax
- Evaluating individual models within a multi-model system
- Reducing evaluation variance through paired comparisons
- Separating model selection from final performance evaluation

---

## Technical Stack

| Area | Technologies and Methods |
|---|---|
| Programming | Python |
| Deep Learning | PyTorch |
| Model Architecture | Feed-forward Neural Networks |
| Game Theory | Minimax, Memoisation |
| Decision-Making | State-Action Evaluation |
| Model Selection | Controlled Matchups |
| Statistical Evaluation | Paired Comparisons, Confidence Intervals |

---

## Source Code

The implementation and trained models are currently private.

This repository documents the model architecture, training methodology, evaluation protocol and experimental results.

---

## Author

**Semion Zubov**

Python Engineer | Machine Learning | Algorithm Development

[LinkedIn](https://www.linkedin.com/in/semion-zubov/) · [GitHub](https://github.com/semion-zubov)
