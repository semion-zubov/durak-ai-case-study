# Public data dictionary

All numbers originate from saved experimental JSON records. Empty cells mean missing/not applicable, with no interpolation. Session dates are ISO format. Original runs are zero-based, epochs one-based; global_epoch concatenates sessions for display only. It is not a claim that training batches or loss distributions are identical.

| File | Unit | Main fields |
| --- | --- | --- |
| sessions.csv | session | Run/epoch counts; configured game and championship budgets; seeds; exploration settings |
| training_history.csv | epoch | Run, local and cumulative epoch, global epoch, raw MSE/MAE, actually promoted stage |
| validation_history.csv | run | Final retained-team validation games, wins/draws/losses, win rate, mean reward, promotion |
| epoch_validation.csv | epoch | Epoch-aligned retained-team validation performance; no validation prediction loss |
| stage_results.csv | stage × epoch | Matchup counts/win rate, paired mean reward, saved reward CI, qualified, actually promoted, candidate/baseline decision counts |
| evaluation_results.csv | team × session | Held-out starting/retained game counts, win rates and reward |
| paired_outcomes.csv | held-out deal | Two ordered game outcomes for each team: 1 win, 0 draw, -1 loss; unswapped then swapped |
| decision_errors.csv | training run | Collected games, solver-covered decisions, mistaken decisions, mistake rate %, better-action examples |
| opponent_results.csv | opponent type × evaluation | Collection/validation/test counts, outcomes, win rates and rewards; run empty for final test |
| head_to_head.csv | available promotion event | Recorded candidate/retained assembled-team head-to-head monitoring; absent events are not zero results |
| stage_summary.csv | stage × session | Attempts, qualifications, actual promotions, promotion frequency, descriptive average paired reward |
| provenance.json | source pair | Content hashes, Markdown checks, pairing-verification statement; no raw paths |
| schedule_overlap.json | cross-session comparison | Verified aggregate overlap counts and schedule hashes; private states and opponent identities are excluded |

Generated `reports/opponent_improvements.csv` contains starting/retained win rates, signed percentage-point gains, additional wins, signed contributions to total additional wins, and games per team. Contributions are missing if total additional wins are zero. No subgroup paired confidence intervals are estimated.

`paired_mean_reward` and its saved CIs use game reward units (-1 loss, 0 draw, +1 win), not percentage points. Final test confidence intervals use differences in win indicators and are expressed in percentage points. `qualified` is not identical to `promoted`.

`candidate_decisions` and `baseline_decisions` count stage matchup decisions; they are not stage mistakes. `better_action_examples` counts better solver-labelled alternatives, not mistaken states. Phase-specific mistake counts are unavailable.

Pair identity was established from the original evaluator's schedule loop and benchmark documentation. JSON contains ordered outcomes but no deal identifiers. Public `deal` values are positional identifiers, not original private game states. Saved private schedules were subsequently inspected: the smaller test schedule is an exact prefix of the larger one for initial states, draw piles, opponent-type and model-slot labels, and seeds. Opponent slot labels do not establish equal opponent weights. Sessions must not be assumed independent. No private opponent checkpoint identities are included.
