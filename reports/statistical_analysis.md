# Statistical analysis

## Observed held-out improvements

| Session | Retained win % | Starting win % | Gain (pp) |
| --- | --- | --- | --- |
| 2026-11-14 | 67.96 | 64.61 | 3.35 |
| 2026-11-19 | 70.555 | 67.365 | 3.19 |

| Session | Paired deals | Gain (pp) | Sample SD (pp) | SE (pp) | Lower 95% (pp) | Upper 95% (pp) |
| --- | --- | --- | --- | --- | --- | --- |
| 2026-11-14 | 5000 | 3.35 | 42.856094 | 0.606077 | 2.16209 | 4.53791 |
| 2026-11-19 | 10000 | 3.19 | 40.080975 | 0.40081 | 2.404413 | 3.975587 |

Win rates use completed games; these saved test records contain no unfinished games. A draw or loss contributes zero to the win indicator.

## Pairing and uncertainty

Both teams used an identical fixed held-out deal/opponent schedule within each session. The evaluator appends the unswapped game followed by the swapped game for each deal, preserving draw order. Consecutive outcome pairs were verified against that evaluator and the repository protocol description. Raw JSON does not contain deal IDs or opponent-assignment IDs; pairing cannot be independently re-established from outcomes alone. The sanitised deal index preserves the verified ordering.

For each deal, average the two differences between retained and starting win indicators, then multiply by 100. Sample SD uses ddof=1; SE = SD / sqrt(number of deals). The reported interval is mean ± 1.96 × SE. Both intervals exclude zero under this protocol. A 95% confidence procedure covers the fixed-comparison population improvement in approximately 95% of repeated independent samples under its assumptions; it is not a 95% probability statement about this realised interval.

Intervals describe paired improvements, not absolute team win rates. Independence is assumed between sampled deals; pairing handles dependence between the two games within a deal. Fixed teams and opponent mixture are treated as given: training-seed variability, opponent-population uncertainty, and model-selection uncertainty are not included.

The second session has more paired deals and a different observed SD. SE depends on both quantities; its narrower interval is not evidence that the second training procedure is superior. Interval overlap alone is not a formal between-session test.

## Training, validation and stage selection

| session | epochs | promotions |
| --- | --- | --- |
| 2026-11-14 | 21 | 7 |
| 2026-11-19 | 19 | 7 |

Each run introduces a fresh collected game batch; unsuccessful epochs reuse that batch. Learner weights and optimizer progress persist within the original session. A qualified stage has a positive approximate paired reward interval; at most one qualified stage is promoted. The retained team changes only at actual promotions. Repeated stage comparisons and choosing the strongest qualified stage create selection optimism; nominal stage CIs are not simultaneous multiple-comparison guarantees.

Training MSE/MAE measure prediction error on the current batch, not generalisation. Do not interpret jumps between fresh batches as convergence or divergence. Retained-team validation is monitoring on a reused schedule and does not veto a qualified promotion. Final held-out tests are separate from those selection comparisons; they were not used for promotion according to the recorded protocol.

## Recorded experiment budgets

| session | runs | epochs | training_games | validation_games | test_games_per_team | championship_games_per_epoch |
| --- | --- | --- | --- | --- | --- | --- |
| 2026-11-14 | 10 | 21 | 100000 | 2000 | 10000 | 6400 |
| 2026-11-19 | 10 | 19 | 200000 | 2000 | 20000 | 9600 |

Training games are summed across fresh run collections, not multiplied by epochs. Championship budget is per evaluated epoch; final-test games are per team. These counts do not measure wall-clock efficiency.

## Stage promotion summary

| Session | Specialisation | Attempts | Qualified | Promoted | Average paired reward | Promotion frequency |
| --- | --- | --- | --- | --- | --- | --- |
| 2026-11-14 | Attack · deck present | 21 | 1 | 1 | 0.01125 | 0.047619 |
| 2026-11-14 | Defend or take · deck present | 21 | 3 | 2 | 0.031667 | 0.095238 |
| 2026-11-14 | Throw after defence · deck present | 21 | 0 | 0 | -0.04875 | 0.0 |
| 2026-11-14 | Throw after take · deck present | 21 | 0 | 0 | 0.00256 | 0.0 |
| 2026-11-14 | Attack · deck empty | 21 | 2 | 2 | 0.01 | 0.095238 |
| 2026-11-14 | Defend or take · deck empty | 21 | 0 | 0 | 0.002976 | 0.0 |
| 2026-11-14 | Throw after defence · deck empty | 21 | 1 | 1 | 0.002976 | 0.047619 |
| 2026-11-14 | Throw after take · deck empty | 21 | 1 | 1 | 0.002857 | 0.047619 |
| 2026-11-19 | Attack · deck present | 19 | 1 | 1 | -0.013246 | 0.052632 |
| 2026-11-19 | Defend or take · deck present | 19 | 1 | 1 | -0.009649 | 0.052632 |
| 2026-11-19 | Throw after defence · deck present | 19 | 0 | 0 | -0.020439 | 0.0 |
| 2026-11-19 | Throw after take · deck present | 19 | 1 | 1 | 0.005439 | 0.052632 |
| 2026-11-19 | Attack · deck empty | 19 | 1 | 1 | 0.006491 | 0.052632 |
| 2026-11-19 | Defend or take · deck empty | 19 | 2 | 2 | 0.008333 | 0.105263 |
| 2026-11-19 | Throw after defence · deck empty | 19 | 1 | 0 | 0.004825 | 0.0 |
| 2026-11-19 | Throw after take · deck empty | 19 | 1 | 1 | 0.001316 | 0.052632 |

Attempts count every recorded stage comparison, including repeats within a run. Promotion frequency is actual promotions / attempts, not qualifications / attempts. The eight stages are tested each epoch, but at most one is promoted.

## Sequential-session interpretation

The retained eight checkpoints from 14 November initialised the 19 November session. This is a continuation, not an independent training replicate. Direct schedule inspection supersedes the earlier uncertainty about test overlap; the shared prefix and changed opponent weights must be considered when interpreting different headline rates.

## Evaluation schedule overlap

Saved schedule inspection compared 5,000 deals. Identical initial states: 5,000; identical draw-pile orders: 5,000; matching opponent-type labels: 5,000; matching model-slot labels: 5,000; matching game seeds: 5,000. Outcome agreement at the shared positions is 84.6%. These sessions reuse a complete test-schedule prefix. Matching model-slot labels do not imply matching opponent weights: 0 of 4 frozen opponent teams were byte-identical across sessions. The retained-to-starting focal-team hand-off was byte-identical for all eight networks. The same seeded generation sequence creates deals independently of requested total count; increasing that count preserves the prefix. Opponent-slot sampling also retains the prefix when slot ordering is unchanged, as the saved schedules confirm here. This verifies shared evaluation inputs, not independent samples between sessions. Opponent-weight changes affect model-opponent games, but some non-model-opponent outcomes differ too. The stored records do not isolate every source of residual difference (including as-run implementation, policy execution or numeric/tie behaviour); no single causal explanation is established. Only aggregate overlap counts and provenance hashes are public; game states, draw orders, source code and opponent weights remain private.

The later session changes both fresh-game volume and championship evaluation budget. No controlled experiment isolates the causal effect of more data. The two session gains cannot establish that either training procedure is statistically superior.

## Decision errors

The denominator is the number of unique collection decision states for which solver-labelled actions were available, counted within each game. A mistaken decision has at least one solver-evaluated alternative strictly better than the chosen action. better_action_examples counts alternative action examples and can exceed mistaken decisions. Coverage is primarily solver-covered endgame collection, with training exploration; it is not all decisions or held-out test error. The data does not attribute mistakes to individual networks.

## Opponents and external validity

The configured collection mixture contains heuristic, frozen model teams, simple and random opponents. Realised proportions vary and are reported in opponent_results.csv. Test aggregates support opponent-stratified win rates, but the JSON lacks per-deal opponent assignments for subgroup paired intervals. Results apply to these fixed schedules and opponent mixtures, not arbitrary opponents, game variants or deployment conditions.

Only two selected training sessions and one seed per session are available. Earlier experiment-selection history is not recorded here; potential reporting/selection bias remains. Better evidence requires independent repeated training seeds, additional opponent populations and preregistered held-out comparisons.

## Improvement by opponent type

| session | Opponent type | Games per team | Starting win % | Retained win % | Gain (pp) | Additional wins | Contribution (%) |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 2026-11-14 | Heuristic | 5070 | 69.60552 | 73.57002 | 3.9645 | 201 | 60.0 |
| 2026-11-14 | Frozen model teams | 3068 | 49.73924 | 52.31421 | 2.57497 | 79 | 23.58209 |
| 2026-11-14 | Random | 438 | 99.31507 | 99.54338 | 0.22831 | 1 | 0.29851 |
| 2026-11-14 | Simple | 1424 | 68.1882 | 71.98034 | 3.79213 | 54 | 16.1194 |
| 2026-11-19 | Heuristic | 10128 | 73.44984 | 75.93799 | 2.48815 | 252 | 39.49843 |
| 2026-11-19 | Frozen model teams | 6012 | 50.0998 | 55.78842 | 5.68862 | 342 | 53.60502 |
| 2026-11-19 | Random | 958 | 99.3737 | 99.47808 | 0.10438 | 1 | 0.15674 |
| 2026-11-19 | Simple | 2902 | 71.33012 | 72.81185 | 1.48174 | 43 | 6.73981 |

Contributions divide each signed additional-win count by the session total additional wins. They sum to 100% when the total is nonzero; negative contributions and values above 100% are possible. A zero total gives an undefined (missing) contribution. These are aggregate point estimates, without subgroup paired confidence intervals. Public outcome rows lack opponent labels even though assignments were inspected privately.

![Opponent-specific improvements](../figures/opponent_improvement.png)

## Supplementary figures

![Validation monitoring](../figures/validation_performance.png)

![Stage reward heatmaps](../figures/stage_performance.png)

![Stage selection summary](../figures/stage_summary.png)

![Solver-covered collection errors](../figures/decision_errors.png)

![Absolute opponent win rates](../figures/opponent_performance.png)

## Supported analyses and missing records

| Analysis | Support | Evidence / records needed |
| --- | --- | --- |
| Validation loss per epoch | Not supported | Epoch records contain retained-team win rate and reward, not validation MSE/MAE. Need held-out target/prediction losses. |
| Individual opponent types | Supported | Training, validation and final test aggregate games, outcomes and rewards by four opponent types. Per-deal opponent labels are absent from JSON, preventing opponent-specific paired CIs. |
| Performance by decision phase | Partially supported | Stage championships provide phase-specific paired reward, qualification and promotion. Need labelled decisions/outcomes for standalone phase accuracy. |
| Early-game versus endgame | Partially supported | Stage identifiers distinguish deck-present and deck-empty comparisons; not equivalent to independent full-game policies or per-phase test errors. |
| Promotion stability | Partially supported | Chronological qualifications and promotions are recorded. Need repeated independent seeds/schedules and rollback evaluations for robust stability claims. |
| Training efficiency | Partially supported | Games per batch, epoch counts and championship budgets are recorded. Wall-clock time, hardware and per-stage batch sizes are not. |
| Decision error reduction | Partially supported | Solver-covered collection counts are available per run. Fresh trajectories, exploration and changing coverage preclude controlled before/after generalisation claims. |
| Head-to-head validation | Supported | Available for promotion events; absent elsewhere. Selection-dependent and not the independent final test. |
| Training loss vs validation performance | Partially supported | Epoch-aligned records permit descriptive inspection. Reused validation schedules and fresh training batches confound causal interpretation; no independent convergence claim. |
| Mistakes by individual model | Not supported | No stage-labelled mistaken-decision counts. Stage candidate_decisions and better-action examples are not per-model errors. |
| Recalculate stage reward CIs | Not supported | Saved aggregate intervals are available, but underlying stage per-deal rewards are absent in these JSONs. |

Missing observations remain empty CSV cells or absent records; none are interpolated or synthesised. Head-to-head rows only exist where recorded. Optional bootstrap analysis was not performed; the published intervals use the requested normal approximation.

## Reproducibility and provenance

Numerical results above are regenerated from sanitised CSVs. provenance.json records hashes of the privately read JSON/Markdown sources and the number of successful Markdown checks. The public package intentionally cannot reconstruct game-engine evaluations, weights or raw training. It reproduces analysis of the saved observations only.
