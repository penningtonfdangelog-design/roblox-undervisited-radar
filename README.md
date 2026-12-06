[![make.fun · u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4](https://make.fun/badge/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4.svg)](https://make.fun/bounty/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4?utm_source=github&utm_medium=readme&utm_campaign=u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4)
[![rank](https://make.fun/badge/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4/penningtonfdangelog-design/roblox-undervisited-radar/rank.svg)](https://make.fun/bounty/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4/leaderboard?utm_source=github&utm_medium=readme&utm_campaign=u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4)
[![reward](https://make.fun/badge/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4/penningtonfdangelog-design/roblox-undervisited-radar/reward.svg)](https://make.fun/bounty/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4?utm_source=github&utm_medium=readme&utm_campaign=u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4)

# Undervisited Radar: Rank the Next Roblox Breakout

Entry for [make.fun's "Undervisited Radar: Rank the Next Roblox Breakout" bounty](https://make.fun/bounty/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4)
($500 total prize, $151 for 1st place).

## Approach

A small ensemble fitted offline on the 12 public practice snapshots:
a logistic breakout classifier blended with a ridge regressor on log
30-day outcome. Features per eligible game (under 25,000 visits):

- level (median/mean of recent days, fitted level) and robust log-growth
  slope with the single spike day excluded, shrunk for short histories;
- 30-day visit projections under growth slopes decaying at several rates;
- quality signals: favorites rate and average session length, interacted
  with growth and new-launch status;
- spike shape (peak vs typical day, last day vs peak, residual noise);
- platform drift, estimated as the median growth slope of established
  games, as one of the model's features.

Two decisions sit on top of the ranking. First, whether to abstain:
some weeks nothing breaks out at all, and then an empty list is the
right answer. No single drift estimate identifies those weeks reliably,
so the entry averages seven standardised signals — the established
games' median, mean and winsorised-mean slope, the median slope of all
games at least two weeks old, the share of established games still
growing, and the sum and maximum of the model's breakout probabilities
— each centred between the practice set's dead-week and quiet-week
means. If the average leans clearly dead, it returns an empty list.
Second, how many picks to list: the summed breakout probabilities are
the expected number of breakouts, so it lists that many games, rounded
and clamped to between 1 and 10, rather than padding quiet weeks with
long shots that only dilute the score.

On the practice set this keeps empty lists on all three no-breakout
weeks, and in bootstrap validation that perturbs each snapshot's
platform drift it scores consistently above the earlier single-drift
abstention rule and drift-mapped pick count.

## Run it

```sh
python3 main.py            # reads /input/*.in, writes /output/*.out
python3 main.py in.json out.json
```

Python 3.13, standard library only, deterministic.
