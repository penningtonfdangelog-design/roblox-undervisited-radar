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
  games. Drift separates dead weeks (abstain with an empty list) from
  quiet, normal and viral weeks, and sets the expected breakout count
  used to choose how many picks to list by expected DCG-style score.

Leave-one-snapshot-out on the practice set: mean score about 0.70,
including empty lists on all three no-breakout weeks.

## Run it

```sh
python3 main.py            # reads /input/*.in, writes /output/*.out
python3 main.py in.json out.json
```

Python 3.13, standard library only, deterministic.
