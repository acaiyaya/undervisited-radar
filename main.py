"""Rank Roblox games by their chance of reaching 100,000 visits in 30 days."""

import json
import sys
from math import exp, expm1, isfinite, log, log1p, sqrt
from pathlib import Path
from statistics import median

ELIGIBLE = 25_000
TARGET = 100_000
EMPTY = '{"ranked":[]}\n'

# Growth projection, then launch forecast.
MATURE = (0.6246525, 0.7057329, 0.3803773, 0.03639037, 0.02287494, -0.009167554,
          0.62, 0.15, 0.04613815)
LAUNCH = (0.6620919, 4.719521, 0.4468349, 0.4957605, 0.55, 2.909938, 1788.286,
          0.7876147, 0.13, 25, 0.2)
COUNTS = (0.6831866, 0.9893711, 0.07878262, 1, 10, 0.01743492, 2)
COLD_DRIFT = -0.014


def clip(value, low, high):
    return max(low, min(high, value))


def sigmoid(value):
    return 1.0 / (1.0 + exp(-clip(value, -60.0, 60.0)))


def trend(daily):
    """Fit log daily traffic and measure the scatter around the trend."""
    count = len(daily)
    if count < 2:
        return 0.0, 0.0
    midpoint = (count - 1) / 2
    values = [log1p(value) for value in daily]
    mean = sum(values) / count
    slope = (12 * sum((i - midpoint) * value for i, value in enumerate(values))
             / (count * (count * count - 1)))
    residual = sum((value - mean - slope * (i - midpoint)) ** 2
                   for i, value in enumerate(values))
    return slope, sqrt(residual / count)


def snapshot_features(snapshot):
    games = snapshot["games"]
    if not isinstance(games, list):
        raise ValueError("games must be an array")
    eligible, established, seen = [], [], set()
    for game in games:
        ident = game["id"]
        visits = game["visits"]
        age = game["days_since_release"]
        daily = game["daily_visits"]
        if (not isinstance(ident, str) or ident in seen or type(visits) is not int
                or visits < 0 or type(age) is not int or age < 1
                or not isinstance(daily, list)
                or any(type(n) is not int or n < 0 for n in daily)):
            raise ValueError("invalid game record")
        seen.add(ident)
        daily = daily[-min(age, 14):]
        if visits >= ELIGIBLE:
            if len(daily) >= 7 and sum(n > 0 for n in daily) >= 4:
                established.append(trend(daily)[0])
            continue
        share = game["favorites"] / max(1, visits)
        session = game["avg_session_min"]
        if not 0 <= share <= 1 or not isfinite(session) or session < 0:
            raise ValueError("invalid engagement")
        eligible.append((ident, visits, age, daily, share, session))

    # A few large titles can move independently of the platform.
    drift = median(established) if len(established) >= 5 else 0.0
    if not eligible:
        return drift, []
    base_share = max(0.03, median(game[4] for game in eligible))
    base_session = max(8, median(game[5] for game in eligible))
    rows = []
    for ident, visits, age, daily, share, session in eligible:
        positive = [n for n in daily if n]
        if not positive:
            continue
        peak = max(daily)
        other_days = sorted(daily)[:-1]
        faded = len(daily) >= 2 and daily[-1] < 0.6 * peak and peak > 3 * median(other_days)
        jump = max(((n + 1) / (max(daily[i - 3:i]) + 1)
                    for i, n in enumerate(daily) if i >= 3), default=1.0)
        if faded or jump > 3:
            continue

        recent = daily[-7:]
        short, _ = trend(recent)
        long, rough = trend(daily)
        if len(positive) >= 3:
            a, b, c = positive[-3:]
            level = (a + 2 * b + 3 * c) / 6
        else:
            level = positive[-1]
        volume = log(level / (TARGET - visits))
        favorites = log((share + 0.015) / (base_share + 0.015))
        sessions = log((session + 4) / (base_session + 4))
        rows.append((ident, (age, volume, favorites, sessions, short, long, rough,
                            sum(n > 0 for n in recent), daily[0])))
    return drift, rows


def probability(row, drift, mature, launch):
    age, volume, favorites, sessions, short, long, rough, observed, first = row
    long_weight, gain, saturation, favorite, session, decay, scale, noise, gate = mature
    (level_weight, intercept, width, launch_fav, launch_session, momentum,
     opening, penalty, age_penalty, launch_drift, early_fav) = launch
    cold = clip((drift + 0.011) / 0.010, -3.0, 0.0)
    growth = (1 - long_weight) * short + long_weight * long

    if age <= 4 or observed < 4:
        upswing = clip(growth - drift, -0.15, 0.40) if age >= 4 else 0.0
        large_start = log1p((first / opening) ** 6)
        score = (level_weight * (volume + log(1000)) + intercept - log(1000)
                 + launch_fav * favorites + launch_session * sessions
                 + early_fav * favorites * (age <= 3) + launch_drift * min(drift, 0.028)
                 + momentum * upswing - penalty * large_start
                 - age_penalty * age * (age > 1) + 1.3 * cold)
        log_odds = score / width
        if 2 <= age <= 4 and -0.002 <= drift < 0.014:
            log_odds -= 0.14
        return sigmoid(log_odds)

    slope = drift + gain * (growth - drift) * observed / (observed + 3)
    if slope > 0:
        slope /= 1 + slope / saturation
    rate = (log1p(clip(slope, -0.05, 0.35)) + favorite * favorites + session * sessions
            - decay - noise * max(rough - 0.17, 0.0) * 0.03)
    multiplier = exp(rate) * expm1(30 * rate) / expm1(rate) if abs(rate) > 1e-10 else 30.0
    forecast = (volume + log(multiplier)) / scale + 12 * drift + 1.8 * cold
    gate = sigmoid((growth - drift - gate) * 65)
    return sigmoid(forecast) * (0.04 + 0.96 * gate)


def select(drift, rows, mature=MATURE, launch=LAUNCH, counts=COUNTS):
    offset, weight, floor, power, drift_weight, viral, quiet_limit = counts
    ranked = [(ident, probability(row, drift, mature, launch), row) for ident, row in rows]
    ranked.sort(key=lambda pick: (-pick[1], pick[0]))
    if drift > viral:
        return [ident for ident, _, _ in ranked[:10]]
    if drift < COLD_DRIFT:
        # A cold-week pick needs a sustained climb on both timescales.
        for ident, chance, row in ranked:
            short, long, rough, observed = row[4:8]
            required = 0.19 + 2 * max(0, rough - 0.10)
            if observed == 7 and min(short, long) >= 0.11 and chance >= required:
                return [ident]
        return []
    if not ranked or ranked[0][1] < 0.14:
        return []

    total = sum(chance ** power for _, chance, _ in ranked if chance > floor)
    count = min(10, round(offset + weight * total + drift_weight * drift))
    lead = ranked[0][1]
    if drift < -0.002:
        # Keep a third pick when the leading candidates are closely matched.
        if quiet_limit == 2 and len(ranked) >= 3 and lead < 0.53 and ranked[2][1] > 0.72 * lead:
            quiet_limit = 3
        count = min(count, quiet_limit)
    else:
        count = min(count, 8)
    if len(ranked) > 1 and ranked[1][1] < min(0.22, 0.34 * lead):
        count = min(count, 1)
    return [ident for ident, chance, _ in ranked[:max(0, count)] if chance > floor]


def answer(read):
    try:
        drift, rows = snapshot_features(json.loads(read()))
        return json.dumps({"ranked": select(drift, rows)}, separators=(",", ":")) + "\n"
    except Exception:
        return EMPTY


def main():
    try:
        source, destination = (map(Path, sys.argv[1:]) if len(sys.argv) == 3
                               else (Path("/input"), Path("/output")))
        paths = sorted(source.glob("*.in"))
        if not paths:
            sys.stdout.write(answer(sys.stdin.read))
            return
        destination.mkdir(parents=True, exist_ok=True)
        for path in paths:
            result = answer(lambda: path.read_text(encoding="utf-8"))
            (destination / path.with_suffix(".out").name).write_text(result, encoding="utf-8")
    except Exception:
        # A closed stream or unwritable mount cannot receive an answer.
        return


if __name__ == "__main__":
    main()
