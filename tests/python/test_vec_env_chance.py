"""VecEnv chance events (``chance_outcomes``): every outcome with the engine's exact odds.

A step's events are checked against an independent replay in Python: a copy of the env's
game (random stream included) plays the same action and the forced moves after it, and at
every chance action the outcomes are enumerated from the public rules (the balanced dice's
``roll_probabilities``, the cards left in the deck, the victim's hand), each executed as a
replay and encoded.
"""

from __future__ import annotations

from collections import defaultdict

import numpy as np
import pytest

import cppanatron as cpp

ROLL, CARD, STEAL = 0, 1, 2
FR = dict(dice_mode=cpp.DiceMode.BALANCED, friendly_robber=True, vps_to_win=15, discard_limit=9)


def make(rules: dict | None = None, *, num_envs: int = 4, seed: int = 1, seats=None, turn_limit: int = 1000,
         num_players: int = 2, **kwargs):
    scenario = cpp.Scenario(num_players=num_players, rules=cpp.GameRules(**(FR if rules is None else rules)),
                            seats=seats, turn_limit=turn_limit)
    env = cpp.VecEnv([scenario], num_envs=num_envs, seed=seed, level=cpp.InfoLevel.FULL, **kwargs)
    buffers = env.allocate()
    env.reset()
    return env, buffers


def sample_actions(env, buffers, rng) -> None:
    offset, (size,) = env.encoder.layout()["action_mask"]
    mask = buffers["observations"][:, offset: offset + size]
    buffers["actions"][:] = np.argmax(np.where(mask > 0, rng.random(mask.shape), -1.0), axis=1)


def copy_rows(env) -> dict:
    return {name: np.array(array) for name, array in env.chance_rows().items()}


def key_of(encoder, game) -> bytes | tuple:
    """What an outcome row shows: the result if the game is over, else the encoded row."""
    if game.winning_color is not None:
        return ("won", game.winning_player_index)
    return encoder.encode(game, game.current_player_index).tobytes()


def outcomes_of(game, action) -> list[tuple[float, object]] | None:
    """(odds, game after) for every outcome of a chance action, from the rules; None for others."""
    kind = action.action_type
    seat = list(game.colors).index(action.color)
    out = []
    if kind == cpp.ActionType.ROLL:
        for total, probability in zip(range(2, 13), game.roll_probabilities(seat)):
            if probability <= 0.0:
                continue
            if game.dice_mode == cpp.DiceMode.BALANCED:
                dice = tuple(game.balanced_dice.card_for_total(total))
            else:
                dice = (1, total - 1) if total <= 7 else (6, total - 6)
            after = game.copy()
            after.execute(action, dice=dice)
            out.append((probability, after))
        return out
    if kind == cpp.ActionType.BUY_DEVELOPMENT_CARD:
        left = np.array(game.rules.development_deck)
        for color in game.colors:
            player = game.player(color)
            left = left - np.array(player.development_cards) - np.array(player.played_development_cards)
        assert left.sum() == game.development_cards_remaining
        for card, count in zip(cpp.DevelopmentCard.__members__.values(), left):
            if count > 0:
                after = game.copy()
                after.execute(action, development_card=card)
                out.append((count / left.sum(), after))
        return out
    if kind == cpp.ActionType.MOVE_ROBBER and action.value[1] is not None:
        hand = np.array(game.player(action.value[1]).resources)
        if hand.sum() == 0:
            return None
        for resource, count in zip(cpp.Resource.__members__.values(), hand):
            if count > 0:
                after = game.copy()
                after.execute(action, stolen_resource=resource)
                out.append((count / hand.sum(), after))
        return out
    return None


KIND = {cpp.ActionType.ROLL: ROLL, cpp.ActionType.BUY_DEVELOPMENT_CARD: CARD, cpp.ActionType.MOVE_ROBBER: STEAL}


def replay_step(env, e: int, index: int, turn_limit: int) -> tuple[list[dict], object, bool]:
    """Replay env ``e``'s next step on a copy of its game: the expected events, the game after,
    and whether the game ended (the env has then started another)."""
    game = env.game(e)
    encoder = env.row_encoder
    learner = [kind == cpp.SeatKind.LEARNER for kind in env.seat_kinds(e)]
    assert all(learner), "the replay plays learner seats only"
    events = []
    action = env.encoder.action_space.decode(game, index)
    while True:
        outcomes = outcomes_of(game, action)
        seat = list(game.colors).index(action.color)
        game.execute(action)  # the copy's random stream is the env's: the same outcome
        if outcomes is not None:
            odds: dict = defaultdict(float)
            for probability, after in outcomes:
                odds[key_of(encoder, after)] += probability
            if len(odds) > 1:
                events.append({"kind": KIND[action.action_type], "seat": seat, "odds": dict(odds),
                               "actual": key_of(encoder, game)})
        if game.winning_color is not None or game.num_turns >= turn_limit:
            return events, game, True
        if len(game.playable_actions) != 1:
            return events, game, False
        action = game.playable_actions[0]


def check_step(env, rows: dict, expected: dict[int, list[dict]]) -> None:
    """The env's gathered events against the replays', in order."""
    flat = [(e, event) for e in sorted(expected) for event in expected[e]]
    assert rows["event_env"].tolist() == [e for e, _ in flat]
    assert rows["event_kind"].tolist() == [event["kind"] for _, event in flat]
    assert rows["event_seat"].tolist() == [event["seat"] for _, event in flat]
    assert (np.diff(rows["event"]) >= 0).all()
    for i, (_, event) in enumerate(flat):
        at = np.flatnonzero(rows["event"] == i)
        assert len(at) >= 2
        assert rows["probability"][at].sum() == pytest.approx(1.0, abs=1e-12)
        assert rows["actual"][at].sum() == 1
        found: dict = defaultdict(float)
        for r in at:
            if rows["winner"][r] >= 0:
                assert rows["observer"][r] == -1 and not rows["observations"][r].any()
                key = ("won", int(rows["winner"][r]))
            else:
                assert rows["observer"][r] >= 0
                key = rows["observations"][r].tobytes()
            found[key] += rows["probability"][r]
            if rows["actual"][r]:
                assert key == event["actual"]
        assert found.keys() == event["odds"].keys()
        for key, probability in event["odds"].items():
            assert found[key] == pytest.approx(probability, abs=1e-12)


def run_checked(env, buffers, steps: int, turn_limit: int = 1000, seed: int = 0) -> dict:
    rng = np.random.default_rng(seed)
    players = env.max_players
    counts = {"events": np.zeros(3, dtype=int), "rows": 0, "won_rows": 0, "ended": 0, "merged": 0}
    for _ in range(steps):
        sample_actions(env, buffers, rng)
        expected, after = {}, {}
        for e in range(env.num_envs):
            seat = env.game(e).current_player_index
            expected[e], game, ended = replay_step(env, e, int(buffers["actions"][e * players + seat]), turn_limit)
            after[e] = None if ended else game
            counts["ended"] += ended
        env.step()
        rows = env.chance_rows()
        check_step(env, rows, expected)
        for e, game in after.items():  # the replay stayed on the env's game
            if game is not None:
                seat = game.current_player_index
                assert np.array_equal(buffers["observations"][e * players + seat], env.row_encoder.encode(game, seat))
        counts["events"] += np.bincount(rows["event_kind"], minlength=3)
        counts["rows"] += len(rows["event"])
        counts["won_rows"] += int((rows["winner"] >= 0).sum())
    return counts


def test_off_by_default_and_refused():
    env, _ = make(num_envs=1)
    assert env.chance_outcomes is False
    with pytest.raises(RuntimeError, match="chance_outcomes is off"):
        env.chance_rows()
    with pytest.raises(ValueError, match="chance_fraction"):
        make(chance_outcomes=True, chance_fraction=0.0)
    with pytest.raises(ValueError, match="chance_fraction"):
        make(chance_outcomes=True, chance_fraction=1.5)


def test_reset_records_nothing():
    env, _ = make(chance_outcomes=True)
    rows = env.chance_rows()
    assert rows["observations"].shape == (0, env.observation_size) and rows["event_env"].shape == (0,)
    assert rows["probability"].dtype == np.float64 and rows["observations"].dtype == np.float32


def test_events_match_the_balanced_dice_the_deck_and_the_hands():
    """Odds sum to 1 and are the balanced dice's own (and the deck's, and the victim's hand's)."""
    env, buffers = make(num_envs=6, seed=11, chance_outcomes=True, num_threads=3)
    counts = run_checked(env, buffers, 500)
    assert counts["events"][ROLL] > 1000 and counts["events"][CARD] > 20 and counts["events"][STEAL] > 10
    assert counts["rows"] > 2 * counts["events"].sum()


def test_events_under_random_dice_with_a_game_ending_draw():
    """2d6 odds; a low target makes victory point cards end games: those rows are the result."""
    env, buffers = make(dict(vps_to_win=3), num_envs=6, seed=5, chance_outcomes=True)
    counts = run_checked(env, buffers, 1200)
    assert counts["ended"] > 20 and counts["won_rows"] > 0 and counts["events"][ROLL] > 500


def test_dice_state_rows_keep_totals_apart():
    env, buffers = make(num_envs=3, seed=2, chance_outcomes=True, dice_state=True)
    plain, plain_buffers = make(num_envs=3, seed=2, chance_outcomes=True)
    rng, rng2 = np.random.default_rng(4), np.random.default_rng(4)
    rolls = merged = 0
    for _ in range(150):
        sample_actions(env, buffers, rng)
        sample_actions(plain, plain_buffers, rng2)
        assert np.array_equal(buffers["actions"], plain_buffers["actions"])
        env.step()
        plain.step()
        with_dice, without = copy_rows(env), copy_rows(plain)
        assert with_dice["event_kind"].tolist() == without["event_kind"].tolist()
        for i in np.flatnonzero(with_dice["event_kind"] == ROLL):
            a = (with_dice["event"] == i).sum()
            b = (without["event"] == i).sum()
            assert a >= b
            rolls += 1
            merged += a > b
    assert rolls > 100 and merged > 20, "without the dice state, totals that pay nobody are one row"
    # and the rows with the dice state pass the replay check too
    run_checked(env, buffers, 150)


def test_recording_does_not_change_the_games_or_depend_on_threads():
    runs = []
    for kwargs in ({}, {"chance_outcomes": True}, {"chance_outcomes": True, "num_threads": 3},
                   {"chance_outcomes": True, "chance_fraction": 0.5}):
        env, buffers = make(num_envs=5, seed=9, **kwargs)
        rng = np.random.default_rng(1)
        trace, chance = [], []
        for _ in range(300):
            sample_actions(env, buffers, rng)
            env.step()
            trace.append((buffers["observations"].copy(), buffers["rewards"].copy(), buffers["terminals"].copy()))
            if kwargs:
                chance.append(copy_rows(env))
        runs.append((trace, chance))
    for trace, _ in runs[1:]:
        for a, b in zip(runs[0][0], trace):
            assert all(np.array_equal(x, y) for x, y in zip(a, b))
    for a, b in zip(runs[1][1], runs[2][1]):
        assert a.keys() == b.keys() and all(np.array_equal(a[k], b[k]) for k in a)
    # a fraction records a subset of the same events, whole
    full = sum(len(rows["event_env"]) for rows in runs[1][1])
    half = sum(len(rows["event_env"]) for rows in runs[3][1])
    assert 0.4 * full < half < 0.6 * full
    for a, b in zip(runs[1][1], runs[3][1]):
        events = {(int(e), a["observations"][a["event"] == i].tobytes(), a["probability"][a["event"] == i].tobytes())
                  for i, e in enumerate(a["event_env"])}
        for i, e in enumerate(b["event_env"]):
            assert (int(e), b["observations"][b["event"] == i].tobytes(),
                    b["probability"][b["event"] == i].tobytes()) in events


def test_bot_seats_events_are_recorded_too():
    env, buffers = make(num_envs=4, seed=3, seats=["learner", "R"], chance_outcomes=True)
    rng = np.random.default_rng(0)
    seats = set()
    for _ in range(200):
        sample_actions(env, buffers, rng)
        env.step()
        rows = env.chance_rows()
        for i, e in enumerate(rows["event_env"]):
            kinds = env.seat_kinds(int(e))
            seats.add(kinds[int(rows["event_seat"][i])] == cpp.SeatKind.LEARNER)
            at = np.flatnonzero(rows["event"] == i)
            assert rows["probability"][at].sum() == pytest.approx(1.0, abs=1e-12)
    assert seats == {True, False}


@pytest.mark.parametrize("fraction", [1.0, 0.5])
def test_luck_is_mean_zero_under_the_engines_own_chance(fraction):
    """For any valuation of the outcome rows, (value of the outcome that happened) minus (the
    odds-weighted mean) averages to zero over events the engine itself drew."""
    env, buffers = make(num_envs=64, seed=21, chance_outcomes=True, chance_fraction=fraction, num_threads=4)
    rng = np.random.default_rng(3)
    weights = np.random.default_rng(8).normal(size=env.observation_size) / 8.0
    offset, shape = env.encoder.layout()["players"]
    names = env.encoder.feature_names()["players"]
    hand = offset + names.index("hand_size")
    luck = {ROLL: [], CARD: [], STEAL: []}
    naive = []
    for _ in range(400):
        sample_actions(env, buffers, rng)
        env.step()
        rows = env.chance_rows()
        if not len(rows["event_env"]):
            continue
        obs = rows["observations"]
        # an arbitrary critic, and one that likes the mover's hand (what a roll pays shows there)
        values = np.stack([0.5 + 0.5 * np.sin(obs @ weights), obs[:, hand] * 4.0], axis=1)
        values[rows["winner"] >= 0] = 1.0
        events = len(rows["event_env"])
        term = values * (rows["actual"].astype(np.float64) - rows["probability"])[:, None]
        per_event = np.zeros((events, 2))
        np.add.at(per_event, rows["event"], term)
        # the same with uniform odds over an event's rows: not mean zero (the test has power)
        sizes = np.bincount(rows["event"], minlength=events)[rows["event"]]
        uniform = np.zeros((events, 2))
        np.add.at(uniform, rows["event"], values * (rows["actual"] - 1.0 / sizes)[:, None])
        for kind in luck:
            luck[kind].append(per_event[rows["event_kind"] == kind])
        naive.append(uniform[rows["event_kind"] == ROLL])
    for kind, parts in luck.items():
        sample = np.concatenate(parts)
        assert len(sample) > (2000 if kind == ROLL else 100) * fraction
        mean, error = sample.mean(axis=0), sample.std(axis=0, ddof=1) / np.sqrt(len(sample))
        # not trivially zero (a card bought or stolen leaves the mover's hand size the same)
        assert sample[:, 0].std() > 1e-3 and (kind != ROLL or sample[:, 1].std() > 1e-3)
        assert (np.abs(mean) < 4.0 * error).all(), (kind, mean, error)
    sample = np.concatenate(naive)
    mean, error = sample.mean(axis=0), sample.std(axis=0, ddof=1) / np.sqrt(len(sample))
    assert (np.abs(mean) > 6.0 * error).any(), "uniform odds should show a bias"
