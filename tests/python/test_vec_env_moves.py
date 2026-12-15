"""VecEnv moves (``move_outcomes``): where every legal action of a learner decision leads.

A step's alternatives are checked against an independent replay in Python: for every legal
action index of the position, a copy of the env's game plays it and the forced moves after
it, up to a seat with a choice, the game's end or a chance action, whose outcomes are
enumerated from the public rules (as tests/python/test_vec_env_chance.py does).
"""

from __future__ import annotations

from collections import defaultdict

import numpy as np
import pytest
from test_vec_env_chance import key_of, make, outcomes_of, sample_actions

import cppanatron as cpp

TRUNCATED = ("truncated",)


def is_chance(action) -> bool:
    kind = action.action_type
    return (kind in (cpp.ActionType.ROLL, cpp.ActionType.BUY_DEVELOPMENT_CARD)
            or (kind == cpp.ActionType.MOVE_ROBBER and action.value[1] is not None))


def chance_node(encoder, game, action) -> dict:
    """key -> odds of a chance action's outcomes (one outcome when there is nothing to draw)."""
    outcomes = outcomes_of(game, action)
    if outcomes is None:
        after = game.copy()
        after.execute(action)
        outcomes = [(1.0, after)]
    odds: dict = defaultdict(float)
    for probability, after in outcomes:
        odds[key_of(encoder, after)] += probability
    return dict(odds)


def afterstate(env, e: int, index: int, turn_limit: int) -> dict:
    """key -> odds of the rows the afterstate of action ``index`` in env ``e`` has."""
    game = env.game(e)
    encoder = env.row_encoder
    action = env.encoder.action_space.decode(game, index)
    if is_chance(action):
        return chance_node(encoder, game, action)
    game.execute(action)
    while True:
        if game.winning_color is not None:
            return {key_of(encoder, game): 1.0}
        if game.num_turns >= turn_limit or not game.playable_actions:
            return {TRUNCATED: 1.0}
        if len(game.playable_actions) > 1:
            return {key_of(encoder, game): 1.0}
        forced = game.playable_actions[0]
        if is_chance(forced):
            return chance_node(encoder, game, forced)
        game.execute(forced)


def rows_key(rows: dict, r: int):
    if rows["observer"][r] < 0:
        assert not rows["observations"][r].any()
        return ("won", int(rows["winner"][r])) if rows["winner"][r] >= 0 else TRUNCATED
    assert rows["winner"][r] == -1
    return rows["observations"][r].tobytes()


def same_odds(found: dict, expected: dict) -> None:
    assert found.keys() == expected.keys()
    for key, probability in expected.items():
        assert found[key] == pytest.approx(probability, abs=1e-12)


def legal(env, buffers, row: int) -> list[int]:
    offset, (size,) = env.encoder.layout()["action_mask"]
    return np.flatnonzero(buffers["observations"][row, offset: offset + size] > 0).tolist()


def run_checked(env, buffers, steps: int, turn_limit: int = 1000, seed: int = 0, chance: bool = True) -> dict:
    rng = np.random.default_rng(seed)
    players = env.max_players
    counts = {"moves": 0, "alternatives": 0, "rows": 0, "next": 0, "event": 0, "own": 0, "skipped": 0,
              "truncated": 0, "won": 0, "nodes": 0}
    for _ in range(steps):
        sample_actions(env, buffers, rng)
        expected = {}
        for e in range(env.num_envs):
            kinds = env.seat_kinds(e)
            seat = env.game(e).current_player_index
            if sum(kind == cpp.SeatKind.LEARNER for kind in kinds) < 2:
                counts["skipped"] += 1
                continue
            row = e * players + seat
            indices = legal(env, buffers, row)
            assert len(indices) > 1 and buffers["acting"][row]
            expected[e] = (seat, int(buffers["actions"][row]),
                           {index: afterstate(env, e, index, turn_limit) for index in indices})
        env.step()
        rows = env.move_rows()
        events = env.chance_rows() if chance else None
        assert rows["move_env"].tolist() == sorted(expected)
        assert (np.diff(rows["alt_move"]) >= 0).all() and (np.diff(rows["alternative"]) >= 0).all()
        for m, e in enumerate(rows["move_env"].tolist()):
            seat, played, alternatives = expected[e]
            assert rows["move_seat"][m] == seat
            at = np.flatnonzero(rows["alt_move"] == m)
            assert sorted(rows["alt_action"][at].tolist()) == sorted(alternatives)
            assert rows["alt_actual"][at].tolist() == [0] * (len(at) - 1) + [1]  # the action played is the last
            assert rows["alt_action"][at[-1]] == played
            for alt in at:
                mine = np.flatnonzero(rows["alternative"] == alt)
                source = int(rows["alt_source"][alt])
                want = alternatives[int(rows["alt_action"][alt])]
                found: dict = defaultdict(float)
                if source == -1:
                    assert len(mine) >= 1
                    for r in mine:
                        found[rows_key(rows, r)] += rows["probability"][r]
                    counts["own"] += int(rows["alt_actual"][alt])
                else:
                    assert rows["alt_actual"][alt] and not len(mine)  # the step met the afterstate: no rows
                    if source == -2:  # the env's next decision, in the same game
                        assert not buffers["terminals"][e * players: (e + 1) * players].any()
                        to_move = env.game(e).current_player_index
                        found[buffers["observations"][e * players + to_move].tobytes()] = 1.0
                        counts["next"] += 1
                    else:  # the step's chance event at the afterstate's chance node
                        assert events is not None and events["event_env"][source] == e
                        assert source == np.flatnonzero(events["event_env"] == e)[0]  # the env's first
                        for r in np.flatnonzero(events["event"] == source):
                            key = (("won", int(events["winner"][r])) if events["winner"][r] >= 0
                                   else events["observations"][r].tobytes())
                            found[key] += events["probability"][r]
                        counts["event"] += 1
                same_odds(found, want)
                counts["truncated"] += TRUNCATED in want
                counts["won"] += any(isinstance(key, tuple) and key[0] == "won" for key in want)
                counts["nodes"] += len(want) > 1
            counts["alternatives"] += len(at)
        counts["moves"] += len(rows["move_env"])
        counts["rows"] += len(rows["alternative"])
    return counts


def test_off_by_default_and_refused():
    env, buffers = make()
    assert env.move_outcomes is False
    with pytest.raises(RuntimeError, match="records no moves"):
        env.move_rows()
    env, buffers = make(move_outcomes=True)
    assert env.move_outcomes is True and env.chance_outcomes is False and env.move_seconds < 0.01


def test_reset_records_nothing():
    env, buffers = make(move_outcomes=True, chance_outcomes=True)
    rows = env.move_rows()
    assert {len(array) for array in rows.values()} == {0}
    assert rows["observations"].shape == (0, env.observation_size)


def test_alternatives_match_a_replay():
    env, buffers = make(num_envs=4, seed=2, move_outcomes=True, chance_outcomes=True)
    counts = run_checked(env, buffers, 500)
    assert counts["moves"] == 4 * 500 and counts["skipped"] == 0  # every decision, one move each
    assert counts["alternatives"] > 3 * counts["moves"]
    assert counts["next"] > 300 and counts["event"] > 300 and counts["nodes"] > 1000
    # the action played spends rows only when its chance node is no recorded event (one distinct outcome)
    assert counts["own"] < 0.05 * counts["moves"]
    assert env.move_seconds > 0.0


def test_alternatives_under_random_dice_to_the_games_end():
    rules = dict(dice_mode=cpp.DiceMode.RANDOM, vps_to_win=4, discard_limit=7)
    env, buffers = make(rules, num_envs=4, seed=5, move_outcomes=True, chance_outcomes=True)
    counts = run_checked(env, buffers, 400)
    assert counts["won"] > 10  # an action that wins, or a card that does


def test_the_turn_limit_ends_an_afterstate_without_a_winner():
    env, buffers = make(num_envs=4, seed=6, turn_limit=14, move_outcomes=True, chance_outcomes=True)
    counts = run_checked(env, buffers, 300, turn_limit=14)
    assert counts["truncated"] > 10


def test_without_chance_events_and_with_a_fraction_the_action_played_has_rows():
    env, buffers = make(num_envs=4, seed=2, move_outcomes=True)
    counts = run_checked(env, buffers, 200, chance=False)
    assert counts["event"] == 0 and counts["own"] > 50 and counts["next"] > 50
    env, buffers = make(num_envs=4, seed=2, move_outcomes=True, chance_outcomes=True, chance_fraction=0.5)
    counts = run_checked(env, buffers, 300)
    assert counts["event"] > 50 and counts["own"] > 50


def test_a_bots_choice_ends_the_afterstate_and_one_learner_records_nothing():
    env, buffers = make(num_envs=4, seed=3, seats=["learner", "R"], move_outcomes=True, chance_outcomes=True)
    counts = run_checked(env, buffers, 150)
    assert counts["moves"] == 0 and counts["rows"] == 0 and counts["skipped"] == 4 * 150
    env, buffers = make(num_envs=4, seed=3, num_players=3, seats=["learner", "learner", "R"],
                        move_outcomes=True, chance_outcomes=True)
    counts = run_checked(env, buffers, 300)
    assert counts["moves"] == 4 * 300 and counts["own"] > 20  # rows encoded for the bot about to choose


def test_recording_does_not_change_the_games_or_depend_on_threads():
    runs = []
    for kwargs in ({}, {"move_outcomes": True}, {"move_outcomes": True, "chance_outcomes": True},
                   {"move_outcomes": True, "chance_outcomes": True, "num_threads": 3}):
        env, buffers = make(num_envs=5, seed=9, **kwargs)
        rng = np.random.default_rng(1)
        trace, moves = [], []
        for _ in range(300):
            sample_actions(env, buffers, rng)
            env.step()
            trace.append((buffers["observations"].copy(), buffers["rewards"].copy(), buffers["terminals"].copy()))
            if kwargs:
                moves.append({name: np.array(array) for name, array in env.move_rows().items()})
        runs.append((trace, moves))
    for trace, _ in runs[1:]:
        for a, b in zip(runs[0][0], trace):
            assert all(np.array_equal(x, y) for x, y in zip(a, b))
    for a, b in zip(runs[2][1], runs[3][1]):
        assert a.keys() == b.keys() and all(np.array_equal(a[k], b[k]) for k in a)
