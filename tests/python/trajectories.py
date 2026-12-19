"""Seeded games and searches reduced to digests, to tell whether two builds
of the engine play alike: a change to how the game keeps its state (its
containers, their order) must leave every digest as it was.

A game is played with a seeded policy that likes to build. Each decision
adds to the game's digest the legal actions in their order, the action
taken, the board (buildings, roads, road networks, road lengths, buildable
nodes and edges), every player's pieces and cards, and the graph observation
of the seat to move (the flat one too on the base map). At a few decisions a
SearchPool searches the position with a stand-in network computed from the
observation: visits, the action chosen and tree sizes go into the search
digest, and the values (q, root value, policy target: floating point, so
they may differ between compilers) into a digest of their own.

Run as a script to print the digests of CONFIGS as JSON:

    python tests/python/trajectories.py --games 14 > digests.json

test_golden_trajectories.py pins the digests of one game per configuration.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys

import numpy as np

import cppanatron as cpp
from cppanatron.catanatron import observation_layout
from map_shapes import SHAPES, build_spec, hexagon

OPENHEX = dict(friendly_robber=True, dice_mode=cpp.DiceMode.BALANCED, win_on_turn=True,
               openhex_roads=True)
EXTENSION = dict(resource_bank=[24] * 5, development_deck=[20, 3, 3, 3, 5])
#: More pieces and cards than the base game's: lists longer than the engine
#: keeps inline.
MANY_PIECES = dict(vps_to_win=16, roads_per_player=26, settlements_per_player=10,
                   cities_per_player=9, development_deck=[30, 5, 5, 5, 8])

#: name -> (map: a MapType name, a map_shapes shape or a hexagon's radius;
#: players; rules; whether seats leave during the game).
#: A hexagon of radius 4 has 150 land nodes and 210 land edges and one of
#: radius 5 has 216 and 306: more than a board keeps inline.
CONFIGS = {
    "base-2p": ("BASE", 2, {}, False),
    "base-3p": ("BASE", 3, {}, False),
    "base-4p": ("BASE", 4, {}, False),
    "base-2p-openhex": ("BASE", 2, OPENHEX, False),
    "base-4p-openhex-leave": ("BASE", 4, OPENHEX, True),
    "base-3p-many-pieces": ("BASE", 3, MANY_PIECES, False),
    "mini-2p": ("MINI", 2, {}, False),
    "tournament-3p-leave": ("TOURNAMENT", 3, {}, True),
    "hexagon3-4p": ("hexagon3", 4, {}, False),
    "hexagon3-6p-extension": ("hexagon3", 6, EXTENSION, False),
    "hexagon3-3p-many-pieces-openhex": ("hexagon3", 3, {**MANY_PIECES, **OPENHEX}, False),
    "extension-5p": ("extension", 5, EXTENSION, False),
    "extension-6p-openhex-leave": ("extension", 6, {**EXTENSION, **OPENHEX}, True),
    "rectangle-3p": ("rectangle", 3, {}, False),
    "blob-2p-openhex": ("blob", 2, OPENHEX, False),
    "blob-4p": ("blob", 4, {}, False),
    "big_hexagon-5p": ("big_hexagon", 5, EXTENSION, False),
    "strip-2p": ("strip", 2, {}, False),
    "strip-6p-openhex": ("strip", 6, {**EXTENSION, **OPENHEX}, False),
    "lake-4p": ("lake", 4, {}, False),
    "islands-3p": ("islands", 3, {}, False),
    "bare-2p": ("bare", 2, {}, False),
    "hexagon4-4p": (4, 4, {}, False),
    "hexagon4-2p-many-pieces-openhex": (4, 2, {**MANY_PIECES, **OPENHEX}, False),
    "hexagon5-6p-extension-leave": (5, 6, EXTENSION, True),
}

MAX_DECISIONS = 2500
#: The decisions of a game at which its position is searched.
SEARCH_AT = (40, 130, 300, 600, 1000)
BUILDS = (cpp.ActionType.BUILD_ROAD, cpp.ActionType.BUILD_SETTLEMENT, cpp.ActionType.BUILD_CITY,
          cpp.ActionType.BUY_DEVELOPMENT_CARD)
#: The searches a game cycles through.
SEARCHES = (
    dict(simulations=96),
    dict(simulations=64, root=cpp.RootSelection.GUMBEL, gumbel_considered=8, max_pending=4),
    dict(simulations=96, transpositions=True, dirichlet_alpha=0.3),
    dict(simulations=64, determinizations=2),
    dict(simulations=96, release_games=False, max_pending=2),
)


class Draws:
    """SplitMix64: the same draws with any Python."""

    def __init__(self, seed: int):
        self.state = seed & 0xFFFFFFFFFFFFFFFF

    def below(self, bound: int) -> int:
        self.state = (self.state + 0x9E3779B97F4A7C15) & 0xFFFFFFFFFFFFFFFF
        z = self.state
        z = ((z ^ (z >> 30)) * 0xBF58476D1CE4E5B9) & 0xFFFFFFFFFFFFFFFF
        z = ((z ^ (z >> 27)) * 0x94D049BB133111EB) & 0xFFFFFFFFFFFFFFFF
        return (z ^ (z >> 31)) % bound


def build_map(shape, seed: int) -> cpp.CatanMap:
    if isinstance(shape, int):
        return cpp.CatanMap.from_spec(build_spec(hexagon(shape), seed, deserts=2))
    if shape in cpp.MapType.__members__:
        return cpp.CatanMap.build(cpp.MapType.__members__[shape], seed)
    return cpp.CatanMap.from_spec(SHAPES[shape][0](seed))


def evaluate(observations: np.ndarray, action_size: int, max_players: int):
    """A stand-in network in whole numbers: logits and values from the observation."""
    cells = np.rint(observations * 16.0).astype(np.int64)
    key = (cells * (1 + np.arange(observations.shape[1], dtype=np.int64) % 251)).sum(axis=1)
    key = np.abs(key)[:, None]
    logits = ((key * 2654435761 + np.arange(action_size, dtype=np.int64) * 40503) >> 7) % 1024
    values = (key + np.arange(max_players, dtype=np.int64) * 7919) % 64
    return ((logits / 256.0 - 2.0).astype(np.float32), (0.1 + values / 80.0).astype(np.float32))


def search(game, tracker, codec, encoder, players: int, seed: int, digest, values_digest,
           **config) -> None:
    pool = cpp.SearchPool(codec, encoder, cpp.SearchConfig(max_players=players, **config))
    search_id = pool.add(game, seed, tracker if config.get("determinizations") else None)
    observations = np.zeros((16, pool.observation_size), dtype=np.float32)
    ids = np.zeros(16, dtype=np.int64)
    while n := pool.collect(observations, ids):
        pool.apply(*evaluate(observations[:n], pool.action_size, pool.max_players))
    stats = pool.stats(search_id)
    digest.update(pool.visits(search_id).tobytes())
    digest.update(repr((pool.select(search_id), stats.nodes, stats.chance_nodes, stats.edges,
                        stats.max_depth)).encode())
    values_digest.update(pool.q(search_id).tobytes())
    values_digest.update(pool.value(search_id).tobytes())
    values_digest.update(pool.policy_target(search_id).tobytes())


def play(name: str, index: int, trajectory, searches, search_values, counts: dict) -> None:
    """Game ``index`` of configuration ``name``, added to the digests."""
    shape, players, rules, leaving = CONFIGS[name]
    seed = 1000 * (1 + list(CONFIGS).index(name)) + index
    catan_map = build_map(shape, seed)
    game = cpp.Game(players, map=catan_map, seed=seed, rules=cpp.GameRules(**rules))
    draws = Draws(seed)
    dims = cpp.EncoderDims(max_players=players, max_tiles=catan_map.num_land_tiles,
                           max_nodes=len(catan_map.node_ids), max_edges=len(catan_map.land_edges))
    graph_codec, graph_encoder = cpp.GraphActionSpace(dims), cpp.GraphEncoder(dims)
    flat = shape == "BASE"
    if flat:
        flat_codec = cpp.FlatActionCodec(players, cpp.MapType.BASE)
        flat_encoder = cpp.FlatObservationEncoder(players, observation_layout())
    trackers = [cpp.HandTracker(game, seat) for seat in range(players)]
    colors = game.colors
    searched = 0
    for decision in range(MAX_DECISIONS):
        if game.winning_color is not None:
            break
        actions = game.playable_actions
        seat = game.current_player_index
        if decision >= SEARCH_AT[min(searched, len(SEARCH_AT) - 1)] and len(actions) > 1 and (
                searched < len(SEARCH_AT)):
            config = SEARCHES[(index + searched) % len(SEARCHES)]
            on_flat = flat and searched % 2 == 0
            search(game, trackers[seat], flat_codec if on_flat else graph_codec,
                   flat_encoder if on_flat else graph_encoder, players, seed + searched, searches,
                   search_values, **config)
            searched += 1
            counts["searches"] += 1
        builds = [i for i, action in enumerate(actions) if action.action_type in BUILDS]
        if builds and draws.below(2) == 0:
            pick = builds[draws.below(len(builds))]
        else:
            pick = draws.below(len(actions))
        trajectory.update(repr((decision, seat, game.current_prompt, actions, pick)).encode())
        before = game.copy()
        game.execute(actions[pick])
        for tracker in trackers:
            tracker.observe(before, actions[pick], game)
        if leaving and decision % 97 == 96 and len(game.colors_in_play) > 2:
            leaver = game.colors_in_play[draws.below(len(game.colors_in_play))]
            try:
                game.leave(leaver)
                trajectory.update(repr(("left", leaver)).encode())
                # A seat's leaving is not an action: follow the hands from here again.
                trackers = [cpp.HandTracker(game, s) for s in range(players)]
            except ValueError:
                trajectory.update(repr(("stayed", leaver)).encode())
        board = game.board
        mover = game.current_color
        trajectory.update(repr((
            board.buildings, board.roads, [board.road_components(c) for c in colors],
            board.road_lengths, [board.longest_road(c) for c in colors],
            board.longest_road_color, board.longest_road_length, board.robber_coordinate,
            board.buildable_node_ids(mover, game.is_initial_build_phase),
            board.buildable_edges(mover),
            [(p.settlements, p.cities, p.roads, p.victory_points, p.actual_victory_points,
              p.resources, p.development_cards, p.played_development_cards, p.has_road,
              p.has_army, p.longest_road_length) for p in game.players],
            game.resource_bank, game.development_cards_remaining, game.colors_in_play,
            game.winning_color, game.num_turns)).encode())
        trajectory.update(graph_encoder.encode(game, game.current_player_index).tobytes())
        trajectory.update(graph_codec.mask(game).tobytes())
        counts["observations"] += 1
        if flat:
            trajectory.update(flat_encoder.encode(game, game.current_player_index).tobytes())
            trajectory.update(flat_codec.mask(game).tobytes())
            counts["observations"] += 1
        counts["decisions"] += 1
    counts["games"] += 1
    counts["finished"] += game.winning_color is not None


def digests(games: int, names=None) -> dict:
    """Per configuration: the digests of its first ``games`` games, and what they cover."""
    result = {}
    for name in names or CONFIGS:
        trajectory, searches, search_values = hashlib.sha256(), hashlib.sha256(), hashlib.sha256()
        counts = dict(games=0, finished=0, decisions=0, observations=0, searches=0)
        for index in range(games):
            play(name, index, trajectory, searches, search_values, counts)
        result[name] = dict(counts, trajectory=trajectory.hexdigest(), search=searches.hexdigest(),
                            search_values=search_values.hexdigest())
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--games", type=int, default=1, help="games per configuration")
    parser.add_argument("--configs", nargs="*", help="configurations (default: all)")
    arguments = parser.parse_args()
    table = {}
    for config_name in arguments.configs or CONFIGS:
        table.update(digests(arguments.games, [config_name]))
        print(f"{config_name}: {table[config_name]}", file=sys.stderr, flush=True)
    json.dump(table, sys.stdout, indent=1)
    print()
