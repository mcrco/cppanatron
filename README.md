# cppanatron

`cppanatron` is a completely Codex'ed C++20 rewrite of the Catanatron game engine. Its compatibility
target is the Catanatron revision pinned by the parent `catanrl` repository.

The project is split into:

- a dependency-free C++ rules engine;
- `cppanatron`, a Python package whose `_core` extension binds the engine with
  [nanobind](https://github.com/wjakob/nanobind);
- a parity harness and test suite that run the same scenarios on Catanatron and
  on this engine.

Status: the rules engine implements MINI, BASE, and TOURNAMENT maps and
explicit maps of any shape for 2–6 players, complete setup and turn transitions, seven/discard/robber handling,
builds, development cards, maritime and domestic trades, Longest Road, Largest
Army, terminal scoring, the CatanRL flat action table, and the pinned
`ValueFunctionPlayer` heuristic. `GameRules` sets the
victory point target, discard limit, friendly robber, bank, development deck and
pieces per player, e.g. the 5–6 player extension's bank of 24 per resource and
34-card deck. The friendly robber is OpenHex's (and differs from Catanatron's):
a tile is shielded when any player with at most 2 public victory points
(buildings and awards, never hidden victory point cards) has a building on it,
the mover included, and the robber may not move to a shielded tile. There is
no fallback: when every tile but the robber's is shielded, the robber stays
and nobody is robbed. A 7 then owes no robber move (after the discards, which
still happen, the roller plays on), and a knight is played without a robber
prompt: it still leaves the hand, counts for Largest Army and uses the turn's
development card. A knight's robber is judged on the points after the knight's
Largest Army award (`Game.largest_army_taken_from`, which served the earlier
rule, is kept but always unset). A roll the bank cannot pay in full is settled
per resource as OpenHex does, in every game: when one player alone claims the
resource it takes what the bank has left (however many buildings the claim
comes from), and when several claim it nobody gets any. The 5–6 player special building phase is not implemented.

The engine also includes a policy/value-guided stochastic PUCT implementation.
It keeps cloned game states, tree traversal, exact dice/development-card/robber
chance outcomes, and value backup in C++. It is pull-based: the caller evaluates
the root and each selected leaf with its own model, so CatanRL can batch PyTorch
inference across many searches. `SearchPool` (below) supersedes it with
N-player, batched and determinized search.

## Python

```python
import numpy as np
import cppanatron as cpp

game = cpp.Game(2, map_type=cpp.MapType.BASE, seed=7)
game.playable_actions        # [Action(Color.RED, ActionType.BUILD_SETTLEMENT, 0), ...]
game.execute(game.playable_actions[0])
game.execute(cpp.Action(cpp.Color.RED, cpp.ActionType.BUILD_ROAD, (0, 1)))

space = cpp.FlatActionSpace(2, cpp.MapType.BASE)   # CatanRL's fixed action table
index = int(np.flatnonzero(space.mask(game))[0])
game.execute(space.decode(index, game))  # dice=(3, 4) would replay a roll
```

The Python names mirror Catanatron's (`Color.RED`, `ActionType.BUILD_ROAD`,
`ActionPrompt.PLAY_TURN`, `MapType.BASE`), and `Action` unpacks like
Catanatron's `(color, action_type, value)` namedtuple. Rules beyond the base
game go in one object, `cpp.Game(6, rules=cpp.GameRules(resource_bank=(24,) * 5,
development_deck=(20, 3, 3, 3, 5)))`; `value_action(game, enemies=cpp.ValueEnemies.ALL)`
scores every opponent's production rather than only the next seat's.
`game.apply_setup([cpp.PlayerSetup(settlements=[...], roads=[...], resources=...), ...],
current_player=1, has_rolled=True)` puts a fresh game into an exact position;
the bank, deck, victory points and awards are derived. Any prompt but a trade
negotiation can be declared (`prompt=`, `acting_player=` for a discarding
seat, `free_roads=` mid road building, the initial placement read from the
pieces), along with per-seat cards still to discard, kinds held since the
turn began, road networks and cached road lengths, so a single Catanatron
view becomes the same position without replaying the game. Chance outcomes
come from the game's RNG unless passed to `execute` (`dice`,
`development_card`, `stolen_resource`), which replays recorded games exactly. Unplayable actions
raise `ValueError`, as in Catanatron.

Maps are immutable and shared: `cpp.CatanMap.build(cpp.MapType.BASE, seed)` or
`cpp.CatanMap.from_spec(spec)` builds one, and `cpp.Game(4, map=m, rules=...,
seed=...)` plays on it without copying. A `cpp.MapSpec` lists every tile in
order (`MapSpec.from_dict` / `.to_dict` use the JSON shape `{"tiles":
[{"coordinate": [x, y, z], "type": "land" | "water" | "port", "resource",
"number", "direction", "port_resource"}]}`, None for the desert and 3:1 ports);
node and edge ids follow Catanatron's `from_tiles` numbering, so a spec builds
the same board in both engines. Roads run along land-tile edges.

`cpp.GraphActionSpace(cpp.EncoderDims(max_players=..., max_tiles=..., max_nodes=...,
max_edges=...))` is the map-agnostic action space of graph networks: globals
(roll, end turn, development cards, discards, monopoly, year of plenty,
maritime trades), then a settlement and a city per node slot, a road per edge
slot, a robber move per tile and relative victim seat, and a final no-op for
waiting seats. `index`, `decode`, `mask` and `layout()` work on any map within
the dims; domestic trades are outside it.

`cpp.GraphEncoder(dims, cpp.InfoLevel.PRIVATE)` writes one float32 row per
(game, seat), relative to that seat and padded to the dims: `[global | players
| tiles | nodes | edges | edge_nodes | tile_nodes | action_mask]`, where the
topology blocks hold node slots (-1 padding) and the mask is the action
space's for the seat to act (only the no-op for the others). `layout()` maps
each block to `(offset, shape)`, `feature_names()` names every per-slot
feature, and the header documents them. `PUBLIC` adds opponents' resource
hands and `FULL` their development cards and actual victory points; tests
check that hidden changes leave lower levels' rows unchanged.

`cpp.VecEnv(scenarios, num_envs=..., dims=..., level=..., seed=...,
num_threads=...)` steps many games for training. A `cpp.Scenario(num_players=4,
rules=..., maps=[...] or map_type=..., seats=["learner", "F", "R", ...],
shuffle_seats=True, turn_limit=..., weight=...)` describes each kind of game;
every reset draws one by weight. Each env has a row per seat slot (`row = env
* max_players + seat`); `allocate()` (or `bind(...)` with caller-owned NumPy
arrays: observations float32 `[rows, observation_size]`, actions int32,
rewards float32, terminals/truncations/acting/learner uint8 or bool,
seat/env_index int32, num_players int32 per env) sets up the buffers. `step()` releases the
GIL, applies the acting rows' actions, plays forced moves and bot seats until
a learner must decide, and writes every row; a finished game pays 1 to the
winner's row, flags every row of its env terminal (a game cut off at the turn
limit pays nothing and is flagged both terminal and truncated, since PufferLib
learns from terminals only) and is replaced in the same step. `pop_stats()` returns
episode aggregates. `tools/bench_vec_env.py` measures throughput.

`cpp.VecEnv(..., chance_outcomes=True)` also records every chance event a
step plays (a dice roll, a development card bought, a robber steal with a
victim; the learner's own action and every forced or bot move after it) for a
luck baseline. `chance_rows()` returns the last step's events as read-only
NumPy views (valid until the next step): one row per distinct outcome with
the engine's exact odds (`probability`, summing to 1 per `event`; outcomes
that leave the same position are one row), `actual` flagging the outcome that
happened, `observations` holding the position right after the outcome encoded
like a training row for the seat to move there (`observer`), and `winner`
set for an outcome that ends the game; per event `event_env`, `event_kind`
(0 roll, 1 card, 2 steal) and `event_seat`. The game still draws its outcome
from its own random stream, so recording changes no game. Events of a game
the step finishes are kept; those of the game that starts in the same step
are not. `chance_fraction` in (0, 1] records that share of the events, chosen
by a hash of the game's seed and the event's number, not by its outcome.
Recording costs about 9 µs per outcome row on one thread (a game copy, the
replayed action and the encoding).

`cpp.VecEnv(..., move_outcomes=True)` records, for the learner decision a
step applies in a game with another learner seat, where every legal action of
the seat leads, for a baseline over the mover's own sampling (the other
seats' returns lose the value after the action played minus the
policy-weighted mean over the legal actions). `move_rows()` returns the last
step's moves as read-only views: per move `move_env` and `move_seat`; per
legal action index one alternative (`alt_move`, `alt_action`, `alt_actual`
for the one played, which is the move's last, `alt_source`); and the rows of
each alternative's afterstate (`alternative`, `probability` summing to 1 per
alternative, `observations`, `observer`, `winner`, as in `chance_rows()`). The
afterstate is found without playing anything random: the outcomes of a chance
action; else the position after the action and every forced move that
follows it, up to a seat with more than one legal action (one row), the end
of the game (one row: `winner`, or `observer` and `winner` both -1 for a game
that ends without one, worth 0 to every seat) or a forced chance action (one
row per distinct outcome). The action played spends no rows when the step
itself met its afterstate: `alt_source` is the index in `chance_rows()` of
the step's event at its chance node (the event's odds-weighted mean is the
alternative's value), or -2 for the env's next learner decision in the same
game (the env's new observation rows); -1 means the alternative's own rows
(an event that was not recorded, or a bot about to choose). A game with one
learner seat and an action given by `set_action` record nothing. It is
independent of `chance_outcomes` and changes no game.

For evaluation, `cpp.VecEnv(..., auto_reset=False)` is schedule mode: envs
sit idle until `start_games([{"env": e, "map": ..., "game_seed": ...,
"seats": ["learner", "F", ...], "bot_seed": ..., "lineup_slots": [...]}])`
puts exact games into them, a finished env stays idle, and `pop_finished()`
reports each game's winner (seat and lineup slot), turns, truncation and
decisions per seat, so the games played do not depend on `num_envs`, threads
or finishing order. Random bots draw from a stream seeded per game, and the
optional `lineup_slot` buffer says who plays each row's seat.

Domestic trades stay outside the action space: a harness agent plays them
through `env.set_action(e, action)`, which makes env `e`'s acting learner row
play that `cpp.Action` (an offer, accept, reject, confirm or cancel) on the
next `step()` instead of its `actions` entry, checked before any env moves and
counted as the seat's decision; `env.clear_action(e)` drops it.

`trackers=True` keeps a `HandTracker` for every learner seat, fed every
transition in the env (learner actions, forced moves, bot moves) and the
seat's own options; `env.tracker(e, seat)` returns a copy for
`SearchPool.add` and `sample_world`, so determinized search and belief agents
run on the threaded VecEnv.

`env.expert_actions(out)` labels every acting row with the index of the action
Catanatron's value function player (F) would choose there (-1 elsewhere),
computed on the env threads, for imitation learning.

`critic_level=cpp.InfoLevel.FULL` (with, say, `level=PRIVATE`) appends a
critic block to every encoded row: the players block at the critic's level,
the only block the levels differ in. `env.layout()` gives its offset as
`critic_players`; `GraphEncoder.encode_players` writes the same block, and
`cpp.ActorCriticEncoder(dims, level, critic_level)` (also `env.row_encoder`)
writes whole rows, so a `SearchPool` built with it evaluates leaves exactly
as the model was trained. With determinizations a leaf is a sampled world,
whose (sampled) hidden cards a full-information critic block shows.

`cppanatron.catanatron` converts actions, colors and boards to and from
Catanatron (`map_spec_from_catanatron`, `catanatron_map_from_spec`) and builds
the observation layout of Catanatron's board tensor. Our Catanatron fork gives
every map its own node graph of land-tile edges, the same adjacency, so both
engines play any shape alike. The older two-player flat environment
(`GameBatch`), search leaves (`MCTSSearch`) and observations write straight
into caller-owned NumPy buffers as well.

## Hidden information and batched search

`HandTracker(game, seat)` follows a game from one seat using only what that
seat sees: hand sizes, a known lower bound per resource and the unknown cards
beyond it (whose per-resource total is known from the bank), development-card
counts and the unseen cards (deck plus other hands). Feed it true transitions
with `observe(before, action, after)`, or, when you only have views (a server
bot), public events: `gain`, `lose`, `transfer`, `steal` (resource only if you
were thief or victim), `monopoly`, `buy_development_card` (card only for
yourself), `play_development_card`, `end_turn`, `public_victory_points` (after
every step: victory point cards are capped by the fewest points a seat held
without winning), and `observe_options(view, legal)` when you are to move (a
hook: the engine's legal actions reveal nothing hidden, since the friendly
robber reads public points). `sample_world(game,
tracker, seed)` deals a full game consistent with that knowledge, never
reading the hidden cards of `game`; `expected_resources(seat)` gives the mean
hand.

`HandTracker(game, seat, cpp.TrackerMode.EXACT)` also keeps the exact
posterior over every seat's hand: weighted hypotheses branched at hidden
steals (each kind by its count in the victim's hand, as the robber draws
uniformly), weighted by seen steals and pruned by every later payment, trade
and monopoly, merged when identical. `sample_world` then draws a hypothesis by
its probability (`deal=cpp.TrackerMode.POOL` still deals the pool from it, as
`SearchPool.add(..., deal=...)` does). Above `max_hypotheses` (4096) the
belief is dropped (`belief_overflows`) and the pool is dealt until every hand
is known again; `tracker.exact` says which, `tracker.hypotheses` lists the
worlds. `VecEnv(trackers=True, tracker_mode=...)` keeps its trackers in that
mode.

`SearchPool` runs many N-player searches in lockstep. It takes an
`ActionCodec` and an `ObservationEncoder` (implemented in C++; `FlatActionCodec`
and `FlatObservationEncoder` wrap the v1 flat table and observation) and a
`SearchConfig`:

```python
codec = cpp.FlatActionCodec(4, cpp.MapType.BASE)
encoder = cpp.FlatObservationEncoder(4, observation_layout())
pool = cpp.SearchPool(codec, encoder, cpp.SearchConfig(
    simulations=256, max_players=4, root=cpp.RootSelection.GUMBEL, determinizations=4))
ids = [pool.add(game, seed=i, tracker=trackers[game.current_player_index])
       for i, (game, trackers) in enumerate(boards)]
obs = np.empty((512, pool.observation_size), np.float32)
rows = np.empty(512, np.int64)
while n := pool.collect(obs, rows):          # leaves of every search, GIL released
    logits, values = net(obs[:n])            # [n, A], [n, P] seat-relative win probabilities
    pool.apply(logits, values)
action = pool.select(ids[0])                 # also visits(), q(), policy_target(), value()
```

A rejected `apply` (wrong shape, non-finite values) changes nothing and can be
retried; `cancel()` withdraws the last collect's rows. `advance(id, action)`
reuses a subtree when it is safe; with determinizations it refuses drawn
outcomes, monopolies and anything the worlds disagree on, and the caller then
adds a new search from the real position with the updated tracker.
Determinized roots offer exactly the real game's legal actions.

`determinizations=N` samples N worlds (equal draws share a tree), deals the
simulations between them in turn and pools the root visits.
`world_choice=cpp.WorldChoice.LIKELY` takes the N most likely deals of the
hidden cards instead: `likely_worlds(game, tracker)` lists every deal
`sample_world` can draw with its exact probability, most likely first, and
each of the N kept is searched by its probability among them
(`world_weights(id)`). Every world's simulations stay within one of its
share of those run so far, at a Gumbel root action by action, and the root's
logits and value average the worlds by the same weights;
`world_visits(id)` gives the root visits world by world. The worlds do not
depend on the seed (it still shuffles each world's deck). Two-player positions
always list (the other seat's resources are known; a handful of development
cards have a few dozen deals); `add` raises `ValueError` ("likely worlds
need ...") when a pool dealt over several seats has more than 65,536 deals.
`advance` keeps the worlds and weights: what it accepts reveals nothing, so a
new search would choose the same. It needs the move searched in every world,
which a world with a small weight, and so few simulations, may not have done.

A search can have its own budget, leaves per round and root noise instead of
the pool's: `add(..., simulations=, max_pending=, dirichlet_alpha=)`, so
searches of different sizes share a pool. `reroot(id, action, simulations=,
...)` is `advance` under a visit cap: the visits the new root already has
count towards `simulations`, the search only tops the root up to them, and it
is done at once (no simulation) when the root has as many or more. The
settings given to `reroot` are the search's from then on, so one tree can
serve a game's consecutive searches of different budgets; a PUCT root with
noise draws fresh Dirichlet noise at every root, and `root_priors(id)` returns
the root's priors without it (the tree keeps the network's). `reroot` is for
PUCT roots: Sequential Halving plans its visits from an empty root.

Two `SearchConfig` settings say how a search with several leaves per round
(`max_pending` > 1) treats the leaves awaiting evaluation; off (the
defaults) the search is the one before they existed. A descent can reach
such a leaf (a collision). At `collision_retries` 0 the search's round ends
there, with the leaves it has. Above 0 the descent is given up and the next
made at once: it leaves one visit on every node it went through, so the
selections that led there find that line a visit less attractive, the round
ends when it has its leaves or after more than `collision_retries`
collisions in a row, and the visits are then taken back (a collision is no
simulation: a search still makes exactly its budget, and its final counts
hold none of them). Forced playouts then pass over a root action whose own
evaluation is awaited. `exclude_inflight` keeps the visits in flight (the
awaited leaves', and those of given-up descents) out of the value means:
a node's mean, first-play urgency and a chance node's average read
evaluated visits only, while exploration still divides by all visits; off,
a visit in flight is a visit worth 0 to every seat until its value arrives.
`SearchStats.collisions` counts the collisions of a search and
`SearchStats.in_flight` the visits in flight (0 with nothing pending).

Two more settings shape a PUCT root's exploration, in `SearchConfig` and per
search (`add(..., root_policy_temperature=, forced_playouts=)`, `reroot`
alike); a Gumbel root refuses both. `root_policy_temperature` T (1 = off)
makes the root select by the network's priors raised to 1 / T and
renormalized over its actions, before the noise is mixed in; every search
applies it to the network's priors anew, so nothing compounds over re-rooted
searches, `root_priors(id)` stays the network's and `root_search_priors(id)`
gives the priors in use (after temperature and noise). `forced_playouts` k
(0 = off; KataGo uses 2) makes the root select, before PUCT is asked, the
visited action furthest below `sqrt(k * P * N)` visits, when one is below:
`P` is the action's prior in use and `N` the visits of all the root's
actions, both counts including leaves awaiting evaluation. As in KataGo only
an action that already has a visit is forced: PUCT (and the noise) opens an
unvisited one, as it would without forced playouts.
Each root world forces on its own counts, and only the root does. The visits
this adds are meant to be pruned from a policy target (KataGo's policy target
pruning; `catanrl.train.alphazero.pruned_visits`).

`SearchConfig(transpositions=True)` makes each world a graph: a position that
another order of actions already reached (two roads built either way round,
one discarder's kinds in any order, a bank trade before or after a build)
links to the existing node instead of growing a second subtree, so it is
searched once and its visits and values serve every parent; values back up
along the path a simulation took. Links are made below the root's children
and only between nodes at the same depth (reorderings keep the length), so the
graph stays acyclic and the root's visit counts stay exact; a match is
verified with `Game.search_equivalent`. `stats(id).transpositions` counts the
links; `advance` keeps a linked subtree as a whole but makes the new root's
children private again: a root edge onto a child an earlier root edge already
has builds its own, and a child whose visits came partly through other
parents (or before its parent's statistics restarted) keeps its subtree and
restarts its own visits and values, so the new root counts each simulation
once. Off (the default) the search is the plain tree, visit for visit.

Values are per-seat win probabilities (slot 0 = the leaf's player to move);
each node picks by its own player's value (max^n), which for two players whose
values sum to one is the usual zero-sum search (`c_puct` is half of
`MCTSSearch`'s). Chance actions sample exact outcomes, and outcomes reaching
the same position share a child. Children and their games are built only when
first selected, and expanded positions drop their games until needed: a
256-simulation tree takes about 4.4 MB on 2-player BASE, versus 29 MB for
`MCTSSearch` (`build/cppanatron_search_bench` measures both).

### Whole-turn search

`TurnSearchPool` is a second search with the same pull-based interface
(`add`, `collect`, `apply`, `cancel`, `done`, `select`, `remove`, `cache`): a
beam over the searching seat's own turn, the opponent's reply plan after
every total it can roll, optionally the seat's second turn, and play-outs on
shared random streams with a luck correction (Clairo's method, written
afresh on `Game`; `include/cppanatron/turn_search.hpp` describes every
setting of `TurnSearchConfig`). Two-player games.

```python
config = cpp.TurnSearchConfig()          # Clairo's defaults; set fields after construction
config.max_players, config.rounds = 2, 0  # no play-outs: the plan and the reply
pool = cpp.TurnSearchPool(codec, encoder, config)
sid = pool.add(game, seed=1, tracker=tracker)   # with a tracker: dealt worlds only
while (n := pool.collect(observations, ids)):
    pool.apply(*network(observations[:n]))      # logits [n, A], values [n, P]
action = codec.decode(game, pool.select(sid))
pool.moves(sid)    # the first actions compared: action, value, play-outs, paired gain
pool.stats(sid)    # rows asked and sent by TurnStage, positions, play-outs
```

A search asks for rows in rounds, and rounds of different searches share a
batch. Rows are answered in the order a search asked for them, so its choice
does not depend on the batch size, the threads or what the cache holds.
`sure_win(game)` is the search's check for a win this turn that draws
nothing. `tests/test_turn_search.cpp` holds the checks: legal choices over
random positions, the roll expanded at the balanced deck's odds, the same
dice for every candidate, the luck correction's zero mean and lower variance,
no read of the hidden cards, constructed wins.

## Parity

`cppanatron.parity.new_game(engine, ...)` returns a game with the same
Catanatron-shaped interface on either engine (`"catanatron"` or
`"cppanatron"`), with forced chance outcomes and full state snapshots. The suite
in `tests/python` uses it three ways:

- `test_rules.py` asserts Catan rules once and runs them on both engines;
- `test_differential.py` replays random games in lockstep and requires identical
  snapshots, including the exact playable-action set, before every transition,
  on template maps and explicit ones (templates as specs; hexagons, the 5–6
  player board, a rectangle, a random island, a strip, a lake, islands and a
  board without water) for 2–6 players (`CPPANATRON_PARITY_GAMES=50` fuzzes
  more seeds);
- `test_bindings.py` covers the Python API itself.

Every draw (dice, steals, deck shuffles, map generation, VecEnv sampling,
search chance nodes, Dirichlet and Gumbel noise, sampled worlds) goes through
the samplers in `include/cppanatron/random.hpp` over `std::mt19937_64`, not
the standard library's distributions, so a seed gives the same results with
any compiler or standard library (`tests/test_random.cpp` and
`tests/python/test_golden_random.py` pin seeded games, maps, schedules and
worlds; floating-point noise can still differ in the last bit where math
libraries round `log` differently).

Where Catanatron departs from the printed rules in a well-defined way, the
engine follows it: after a settlement cuts a road, Longest Road goes to the
longest road left even below five (the first such in the order players built
their first road, which is seating order in a game played from the start),
and a road walk may start at, but not enter, an opponent's building.

Parity means matching legal actions, state transitions, terminal conditions,
observations, rewards and flat action indices. Random streams differ across
languages; replaying recorded outcomes must reproduce identical states. Map and
in-game randomness use independent seeds.

A game's state is plain data stored in place: the board keeps buildings,
roads, the spots still open and each color's road networks in arrays and bit
sets indexed by the map's node and edge slots, and a game keeps its seats,
their pieces and the deck in fixed arrays (`InlineVector`). A copy of a board
allocates nothing, and a copy of a game allocates only its list of playable
actions, which is what a search does at every node. The sizes are limits: a
board plays on at most 256 land nodes and 320 land edges (a hexagon of radius
5 has 216 and 306) and holds at most 48 road networks; a seat has at most 32
roads, 16 settlements and 16 cities, and a deck at most 64 cards
(`validate_rules` refuses more). `board.buildings()` and `board.roads()` are
views in ascending order of node and edge; `board.building_at(node)` reads
one node.

`build/cppanatron_trajectory_hash` plays random games over players, maps and
rules and prints a hash per cell of everything each step shows (state, legal
actions, road networks). A change to how state is kept has to print the same
lines as the build before it.

`cpp.build_info()` says how the loaded extension was built: the engine repo's
git commit and whether tracked files were modified (recorded at every build;
`uv sync`/`uv run` rebuild after a commit or an edit), the compiler, build
type and flags, and the nanobind and Python versions.

## Build and test

The C++ engine and its tests:

```bash
cmake -S . -B build
cmake --build build
ctest --test-dir build --output-on-failure
```

The Python package builds with scikit-build-core. Inside CatanRL, `uv sync`
installs it in editable mode and rebuilds the extension whenever engine sources
change. Standalone:

```bash
pip install -e '.[catanatron]' pytest
pytest
```

## License

GPL-3.0-or-later, matching Catanatron.
