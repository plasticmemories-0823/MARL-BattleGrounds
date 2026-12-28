"""Check Relay Five's combat, source permissions and per-actor history."""

from __future__ import annotations

from collections.abc import Callable
from pathlib import Path
from typing import cast

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from jax import Array

from marl_battlegrounds.core import env as core
from marl_battlegrounds.core.types import Action, ActionMask
from marl_battlegrounds.evaluation.policy_execution import (
    apply_policies,
    policy,
)
from marl_battlegrounds.modes.team_deathmatch.bots.fast_bots import (
    make_fast_tdm_policy,
)
from marl_battlegrounds.policies.input import Observations, build_observations
from marl_battlegrounds.tasks import make_standard_team_deathmatch_config


def test_relay_five_combat_and_actor_history(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    config = make_standard_team_deathmatch_config(
        map_id=0,
        team_a_roster=("mage", "warrior", "hunter", "rogue", "priest"),
        team_b_roster=("mage", "warrior", "hunter", "rogue", "priest"),
    )
    custom = make_fast_tdm_policy("tdm-relay-five", [config], cache_dir=tmp_path)
    monkeypatch.setattr(
        "marl_battlegrounds.evaluation.policy_execution.load_installed_tdm_navigation_tables",
        lambda: custom.variables,
    )
    bot = policy("tdm-relay-five")
    initial = jnp.array([0, 0, -1, 0, 0, 0], dtype=jnp.float32)
    for adapter in (bot, custom):
        np.testing.assert_array_equal(adapter.initial_carry, initial)
        assert adapter.initial_carry.dtype == jnp.float32

    state, _, _, _ = core.reset(config, jax.random.key(0))
    positions = jnp.array(
        [
            [6.0, 5.0],
            [7.5, 5.0],
            [6.0, 6.5],
            [7.5, 3.5],
            [6.0, 3.5],
            [9.0, 5.0],
            [10.5, 6.5],
            [10.5, 3.5],
            [9.0, 3.5],
            [10.5, 5.0],
        ],
        dtype=jnp.float32,
    )
    health = jnp.array([100, 100, 100, 100, 25, 20, 35, 50, 60, 80], dtype=jnp.float32)
    traps = jnp.array([0, 0, 0, 0, 0, 2, 0, 1, 0, 0], dtype=jnp.int32)
    state = state._replace(
        agent_positions=positions,
        current_health=jnp.minimum(health, config.agent_profile.max_health),
        stun_durations=state.stun_durations.at[:, 1].set(traps),
        spawn_shield_durations=jnp.zeros(10, dtype=jnp.int32),
    )
    _, obs, mask = core.initialize_scenario_state(state, config)[:3]
    team_view = build_observations(obs, config)
    memory = jnp.broadcast_to(initial, (10, 6))

    def decide(
        view: Observations, legal: ActionMask, history: Array
    ) -> tuple[Action, Array]:
        actions, left, right = apply_policies(
            bot.apply,
            custom.apply,
            bot.variables,
            custom.variables,
            history[:5],
            history[5:],
            view,
            legal,
            jax.random.split(jax.random.key(5), 10),
        )
        return actions, jnp.concatenate((left, right))

    play = cast(
        Callable[[Observations, ActionMask, Array], tuple[Action, Array]],
        jax.jit(decide),
    )
    # Combat choices from the original Season 1 entry (811a5a1) on this state.
    # Movement may differ with the corner graph.
    actions, seen = play(team_view, mask, memory)
    np.testing.assert_array_equal(
        actions.select_target, [6, 6, 6, 9, 5, 0, 10, 0, 9, 1]
    )
    np.testing.assert_array_equal(actions.use_ultimate, [0, 1, 0, 1, 1, 0, 1, 0, 1, 1])
    rows = jnp.arange(10)
    moves = np.asarray(actions.move)
    assert np.all((moves >= 0) & (moves < mask.move_mask.shape[-1]))
    assert np.any(moves[:5] != 0) and np.any(moves[5:] != 0)
    assert bool(jnp.all(mask.move_mask[rows, actions.move]))
    legal_pairs = mask.select_target_use_ultimate_joint_mask
    assert bool(jnp.all(legal_pairs[rows, actions.select_target, actions.use_ultimate]))
    assert seen.shape == (10, 6)
    assert seen.dtype == jnp.float32
    np.testing.assert_array_equal(seen[:, 3:5], positions)
    np.testing.assert_array_equal(seen[:, 2], jnp.zeros(10))
    np.testing.assert_array_equal(seen[0, :2], [9.0, 5.0])

    # With teammate sensors off the Mage sees a different focus and primes Burst.
    denied = team_view._replace(
        source_availability=jnp.zeros_like(team_view.source_availability)
    )
    alone, own = play(denied, mask, memory)
    assert int(alone.select_target[0]) == 0 and int(alone.use_ultimate[0]) == 1
    np.testing.assert_array_equal(own[0, :2], [9.0, 3.5])

    # Losing all sightings preserves each actor's focus and advances its own age.
    # A fresh actor in the very same position has no remembered target.
    hidden = denied._replace(
        observation=obs._replace(
            enemy_visibility_mask=jnp.zeros_like(obs.enemy_visibility_mask),
            enemy_unit_features=jnp.zeros_like(obs.enemy_unit_features),
        )
    )
    _, faded = play(hidden, mask, seen)
    _, fresh = play(hidden, mask, memory)
    np.testing.assert_array_equal(faded[:, :2], seen[:, :2])
    np.testing.assert_array_equal(faded[:, 2], jnp.ones(10))
    np.testing.assert_array_equal(fresh[:, :3], memory[:, :3])
