"""Coordinate focus fire, cover and healing in Team Deathmatch.

Relay Five by infinity0823 (@plasticmemories-0823), adapted from the Season 1
entry at plasticmemories-0823/relay-five@811a5a1. Each actor uses only its own
memory, permitted sensors and action mask. This version routes movement with
the package's corner graph and the entry's four fixed unit weights.
"""

from __future__ import annotations

import jax
import jax.numpy as jnp
from jax import Array

from marl_battlegrounds.core import types as t
from marl_battlegrounds.core.axis_mappings import (
    UNIT_DIRECTION_VECTOR_BY_MOVEMENT_ACTION_ARRAY as DIR,
)
from marl_battlegrounds.core.geometry import has_clear_line_of_sight
from marl_battlegrounds.core.types import ActionMask
from marl_battlegrounds.policies.actor import ActorAction
from marl_battlegrounds.policies.fast_navigation import (
    FastNavigationTables,
    choose_fast_move,
)
from marl_battlegrounds.policies.input import ActorInput
from marl_battlegrounds.policies.shared_obs import compose_shared_obs_unit_features

MAGE, WARRIOR = t.MAGE_CLASS_ID, t.WARRIOR_CLASS_ID
HUNTER, ROGUE, PRIEST = t.HUNTER_CLASS_ID, t.ROGUE_CLASS_ID, t.PRIEST_CLASS_ID
HP, CAP = t.AGENT_FEATURE_CURRENT_HEALTH, t.AGENT_FEATURE_MAX_HEALTH
JOB, CD = t.AGENT_FEATURE_CLASS_ID, t.AGENT_FEATURE_ULTIMATE_COOLDOWN_REMAINING
REACH, SPEED = (
    t.AGENT_FEATURE_BASIC_INTERACTION_RADIUS,
    t.AGENT_FEATURE_EFFECTIVE_MOVEMENT_SPEED,
)
TRAP = t.AGENT_FEATURE_STUN_HUNTER_TRAP_DURATION


def relay_five_initial_carry() -> Array:
    """Start an actor with no remembered target or stalled movement.

    Returns
    -------
    Array
        Six float32 values for target position, sighting age, previous position
        and stall count. A negative age means the actor has seen no target yet.
    """
    return jnp.array([0.0, 0.0, -1.0, 0.0, 0.0, 0.0], dtype=jnp.float32)


def _norm(x: Array) -> Array:
    """Measure distance with a floor so coincident points stay finite.

    Parameters
    ----------
    x : Array
        Displacements with coordinates on the last axis.

    Returns
    -------
    Array
        One length per displacement, at least 0.0001.
    """
    return jnp.sqrt(jnp.maximum(jnp.sum(x * x, axis=-1), 1e-8))


def _unit(x: Array) -> Array:
    """Normalize movement vectors without amplifying zero vectors.

    Parameters
    ----------
    x : Array
        Displacements with coordinates on the last axis.

    Returns
    -------
    Array
        Directions with the same shape as the input.
    """
    return x / _norm(x)[..., None]


def _pick(values: Array, allowed: Array) -> Array:
    """Choose a permitted row by score.

    Parameters
    ----------
    values : Array
        Scores over the candidate rows.
    allowed : Array
        Boolean mask of eligible rows.

    Returns
    -------
    Array
        Scalar int32 row. The first row breaks ties and is the placeholder
        when no row qualifies. Callers check availability before acting.
    """
    return jnp.argmax(jnp.where(allowed, values, -1e6)).astype(jnp.int32)


def _pressure(
    attackers: Array, live: Array, targets: Array, sight: Array
) -> tuple[Array, Array]:
    """Estimate damage from permitted observations and attack ranges.

    Parameters
    ----------
    attackers : Array
        Observed unit features for the attacking side.
    live : Array
        Mask of active, visible attackers without spawn protection.
    targets : Array
        Observed unit features for the opposing side.
    sight : Array
        Estimated lines of sight from each attacker to each target.

    Returns
    -------
    tuple[Array, Array]
        Immediate and projected damage per target. Reverse sight lines are
        estimates because characters may have different vision ranges.
    """
    d = _norm(attackers[:, None, :2] - targets[None, :, :2])
    role = attackers[:, JOB]
    ready = attackers[:, CD] == 0
    burst = jnp.where(
        ready & (role == ROGUE),
        36.0,
        attackers[:, t.AGENT_FEATURE_CAPABILITY_BASIC_DAMAGE],
    )
    upper = jnp.where(ready & (role == WARRIOR), 5.75, attackers[:, REACH])
    burst = jnp.where(ready & (role == WARRIOR), 20.0, burst)
    first_stun = t.AGENT_FEATURE_STUN_WARRIOR_CHARGE_DURATION
    after_stuns = t.AGENT_FEATURE_STUN_ROGUE_POISON_DURATION + 1
    awake = jnp.max(attackers[:, first_stun:after_stuns], axis=-1) <= 0
    hit = (live & awake & (role != PRIEST))[:, None] * burst[:, None]
    now = jnp.sum(hit * sight * (d <= upper[:, None] + 1e-4), axis=0)
    soon = jnp.sum(
        hit
        * jnp.where(sight, 1.0, 0.3)
        * jnp.clip(1.0 + (upper[:, None] - d) / 2.5, 0, 1),
        axis=0,
    )
    return now, soon


def relay_five_policy(
    tables: object,
    memory: Array,
    actor: ActorInput,
    mask: ActionMask,
    key: Array,
) -> tuple[ActorAction, Array]:
    """Choose one action and remember a recently seen target for this actor.

    Parameters
    ----------
    tables : FastNavigationTables
        Navigation data matched by observed obstacle geometry.
    memory : Array
        This actor's six float32 values from the preceding decision, or the
        result of ``relay_five_initial_carry()`` at the start of the game.
    actor : ActorInput
        The actor's own observation and allowed teammate sensors.
    mask : ActionMask
        This actor's movement and joint target and Ultimate masks.
    key : Array
        Unused random key. Relay Five is deterministic.

    Returns
    -------
    tuple[ActorAction, Array]
        Legal movement, target and Ultimate choices, plus the next memory.

    Raises
    ------
    TypeError
        The policy variables are not ``FastNavigationTables``.
    """
    if not isinstance(tables, FastNavigationTables):
        raise TypeError("Relay Five requires FastNavigationTables in Policy.variables")
    del key
    obs = actor.observation
    own = obs.self_features
    allies, foes, va, vf = compose_shared_obs_unit_features(
        obs, actor.source_bank, actor.source_availability
    )
    pads = obs.spawn_lifecycle.spawn_pad_positions_by_agent_by_team
    shield = obs.spawn_lifecycle.spawn_shield_actual_durations_by_agent_by_team
    me = obs.self_ally_index
    job = own[JOB]
    mage, warrior, hunter = job == MAGE, job == WARRIOR, job == HUNTER
    priest, rogue = job == PRIEST, job == ROGUE
    pos = own[:2]
    a = allies[:, :2]
    f = foes[:, :2]
    va &= (allies[:, HP] > 0) & (shield[0] <= 0)
    vf &= (foes[:, HP] > 0) & (shield[1] <= 0)
    dist = _norm(f - pos)
    joint = mask.select_target_use_ultimate_joint_mask
    # A teammate spotting an enemy does not mean that I can hit it. Treat
    # the reverse sight line as an approximation of exposure, never a mask.
    sight = actor.source_bank.unit_visibility_by_source_and_candidate[:, 5:]
    sight = (
        (sight & actor.source_availability[:, None])
        .at[me]
        .set(obs.enemy_visibility_mask)
    )
    close, near = _pressure(allies, va, foes, sight)
    danger, incoming = _pressure(foes, vf, allies, sight.T)

    # Favor targets our team can finish. Frozen targets are an opportunity to
    # concentrate elsewhere. Ignore that cost when they are the only option.
    health, role = foes[:, HP], foes[:, JOB]
    priority = jnp.take(
        jnp.array([0.0, 22.0, 0.0, 15.0, 17.0, 20.0]), role.astype(jnp.int32)
    )
    held = (foes[:, TRAP] > 1) & (health > close)
    fit = (
        priority
        + 0.42 * near
        + 0.34 * close
        + 48 * ((health <= close) & (health > 0))
        - 0.50 * health
        - 58 * held
        + 8 * (foes[:, t.AGENT_FEATURE_ANTI_HEAL_ROGUE_POISON_DURATION] > 0)
    )
    # Pull fights into a supported pocket just beyond our double-score strip.
    # The whole squad sees the same lane geometry and evaluates the same front.
    home = jnp.mean(pads[0], axis=0)
    away = jnp.mean(pads[1], axis=0)
    forward = _unit(away - home)
    normal = jnp.stack([-forward[1], forward[0]])
    half = _norm(away - home) * 0.5
    line = home + forward * jnp.maximum(half - 2.1, 5.4)
    intrusion = (f - line) @ forward
    fit += 6.0 * jnp.clip(2.0 - intrusion, -3.0, 3.0)
    intruder = (role == ROGUE) & (intrusion < 3.4)
    fit += intruder * (18.0 + (foes[:, CD] == 0) * 12.0)
    fit += 11 * obs.enemy_visibility_mask
    focus = _pick(fit - jnp.maximum(dist - own[REACH], 0) * 12.0, vf)
    basic = joint[6:, 0] & vf
    basic &= ~held | ~jnp.any(vf & ~held)
    special = joint[6:, 1] & vf
    # Flank with the fast attacker while the warrior keeps melee off our casters.
    flank = _pick(fit - 13 * dist, vf)
    focus = jnp.where(rogue & (health[focus] > close[focus] + 10), flank, focus)
    strike = _pick(
        fit + 30 * (health <= own[t.AGENT_FEATURE_CAPABILITY_BASIC_DAMAGE]), basic
    )
    # The Hunter can lock a healer out of a fight while the squad hits a
    # different target. Charge favors targets already contested by allies.
    trap_value = (
        priority
        + 21 * (role == PRIEST)
        + 10 * (role == MAGE)
        - 0.65 * close
        + 24 * (health <= 10)
        - 70 * (foes[:, TRAP] > 0)
    )
    can_charge = (allies[:, JOB] == WARRIOR) & va & (allies[:, CD] == 0)
    covered_by_warrior = jnp.any(
        can_charge[:, None] & sight & (_norm(a[:, None, :] - f) < 5.6), axis=0
    )
    # Leave a contested caster to the warrior. Use the trap elsewhere, or
    # preserve it while a more valuable target is just outside the lane.
    charge_mark = (role == MAGE) & (foes[:, TRAP] == 0)
    trap_value += (role == MAGE) * 22.0 - (role == WARRIOR) * 25.0
    special &= ~hunter | (
        (foes[:, TRAP] == 0)
        & ~((role == WARRIOR) & (health > 45))
        & ~(charge_mark & covered_by_warrior)
    )
    special &= (
        ~warrior
        | (health < 43)
        | (charge_mark & (intrusion < 3.8))
        | (intruder & (dist < 3.6))
    )
    victim = _pick(
        jnp.where(hunter, trap_value, fit + 37 * (warrior & charge_mark)), special
    )
    use_skill = jnp.any(special)
    target = jnp.where(use_skill, 6 + victim, jnp.where(jnp.any(basic), 6 + strike, 0))
    # Burst costs the current attack. Prime it one stride before entering
    # range, or at the start of a fight with no immediate finishing blow.
    prime = (
        mage
        & joint[0, 1]
        & jnp.any(vf & obs.enemy_visibility_mask & (dist < 3.9))
        & ~jnp.any(basic & (health <= close))
    )
    target = jnp.where(prime, 0, target)
    ult = use_skill | prime

    # Rank healing by predicted danger. Do not waste a long cooldown topping
    # off an ally who can recover while out of contact.
    lost = allies[:, CAP] - allies[:, HP]
    remain = allies[:, HP] - danger
    caster = allies[:, JOB] == MAGE
    protect = caster & ((lost >= 4) | (incoming > 0))
    urgency = (
        lost * 0.46
        + incoming * 0.67
        + 32 * (remain < 26)
        - 0.40 * allies[:, HP]
        + 65 * ((remain <= 5) & (incoming > 0))
        + 10 * (allies[:, JOB] == PRIEST)
        + 74 * protect
    )
    minor = joint[1:6, 0] & va & ((lost > 0) | (danger > 0))
    save = (
        joint[1:6, 1]
        & va
        & (
            (lost >= 150)
            | ((remain <= 6) & (incoming > 0) & (allies[:, HP] <= 32))
            | (allies[:, HP] < 15)
            | (caster & (remain <= 24) & (incoming > 0))
        )
    )
    pt = jnp.where(
        jnp.any(save),
        _pick(urgency, save) + 1,
        jnp.where(jnp.any(minor), _pick(urgency, minor) + 1, 0),
    )
    target = jnp.where(priest, pt, target)
    ult = jnp.where(priest, jnp.any(save), ult).astype(jnp.int32)
    legal = joint[target, ult]

    # A common route keeps the front and back line in aura range. Each actor
    # can follow a recently observed foe briefly after breaking line of sight.
    seen = jnp.any(vf)
    age = jnp.where(seen, 0.0, jnp.where(memory[2] < 0, -1.0, memory[2] + 1.0))
    trace = jnp.where(seen, f[focus], memory[:2])
    fresh = (age >= 0) & (age < 4) & (_norm(trace - pos) > 1.0)
    frontline = va & (allies[:, JOB] != PRIEST)
    centroid = jnp.sum(frontline[:, None] * a, axis=0) / jnp.maximum(
        1, jnp.sum(frontline)
    )
    center = jnp.where(jnp.any(frontline), centroid, line)
    # Make a small staggered formation. Retreating into our own red zone costs
    # twice as much as an ordinary fall, so hold the rear outside the strip.
    offset = jnp.where(
        warrior,
        0.95,
        jnp.where(rogue, 0.45, jnp.where(priest, -1.25, jnp.where(mage, -0.65, 0.0))),
    )
    lane = jnp.where(
        mage,
        -0.65,
        jnp.where(hunter, 0.7, jnp.where(warrior, -0.35, jnp.where(rogue, 0.8, 0.0))),
    )
    pocket = line + forward * offset + normal * lane
    advance = jnp.where(obs.context_features[0] > 200, 2.25, 0.0)
    destination = pocket + forward * advance
    route = jnp.where(fresh & ~priest, trace, destination) - pos
    route = jnp.where(_norm(route) < 0.55, jnp.zeros(2), route)

    # Score the nine candidate moves by range band, predicted melee exposure,
    # ally auras and local congestion. Geometry steering then realizes the move.
    point = pos + DIR * own[SPEED]
    sep = _norm(point[:, None, :] - f[None, :, :])
    gap = _norm(point[:, None, :] - a[None, :, :])
    goal = sep[:, focus]
    band = jnp.where(hunter, 3.23, jnp.where(mage, 2.68, 1.07))
    influence = jnp.sum(
        jnp.maximum(2.4 - sep, 0.0) * (vf & ((role == ROGUE) | (role == WARRIOR))),
        axis=1,
    )
    aura = jnp.sum(
        (gap <= 1.98) * (va & ((allies[:, JOB] == MAGE) | (allies[:, JOB] == WARRIOR))),
        axis=1,
    )
    space = jnp.sum(jnp.maximum(1.0 - gap, 0.0) * (va & (jnp.arange(5) != me)), axis=1)
    backline = mage | hunter
    utility = (
        -jnp.abs(goal - band) * 2.4
        - jnp.maximum(goal - own[REACH], 0.0) * 1.8
        - influence * backline * 1.6
        + aura * 0.75
        - 1.75 * space
    )
    # Choose a position from which the most urgent ally can be healed while
    # maintaining separation from melee. Follow the group through fog.
    patient = _pick(urgency - _norm(a - pos) * 2, va)
    nearest = jnp.min(jnp.where(vf, sep, 12.0), axis=1)
    healer = (
        -2.8 * jnp.maximum(gap[:, patient] - 2.7, 0.0)
        - 1.0 * _norm(point - center)
        + jnp.minimum(nearest, 4.3) * 1.9
        - 1.8 * space
        - influence
    )
    # Reward several legal follow-up options and deny enemy melee range.
    fight_range = own[REACH]
    nearest_foe = jnp.min(jnp.where(vf, sep, 99.0), axis=1)
    options = jnp.sum(
        (vf & obs.enemy_visibility_mask) * (sep <= fight_range - 0.04), axis=1
    )
    utility += jnp.minimum(2, options) * 1.3
    # Test one ray per possible move. This is an estimate before contact
    # projection. A round pillar can occlude even a target inside the band.
    clear = jax.vmap(has_clear_line_of_sight, in_axes=(0, None, None))(
        point, f[focus], obs.map_obstacle_features
    )
    firing_line = clear & (goal <= fight_range)
    utility += backline * (clear * 2.2 + firing_line * 4.5)
    utility -= jnp.maximum(fight_range * 0.9 - nearest_foe, 0.0) * jnp.where(
        backline, 2.1, 0.0
    )
    utility += 1.8 * warrior * jnp.sum((gap < 2.0) * va, axis=1)
    in_danger = (own[HP] < own[CAP] * 0.38) & (own[HP] > 0)
    priest_slot = _pick(-_norm(a - pos), va & (allies[:, JOB] == PRIEST))
    can_heal = jnp.any(va & (allies[:, JOB] == PRIEST))
    utility -= (
        (in_danger & can_heal) * jnp.maximum(gap[:, priest_slot] - 2.5, 0.0) * 3.0
    )
    healer -= 1.2 * jnp.sum(jnp.maximum(gap - 3.0, 0.0) * (va & (lost > 12)), axis=1)
    # Compare current and projected contact. A caster should prefer a square
    # from which it can threaten the intruder while still covered by the tank.
    depth = (point - line) @ forward
    advance_cost = jnp.maximum(depth - offset - 1.0, 0.0) * jnp.where(
        jnp.sum(va) >= 4, 3.2, 6.0
    )
    home_cost = jnp.maximum(-depth - 1.8, 0.0) * 5.0
    hold = jnp.maximum(_norm(point - pocket) - 1.25, 0.0)
    covered = jnp.sum((gap < 1.98) * (va & (allies[:, JOB] == WARRIOR)), axis=1)
    utility += 1.8 * covered + 1.2 * aura
    # The burst caster contributes more damage per tick than the frontline.
    # Give it cover and keep it within the reach of a basic heal.
    mage_slot = _pick(-_norm(a - pos), va & caster)
    escort = jnp.any(va & caster)
    utility += (mage * 4.5) * covered
    utility -= (mage & can_heal) * 3.2 * jnp.maximum(gap[:, priest_slot] - 2.45, 0.0)
    utility -= (warrior & escort) * 4.4 * jnp.maximum(gap[:, mage_slot] - 1.6, 0.0)
    healer -= escort * (7.5 * jnp.maximum(gap[:, mage_slot] - 2.10, 0.0))
    # Hold the fragile diver in reserve when the target is beyond friendly
    # fire support. Let it commit as soon as the target enters the pocket.
    isolated = rogue & (close[focus] < 28.0) & (health[focus] > 40)
    utility -= isolated * (jnp.maximum(depth - 0.35, 0.0) * 4.6 + 1.8 * hold)
    utility -= hold * jnp.where(warrior | rogue, 1.35, 1.8) + advance_cost + home_cost
    healer += covered * 1.4 - 1.45 * hold - 1.6 * advance_cost - 0.75 * home_cost
    move = _pick(jnp.where(priest, healer, utility), mask.move_mask)
    # Use the real destination for distant pursuits so obstacle steering can
    # select an end of a wall rather than the nearest point on its face.
    chase = (
        seen
        & ~priest
        & (dist[focus] > own[REACH] + 1.1)
        & (jnp.dot(pos - line, forward) < -1.4)
    )
    obstructed = seen & ~obs.enemy_visibility_mask[focus] & ~jnp.any(basic)
    chase |= (
        obstructed
        & backline
        & ~jnp.any(firing_line & mask.move_mask)
        & (intrusion[focus] < 3.5)
    )
    intent = jnp.where(seen, jnp.where(chase, f[focus] - pos, DIR[move]), route)
    stalled = jnp.where(
        (_norm(pos - memory[3:5]) < 0.12) & (_norm(intent) > 0.8), memory[5] + 1.0, 0.0
    )
    side = jnp.where((me % 2) == 0, 1.0, -1.0)
    intent = jnp.where(
        (stalled >= 3.0) & (~seen | chase), intent + normal * side * 3.0, intent
    )
    movement = choose_fast_move(tables, obs, mask, intent, approach=chase | ~seen)
    carry = jnp.concatenate((trace, age[None], pos, stalled[None])).astype(jnp.float32)
    return ActorAction(
        movement,
        jnp.where(legal, target, 0).astype(jnp.int32),
        jnp.where(legal, ult, 0).astype(jnp.int32),
    ), carry
