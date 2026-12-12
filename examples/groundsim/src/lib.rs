//! Reference-domain behaviour and rules; none of these types are used by the simulation library.
pub mod doctrine;
pub mod mlp;
#[cfg(feature = "rch-live")]
pub mod geography;
#[cfg(feature = "rch-live")]
pub mod rch;

use digitalrust_simulation::{
    Action, Behaviour, Entity, Goal, GoalStatus, Metamodel, Metric, Observation, Rules, World,
};
use serde_json::{Value, json};
use std::collections::BTreeMap;

/// Load and compose the 3-layer GroundSim metamodel: C2SIM Core -> SMX Profile -> GroundSim Game Extension.
pub fn load_ground_metamodel() -> Result<Metamodel, String> {
    let core: Metamodel =
        serde_json::from_str(include_str!("../../../docs/simulation/c2sim-core-layer.json"))
            .map_err(|e| format!("invalid core metamodel: {e}"))?;
    let smx: Metamodel =
        serde_json::from_str(include_str!("../../../docs/simulation/c2sim-smx-profile.json"))
            .map_err(|e| format!("invalid SMX profile: {e}"))?;
    let game: Metamodel = serde_json::from_str(include_str!("../data/ground-metamodel.json"))
        .map_err(|e| format!("invalid GroundSim metamodel: {e}"))?;
    Metamodel::compose(&[&core, &smx, &game])
}

type Changes = Vec<(String, Option<String>, Value)>;
/// Manhattan radius around a `GameZone` within which alive units contest control.
pub const ZONE_CONTROL_RADIUS: i64 = 2;
/// Points awarded per tick for strict majority control of a `GameZone`.
pub const ZONE_CONTROL_POINTS: i64 = 1;
/// Bonus combat points awarded for destroying an enemy unit (on top of +1 per hit).
pub const KILL_BONUS_POINTS: i64 = 3;
fn number(entity: &Entity, key: &str) -> i64 {
    entity
        .properties
        .get(key)
        .and_then(Value::as_i64)
        .unwrap_or_default()
}
/// Format a compact, human-readable synthetic display name such as `SIMRed1` or `SIMBlue0`.
pub fn unit_display_name(id: &str) -> String {
    let mut out = String::from("SIM");
    for part in id.split('-').filter(|p| !p.is_empty()) {
        let mut chars = part.chars();
        if let Some(first) = chars.next() {
            out.extend(first.to_uppercase());
            out.push_str(chars.as_str());
        }
    }
    out
}

fn text<'a>(entity: &'a Entity, key: &str) -> &'a str {
    entity
        .properties
        .get(key)
        .and_then(Value::as_str)
        .unwrap_or_default()
}

// Stable seeded rolls make a game replay reproducible; 1..=100 is the die range.
fn roll(seed: u64, tick: u64, id: &str, stream: u64) -> i64 {
    let mut n = seed ^ tick.wrapping_mul(0x9e3779b97f4a7c15) ^ stream;
    for byte in id.bytes() {
        n = (n ^ u64::from(byte)).wrapping_mul(0x100000001b3);
    }
    n ^= n >> 30;
    n = n.wrapping_mul(0xbf58476d1ce4e5b9);
    n ^= n >> 27;
    n = n.wrapping_mul(0x94d049bb133111eb);
    n ^= n >> 31;
    (n % 100 + 1) as i64
}
pub(crate) fn side_id(entity: &Entity) -> Option<&str> {
    entity
        .relationships
        .get("side")
        .and_then(|ids| ids.first())
        .map(String::as_str)
}
fn is_same_side(a: &Entity, b: &Entity) -> bool {
    match (side_id(a), side_id(b)) {
        (Some(sa), Some(sb)) => sa == sb,
        _ => text(a, "team") == text(b, "team"),
    }
}
fn is_hostile_with<'a>(
    a: &Entity,
    b: &Entity,
    lookup_side: impl Fn(&str) -> Option<&'a Entity>,
) -> bool {
    if let (Some(sa), Some(sb)) = (side_id(a), side_id(b)) {
        if sa == sb {
            return false;
        }
        if let Some(side_entity) = lookup_side(sa) {
            return side_entity
                .relationships
                .get("hostile_to")
                .is_some_and(|targets| targets.iter().any(|t| t == sb));
        }
    }
    text(a, "team") != text(b, "team")
}
fn alive(e: &Entity) -> bool {
    e.kind == "GroundUnit"
        && !matches!(text(e, "operational_status"), "NOP" | "TNOPS")
        && e.properties.get("destroyed").and_then(Value::as_bool) != Some(true)
}
const CONTACT_MEMORY_TICKS: u64 = 4;
const SQUAD_COHESION_DIST: i64 = 2;

#[derive(Clone, Debug)]
struct Contact {
    id: String,
    x: i64,
    y: i64,
    shield: i64,
    tick: u64,
}
fn dist_sq(ax: i64, ay: i64, bx: i64, by: i64) -> i128 {
    let dx = i128::from(ax) - i128::from(bx);
    let dy = i128::from(ay) - i128::from(by);
    dx * dx + dy * dy
}
fn manhattan(ax: i64, ay: i64, bx: i64, by: i64) -> i64 {
    (ax - bx).abs() + (ay - by).abs()
}
fn within(a: &Entity, b: &Entity, range: i64) -> bool {
    let r = i128::from(range.max(0));
    dist_sq(number(a, "x"), number(a, "y"), number(b, "x"), number(b, "y")) <= r * r
}
fn parse_contacts(value: Option<&Value>) -> Vec<Contact> {
    let Some(items) = value.and_then(Value::as_array) else {
        return Vec::new();
    };
    items
        .iter()
        .filter_map(|v| {
            Some(Contact {
                id: v.get("id")?.as_str()?.to_owned(),
                x: v.get("x")?.as_i64()?,
                y: v.get("y")?.as_i64()?,
                shield: v.get("shield")?.as_i64()?,
                tick: v.get("tick").and_then(Value::as_u64).unwrap_or(0),
            })
        })
        .collect()
}
fn parse_last_seen(value: Option<&Value>) -> Vec<Contact> {
    let Some(map) = value.and_then(Value::as_object) else {
        return Vec::new();
    };
    map.iter()
        .filter_map(|(id, v)| {
            Some(Contact {
                id: id.clone(),
                x: v.get("x")?.as_i64()?,
                y: v.get("y")?.as_i64()?,
                shield: v.get("shield")?.as_i64()?,
                tick: v.get("tick")?.as_u64()?,
            })
        })
        .collect()
}
fn should_retreat(agent: &Entity, enemies: &[Contact], allies: &[Contact]) -> bool {
    if enemies.is_empty() {
        return false;
    }
    let (ax, ay) = (number(agent, "x"), number(agent, "y"));
    let threat_range = i128::from(number(agent, "weapon_range").max(0) + 1);
    let threat_sq = threat_range * threat_range;
    let close_enemies = enemies
        .iter()
        .filter(|e| dist_sq(ax, ay, e.x, e.y) <= threat_sq)
        .count();
    if close_enemies == 0 {
        return false;
    }
    let shield = number(agent, "shield");
    let has_healthier_ally = allies.iter().any(|a| a.shield > shield);
    let heavily_outnumbered = close_enemies >= allies.len() + 2 && !allies.is_empty();
    (shield <= 1 && has_healthier_ally) || heavily_outnumbered
}
fn choose_step(
    agent: &Entity,
    observation: &Observation,
    seed: u64,
    occupied: &[(i64, i64)],
    squad_mates: &[Contact],
    score_cell: impl Fn(i64, i64) -> i64,
) -> Option<(i64, i64)> {
    let (ax, ay) = (number(agent, "x"), number(agent, "y"));
    let (width, height) = observation
        .entities
        .iter()
        .find(|e| e.kind == "Environment")
        .map(|e| (number(e, "width"), number(e, "height")))
        .unwrap_or((10, 10));
    let x_first = seed
        .wrapping_add(observation.tick)
        .wrapping_add(agent.id.bytes().map(u64::from).sum::<u64>())
        .is_multiple_of(2);
    let dirs: [(i64, i64); 4] = if x_first {
        [(1, 0), (-1, 0), (0, 1), (0, -1)]
    } else {
        [(0, 1), (0, -1), (1, 0), (-1, 0)]
    };
    let mut best: Option<(i64, i64, i64)> = None;
    for (dx, dy) in dirs {
        let (nx, ny) = (ax + dx, ay + dy);
        if nx < 0 || ny < 0 || nx >= width || ny >= height {
            continue;
        }
        let occ_penalty = if occupied.contains(&(nx, ny)) {
            -100
        } else {
            0
        };
        // Maintain group cohesion: reward staying within SQUAD_COHESION_DIST of a squadmate,
        // penalize drifting apart, and avoid crowding more than 2 adjacent allies.
        let cohesion = if squad_mates.is_empty() {
            0
        } else {
            let min_d = squad_mates
                .iter()
                .map(|a| manhattan(nx, ny, a.x, a.y))
                .min()
                .unwrap_or(0);
            let adj = squad_mates
                .iter()
                .filter(|a| manhattan(nx, ny, a.x, a.y) == 1)
                .count() as i64;
            let stay_close = if min_d <= SQUAD_COHESION_DIST {
                2
            } else {
                -2 * (min_d - SQUAD_COHESION_DIST)
            };
            let crowd_penalty = if adj >= 3 { -(adj - 2) } else { 0 };
            stay_close + crowd_penalty
        };
        let total = score_cell(nx, ny) + occ_penalty + cohesion;
        if best.is_none_or(|(best_score, _, _)| total > best_score) {
            best = Some((total, dx, dy));
        }
    }
    best.map(|(_, dx, dy)| (dx, dy))
}
pub struct GroundBehaviour;
impl Behaviour for GroundBehaviour {
    fn can_act(&self, agent: &Entity) -> bool {
        alive(agent)
    }
    fn uses_co_located(&self) -> bool {
        false
    }
    fn order(&self, mut agents: Vec<String>, world: &World) -> Vec<String> {
        agents.sort_by(|a, b| {
            number(&world.entities[b], "initiative")
                .cmp(&number(&world.entities[a], "initiative"))
                .then_with(|| a.cmp(b))
        });
        agents
    }
    fn observe(&self, agent: &Entity, observation: &Observation) -> BTreeMap<String, Value> {
        let mut beliefs = agent.beliefs.clone();
        let zones: serde_json::Map<String, Value> = observation
            .entities
            .iter()
            .filter(|e| e.kind == "GameZone")
            .map(|e| (e.id.clone(), json!({"x":number(e,"x"),"y":number(e,"y")})))
            .collect();
        beliefs.insert("zones".into(), Value::Object(zones));
        let radar = number(agent, "radar");
        let (ax, ay) = (number(agent, "x"), number(agent, "y"));
        let lookup_side = |id: &str| {
            observation
                .entities
                .iter()
                .find(|e| e.kind == "ForceSide" && e.id == id)
        };
        let mut visible_enemies: Vec<Contact> = observation
            .entities
            .iter()
            .filter(|e| {
                alive(e)
                    && is_hostile_with(agent, e, lookup_side)
                    && within(agent, e, radar)
            })
            .map(|e| Contact {
                id: e.id.clone(),
                x: number(e, "x"),
                y: number(e, "y"),
                shield: number(e, "shield"),
                tick: observation.tick,
            })
            .collect();
        visible_enemies.sort_by(|a, b| a.id.cmp(&b.id));
        let visible_ally_entities: Vec<&Entity> = observation
            .entities
            .iter()
            .filter(|e| {
                alive(e) && e.id != agent.id && is_same_side(agent, e) && within(agent, e, radar)
            })
            .collect();
        let mut visible_allies: Vec<Contact> = visible_ally_entities
            .iter()
            .map(|e| Contact {
                id: e.id.clone(),
                x: number(e, "x"),
                y: number(e, "y"),
                shield: number(e, "shield"),
                tick: observation.tick,
            })
            .collect();
        visible_allies.sort_by(|a, b| a.id.cmp(&b.id));

        // Squad membership: friends currently within SQUAD_COHESION_DIST form an active group.
        let squad_mates: Vec<Contact> = visible_allies
            .iter()
            .filter(|a| manhattan(ax, ay, a.x, a.y) <= SQUAD_COHESION_DIST)
            .cloned()
            .collect();
        let squad_leader = std::iter::once((number(agent, "shield"), agent.id.as_str()))
            .chain(squad_mates.iter().map(|a| (a.shield, a.id.as_str())))
            .max_by(|a, b| a.0.cmp(&b.0).then_with(|| b.1.cmp(a.1)))
            .map(|(_, id)| id.to_owned())
            .unwrap_or_else(|| agent.id.clone());

        // Shared radar: acknowledge enemies spotted by visible allies on the same ForceSide.
        let mut shared_contacts: BTreeMap<String, Contact> = BTreeMap::new();
        for ally in &visible_ally_entities {
            let ally_radar = number(ally, "radar");
            for enemy in observation.entities.iter().filter(|e| {
                alive(e)
                    && is_hostile_with(agent, e, lookup_side)
                    && within(ally, e, ally_radar)
            }) {
                if !visible_enemies.iter().any(|v| v.id == enemy.id) {
                    shared_contacts.insert(
                        enemy.id.clone(),
                        Contact {
                            id: enemy.id.clone(),
                            x: number(enemy, "x"),
                            y: number(enemy, "y"),
                            shield: number(enemy, "shield"),
                            tick: observation.tick,
                        },
                    );
                }
            }
        }
        let shared_list: Vec<Contact> = shared_contacts.into_values().collect();

        let mut last_seen: serde_json::Map<String, Value> = serde_json::Map::new();
        for old in parse_last_seen(agent.beliefs.get("last_seen")) {
            let fresh = observation.tick.saturating_sub(old.tick) <= CONTACT_MEMORY_TICKS;
            let cleared_cell = (old.x, old.y) == (ax, ay);
            if fresh && !cleared_cell {
                last_seen.insert(
                    old.id,
                    json!({"x":old.x,"y":old.y,"shield":old.shield,"tick":old.tick}),
                );
            }
        }
        for enemy in visible_enemies.iter().chain(&shared_list) {
            last_seen.insert(
                enemy.id.clone(),
                json!({"x":enemy.x,"y":enemy.y,"shield":enemy.shield,"tick":enemy.tick}),
            );
        }
        let weapon_range = i128::from(number(agent, "weapon_range").max(0));
        let in_weapon_range = visible_enemies
            .iter()
            .any(|e| dist_sq(ax, ay, e.x, e.y) <= weapon_range * weapon_range);
        let has_other_ally = !visible_allies.is_empty();
        let posture = if should_retreat(agent, &visible_enemies, &visible_allies) {
            "retreat"
        } else if in_weapon_range {
            "engage"
        } else if squad_mates.is_empty() && has_other_ally {
            // Isolated from squad while a friendly unit is visible: link up to form a group.
            "regroup"
        } else if !visible_enemies.is_empty() || !shared_list.is_empty() {
            "intercept"
        } else if !last_seen.is_empty() {
            "investigate"
        } else {
            "advance"
        };
        let enemy_json: Vec<Value> = visible_enemies
            .iter()
            .map(|e| json!({"id":e.id,"x":e.x,"y":e.y,"shield":e.shield}))
            .collect();
        let shared_json: Vec<Value> = shared_list
            .iter()
            .map(|e| json!({"id":e.id,"x":e.x,"y":e.y,"shield":e.shield}))
            .collect();
        let ally_json: Vec<Value> = visible_allies
            .iter()
            .map(|a| json!({"id":a.id,"x":a.x,"y":a.y,"shield":a.shield}))
            .collect();
        let squad_ids: Vec<&str> = squad_mates.iter().map(|a| a.id.as_str()).collect();
        beliefs.insert("visible_enemies".into(), Value::Array(enemy_json));
        beliefs.insert("shared_enemies".into(), Value::Array(shared_json));
        beliefs.insert("visible_allies".into(), Value::Array(ally_json));
        beliefs.insert("squad_mates".into(), json!(squad_ids));
        beliefs.insert("squad_leader".into(), json!(squad_leader));
        beliefs.insert("last_seen".into(), Value::Object(last_seen));
        beliefs.insert("posture".into(), json!(posture));
        beliefs
    }
    fn propose(
        &self,
        agent: &Entity,
        observation: &Observation,
        goals: &[Goal],
        seed: u64,
    ) -> Option<Action> {
        let goal = goals
            .iter()
            .filter(|g| {
                g.owner == agent.id
                    && g.status == GoalStatus::Active
                    && g.dependencies.iter().all(|id| {
                        goals
                            .iter()
                            .any(|dep| dep.id == *id && dep.status == GoalStatus::Achieved)
                    })
            })
            .max_by(|a, b| a.priority.cmp(&b.priority).then_with(|| b.id.cmp(&a.id)))?;
        let (ax, ay) = (number(agent, "x"), number(agent, "y"));
        let weapon_range = i128::from(number(agent, "weapon_range").max(0));
        let enemies = parse_contacts(agent.beliefs.get("visible_enemies"));
        let shared_enemies = parse_contacts(agent.beliefs.get("shared_enemies"));
        let allies = parse_contacts(agent.beliefs.get("visible_allies"));
        let squad_mates: Vec<Contact> = allies
            .iter()
            .filter(|a| manhattan(ax, ay, a.x, a.y) <= SQUAD_COHESION_DIST)
            .cloned()
            .collect();
        let last_seen = parse_last_seen(agent.beliefs.get("last_seen"));
        let mut occupied: Vec<(i64, i64)> = allies.iter().map(|a| (a.x, a.y)).collect();
        occupied.extend(enemies.iter().map(|e| (e.x, e.y)));
        let posture = agent
            .beliefs
            .get("posture")
            .and_then(Value::as_str)
            .unwrap_or("advance");

        let pick_shot_target = || -> Option<&Contact> {
            enemies
                .iter()
                .filter(|e| dist_sq(ax, ay, e.x, e.y) <= weapon_range * weapon_range)
                .min_by(|a, b| {
                    a.shield
                        .cmp(&b.shield)
                        .then_with(|| dist_sq(ax, ay, a.x, a.y).cmp(&dist_sq(ax, ay, b.x, b.y)))
                        .then_with(|| a.id.cmp(&b.id))
                })
        };

        match posture {
            "retreat" => {
                if let Some(nearest_enemy) = enemies.iter().min_by(|a, b| {
                    dist_sq(ax, ay, a.x, a.y)
                        .cmp(&dist_sq(ax, ay, b.x, b.y))
                        .then_with(|| a.id.cmp(&b.id))
                }) {
                    let my_shield = number(agent, "shield");
                    let rally = allies
                        .iter()
                        .filter(|a| a.shield > my_shield)
                        .min_by(|a, b| {
                            dist_sq(ax, ay, a.x, a.y)
                                .cmp(&dist_sq(ax, ay, b.x, b.y))
                                .then_with(|| a.id.cmp(&b.id))
                        })
                        .or_else(|| {
                            allies.iter().min_by(|a, b| {
                                dist_sq(ax, ay, a.x, a.y)
                                    .cmp(&dist_sq(ax, ay, b.x, b.y))
                                    .then_with(|| a.id.cmp(&b.id))
                            })
                        });
                    let curr_enemy_dist = manhattan(ax, ay, nearest_enemy.x, nearest_enemy.y);
                    if let Some((dx, dy)) =
                        choose_step(agent, observation, seed, &occupied, &[], |nx, ny| {
                            let enemy_dist = manhattan(nx, ny, nearest_enemy.x, nearest_enemy.y);
                            let rally_term = rally
                                .map(|r| -2 * manhattan(nx, ny, r.x, r.y))
                                .unwrap_or(0);
                            4 * enemy_dist + rally_term
                        })
                        && manhattan(ax + dx, ay + dy, nearest_enemy.x, nearest_enemy.y)
                            > curr_enemy_dist
                    {
                        return Some(Action {
                            actor: agent.id.clone(),
                            capability: "move".into(),
                            payload: json!({"dx":dx,"dy":dy}),
                        });
                    }
                }
                if let Some(target) = pick_shot_target() {
                    return Some(Action {
                        actor: agent.id.clone(),
                        capability: "shoot".into(),
                        payload: json!({"target":target.id}),
                    });
                }
                None
            }
            "engage" => {
                let target = pick_shot_target()?;
                Some(Action {
                    actor: agent.id.clone(),
                    capability: "shoot".into(),
                    payload: json!({"target":target.id}),
                })
            }
            "regroup" => {
                let friend = allies.iter().min_by(|a, b| {
                    dist_sq(ax, ay, a.x, a.y)
                        .cmp(&dist_sq(ax, ay, b.x, b.y))
                        .then_with(|| b.shield.cmp(&a.shield))
                        .then_with(|| a.id.cmp(&b.id))
                })?;
                let (dx, dy) =
                    choose_step(agent, observation, seed, &occupied, &[], |nx, ny| {
                        -4 * manhattan(nx, ny, friend.x, friend.y)
                    })?;
                Some(Action {
                    actor: agent.id.clone(),
                    capability: "move".into(),
                    payload: json!({"dx":dx,"dy":dy}),
                })
            }
            "intercept" => {
                let target = enemies
                    .iter()
                    .chain(&shared_enemies)
                    .min_by(|a, b| {
                        dist_sq(ax, ay, a.x, a.y)
                            .cmp(&dist_sq(ax, ay, b.x, b.y))
                            .then_with(|| a.shield.cmp(&b.shield))
                            .then_with(|| a.id.cmp(&b.id))
                    })?;
                let (dx, dy) = choose_step(
                    agent,
                    observation,
                    seed,
                    &occupied,
                    &squad_mates,
                    |nx, ny| -4 * manhattan(nx, ny, target.x, target.y),
                )?;
                Some(Action {
                    actor: agent.id.clone(),
                    capability: "move".into(),
                    payload: json!({"dx":dx,"dy":dy}),
                })
            }
            "investigate" => {
                let contact = last_seen.iter().max_by(|a, b| {
                    a.tick
                        .cmp(&b.tick)
                        .then_with(|| dist_sq(ax, ay, b.x, b.y).cmp(&dist_sq(ax, ay, a.x, a.y)))
                        .then_with(|| b.id.cmp(&a.id))
                })?;
                if (ax, ay) == (contact.x, contact.y) {
                    return None;
                }
                let (dx, dy) = choose_step(
                    agent,
                    observation,
                    seed,
                    &occupied,
                    &squad_mates,
                    |nx, ny| -4 * manhattan(nx, ny, contact.x, contact.y),
                )?;
                Some(Action {
                    actor: agent.id.clone(),
                    capability: "move".into(),
                    payload: json!({"dx":dx,"dy":dy}),
                })
            }
            _ => {
                let zone_id = goal.target.get("zone")?.as_str()?;
                let zone = agent.beliefs.get("zones")?.get(zone_id)?;
                let (zx, zy) = (zone.get("x")?.as_i64()?, zone.get("y")?.as_i64()?);
                if (ax, ay) == (zx, zy) {
                    return None;
                }
                let (dx, dy) = choose_step(
                    agent,
                    observation,
                    seed,
                    &occupied,
                    &squad_mates,
                    |nx, ny| -4 * manhattan(nx, ny, zx, zy),
                )?;
                Some(Action {
                    actor: agent.id.clone(),
                    capability: "move".into(),
                    payload: json!({"dx":dx,"dy":dy}),
                })
            }
        }
    }
}
pub struct GroundRules;
impl Rules for GroundRules {
    fn begin_round(&mut self, world: &mut World, seed: u64) -> Changes {
        let mut events = Vec::new();
        for e in world.entities.values_mut().filter(|e| alive(e)) {
            let initiative = roll(seed, world.tick, &e.id, 1);
            e.properties.insert("initiative".into(), json!(initiative));
            events.push((
                "unit.initiative".into(),
                Some(e.id.clone()),
                json!({"initiative":initiative}),
            ));
        }
        events
    }
    fn apply(&mut self, world: &mut World, action: Action, seed: u64) -> Result<Changes, String> {
        let actor = world.entities.get(&action.actor).ok_or("unknown actor")?;
        if !alive(actor) {
            return Err("unit is destroyed or invalid".into());
        }
        match action.capability.as_str() {
            "move" => {
                let dx = action
                    .payload
                    .get("dx")
                    .and_then(Value::as_i64)
                    .ok_or("missing dx")?;
                let dy = action
                    .payload
                    .get("dy")
                    .and_then(Value::as_i64)
                    .ok_or("missing dy")?;
                if !matches!((dx, dy), (1, 0) | (-1, 0) | (0, 1) | (0, -1)) {
                    return Err("move must be one cell".into());
                }
                let (x, y) = (number(actor, "x") + dx, number(actor, "y") + dy);
                let map = world
                    .entities
                    .values()
                    .find(|e| e.kind == "Environment")
                    .ok_or("no map")?;
                if x < 0 || y < 0 || x >= number(map, "width") || y >= number(map, "height") {
                    return Err("outside map".into());
                }
                let actor = world
                    .entities
                    .get_mut(&action.actor)
                    .ok_or("unknown actor")?;
                actor.properties.insert("x".into(), json!(x));
                actor.properties.insert("y".into(), json!(y));
                Ok(vec![(
                    "entity.position".into(),
                    Some(action.actor),
                    json!({"x":x,"y":y}),
                )])
            }
            "shoot" => {
                let target_id = action
                    .payload
                    .get("target")
                    .and_then(Value::as_str)
                    .ok_or("missing target")?
                    .to_owned();
                let target = world.entities.get(&target_id).ok_or("unknown target")?;
                let hostile =
                    is_hostile_with(actor, target, |id| world.entities.get(id));
                if !alive(target) || !hostile {
                    return Err("target is not an active hostile opponent".into());
                }
                if !within(actor, target, number(actor, "radar"))
                    || !within(actor, target, number(actor, "weapon_range"))
                {
                    return Err("target outside radar or weapon range".into());
                }
                let hit_roll = roll(seed, world.tick, &action.actor, 2);
                let hit = hit_roll <= number(actor, "effectiveness");
                let damage = if hit { number(actor, "damage") } else { 0 };
                let group = actor
                    .relationships
                    .get("group")
                    .and_then(|ids| ids.first())
                    .cloned()
                    .ok_or("missing group")?;
                let shield = (number(target, "shield") - damage).max(0);
                let killed = hit && shield == 0;
                let combat_pts = i64::from(hit) + if killed { KILL_BONUS_POINTS } else { 0 };
                let unit_score = number(actor, "score") + combat_pts;
                let group_score =
                    number(world.entities.get(&group).ok_or("unknown group")?, "score")
                        + combat_pts;
                let (x, y) = (number(target, "x"), number(target, "y"));
                let mut changes = vec![(
                    "interaction.shot".into(),
                    Some(action.actor.clone()),
                    json!({"target":target_id,"hit":hit,"damage":damage,"shield":shield}),
                )];
                if hit {
                    world
                        .entities
                        .get_mut(&action.actor)
                        .ok_or("unknown actor")?
                        .properties
                        .insert("score".into(), json!(unit_score));
                    world
                        .entities
                        .get_mut(&group)
                        .ok_or("unknown group")?
                        .properties
                        .insert("score".into(), json!(group_score));
                    let metric = Metric {
                        name: format!("{group}.score"),
                        value: group_score,
                        unit: "points".into(),
                    };
                    changes.push((
                        "metric.updated".into(),
                        Some(group.clone()),
                        serde_json::to_value(metric).map_err(|e| e.to_string())?,
                    ));
                    let target = world.entities.get_mut(&target_id).ok_or("unknown target")?;
                    let op_status = match shield {
                        0 => "NOP",
                        1 => "MOPS",
                        _ => "OPR",
                    };
                    target.properties.insert("shield".into(), json!(shield));
                    target
                        .properties
                        .insert("destroyed".into(), json!(shield == 0));
                    target
                        .properties
                        .insert("operational_status".into(), json!(op_status));
                    changes.push((
                        "entity.state".into(),
                        Some(target_id.clone()),
                        json!({"shield":shield,"destroyed":shield==0,"operational_status":op_status}),
                    ));
                    if shield == 0 {
                        let mecp_severity =
                            if side_id(target) == Some("side-red") || text(target, "team") == "red"
                            {
                                0 // Mayday (red)
                            } else if side_id(target) == Some("side-blue")
                                || text(target, "team") == "blue"
                            {
                                2 // Safety (green)
                            } else {
                                3 // Routine
                            };
                        changes.push((
                            "entity.destroyed".into(),
                            Some(target_id.clone()),
                            json!({"x":x,"y":y}),
                        ));
                        let display = unit_display_name(&target_id);
                        changes.push((
                            "exercise.mecp".into(),
                            Some(target_id),
                            json!({"x":x,"y":y,"content":format!("MECP/{mecp_severity}/X03 {display} destroyed")}),
                        ));
                    }
                }
                Ok(changes)
            }
            _ => Err("unknown action".into()),
        }
    }
    fn evaluate_goals(&mut self, world: &mut World) -> Changes {
        let non_operational: Vec<String> = world
            .entities
            .values()
            .filter(|e| e.kind == "GroundUnit" && !alive(e))
            .map(|e| e.id.clone())
            .collect();
        let mut changes = Vec::new();
        // Balanced Objective Zone Control: strict majority within ZONE_CONTROL_RADIUS of a GameZone
        // awards +ZONE_CONTROL_POINTS per tick, capped at 50% of the opposing force's total combat
        // value so conquering a zone complements—but never replaces—combat effectiveness.
        let zones: Vec<(String, i64, i64)> = world
            .entities
            .values()
            .filter(|e| e.kind == "GameZone")
            .map(|z| (z.id.clone(), number(z, "x"), number(z, "y")))
            .collect();
        let group_sizes: BTreeMap<String, i64> = world
            .entities
            .values()
            .filter(|e| e.kind == "Group")
            .map(|g| {
                let n = g
                    .relationships
                    .get("subordinates")
                    .map(|s| s.len() as i64)
                    .unwrap_or(0);
                (g.id.clone(), n)
            })
            .collect();
        let total_units: i64 = group_sizes.values().sum();
        for (zone_id, zx, zy) in &zones {
            let mut counts: BTreeMap<String, usize> = BTreeMap::new();
            for unit in world.entities.values().filter(|e| alive(e)) {
                if manhattan(number(unit, "x"), number(unit, "y"), *zx, *zy) <= ZONE_CONTROL_RADIUS
                    && let Some(group_id) = unit
                        .relationships
                        .get("group")
                        .and_then(|ids| ids.first())
                {
                    *counts.entry(group_id.clone()).or_insert(0) += 1;
                }
            }
            let mut ranked: Vec<(String, usize)> = counts.into_iter().collect();
            ranked.sort_by(|a, b| b.1.cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
            let sole_controller = match ranked.as_slice() {
                [(g, c)] if *c > 0 => Some(g.clone()),
                [(g, c1), (_, c2), ..] if c1 > c2 => Some(g.clone()),
                _ => None,
            };
            if let Some(controller) = sole_controller {
                let own_units = group_sizes.get(&controller).copied().unwrap_or(0);
                let enemy_units = (total_units - own_units).max(1);
                // Each enemy unit is worth 3 hits + KILL_BONUS_POINTS (6 pts); zone cap = 50% of that.
                let zone_cap = (enemy_units * (3 + KILL_BONUS_POINTS)) / 2;
                let current_zone_pts = world
                    .entities
                    .get(&controller)
                    .and_then(|g| g.beliefs.get("zone_score"))
                    .and_then(Value::as_i64)
                    .unwrap_or(0);
                if current_zone_pts < zone_cap {
                    let award = ZONE_CONTROL_POINTS.min(zone_cap - current_zone_pts);
                    let new_zone_pts = current_zone_pts + award;
                    let new_total = if let Some(group) = world.entities.get_mut(&controller) {
                        let total = number(group, "score") + award;
                        group.properties.insert("score".into(), json!(total));
                        group
                            .beliefs
                            .insert("zone_score".into(), json!(new_zone_pts));
                        Some(total)
                    } else {
                        None
                    };
                    if let Some(total) = new_total {
                        changes.push((
                            "zone.controlled".into(),
                            Some(controller.clone()),
                            json!({
                                "zone": zone_id,
                                "controller": controller,
                                "award": award,
                                "zone_score": new_zone_pts,
                                "zone_cap": zone_cap,
                                "total_score": total
                            }),
                        ));
                        let metric = Metric {
                            name: format!("{controller}.score"),
                            value: total,
                            unit: "points".into(),
                        };
                        changes.push((
                            "metric.updated".into(),
                            Some(controller),
                            serde_json::to_value(metric).unwrap_or(Value::Null),
                        ));
                    }
                }
            }
        }
        let active_sides: std::collections::BTreeSet<String> = world
            .entities
            .values()
            .filter(|e| alive(e))
            .map(|e| {
                side_id(e)
                    .map(str::to_owned)
                    .unwrap_or_else(|| text(e, "team").to_owned())
            })
            .collect();
        let hostility_remains = active_sides.iter().any(|sa| {
            world
                .entities
                .get(sa)
                .and_then(|s| s.relationships.get("hostile_to"))
                .is_some_and(|targets| targets.iter().any(|t| active_sides.contains(t)))
        }) || (active_sides.len() > 1
            && !active_sides
                .iter()
                .any(|s| world.entities.get(s).is_some_and(|e| e.kind == "ForceSide")));
        for goal in &mut world.goals {
            if goal.status == GoalStatus::Active && non_operational.contains(&goal.owner) {
                goal.status = GoalStatus::Failed;
                changes.push((
                    "goal.progress".into(),
                    Some(goal.owner.clone()),
                    json!({"goal":goal.id,"progress":goal.progress,"status":goal.status}),
                ));
            }
            if goal.status == GoalStatus::Active && !hostility_remains {
                let owner_active = world.entities.get(&goal.owner).is_some_and(|owner| {
                    if let Some(s) = side_id(owner) {
                        active_sides.contains(s)
                    } else if let Some(subs) = owner.relationships.get("subordinates") {
                        subs.iter()
                            .any(|id| world.entities.get(id).is_some_and(alive))
                    } else {
                        active_sides.contains(text(owner, "team"))
                    }
                });
                goal.status = if owner_active {
                    GoalStatus::Achieved
                } else {
                    GoalStatus::Failed
                };
                changes.push((
                    "goal.progress".into(),
                    Some(goal.owner.clone()),
                    json!({"goal":goal.id,"progress":goal.progress,"status":goal.status}),
                ));
            }
        }
        changes.extend(evaluate(world, "score"));
        changes
    }
}
pub struct DafBehaviour;
impl Behaviour for DafBehaviour {
    fn uses_co_located(&self) -> bool {
        false
    }
    fn propose(&self, agent: &Entity, _: &Observation, goals: &[Goal], _: u64) -> Option<Action> {
        goals
            .iter()
            .any(|g| g.owner == agent.id && g.status == GoalStatus::Active)
            .then(|| Action {
                actor: agent.id.clone(),
                capability: "work".into(),
                payload: Value::Null,
            })
    }
}
pub struct DafRules;
impl Rules for DafRules {
    fn apply(&mut self, world: &mut World, action: Action, _: u64) -> Result<Changes, String> {
        if action.capability != "work" {
            return Err("unknown action".into());
        }
        let actor = world
            .entities
            .get_mut(&action.actor)
            .ok_or("unknown actor")?;
        if actor.kind != "dActor" {
            return Err("only actors can work".into());
        }
        let work = number(actor, "work") + 1;
        actor.properties.insert("work".into(), json!(work));
        Ok(vec![(
            "entity.state".into(),
            Some(action.actor),
            json!({"work":work}),
        )])
    }
    fn evaluate_goals(&mut self, world: &mut World) -> Changes {
        evaluate(world, "work")
    }
}
fn evaluate(world: &mut World, property: &str) -> Changes {
    let mut changes = Vec::new();
    let achieved: Vec<String> = world
        .goals
        .iter()
        .filter(|g| g.status == GoalStatus::Achieved)
        .map(|g| g.id.clone())
        .collect();
    for goal in &mut world.goals {
        if goal.status != GoalStatus::Active {
            continue;
        }
        let progress = world
            .entities
            .get(&goal.owner)
            .map(|e| number(e, property).max(0) as u64)
            .unwrap_or(0);
        let target = goal
            .success
            .get("score_at_least")
            .and_then(Value::as_u64)
            .unwrap_or(u64::MAX);
        let old = goal.progress;
        goal.progress = progress;
        if progress >= target
            && goal
                .dependencies
                .iter()
                .chain(&goal.subgoals)
                .all(|d| achieved.contains(d))
        {
            goal.status = GoalStatus::Achieved;
        } else if goal.deadline.is_some_and(|d| world.tick >= d) {
            goal.status = GoalStatus::Failed;
        }
        if goal.progress != old || goal.status != GoalStatus::Active {
            changes.push((
                "goal.progress".into(),
                Some(goal.owner.clone()),
                json!({"goal":goal.id,"progress":goal.progress,"status":goal.status}),
            ));
        }
    }
    changes
}
