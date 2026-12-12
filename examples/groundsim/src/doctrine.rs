//! Pluggable per-team decision doctrines for side-by-side comparison and tournaments:
//! FSM, Behaviour Tree, Utility AI, GOAP, BDI (persistent intentions), and offline-trained RL policy.
use crate::{
    Contact, GroundBehaviour, GroundRules, SQUAD_COHESION_DIST, alive, choose_step, dist_sq,
    manhattan,
    mlp::{MlpPolicy, MlpV2Policy, MlpV3Policy, mlp_propose, mlp_v2_propose, mlp_v3_propose},
    number, parse_contacts, parse_last_seen, should_retreat, side_id, text,
};
use digitalrust_simulation::{
    Action, Behaviour, Entity, Event, Goal, GoalStatus, Lifecycle, Metamodel, Observation,
    Publisher, Scenario, Simulation, World,
};
use digitalrust_simulation_krabmaga::Krabmaga;
use serde_json::{Value, json};
use std::collections::{BTreeMap, VecDeque};

/// Tunable linear policy weights used by `Doctrine::Utility` (hand-crafted) and `Doctrine::Rl` (offline-trained).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct PolicyWeights {
    pub base_shoot: i64,
    pub kill_bonus: i64,
    pub wound_weight: i64,
    pub focus_synergy: i64,
    pub low_shield_shoot_penalty: i64,
    pub retreat_threat_weight: i64,
    pub retreat_dist_weight: i64,
    pub retreat_ally_weight: i64,
    pub crossfire_penalty: i64,
    pub close_enemy_weight: i64,
    pub enter_range_bonus: i64,
    pub cohesion_bonus: i64,
    pub cohesion_leash: i64,
    pub regroup_weight: i64,
}
impl PolicyWeights {
    pub const HANDCRAFTED_UTILITY: Self = Self {
        base_shoot: 65,
        kill_bonus: 50,
        wound_weight: 15,
        focus_synergy: 12,
        low_shield_shoot_penalty: -35,
        retreat_threat_weight: 45,
        retreat_dist_weight: 20,
        retreat_ally_weight: 14,
        crossfire_penalty: -12,
        close_enemy_weight: 24,
        enter_range_bonus: 18,
        cohesion_bonus: 10,
        cohesion_leash: -8,
        regroup_weight: 22,
    };
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum Doctrine {
    Fsm,
    BehaviourTree,
    Utility,
    Goap,
    Bdi,
    Rl,
    Mlp,
    Mlp2,
    Mlp3,
}
impl Doctrine {
    pub const ALL: [Self; 6] = [
        Self::Fsm,
        Self::BehaviourTree,
        Self::Utility,
        Self::Goap,
        Self::Bdi,
        Self::Rl,
    ];
    pub fn parse(name: &str) -> Result<Self, String> {
        match name.to_ascii_lowercase().as_str() {
            "fsm" => Ok(Self::Fsm),
            "bt" | "behaviour-tree" | "behavior-tree" => Ok(Self::BehaviourTree),
            "utility" | "util" => Ok(Self::Utility),
            "goap" => Ok(Self::Goap),
            "bdi" => Ok(Self::Bdi),
            "rl" => Ok(Self::Rl),
            "mlp" | "mlp1" => Ok(Self::Mlp),
            "mlp2" | "vanguard" => Ok(Self::Mlp2),
            "mlp3" | "apex" => Ok(Self::Mlp3),
            _ => Err(format!(
                "unknown doctrine '{name}' (expected fsm, bt, utility, goap, bdi, rl, mlp, mlp2, or mlp3)"
            )),
        }
    }
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Fsm => "fsm",
            Self::BehaviourTree => "bt",
            Self::Utility => "utility",
            Self::Goap => "goap",
            Self::Bdi => "bdi",
            Self::Rl => "rl",
            Self::Mlp => "mlp",
            Self::Mlp2 => "mlp2",
            Self::Mlp3 => "mlp3",
        }
    }
}

/// Runs a chosen decision doctrine per team (`red` vs. `blue`) over the same BDI beliefs and rules.
#[derive(Clone, Debug)]
pub struct TeamBehaviour {
    pub red: Doctrine,
    pub blue: Doctrine,
    pub rl_weights: PolicyWeights,
    pub mlp_policy: std::sync::Arc<MlpPolicy>,
    pub mlp2_policy: std::sync::Arc<MlpV2Policy>,
    pub mlp3_policy: std::sync::Arc<MlpV3Policy>,
}
impl TeamBehaviour {
    pub fn new(red: Doctrine, blue: Doctrine) -> Self {
        Self {
            red,
            blue,
            rl_weights: PolicyWeights::HANDCRAFTED_UTILITY,
            mlp_policy: std::sync::Arc::new(MlpPolicy::default()),
            mlp2_policy: std::sync::Arc::new(MlpV2Policy::default()),
            mlp3_policy: std::sync::Arc::new(MlpV3Policy::default()),
        }
    }
    pub fn with_rl_weights(mut self, weights: PolicyWeights) -> Self {
        self.rl_weights = weights;
        self
    }
    pub fn with_mlp_policy(mut self, policy: std::sync::Arc<MlpPolicy>) -> Self {
        self.mlp_policy = policy;
        self
    }
    pub fn with_mlp2_policy(mut self, policy: std::sync::Arc<MlpV2Policy>) -> Self {
        self.mlp2_policy = policy;
        self
    }
    pub fn with_mlp3_policy(mut self, policy: std::sync::Arc<MlpV3Policy>) -> Self {
        self.mlp3_policy = policy;
        self
    }
    fn doctrine_for(&self, agent: &Entity) -> Doctrine {
        match side_id(agent) {
            Some("side-blue") => self.blue,
            Some("side-red") => self.red,
            _ => match text(agent, "team") {
                "blue" => self.blue,
                _ => self.red,
            },
        }
    }
}
impl Behaviour for TeamBehaviour {
    fn can_act(&self, agent: &Entity) -> bool {
        GroundBehaviour.can_act(agent)
    }
    fn uses_co_located(&self) -> bool {
        false
    }
    fn order(&self, agents: Vec<String>, world: &World) -> Vec<String> {
        GroundBehaviour.order(agents, world)
    }
    fn observe(&self, agent: &Entity, observation: &Observation) -> BTreeMap<String, Value> {
        let mut beliefs = GroundBehaviour.observe(agent, observation);
        let doctrine = self.doctrine_for(agent);
        beliefs.insert("doctrine".into(), json!(doctrine.as_str()));
        match doctrine {
            Doctrine::Fsm => update_fsm_state(agent, &mut beliefs),
            Doctrine::Bdi => update_bdi_commitment(agent, observation, &mut beliefs),
            _ => {}
        }
        beliefs
    }
    fn propose(
        &self,
        agent: &Entity,
        observation: &Observation,
        goals: &[Goal],
        seed: u64,
    ) -> Option<Action> {
        match self.doctrine_for(agent) {
            Doctrine::Fsm => fsm_propose(agent, observation, goals, seed),
            Doctrine::BehaviourTree => bt_propose(agent, observation, goals, seed),
            Doctrine::Utility => {
                utility_propose(agent, observation, goals, seed, PolicyWeights::HANDCRAFTED_UTILITY)
            }
            Doctrine::Goap => goap_propose(agent, observation, goals, seed),
            Doctrine::Bdi => bdi_propose(agent, observation, goals, seed),
            Doctrine::Rl => utility_propose(agent, observation, goals, seed, self.rl_weights),
            Doctrine::Mlp => mlp_propose(agent, observation, goals, seed, &self.mlp_policy),
            Doctrine::Mlp2 => mlp_v2_propose(agent, observation, goals, seed, &self.mlp2_policy),
            Doctrine::Mlp3 => mlp_v3_propose(agent, observation, goals, seed, &self.mlp3_policy),
        }
    }
}

fn active_goal<'a>(agent: &Entity, goals: &'a [Goal]) -> Option<&'a Goal> {
    goals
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
        .max_by(|a, b| a.priority.cmp(&b.priority).then_with(|| b.id.cmp(&a.id)))
}

fn map_bounds(observation: &Observation) -> (i64, i64) {
    observation
        .entities
        .iter()
        .find(|e| e.kind == "Environment")
        .map(|e| (number(e, "width"), number(e, "height")))
        .unwrap_or((10, 10))
}

fn goal_zone(agent: &Entity, goal: &Goal) -> Option<(i64, i64)> {
    let zid = goal.target.get("zone")?.as_str()?;
    let z = agent.beliefs.get("zones")?.get(zid)?;
    Some((z.get("x")?.as_i64()?, z.get("y")?.as_i64()?))
}

// ---------------------------------------------------------------------------
// 1. Finite State Machine (FSM) with hysteresis
// ---------------------------------------------------------------------------

fn update_fsm_state(agent: &Entity, beliefs: &mut BTreeMap<String, Value>) {
    let prev = agent
        .beliefs
        .get("fsm_state")
        .and_then(Value::as_str)
        .unwrap_or("Advance");
    let (ax, ay) = (number(agent, "x"), number(agent, "y"));
    let wr = i128::from(number(agent, "weapon_range").max(0));
    let enemies = parse_contacts(beliefs.get("visible_enemies"));
    let allies = parse_contacts(beliefs.get("visible_allies"));
    let squad_mates: Vec<Contact> = allies
        .iter()
        .filter(|a| manhattan(ax, ay, a.x, a.y) <= SQUAD_COHESION_DIST)
        .cloned()
        .collect();
    let in_range = enemies
        .iter()
        .any(|e| dist_sq(ax, ay, e.x, e.y) <= wr * wr);
    let safe_dist_sq = (wr + 2) * (wr + 2);
    let still_threatened = enemies
        .iter()
        .any(|e| dist_sq(ax, ay, e.x, e.y) <= safe_dist_sq);

    let keep_retreating =
        prev == "Retreat" && still_threatened && number(agent, "shield") <= 1 && !allies.is_empty();
    let next = if keep_retreating || should_retreat(agent, &enemies, &allies) {
        "Retreat"
    } else if in_range {
        "Engage"
    } else if squad_mates.is_empty() && !allies.is_empty() {
        "Regroup"
    } else if !enemies.is_empty() {
        "Intercept"
    } else {
        "Advance"
    };
    beliefs.insert("fsm_state".into(), json!(next));
}

fn simple_step_toward(
    agent: &Entity,
    observation: &Observation,
    tx: i64,
    ty: i64,
    occupied: &[(i64, i64)],
    away: bool,
) -> Option<(i64, i64)> {
    let (ax, ay) = (number(agent, "x"), number(agent, "y"));
    let (w, h) = map_bounds(observation);
    let mut best: Option<(i64, i64, i64)> = None;
    for (dx, dy) in [(1, 0), (-1, 0), (0, 1), (0, -1)] {
        let (nx, ny) = (ax + dx, ay + dy);
        if nx < 0 || ny < 0 || nx >= w || ny >= h {
            continue;
        }
        let d = manhattan(nx, ny, tx, ty);
        let mut score = if away { d * 4 } else { -d * 4 };
        if occupied.contains(&(nx, ny)) {
            score -= 100;
        }
        if best.is_none_or(|(bs, _, _)| score > bs) {
            best = Some((score, dx, dy));
        }
    }
    best.map(|(_, dx, dy)| (dx, dy))
}

fn fsm_propose(
    agent: &Entity,
    observation: &Observation,
    goals: &[Goal],
    _seed: u64,
) -> Option<Action> {
    let goal = active_goal(agent, goals)?;
    let (ax, ay) = (number(agent, "x"), number(agent, "y"));
    let wr = i128::from(number(agent, "weapon_range").max(0));
    let enemies = parse_contacts(agent.beliefs.get("visible_enemies"));
    let allies = parse_contacts(agent.beliefs.get("visible_allies"));
    let mut occupied: Vec<(i64, i64)> = allies.iter().map(|a| (a.x, a.y)).collect();
    occupied.extend(enemies.iter().map(|e| (e.x, e.y)));
    let state = agent
        .beliefs
        .get("fsm_state")
        .and_then(Value::as_str)
        .unwrap_or("Advance");

    match state {
        "Engage" => {
            // Simple FSM picks nearest enemy in weapon range.
            let target = enemies
                .iter()
                .filter(|e| dist_sq(ax, ay, e.x, e.y) <= wr * wr)
                .min_by(|a, b| {
                    dist_sq(ax, ay, a.x, a.y)
                        .cmp(&dist_sq(ax, ay, b.x, b.y))
                        .then_with(|| a.id.cmp(&b.id))
                })?;
            Some(Action {
                actor: agent.id.clone(),
                capability: "shoot".into(),
                payload: json!({"target": target.id}),
            })
        }
        "Retreat" => {
            let enemy = enemies.iter().min_by(|a, b| {
                dist_sq(ax, ay, a.x, a.y)
                    .cmp(&dist_sq(ax, ay, b.x, b.y))
                    .then_with(|| a.id.cmp(&b.id))
            })?;
            let (dx, dy) = simple_step_toward(agent, observation, enemy.x, enemy.y, &occupied, true)?;
            Some(Action {
                actor: agent.id.clone(),
                capability: "move".into(),
                payload: json!({"dx": dx, "dy": dy}),
            })
        }
        "Regroup" => {
            let ally = allies.iter().min_by(|a, b| {
                dist_sq(ax, ay, a.x, a.y)
                    .cmp(&dist_sq(ax, ay, b.x, b.y))
                    .then_with(|| a.id.cmp(&b.id))
            })?;
            let (dx, dy) = simple_step_toward(agent, observation, ally.x, ally.y, &occupied, false)?;
            Some(Action {
                actor: agent.id.clone(),
                capability: "move".into(),
                payload: json!({"dx": dx, "dy": dy}),
            })
        }
        "Intercept" => {
            let enemy = enemies.iter().min_by(|a, b| {
                dist_sq(ax, ay, a.x, a.y)
                    .cmp(&dist_sq(ax, ay, b.x, b.y))
                    .then_with(|| a.id.cmp(&b.id))
            })?;
            let (dx, dy) = simple_step_toward(agent, observation, enemy.x, enemy.y, &occupied, false)?;
            Some(Action {
                actor: agent.id.clone(),
                capability: "move".into(),
                payload: json!({"dx": dx, "dy": dy}),
            })
        }
        _ => {
            let (zx, zy) = goal_zone(agent, goal)?;
            if (ax, ay) == (zx, zy) {
                return None;
            }
            let (dx, dy) = simple_step_toward(agent, observation, zx, zy, &occupied, false)?;
            Some(Action {
                actor: agent.id.clone(),
                capability: "move".into(),
                payload: json!({"dx": dx, "dy": dy}),
            })
        }
    }
}

// ---------------------------------------------------------------------------
// 2. Explicit Behaviour Tree doctrine
// ---------------------------------------------------------------------------

enum BtStatus {
    Success(Option<Action>),
    Failure,
}
enum BtNode {
    Selector(Vec<BtNode>),
    Sequence(Vec<BtNode>),
    Condition(fn(&BtContext<'_>) -> bool),
    Action(fn(&BtContext<'_>) -> Option<Action>),
}
struct BtContext<'a> {
    agent: &'a Entity,
    observation: &'a Observation,
    goals: &'a [Goal],
    seed: u64,
    enemies: Vec<Contact>,
    shared_enemies: Vec<Contact>,
    allies: Vec<Contact>,
    squad_mates: Vec<Contact>,
    last_seen: Vec<Contact>,
}
impl BtNode {
    fn tick(&self, ctx: &BtContext<'_>) -> BtStatus {
        match self {
            Self::Selector(children) => {
                for child in children {
                    if let BtStatus::Success(act) = child.tick(ctx) {
                        return BtStatus::Success(act);
                    }
                }
                BtStatus::Failure
            }
            Self::Sequence(children) => {
                let mut produced = None;
                for child in children {
                    match child.tick(ctx) {
                        BtStatus::Success(act) => {
                            if act.is_some() {
                                produced = act;
                            }
                        }
                        BtStatus::Failure => return BtStatus::Failure,
                    }
                }
                BtStatus::Success(produced)
            }
            Self::Condition(pred) => {
                if pred(ctx) {
                    BtStatus::Success(None)
                } else {
                    BtStatus::Failure
                }
            }
            Self::Action(act) => match act(ctx) {
                Some(a) => BtStatus::Success(Some(a)),
                None => BtStatus::Failure,
            },
        }
    }
}

fn bt_propose(
    agent: &Entity,
    observation: &Observation,
    goals: &[Goal],
    seed: u64,
) -> Option<Action> {
    let (ax, ay) = (number(agent, "x"), number(agent, "y"));
    let enemies = parse_contacts(agent.beliefs.get("visible_enemies"));
    let shared_enemies = parse_contacts(agent.beliefs.get("shared_enemies"));
    let allies = parse_contacts(agent.beliefs.get("visible_allies"));
    let squad_mates: Vec<Contact> = allies
        .iter()
        .filter(|a| manhattan(ax, ay, a.x, a.y) <= SQUAD_COHESION_DIST)
        .cloned()
        .collect();
    let last_seen = parse_last_seen(agent.beliefs.get("last_seen"));
    let ctx = BtContext {
        agent,
        observation,
        goals,
        seed,
        enemies,
        shared_enemies,
        allies,
        squad_mates,
        last_seen,
    };
    let tree = BtNode::Selector(vec![
        BtNode::Sequence(vec![
            BtNode::Condition(|c| should_retreat(c.agent, &c.enemies, &c.allies)),
            BtNode::Action(|c| GroundBehaviour.propose(c.agent, c.observation, c.goals, c.seed)),
        ]),
        BtNode::Sequence(vec![
            BtNode::Condition(|c| {
                let (x, y) = (number(c.agent, "x"), number(c.agent, "y"));
                let wr = i128::from(number(c.agent, "weapon_range").max(0));
                c.enemies
                    .iter()
                    .any(|e| dist_sq(x, y, e.x, e.y) <= wr * wr)
            }),
            BtNode::Action(|c| GroundBehaviour.propose(c.agent, c.observation, c.goals, c.seed)),
        ]),
        BtNode::Sequence(vec![
            BtNode::Condition(|c| c.squad_mates.is_empty() && !c.allies.is_empty()),
            BtNode::Action(|c| GroundBehaviour.propose(c.agent, c.observation, c.goals, c.seed)),
        ]),
        BtNode::Sequence(vec![
            BtNode::Condition(|c| !c.enemies.is_empty() || !c.shared_enemies.is_empty()),
            BtNode::Action(|c| GroundBehaviour.propose(c.agent, c.observation, c.goals, c.seed)),
        ]),
        BtNode::Sequence(vec![
            BtNode::Condition(|c| !c.last_seen.is_empty()),
            BtNode::Action(|c| GroundBehaviour.propose(c.agent, c.observation, c.goals, c.seed)),
        ]),
        BtNode::Action(|c| GroundBehaviour.propose(c.agent, c.observation, c.goals, c.seed)),
    ]);
    match tree.tick(&ctx) {
        BtStatus::Success(action) => action,
        BtStatus::Failure => None,
    }
}

// ---------------------------------------------------------------------------
// 3. Continuous Utility AI & Offline-Trained RL Policy
// ---------------------------------------------------------------------------

fn utility_propose(
    agent: &Entity,
    observation: &Observation,
    goals: &[Goal],
    seed: u64,
    w: PolicyWeights,
) -> Option<Action> {
    let goal = active_goal(agent, goals)?;
    let (ax, ay) = (number(agent, "x"), number(agent, "y"));
    let my_shield = number(agent, "shield");
    let my_damage = number(agent, "damage").max(1);
    let wr = i128::from(number(agent, "weapon_range").max(0));
    let wr_sq = wr * wr;

    let enemies = parse_contacts(agent.beliefs.get("visible_enemies"));
    let shared_enemies = parse_contacts(agent.beliefs.get("shared_enemies"));
    let allies = parse_contacts(agent.beliefs.get("visible_allies"));
    let squad_mates: Vec<Contact> = allies
        .iter()
        .filter(|a| manhattan(ax, ay, a.x, a.y) <= SQUAD_COHESION_DIST)
        .cloned()
        .collect();
    let last_seen = parse_last_seen(agent.beliefs.get("last_seen"));
    let has_healthier_ally = allies.iter().any(|a| a.shield > my_shield);

    let (width, height) = map_bounds(observation);
    let mut occupied: Vec<(i64, i64)> = allies.iter().map(|a| (a.x, a.y)).collect();
    occupied.extend(enemies.iter().map(|e| (e.x, e.y)));
    let zone = goal_zone(agent, goal);

    let mut best: Option<(i64, Action)> = None;
    let mut consider = |score: i64, action: Action| {
        if best.as_ref().is_none_or(|(s, _)| score > *s) {
            best = Some((score, action));
        }
    };

    for enemy in &enemies {
        let d2 = dist_sq(ax, ay, enemy.x, enemy.y);
        if d2 > wr_sq {
            continue;
        }
        let kill_bonus = if enemy.shield <= my_damage { w.kill_bonus } else { 0 };
        let wound_bonus = w.wound_weight * (3 - enemy.shield.clamp(0, 3));
        let focus_synergy = if squad_mates
            .iter()
            .any(|a| dist_sq(a.x, a.y, enemy.x, enemy.y) <= wr_sq)
        {
            w.focus_synergy
        } else {
            0
        };
        let survival_penalty = if my_shield <= 1 && has_healthier_ally && enemy.shield > my_damage {
            w.low_shield_shoot_penalty
        } else {
            0
        };
        let score =
            w.base_shoot + kill_bonus + wound_bonus + focus_synergy + survival_penalty - (d2 as i64);
        consider(
            score,
            Action {
                actor: agent.id.clone(),
                capability: "shoot".into(),
                payload: json!({"target": enemy.id}),
            },
        );
    }

    let x_first = seed
        .wrapping_add(observation.tick)
        .wrapping_add(agent.id.bytes().map(u64::from).sum::<u64>())
        .is_multiple_of(2);
    let dirs: [(i64, i64); 4] = if x_first {
        [(1, 0), (-1, 0), (0, 1), (0, -1)]
    } else {
        [(0, 1), (0, -1), (1, 0), (-1, 0)]
    };

    let primary_enemy = enemies.iter().chain(&shared_enemies).min_by(|a, b| {
        dist_sq(ax, ay, a.x, a.y)
            .cmp(&dist_sq(ax, ay, b.x, b.y))
            .then_with(|| a.shield.cmp(&b.shield))
            .then_with(|| a.id.cmp(&b.id))
    });
    let nearest_ally = allies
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
    let recent_mem = last_seen.iter().max_by(|a, b| {
        a.tick
            .cmp(&b.tick)
            .then_with(|| dist_sq(ax, ay, b.x, b.y).cmp(&dist_sq(ax, ay, a.x, a.y)))
            .then_with(|| b.id.cmp(&a.id))
    });

    let curr_threats = enemies
        .iter()
        .filter(|e| dist_sq(ax, ay, e.x, e.y) <= wr_sq)
        .count() as i64;

    for (dx, dy) in dirs {
        let (nx, ny) = (ax + dx, ay + dy);
        if nx < 0 || ny < 0 || nx >= width || ny >= height {
            continue;
        }
        let mut score: i64 = 10;
        if occupied.contains(&(nx, ny)) {
            score -= 200;
        }
        let next_threats = enemies
            .iter()
            .filter(|e| dist_sq(nx, ny, e.x, e.y) <= wr_sq)
            .count() as i64;
        if my_shield <= 1 && has_healthier_ally {
            score += w.retreat_threat_weight * (curr_threats - next_threats);
            if let Some(enemy) = primary_enemy {
                let d_gain =
                    manhattan(nx, ny, enemy.x, enemy.y) - manhattan(ax, ay, enemy.x, enemy.y);
                score += w.retreat_dist_weight * d_gain;
            }
            if let Some(ally) = nearest_ally {
                let ally_gain =
                    manhattan(ax, ay, ally.x, ally.y) - manhattan(nx, ny, ally.x, ally.y);
                score += w.retreat_ally_weight * ally_gain;
            }
        } else {
            if next_threats >= 3 {
                score += w.crossfire_penalty * (next_threats - 2);
            }
            if let Some(enemy) = primary_enemy {
                let progress =
                    manhattan(ax, ay, enemy.x, enemy.y) - manhattan(nx, ny, enemy.x, enemy.y);
                score += w.close_enemy_weight * progress;
                if curr_threats == 0 && next_threats > 0 {
                    score += w.enter_range_bonus;
                }
            } else if let Some(mem) = recent_mem {
                let progress = manhattan(ax, ay, mem.x, mem.y) - manhattan(nx, ny, mem.x, mem.y);
                score += 18 * progress;
            } else if let Some((zx, zy)) = zone {
                let progress = manhattan(ax, ay, zx, zy) - manhattan(nx, ny, zx, zy);
                score += 16 * progress;
            }
        }
        if squad_mates.is_empty() {
            if let Some(ally) = nearest_ally {
                let ally_gain =
                    manhattan(ax, ay, ally.x, ally.y) - manhattan(nx, ny, ally.x, ally.y);
                score += w.regroup_weight * ally_gain;
            }
        } else {
            let min_d = squad_mates
                .iter()
                .map(|a| manhattan(nx, ny, a.x, a.y))
                .min()
                .unwrap_or(0);
            if min_d <= SQUAD_COHESION_DIST {
                score += w.cohesion_bonus;
            } else {
                score += w.cohesion_leash * (min_d - SQUAD_COHESION_DIST);
            }
            let adj = squad_mates
                .iter()
                .filter(|a| manhattan(nx, ny, a.x, a.y) == 1)
                .count() as i64;
            if adj >= 3 {
                score -= 4 * (adj - 2);
            }
        }
        consider(
            score,
            Action {
                actor: agent.id.clone(),
                capability: "move".into(),
                payload: json!({"dx": dx, "dy": dy}),
            },
        );
    }
    best.and_then(|(score, action)| (score > 0).then_some(action))
}

// ---------------------------------------------------------------------------
// 4. Goal-Oriented Action Planning (GOAP)
// ---------------------------------------------------------------------------

#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
struct GoapState {
    safe: bool,
    grouped: bool,
    has_contact: bool,
    in_range: bool,
    goal_done: bool,
}

#[derive(Clone, Copy, Debug)]
enum GoapOp {
    TakeLethalShot,
    Disengage,
    FormSquad,
    SearchContact,
    CloseToRange,
    FocusFire,
}

fn plan_goap(start: GoapState, lethal_available: bool, has_ally: bool) -> Option<GoapOp> {
    let mut visited = BTreeMap::new();
    let mut queue = VecDeque::new();
    visited.insert(start, 0u32);
    queue.push_back((start, 0u32, None::<GoapOp>));

    let mut best_goal: Option<(u32, GoapOp)> = None;
    while let Some((st, cost, first_op)) = queue.pop_front() {
        if st.goal_done {
            if let Some(op) = first_op
                && best_goal.is_none_or(|(bc, _)| cost < bc)
            {
                best_goal = Some((cost, op));
            }
            continue;
        }
        let mut transitions: Vec<(GoapOp, u32, GoapState)> = Vec::new();
        if st.in_range && lethal_available {
            let mut next = st;
            next.goal_done = true;
            transitions.push((GoapOp::TakeLethalShot, 1, next));
        }
        if !st.safe {
            let mut next = st;
            next.safe = true;
            next.in_range = false;
            transitions.push((GoapOp::Disengage, 1, next));
        }
        if !st.grouped && has_ally && st.safe {
            let mut next = st;
            next.grouped = true;
            transitions.push((GoapOp::FormSquad, 2, next));
        }
        if !st.has_contact {
            let mut next = st;
            next.has_contact = true;
            transitions.push((GoapOp::SearchContact, 3, next));
        }
        if st.has_contact && !st.in_range && st.safe {
            let mut next = st;
            next.in_range = true;
            transitions.push((GoapOp::CloseToRange, 2, next));
        }
        if st.in_range && st.safe {
            let mut next = st;
            next.goal_done = true;
            transitions.push((GoapOp::FocusFire, if st.grouped { 1 } else { 3 }, next));
        }
        for (op, step_cost, next) in transitions {
            let nc = cost + step_cost;
            if visited.get(&next).is_none_or(|&old| nc < old) {
                visited.insert(next, nc);
                queue.push_back((next, nc, Some(first_op.unwrap_or(op))));
            }
        }
    }
    best_goal.map(|(_, op)| op)
}

fn goap_propose(
    agent: &Entity,
    observation: &Observation,
    goals: &[Goal],
    seed: u64,
) -> Option<Action> {
    let goal = active_goal(agent, goals)?;
    let (ax, ay) = (number(agent, "x"), number(agent, "y"));
    let wr = i128::from(number(agent, "weapon_range").max(0));
    let wr_sq = wr * wr;
    let dmg = number(agent, "damage").max(1);
    let enemies = parse_contacts(agent.beliefs.get("visible_enemies"));
    let shared = parse_contacts(agent.beliefs.get("shared_enemies"));
    let allies = parse_contacts(agent.beliefs.get("visible_allies"));
    let squad_mates: Vec<Contact> = allies
        .iter()
        .filter(|a| manhattan(ax, ay, a.x, a.y) <= SQUAD_COHESION_DIST)
        .cloned()
        .collect();
    let last_seen = parse_last_seen(agent.beliefs.get("last_seen"));
    let mut occupied: Vec<(i64, i64)> = allies.iter().map(|a| (a.x, a.y)).collect();
    occupied.extend(enemies.iter().map(|e| (e.x, e.y)));

    let in_range_enemies: Vec<&Contact> = enemies
        .iter()
        .filter(|e| dist_sq(ax, ay, e.x, e.y) <= wr_sq)
        .collect();
    let lethal_available = in_range_enemies.iter().any(|e| e.shield <= dmg);
    let start = GoapState {
        safe: !should_retreat(agent, &enemies, &allies),
        grouped: !squad_mates.is_empty() || allies.is_empty(),
        has_contact: !enemies.is_empty() || !shared.is_empty() || !last_seen.is_empty(),
        in_range: !in_range_enemies.is_empty(),
        goal_done: false,
    };

    let op = plan_goap(start, lethal_available, !allies.is_empty())?;
    match op {
        GoapOp::TakeLethalShot | GoapOp::FocusFire => {
            let target = in_range_enemies.into_iter().min_by(|a, b| {
                a.shield
                    .cmp(&b.shield)
                    .then_with(|| dist_sq(ax, ay, a.x, a.y).cmp(&dist_sq(ax, ay, b.x, b.y)))
                    .then_with(|| a.id.cmp(&b.id))
            })?;
            Some(Action {
                actor: agent.id.clone(),
                capability: "shoot".into(),
                payload: json!({"target": target.id}),
            })
        }
        GoapOp::Disengage => {
            let enemy = enemies.iter().min_by(|a, b| {
                dist_sq(ax, ay, a.x, a.y)
                    .cmp(&dist_sq(ax, ay, b.x, b.y))
                    .then_with(|| a.id.cmp(&b.id))
            })?;
            let rally = allies.iter().max_by_key(|a| a.shield);
            let (dx, dy) = choose_step(agent, observation, seed, &occupied, &[], |nx, ny| {
                let d_e = manhattan(nx, ny, enemy.x, enemy.y);
                let d_a = rally.map(|r| -2 * manhattan(nx, ny, r.x, r.y)).unwrap_or(0);
                4 * d_e + d_a
            })?;
            Some(Action {
                actor: agent.id.clone(),
                capability: "move".into(),
                payload: json!({"dx": dx, "dy": dy}),
            })
        }
        GoapOp::FormSquad => {
            let ally = allies.iter().min_by(|a, b| {
                dist_sq(ax, ay, a.x, a.y)
                    .cmp(&dist_sq(ax, ay, b.x, b.y))
                    .then_with(|| a.id.cmp(&b.id))
            })?;
            let (dx, dy) = choose_step(agent, observation, seed, &occupied, &[], |nx, ny| {
                -4 * manhattan(nx, ny, ally.x, ally.y)
            })?;
            Some(Action {
                actor: agent.id.clone(),
                capability: "move".into(),
                payload: json!({"dx": dx, "dy": dy}),
            })
        }
        GoapOp::CloseToRange => {
            let target = enemies
                .iter()
                .chain(&shared)
                .chain(&last_seen)
                .min_by(|a, b| {
                    a.shield
                        .cmp(&b.shield)
                        .then_with(|| dist_sq(ax, ay, a.x, a.y).cmp(&dist_sq(ax, ay, b.x, b.y)))
                        .then_with(|| a.id.cmp(&b.id))
                })?;
            let (dx, dy) =
                choose_step(agent, observation, seed, &occupied, &squad_mates, |nx, ny| {
                    -4 * manhattan(nx, ny, target.x, target.y)
                })?;
            Some(Action {
                actor: agent.id.clone(),
                capability: "move".into(),
                payload: json!({"dx": dx, "dy": dy}),
            })
        }
        GoapOp::SearchContact => {
            let (zx, zy) = goal_zone(agent, goal)?;
            if (ax, ay) == (zx, zy) {
                return None;
            }
            let (dx, dy) =
                choose_step(agent, observation, seed, &occupied, &squad_mates, |nx, ny| {
                    -4 * manhattan(nx, ny, zx, zy)
                })?;
            Some(Action {
                actor: agent.id.clone(),
                capability: "move".into(),
                payload: json!({"dx": dx, "dy": dy}),
            })
        }
    }
}

// ---------------------------------------------------------------------------
// 5. BDI with Persistent Multi-Tick Commitments
// ---------------------------------------------------------------------------

fn update_bdi_commitment(
    agent: &Entity,
    observation: &Observation,
    beliefs: &mut BTreeMap<String, Value>,
) {
    let (ax, ay) = (number(agent, "x"), number(agent, "y"));
    let wr = i128::from(number(agent, "weapon_range").max(0));
    let wr_sq = wr * wr;
    let dmg = number(agent, "damage").max(1);
    let enemies = parse_contacts(beliefs.get("visible_enemies"));
    let shared = parse_contacts(beliefs.get("shared_enemies"));
    let allies = parse_contacts(beliefs.get("visible_allies"));
    let squad_mates: Vec<Contact> = allies
        .iter()
        .filter(|a| manhattan(ax, ay, a.x, a.y) <= SQUAD_COHESION_DIST)
        .cloned()
        .collect();

    // Check if an existing commitment is still valid and not expired.
    let existing = agent.beliefs.get("bdi_plan").and_then(|p| {
        let kind = p.get("kind")?.as_str()?;
        let target = p.get("target")?.as_str()?;
        let until = p.get("until")?.as_u64()?;
        if observation.tick > until {
            return None;
        }
        match kind {
            "kill" => enemies
                .iter()
                .chain(&shared)
                .any(|e| e.id == target)
                .then(|| (kind.to_owned(), target.to_owned(), until)),
            "rally" => allies
                .iter()
                .find(|a| a.id == target)
                .filter(|a| manhattan(ax, ay, a.x, a.y) > 1)
                .map(|_| (kind.to_owned(), target.to_owned(), until)),
            _ => None,
        }
    });

    // Immediate preemption: lethal shot available or critical retreat needed.
    let lethal = enemies
        .iter()
        .filter(|e| dist_sq(ax, ay, e.x, e.y) <= wr_sq && e.shield <= dmg)
        .min_by(|a, b| a.id.cmp(&b.id));

    let plan = if let Some(target) = lethal {
        Some(json!({"kind": "kill", "target": target.id, "until": observation.tick + 2}))
    } else if should_retreat(agent, &enemies, &allies) {
        allies
            .iter()
            .max_by_key(|a| a.shield)
            .map(|a| json!({"kind": "rally", "target": a.id, "until": observation.tick + 2}))
    } else if let Some((kind, target, until)) = existing {
        Some(json!({"kind": kind, "target": target, "until": until}))
    } else if squad_mates.is_empty() && !allies.is_empty() {
        allies
            .iter()
            .min_by(|a, b| dist_sq(ax, ay, a.x, a.y).cmp(&dist_sq(ax, ay, b.x, b.y)))
            .map(|a| json!({"kind": "rally", "target": a.id, "until": observation.tick + 3}))
    } else {
        enemies
            .iter()
            .chain(&shared)
            .min_by(|a, b| {
                a.shield
                    .cmp(&b.shield)
                    .then_with(|| dist_sq(ax, ay, a.x, a.y).cmp(&dist_sq(ax, ay, b.x, b.y)))
                    .then_with(|| a.id.cmp(&b.id))
            })
            .map(|target| json!({"kind": "kill", "target": target.id, "until": observation.tick + 3}))
    };

    match plan {
        Some(p) => {
            beliefs.insert("bdi_plan".into(), p);
        }
        None => {
            beliefs.remove("bdi_plan");
        }
    }
}

fn bdi_propose(
    agent: &Entity,
    observation: &Observation,
    goals: &[Goal],
    seed: u64,
) -> Option<Action> {
    let goal = active_goal(agent, goals)?;
    let (ax, ay) = (number(agent, "x"), number(agent, "y"));
    let wr = i128::from(number(agent, "weapon_range").max(0));
    let wr_sq = wr * wr;
    let enemies = parse_contacts(agent.beliefs.get("visible_enemies"));
    let shared = parse_contacts(agent.beliefs.get("shared_enemies"));
    let allies = parse_contacts(agent.beliefs.get("visible_allies"));
    let squad_mates: Vec<Contact> = allies
        .iter()
        .filter(|a| manhattan(ax, ay, a.x, a.y) <= SQUAD_COHESION_DIST)
        .cloned()
        .collect();
    let mut occupied: Vec<(i64, i64)> = allies.iter().map(|a| (a.x, a.y)).collect();
    occupied.extend(enemies.iter().map(|e| (e.x, e.y)));

    if let Some(plan) = agent.beliefs.get("bdi_plan") {
        let kind = plan.get("kind").and_then(Value::as_str).unwrap_or_default();
        let target_id = plan.get("target").and_then(Value::as_str).unwrap_or_default();
        if kind == "kill" {
            if let Some(enemy) = enemies.iter().find(|e| e.id == target_id)
                && dist_sq(ax, ay, enemy.x, enemy.y) <= wr_sq
            {
                return Some(Action {
                    actor: agent.id.clone(),
                    capability: "shoot".into(),
                    payload: json!({"target": enemy.id}),
                });
            }
            if let Some(enemy) = enemies.iter().chain(&shared).find(|e| e.id == target_id) {
                let (dx, dy) =
                    choose_step(agent, observation, seed, &occupied, &squad_mates, |nx, ny| {
                        -4 * manhattan(nx, ny, enemy.x, enemy.y)
                    })?;
                return Some(Action {
                    actor: agent.id.clone(),
                    capability: "move".into(),
                    payload: json!({"dx": dx, "dy": dy}),
                });
            }
        } else if kind == "rally"
            && let Some(ally) = allies.iter().find(|a| a.id == target_id)
        {
            let nearest_enemy = enemies.iter().min_by(|a, b| {
                dist_sq(ax, ay, a.x, a.y).cmp(&dist_sq(ax, ay, b.x, b.y))
            });
            let (dx, dy) = choose_step(agent, observation, seed, &occupied, &[], |nx, ny| {
                let ally_pull = -4 * manhattan(nx, ny, ally.x, ally.y);
                let enemy_push = nearest_enemy
                    .map(|e| 2 * manhattan(nx, ny, e.x, e.y))
                    .unwrap_or(0);
                ally_pull + enemy_push
            })?;
            return Some(Action {
                actor: agent.id.clone(),
                capability: "move".into(),
                payload: json!({"dx": dx, "dy": dy}),
            });
        }
    }

    // Fallback: advance toward objective zone in squad formation.
    let (zx, zy) = goal_zone(agent, goal)?;
    if (ax, ay) == (zx, zy) {
        return None;
    }
    let (dx, dy) = choose_step(agent, observation, seed, &occupied, &squad_mates, |nx, ny| {
        -4 * manhattan(nx, ny, zx, zy)
    })?;
    Some(Action {
        actor: agent.id.clone(),
        capability: "move".into(),
        payload: json!({"dx": dx, "dy": dy}),
    })
}

// ---------------------------------------------------------------------------
// Multi-seed head-to-head comparison harness
// ---------------------------------------------------------------------------

#[derive(Default)]
struct ShotStats {
    red_shots: u64,
    blue_shots: u64,
    red_hits: u64,
    blue_hits: u64,
}
#[derive(Clone, Default)]
struct CountingPublisher(std::sync::Arc<std::sync::Mutex<ShotStats>>);
impl Publisher for CountingPublisher {
    fn publish(&mut self, event: &Event) -> Result<(), String> {
        if event.event_type == "interaction.shot" {
            let hit = event.payload["hit"].as_bool().unwrap_or(false);
            let mut stats = self.0.lock().map_err(|_| "stats lock poisoned")?;
            if event
                .entity_id
                .as_deref()
                .is_some_and(|id| id.starts_with("red-"))
            {
                stats.red_shots += 1;
                if hit {
                    stats.red_hits += 1;
                }
            } else {
                stats.blue_shots += 1;
                if hit {
                    stats.blue_hits += 1;
                }
            }
        }
        Ok(())
    }
}

#[derive(Clone, Debug)]
pub struct MatchSummary {
    pub seeds: u64,
    pub red_doctrine: Doctrine,
    pub blue_doctrine: Doctrine,
    pub red_wins: u64,
    pub blue_wins: u64,
    pub draws: u64,
    pub total_ticks: u64,
    pub red_survivors: u64,
    pub blue_survivors: u64,
    pub red_shots: u64,
    pub blue_shots: u64,
    pub red_hits: u64,
    pub blue_hits: u64,
    pub red_score: i64,
    pub blue_score: i64,
    pub red_zone_score: i64,
    pub blue_zone_score: i64,
}

pub fn run_comparison(
    model: &Metamodel,
    base_scenario: &Scenario,
    red: Doctrine,
    blue: Doctrine,
    seeds: u64,
) -> Result<MatchSummary, String> {
    run_comparison_with_rl(
        model,
        base_scenario,
        red,
        blue,
        seeds,
        PolicyWeights::HANDCRAFTED_UTILITY,
    )
}

pub fn run_comparison_with_policies(
    model: &Metamodel,
    base_scenario: &Scenario,
    red: Doctrine,
    blue: Doctrine,
    seeds: u64,
    rl_weights: PolicyWeights,
    mlp_policy: std::sync::Arc<MlpPolicy>,
) -> Result<MatchSummary, String> {
    run_comparison_with_all_policies(
        model,
        base_scenario,
        red,
        blue,
        seeds,
        rl_weights,
        mlp_policy,
        std::sync::Arc::new(MlpV2Policy::default()),
    )
}

#[derive(Clone, Debug)]
pub struct PolicyBundle {
    pub rl_weights: PolicyWeights,
    pub mlp1: std::sync::Arc<MlpPolicy>,
    pub mlp2: std::sync::Arc<MlpV2Policy>,
    pub mlp3: std::sync::Arc<MlpV3Policy>,
}
impl Default for PolicyBundle {
    fn default() -> Self {
        Self {
            rl_weights: PolicyWeights::HANDCRAFTED_UTILITY,
            mlp1: std::sync::Arc::new(MlpPolicy::default()),
            mlp2: std::sync::Arc::new(MlpV2Policy::default()),
            mlp3: std::sync::Arc::new(MlpV3Policy::default()),
        }
    }
}

#[allow(clippy::too_many_arguments)]
pub fn run_comparison_with_all_policies(
    model: &Metamodel,
    base_scenario: &Scenario,
    red: Doctrine,
    blue: Doctrine,
    seeds: u64,
    rl_weights: PolicyWeights,
    mlp_policy: std::sync::Arc<MlpPolicy>,
    mlp2_policy: std::sync::Arc<MlpV2Policy>,
) -> Result<MatchSummary, String> {
    run_comparison_with_bundle(
        model,
        base_scenario,
        red,
        blue,
        seeds,
        &PolicyBundle {
            rl_weights,
            mlp1: mlp_policy,
            mlp2: mlp2_policy,
            mlp3: std::sync::Arc::new(MlpV3Policy::default()),
        },
    )
}

pub fn run_comparison_with_bundle(
    model: &Metamodel,
    base_scenario: &Scenario,
    red: Doctrine,
    blue: Doctrine,
    seeds: u64,
    policies: &PolicyBundle,
) -> Result<MatchSummary, String> {
    if seeds == 0 {
        return Err("--compare requires at least 1 seed".into());
    }
    let mut summary = MatchSummary {
        seeds,
        red_doctrine: red,
        blue_doctrine: blue,
        red_wins: 0,
        blue_wins: 0,
        draws: 0,
        total_ticks: 0,
        red_survivors: 0,
        blue_survivors: 0,
        red_shots: 0,
        blue_shots: 0,
        red_hits: 0,
        blue_hits: 0,
        red_score: 0,
        blue_score: 0,
        red_zone_score: 0,
        blue_zone_score: 0,
    };
    for offset in 0..seeds {
        let mut scenario = base_scenario.clone();
        scenario.seed = base_scenario.seed.wrapping_add(offset);
        let engine = Krabmaga::new(model.autonomous(&scenario));
        let behaviour = TeamBehaviour::new(red, blue)
            .with_rl_weights(policies.rl_weights)
            .with_mlp_policy(policies.mlp1.clone())
            .with_mlp2_policy(policies.mlp2.clone())
            .with_mlp3_policy(policies.mlp3.clone());
        let counter = CountingPublisher::default();
        let reader = counter.clone();
        let mut sim = Simulation::new(model, scenario, engine, behaviour, GroundRules, counter)?;
        sim.start()?;
        while sim.lifecycle == Lifecycle::Running {
            sim.tick()?;
        }
        summary.total_ticks += sim.world.tick;
        let red_alive = sim
            .world
            .entities
            .values()
            .filter(|e| alive(e) && (side_id(e) == Some("side-red") || text(e, "team") == "red"))
            .count() as u64;
        let blue_alive = sim
            .world
            .entities
            .values()
            .filter(|e| alive(e) && (side_id(e) == Some("side-blue") || text(e, "team") == "blue"))
            .count() as u64;
        summary.red_survivors += red_alive;
        summary.blue_survivors += blue_alive;
        let red_total = sim
            .world
            .entities
            .get("red")
            .map(|e| number(e, "score"))
            .unwrap_or(0);
        let blue_total = sim
            .world
            .entities
            .get("blue")
            .map(|e| number(e, "score"))
            .unwrap_or(0);
        let red_zone = sim
            .world
            .entities
            .get("red")
            .and_then(|e| e.beliefs.get("zone_score"))
            .and_then(Value::as_i64)
            .unwrap_or(0);
        let blue_zone = sim
            .world
            .entities
            .get("blue")
            .and_then(|e| e.beliefs.get("zone_score"))
            .and_then(Value::as_i64)
            .unwrap_or(0);
        summary.red_score += red_total;
        summary.blue_score += blue_total;
        summary.red_zone_score += red_zone;
        summary.blue_zone_score += blue_zone;
        let red_won = sim
            .world
            .goals
            .iter()
            .any(|g| g.id == "red-goal" && g.status == GoalStatus::Achieved);
        let blue_won = sim
            .world
            .goals
            .iter()
            .any(|g| g.id == "blue-goal" && g.status == GoalStatus::Achieved);
        match (red_won, blue_won) {
            (true, false) => summary.red_wins += 1,
            (false, true) => summary.blue_wins += 1,
            _ => match red_total.cmp(&blue_total) {
                std::cmp::Ordering::Greater => summary.red_wins += 1,
                std::cmp::Ordering::Less => summary.blue_wins += 1,
                std::cmp::Ordering::Equal => summary.draws += 1,
            },
        }
        let stats = reader.0.lock().map_err(|_| "stats lock poisoned")?;
        summary.red_shots += stats.red_shots;
        summary.blue_shots += stats.blue_shots;
        summary.red_hits += stats.red_hits;
        summary.blue_hits += stats.blue_hits;
    }
    Ok(summary)
}

pub fn run_comparison_with_rl(
    model: &Metamodel,
    base_scenario: &Scenario,
    red: Doctrine,
    blue: Doctrine,
    seeds: u64,
    rl_weights: PolicyWeights,
) -> Result<MatchSummary, String> {
    run_comparison_with_policies(
        model,
        base_scenario,
        red,
        blue,
        seeds,
        rl_weights,
        std::sync::Arc::new(MlpPolicy::default()),
    )
}
