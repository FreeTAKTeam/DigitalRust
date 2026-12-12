//! Compact, deterministic, pure-Rust 2-layer MLP action-scoring policy (12 -> 16 -> 1, ~225 f32 weights).
//! Zero external ML runtime dependencies; serializes to ~2 KB of JSON.
use crate::{
    Contact, SQUAD_COHESION_DIST, dist_sq, manhattan, number, parse_contacts, parse_last_seen,
};
use digitalrust_simulation::{Action, Entity, Goal, GoalStatus, Observation};
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};

pub const INPUT_DIM: usize = 12;
pub const HIDDEN_DIM: usize = 16;
pub const PARAM_COUNT: usize = INPUT_DIM * HIDDEN_DIM + HIDDEN_DIM + HIDDEN_DIM + 1;

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct MlpPolicy {
    pub w1: Vec<f32>, // HIDDEN_DIM * INPUT_DIM
    pub b1: Vec<f32>, // HIDDEN_DIM
    pub w2: Vec<f32>, // HIDDEN_DIM
    pub b2: f32,
}

impl Default for MlpPolicy {
    fn default() -> Self {
        Self::seeded(1337)
    }
}

impl MlpPolicy {
    /// Deterministic Xavier-like initialization from a seed.
    pub fn seeded(seed: u64) -> Self {
        let mut s = seed ^ 0x9e3779b97f4a7c15;
        let mut next_f32 = || -> f32 {
            s ^= s << 13;
            s ^= s >> 7;
            s ^= s << 17;
            let u = (s as f64) / (u64::MAX as f64); // 0..1
            ((u * 2.0 - 1.0) * 0.35) as f32
        };
        Self {
            w1: (0..HIDDEN_DIM * INPUT_DIM).map(|_| next_f32()).collect(),
            b1: vec![0.0; HIDDEN_DIM],
            w2: (0..HIDDEN_DIM).map(|_| next_f32()).collect(),
            b2: 0.0,
        }
    }

    pub fn to_flat(&self) -> Vec<f32> {
        let mut out = Vec::with_capacity(PARAM_COUNT);
        out.extend_from_slice(&self.w1);
        out.extend_from_slice(&self.b1);
        out.extend_from_slice(&self.w2);
        out.push(self.b2);
        out
    }

    pub fn from_flat(v: &[f32]) -> Result<Self, String> {
        if v.len() != PARAM_COUNT {
            return Err(format!(
                "expected {PARAM_COUNT} MLP parameters, got {}",
                v.len()
            ));
        }
        let w1_end = HIDDEN_DIM * INPUT_DIM;
        let b1_end = w1_end + HIDDEN_DIM;
        let w2_end = b1_end + HIDDEN_DIM;
        Ok(Self {
            w1: v[..w1_end].to_vec(),
            b1: v[w1_end..b1_end].to_vec(),
            w2: v[b1_end..w2_end].to_vec(),
            b2: v[w2_end],
        })
    }

    #[inline]
    pub fn score(&self, x: &[f32; INPUT_DIM]) -> f32 {
        let mut out = self.b2;
        for h in 0..HIDDEN_DIM {
            let row = &self.w1[h * INPUT_DIM..(h + 1) * INPUT_DIM];
            let mut sum = self.b1[h];
            for i in 0..INPUT_DIM {
                sum += row[i] * x[i];
            }
            out += self.w2[h] * sum.tanh();
        }
        out
    }
}

pub fn mlp_propose(
    agent: &Entity,
    observation: &Observation,
    goals: &[Goal],
    seed: u64,
    policy: &MlpPolicy,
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
    let my_shield = number(agent, "shield");
    let my_damage = number(agent, "damage").max(1);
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
    let last_seen = parse_last_seen(agent.beliefs.get("last_seen"));

    let my_shield_norm = (my_shield as f32 / 3.0).clamp(0.0, 1.0);
    let has_healthier_ally = if allies.iter().any(|a| a.shield > my_shield) {
        1.0
    } else {
        0.0
    };
    let curr_threats = enemies
        .iter()
        .filter(|e| dist_sq(ax, ay, e.x, e.y) <= wr_sq)
        .count() as i64;
    let curr_threats_norm = (curr_threats as f32 / 4.0).min(1.0);

    let (width, height) = observation
        .entities
        .iter()
        .find(|e| e.kind == "Environment")
        .map(|e| (number(e, "width"), number(e, "height")))
        .unwrap_or((10, 10));

    let mut occupied: Vec<(i64, i64)> = allies.iter().map(|a| (a.x, a.y)).collect();
    occupied.extend(enemies.iter().map(|e| (e.x, e.y)));

    let zone = goal
        .target
        .get("zone")
        .and_then(Value::as_str)
        .and_then(|zid| agent.beliefs.get("zones")?.get(zid))
        .and_then(|z| Some((z.get("x")?.as_i64()?, z.get("y")?.as_i64()?)));

    let primary_enemy = enemies.iter().chain(&shared).min_by(|a, b| {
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

    let mut best: Option<(f32, Action)> = None;
    let mut consider = |features: [f32; INPUT_DIM], action: Action| {
        let s = policy.score(&features);
        if s.is_finite() && best.as_ref().is_none_or(|(bs, _)| s > *bs) {
            best = Some((s, action));
        }
    };

    // Score shoot candidates
    for enemy in &enemies {
        let d2 = dist_sq(ax, ay, enemy.x, enemy.y);
        if d2 > wr_sq {
            continue;
        }
        let is_lethal = if enemy.shield <= my_damage { 1.0 } else { 0.0 };
        let wound = (3 - enemy.shield.clamp(0, 3)) as f32 / 3.0;
        let focus = if squad_mates
            .iter()
            .any(|a| dist_sq(a.x, a.y, enemy.x, enemy.y) <= wr_sq)
        {
            1.0
        } else {
            0.0
        };
        let features = [
            1.0,
            is_lethal,
            wound,
            focus,
            my_shield_norm,
            has_healthier_ally,
            curr_threats_norm,
            0.0,
            0.0,
            0.0,
            if squad_mates.is_empty() { -0.5 } else { 0.5 },
            -(d2 as f32) / 9.0,
        ];
        consider(
            features,
            Action {
                actor: agent.id.clone(),
                capability: "shoot".into(),
                payload: json!({"target": enemy.id}),
            },
        );
    }

    // Score move candidates
    let x_first = seed
        .wrapping_add(observation.tick)
        .wrapping_add(agent.id.bytes().map(u64::from).sum::<u64>())
        .is_multiple_of(2);
    let dirs: [(i64, i64); 4] = if x_first {
        [(1, 0), (-1, 0), (0, 1), (0, -1)]
    } else {
        [(0, 1), (0, -1), (1, 0), (-1, 0)]
    };

    let has_free_cell = dirs.iter().any(|&(dx, dy)| {
        let (nx, ny) = (ax + dx, ay + dy);
        nx >= 0 && ny >= 0 && nx < width && ny < height && !occupied.contains(&(nx, ny))
    });

    for (dx, dy) in dirs {
        let (nx, ny) = (ax + dx, ay + dy);
        if nx < 0 || ny < 0 || nx >= width || ny >= height {
            continue;
        }
        if has_free_cell && occupied.contains(&(nx, ny)) {
            continue;
        }
        let next_threats = enemies
            .iter()
            .filter(|e| dist_sq(nx, ny, e.x, e.y) <= wr_sq)
            .count() as i64;
        let threat_delta = ((curr_threats - next_threats) as f32 / 3.0).clamp(-1.0, 1.0);
        let enemy_prog = primary_enemy
            .map(|e| {
                let p = (manhattan(ax, ay, e.x, e.y) - manhattan(nx, ny, e.x, e.y)) as f32;
                let enter = if curr_threats == 0 && next_threats > 0 {
                    0.5
                } else {
                    0.0
                };
                (p + enter).clamp(-1.0, 1.5)
            })
            .unwrap_or(0.0);
        let ally_prog = nearest_ally
            .map(|a| (manhattan(ax, ay, a.x, a.y) - manhattan(nx, ny, a.x, a.y)) as f32)
            .unwrap_or(0.0);
        let cohesion = if squad_mates.is_empty() {
            ally_prog
        } else {
            let min_d = squad_mates
                .iter()
                .map(|a| manhattan(nx, ny, a.x, a.y))
                .min()
                .unwrap_or(0);
            if min_d <= SQUAD_COHESION_DIST {
                1.0
            } else {
                -((min_d - SQUAD_COHESION_DIST) as f32 * 0.5).min(1.5)
            }
        };
        let obj_prog = if let Some(mem) = recent_mem {
            (manhattan(ax, ay, mem.x, mem.y) - manhattan(nx, ny, mem.x, mem.y)) as f32
        } else if let Some((zx, zy)) = zone {
            (manhattan(ax, ay, zx, zy) - manhattan(nx, ny, zx, zy)) as f32
        } else {
            0.0
        };
        let features = [
            0.0,
            0.0,
            0.0,
            0.0,
            my_shield_norm,
            has_healthier_ally,
            curr_threats_norm,
            threat_delta,
            enemy_prog,
            ally_prog,
            cohesion,
            obj_prog,
        ];
        consider(
            features,
            Action {
                actor: agent.id.clone(),
                capability: "move".into(),
                payload: json!({"dx": dx, "dy": dy}),
            },
        );
    }

    best.map(|(_, action)| action)
}

// ---------------------------------------------------------------------------
// Second Local AI: Deeper 2-hidden-layer Residual MLP (16 -> 20 -> 12 -> 1 + skip)
// ---------------------------------------------------------------------------

pub const V2_INPUT_DIM: usize = 16;
pub const V2_H1_DIM: usize = 20;
pub const V2_H2_DIM: usize = 12;
pub const V2_PARAM_COUNT: usize = V2_H1_DIM * V2_INPUT_DIM
    + V2_H1_DIM
    + V2_H2_DIM * V2_H1_DIM
    + V2_H2_DIM
    + V2_H2_DIM
    + V2_INPUT_DIM
    + 1;

/// Deeper pure-Rust 2-hidden-layer residual MLP (`16 -> 20 -> 12 -> 1` + linear skip `16 -> 1`).
/// Adds local force-ratio, tick urgency, target HP ratio, and squad density features (~609 f32 params).
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct MlpV2Policy {
    pub w1: Vec<f32>,     // V2_H1_DIM * V2_INPUT_DIM
    pub b1: Vec<f32>,     // V2_H1_DIM
    pub w2: Vec<f32>,     // V2_H2_DIM * V2_H1_DIM
    pub b2: Vec<f32>,     // V2_H2_DIM
    pub w3: Vec<f32>,     // V2_H2_DIM
    pub w_skip: Vec<f32>, // V2_INPUT_DIM (direct linear residual path)
    pub b3: f32,
}

impl Default for MlpV2Policy {
    fn default() -> Self {
        Self::seeded(7331)
    }
}

impl MlpV2Policy {
    pub fn seeded(seed: u64) -> Self {
        let mut s = seed ^ 0xd1b54a32d192ed03;
        let mut next_f32 = |scale: f64| -> f32 {
            s ^= s << 13;
            s ^= s >> 7;
            s ^= s << 17;
            let u = (s as f64) / (u64::MAX as f64);
            ((u * 2.0 - 1.0) * scale) as f32
        };
        Self {
            w1: (0..V2_H1_DIM * V2_INPUT_DIM)
                .map(|_| next_f32(0.30))
                .collect(),
            b1: vec![0.0; V2_H1_DIM],
            w2: (0..V2_H2_DIM * V2_H1_DIM)
                .map(|_| next_f32(0.30))
                .collect(),
            b2: vec![0.0; V2_H2_DIM],
            w3: (0..V2_H2_DIM).map(|_| next_f32(0.30)).collect(),
            w_skip: (0..V2_INPUT_DIM).map(|_| next_f32(0.20)).collect(),
            b3: 0.0,
        }
    }

    pub fn to_flat(&self) -> Vec<f32> {
        let mut out = Vec::with_capacity(V2_PARAM_COUNT);
        out.extend_from_slice(&self.w1);
        out.extend_from_slice(&self.b1);
        out.extend_from_slice(&self.w2);
        out.extend_from_slice(&self.b2);
        out.extend_from_slice(&self.w3);
        out.extend_from_slice(&self.w_skip);
        out.push(self.b3);
        out
    }

    pub fn from_flat(v: &[f32]) -> Result<Self, String> {
        if v.len() != V2_PARAM_COUNT {
            return Err(format!(
                "expected {V2_PARAM_COUNT} MLP-v2 parameters, got {}",
                v.len()
            ));
        }
        let mut pos = 0;
        let take = |n: usize, pos: &mut usize| -> Vec<f32> {
            let slice = v[*pos..*pos + n].to_vec();
            *pos += n;
            slice
        };
        let w1 = take(V2_H1_DIM * V2_INPUT_DIM, &mut pos);
        let b1 = take(V2_H1_DIM, &mut pos);
        let w2 = take(V2_H2_DIM * V2_H1_DIM, &mut pos);
        let b2 = take(V2_H2_DIM, &mut pos);
        let w3 = take(V2_H2_DIM, &mut pos);
        let w_skip = take(V2_INPUT_DIM, &mut pos);
        let b3 = v[pos];
        Ok(Self {
            w1,
            b1,
            w2,
            b2,
            w3,
            w_skip,
            b3,
        })
    }

    #[inline]
    pub fn score(&self, x: &[f32; V2_INPUT_DIM]) -> f32 {
        let mut h1 = [0.0f32; V2_H1_DIM];
        for (h, slot) in h1.iter_mut().enumerate() {
            let row = &self.w1[h * V2_INPUT_DIM..(h + 1) * V2_INPUT_DIM];
            let mut sum = self.b1[h];
            for i in 0..V2_INPUT_DIM {
                sum += row[i] * x[i];
            }
            *slot = sum.tanh();
        }
        let mut out = self.b3;
        for (i, &xi) in x.iter().enumerate() {
            out += self.w_skip[i] * xi;
        }
        for h in 0..V2_H2_DIM {
            let row = &self.w2[h * V2_H1_DIM..(h + 1) * V2_H1_DIM];
            let mut sum = self.b2[h];
            for j in 0..V2_H1_DIM {
                sum += row[j] * h1[j];
            }
            out += self.w3[h] * sum.tanh();
        }
        out
    }
}

pub fn mlp_v2_propose(
    agent: &Entity,
    observation: &Observation,
    goals: &[Goal],
    seed: u64,
    policy: &MlpV2Policy,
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
    let my_shield = number(agent, "shield");
    let my_damage = number(agent, "damage").max(1);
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
    let last_seen = parse_last_seen(agent.beliefs.get("last_seen"));

    let my_shield_norm = (my_shield as f32 / 3.0).clamp(0.0, 1.0);
    let has_healthier_ally = if allies.iter().any(|a| a.shield > my_shield) {
        1.0
    } else {
        0.0
    };
    let curr_threats = enemies
        .iter()
        .filter(|e| dist_sq(ax, ay, e.x, e.y) <= wr_sq)
        .count() as i64;
    let curr_threats_norm = (curr_threats as f32 / 4.0).min(1.0);
    let local_outnumber =
        ((allies.len() as f32 + 1.0 - enemies.len() as f32) / 4.0).clamp(-1.0, 1.0);
    let tick_urgency = (observation.tick as f32 / 100.0).clamp(0.0, 1.0);
    let squad_density = (squad_mates.len() as f32 / 3.0).min(1.0);

    let (width, height) = observation
        .entities
        .iter()
        .find(|e| e.kind == "Environment")
        .map(|e| (number(e, "width"), number(e, "height")))
        .unwrap_or((10, 10));

    let mut occupied: Vec<(i64, i64)> = allies.iter().map(|a| (a.x, a.y)).collect();
    occupied.extend(enemies.iter().map(|e| (e.x, e.y)));

    let zone = goal
        .target
        .get("zone")
        .and_then(Value::as_str)
        .and_then(|zid| agent.beliefs.get("zones")?.get(zid))
        .and_then(|z| Some((z.get("x")?.as_i64()?, z.get("y")?.as_i64()?)));

    let primary_enemy = enemies.iter().chain(&shared).min_by(|a, b| {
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

    let mut best: Option<(f32, Action)> = None;
    let mut consider = |features: [f32; V2_INPUT_DIM], action: Action| {
        let s = policy.score(&features);
        if s.is_finite() && best.as_ref().is_none_or(|(bs, _)| s > *bs) {
            best = Some((s, action));
        }
    };

    // Score shoot candidates
    for enemy in &enemies {
        let d2 = dist_sq(ax, ay, enemy.x, enemy.y);
        if d2 > wr_sq {
            continue;
        }
        let is_lethal = if enemy.shield <= my_damage { 1.0 } else { 0.0 };
        let wound = (3 - enemy.shield.clamp(0, 3)) as f32 / 3.0;
        let focus = if squad_mates
            .iter()
            .any(|a| dist_sq(a.x, a.y, enemy.x, enemy.y) <= wr_sq)
        {
            1.0
        } else {
            0.0
        };
        let target_hp = (enemy.shield.clamp(0, 3) as f32) / 3.0;
        let features = [
            1.0,
            is_lethal,
            wound,
            focus,
            my_shield_norm,
            has_healthier_ally,
            curr_threats_norm,
            0.0,
            0.0,
            0.0,
            if squad_mates.is_empty() { -0.5 } else { 0.5 },
            -(d2 as f32) / 9.0,
            local_outnumber,
            tick_urgency,
            target_hp,
            squad_density,
        ];
        consider(
            features,
            Action {
                actor: agent.id.clone(),
                capability: "shoot".into(),
                payload: json!({"target": enemy.id}),
            },
        );
    }

    // Score move candidates
    let x_first = seed
        .wrapping_add(observation.tick)
        .wrapping_add(agent.id.bytes().map(u64::from).sum::<u64>())
        .is_multiple_of(2);
    let dirs: [(i64, i64); 4] = if x_first {
        [(1, 0), (-1, 0), (0, 1), (0, -1)]
    } else {
        [(0, 1), (0, -1), (1, 0), (-1, 0)]
    };

    let has_free_cell = dirs.iter().any(|&(dx, dy)| {
        let (nx, ny) = (ax + dx, ay + dy);
        nx >= 0 && ny >= 0 && nx < width && ny < height && !occupied.contains(&(nx, ny))
    });
    let primary_enemy_hp = primary_enemy
        .map(|e| (e.shield.clamp(0, 3) as f32) / 3.0)
        .unwrap_or(1.0);

    for (dx, dy) in dirs {
        let (nx, ny) = (ax + dx, ay + dy);
        if nx < 0 || ny < 0 || nx >= width || ny >= height {
            continue;
        }
        if has_free_cell && occupied.contains(&(nx, ny)) {
            continue;
        }
        let next_threats = enemies
            .iter()
            .filter(|e| dist_sq(nx, ny, e.x, e.y) <= wr_sq)
            .count() as i64;
        let threat_delta = ((curr_threats - next_threats) as f32 / 3.0).clamp(-1.0, 1.0);
        let enemy_prog = primary_enemy
            .map(|e| {
                let p = (manhattan(ax, ay, e.x, e.y) - manhattan(nx, ny, e.x, e.y)) as f32;
                let enter = if curr_threats == 0 && next_threats > 0 {
                    0.5
                } else {
                    0.0
                };
                (p + enter).clamp(-1.0, 1.5)
            })
            .unwrap_or(0.0);
        let ally_prog = nearest_ally
            .map(|a| (manhattan(ax, ay, a.x, a.y) - manhattan(nx, ny, a.x, a.y)) as f32)
            .unwrap_or(0.0);
        let cohesion = if squad_mates.is_empty() {
            ally_prog
        } else {
            let min_d = squad_mates
                .iter()
                .map(|a| manhattan(nx, ny, a.x, a.y))
                .min()
                .unwrap_or(0);
            if min_d <= SQUAD_COHESION_DIST {
                1.0
            } else {
                -((min_d - SQUAD_COHESION_DIST) as f32 * 0.5).min(1.5)
            }
        };
        let obj_prog = if let Some(mem) = recent_mem {
            (manhattan(ax, ay, mem.x, mem.y) - manhattan(nx, ny, mem.x, mem.y)) as f32
        } else if let Some((zx, zy)) = zone {
            (manhattan(ax, ay, zx, zy) - manhattan(nx, ny, zx, zy)) as f32
        } else {
            0.0
        };
        let features = [
            0.0,
            0.0,
            0.0,
            0.0,
            my_shield_norm,
            has_healthier_ally,
            curr_threats_norm,
            threat_delta,
            enemy_prog,
            ally_prog,
            cohesion,
            obj_prog,
            local_outnumber,
            tick_urgency,
            primary_enemy_hp,
            squad_density,
        ];
        consider(
            features,
            Action {
                actor: agent.id.clone(),
                capability: "move".into(),
                payload: json!({"dx": dx, "dy": dy}),
            },
        );
    }

    best.map(|(_, action)| action)
}

// ---------------------------------------------------------------------------
// Third Local AI: Dual-Head Encirclement & Breach Residual MLP (MLP-v3)
// Dedicated Shoot Head (12 -> 16 -> 1 + skip) & Move Head (16 -> 20 -> 12 -> 1 + skip)
// ---------------------------------------------------------------------------

pub const V3_SHOOT_IN: usize = 12;
pub const V3_SHOOT_H: usize = 16;
pub const V3_MOVE_IN: usize = 16;
pub const V3_MOVE_H1: usize = 20;
pub const V3_MOVE_H2: usize = 12;

pub const V3_SHOOT_PARAMS: usize =
    V3_SHOOT_H * V3_SHOOT_IN + V3_SHOOT_H + V3_SHOOT_H + V3_SHOOT_IN + 1;
pub const V3_MOVE_PARAMS: usize = V3_MOVE_H1 * V3_MOVE_IN
    + V3_MOVE_H1
    + V3_MOVE_H2 * V3_MOVE_H1
    + V3_MOVE_H2
    + V3_MOVE_H2
    + V3_MOVE_IN
    + 1;
pub const V3_PARAM_COUNT: usize = V3_SHOOT_PARAMS + V3_MOVE_PARAMS;

/// Dual-head pure-Rust residual MLP (`858 f32` params, ~14 KB JSON) with separate
/// shoot and move scorers plus encirclement, corner-pinning, and coordinated-breach features.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct MlpV3Policy {
    // Dedicated Shoot Head: 12 -> 16 -> 1 + skip
    pub s_w1: Vec<f32>,
    pub s_b1: Vec<f32>,
    pub s_w2: Vec<f32>,
    pub s_skip: Vec<f32>,
    pub s_b2: f32,
    // Dedicated Move Head: 16 -> 20 -> 12 -> 1 + skip
    pub m_w1: Vec<f32>,
    pub m_b1: Vec<f32>,
    pub m_w2: Vec<f32>,
    pub m_b2: Vec<f32>,
    pub m_w3: Vec<f32>,
    pub m_skip: Vec<f32>,
    pub m_b3: f32,
}

impl Default for MlpV3Policy {
    fn default() -> Self {
        Self::seeded(9001)
    }
}

impl MlpV3Policy {
    pub fn seeded(seed: u64) -> Self {
        let mut s = seed ^ 0x94d049bb133111eb;
        let mut next_f32 = |scale: f64| -> f32 {
            s ^= s << 13;
            s ^= s >> 7;
            s ^= s << 17;
            let u = (s as f64) / (u64::MAX as f64);
            ((u * 2.0 - 1.0) * scale) as f32
        };
        Self {
            s_w1: (0..V3_SHOOT_H * V3_SHOOT_IN)
                .map(|_| next_f32(0.30))
                .collect(),
            s_b1: vec![0.0; V3_SHOOT_H],
            s_w2: (0..V3_SHOOT_H).map(|_| next_f32(0.30)).collect(),
            s_skip: (0..V3_SHOOT_IN).map(|_| next_f32(0.20)).collect(),
            s_b2: 0.15, // slight initial shoot preference to avoid passive zero-shot starts
            m_w1: (0..V3_MOVE_H1 * V3_MOVE_IN)
                .map(|_| next_f32(0.30))
                .collect(),
            m_b1: vec![0.0; V3_MOVE_H1],
            m_w2: (0..V3_MOVE_H2 * V3_MOVE_H1)
                .map(|_| next_f32(0.30))
                .collect(),
            m_b2: vec![0.0; V3_MOVE_H2],
            m_w3: (0..V3_MOVE_H2).map(|_| next_f32(0.30)).collect(),
            m_skip: (0..V3_MOVE_IN).map(|_| next_f32(0.20)).collect(),
            m_b3: 0.0,
        }
    }

    pub fn to_flat(&self) -> Vec<f32> {
        let mut out = Vec::with_capacity(V3_PARAM_COUNT);
        out.extend_from_slice(&self.s_w1);
        out.extend_from_slice(&self.s_b1);
        out.extend_from_slice(&self.s_w2);
        out.extend_from_slice(&self.s_skip);
        out.push(self.s_b2);
        out.extend_from_slice(&self.m_w1);
        out.extend_from_slice(&self.m_b1);
        out.extend_from_slice(&self.m_w2);
        out.extend_from_slice(&self.m_b2);
        out.extend_from_slice(&self.m_w3);
        out.extend_from_slice(&self.m_skip);
        out.push(self.m_b3);
        out
    }

    pub fn from_flat(v: &[f32]) -> Result<Self, String> {
        if v.len() != V3_PARAM_COUNT {
            return Err(format!(
                "expected {V3_PARAM_COUNT} MLP-v3 parameters, got {}",
                v.len()
            ));
        }
        let mut pos = 0;
        let take = |n: usize, pos: &mut usize| -> Vec<f32> {
            let slice = v[*pos..*pos + n].to_vec();
            *pos += n;
            slice
        };
        let s_w1 = take(V3_SHOOT_H * V3_SHOOT_IN, &mut pos);
        let s_b1 = take(V3_SHOOT_H, &mut pos);
        let s_w2 = take(V3_SHOOT_H, &mut pos);
        let s_skip = take(V3_SHOOT_IN, &mut pos);
        let s_b2 = v[pos];
        pos += 1;
        let m_w1 = take(V3_MOVE_H1 * V3_MOVE_IN, &mut pos);
        let m_b1 = take(V3_MOVE_H1, &mut pos);
        let m_w2 = take(V3_MOVE_H2 * V3_MOVE_H1, &mut pos);
        let m_b2 = take(V3_MOVE_H2, &mut pos);
        let m_w3 = take(V3_MOVE_H2, &mut pos);
        let m_skip = take(V3_MOVE_IN, &mut pos);
        let m_b3 = v[pos];
        Ok(Self {
            s_w1,
            s_b1,
            s_w2,
            s_skip,
            s_b2,
            m_w1,
            m_b1,
            m_w2,
            m_b2,
            m_w3,
            m_skip,
            m_b3,
        })
    }

    #[inline]
    pub fn score_shoot(&self, x: &[f32; V3_SHOOT_IN]) -> f32 {
        let mut out = self.s_b2;
        for (i, &xi) in x.iter().enumerate() {
            out += self.s_skip[i] * xi;
        }
        for h in 0..V3_SHOOT_H {
            let row = &self.s_w1[h * V3_SHOOT_IN..(h + 1) * V3_SHOOT_IN];
            let mut sum = self.s_b1[h];
            for i in 0..V3_SHOOT_IN {
                sum += row[i] * x[i];
            }
            out += self.s_w2[h] * sum.tanh();
        }
        out
    }

    #[inline]
    pub fn score_move(&self, x: &[f32; V3_MOVE_IN]) -> f32 {
        let mut h1 = [0.0f32; V3_MOVE_H1];
        for (h, slot) in h1.iter_mut().enumerate() {
            let row = &self.m_w1[h * V3_MOVE_IN..(h + 1) * V3_MOVE_IN];
            let mut sum = self.m_b1[h];
            for i in 0..V3_MOVE_IN {
                sum += row[i] * x[i];
            }
            *slot = sum.tanh();
        }
        let mut out = self.m_b3;
        for (i, &xi) in x.iter().enumerate() {
            out += self.m_skip[i] * xi;
        }
        for h in 0..V3_MOVE_H2 {
            let row = &self.m_w2[h * V3_MOVE_H1..(h + 1) * V3_MOVE_H1];
            let mut sum = self.m_b2[h];
            for j in 0..V3_MOVE_H1 {
                sum += row[j] * h1[j];
            }
            out += self.m_w3[h] * sum.tanh();
        }
        out
    }
}

pub fn mlp_v3_propose(
    agent: &Entity,
    observation: &Observation,
    goals: &[Goal],
    seed: u64,
    policy: &MlpV3Policy,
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
    let my_shield = number(agent, "shield");
    let my_damage = number(agent, "damage").max(1);
    let wr = i128::from(number(agent, "weapon_range").max(0));
    let wr_sq = wr * wr;
    let wr_plus1_sq = (wr + 1) * (wr + 1);

    let enemies = parse_contacts(agent.beliefs.get("visible_enemies"));
    let shared = parse_contacts(agent.beliefs.get("shared_enemies"));
    let allies = parse_contacts(agent.beliefs.get("visible_allies"));
    let squad_mates: Vec<Contact> = allies
        .iter()
        .filter(|a| manhattan(ax, ay, a.x, a.y) <= SQUAD_COHESION_DIST)
        .cloned()
        .collect();
    let last_seen = parse_last_seen(agent.beliefs.get("last_seen"));

    let (width, height) = observation
        .entities
        .iter()
        .find(|e| e.kind == "Environment")
        .map(|e| (number(e, "width"), number(e, "height")))
        .unwrap_or((10, 10));

    let zone = goal
        .target
        .get("zone")
        .and_then(Value::as_str)
        .and_then(|zid| agent.beliefs.get("zones")?.get(zid))
        .and_then(|z| Some((z.get("x")?.as_i64()?, z.get("y")?.as_i64()?)));

    // 8 shared tactical context features
    let my_shield_norm = (my_shield as f32 / 3.0).clamp(0.0, 1.0);
    let has_healthier_ally = if allies.iter().any(|a| a.shield > my_shield) {
        1.0
    } else {
        0.0
    };
    let curr_threats = enemies
        .iter()
        .filter(|e| dist_sq(ax, ay, e.x, e.y) <= wr_sq)
        .count() as i64;
    let curr_threats_norm = (curr_threats as f32 / 4.0).min(1.0);
    let local_outnumber =
        ((allies.len() as f32 + 1.0 - enemies.len() as f32) / 4.0).clamp(-1.0, 1.0);
    let tick_urgency = (observation.tick as f32 / 100.0).clamp(0.0, 1.0);
    let squad_density = (squad_mates.len() as f32 / 3.0).min(1.0);
    let total_seen_enemies = enemies.len() + shared.len();
    let radar_balance = ((allies.len() as f32 + 1.0)
        / (allies.len() as f32 + 1.0 + total_seen_enemies as f32))
        * 2.0
        - 1.0;
    let dist_to_zone_norm = zone
        .map(|(zx, zy)| (manhattan(ax, ay, zx, zy) as f32 / (width.max(height).max(1) as f32)).min(1.0))
        .unwrap_or(0.0);

    let mut occupied: Vec<(i64, i64)> = allies.iter().map(|a| (a.x, a.y)).collect();
    occupied.extend(enemies.iter().map(|e| (e.x, e.y)));

    let primary_enemy = enemies.iter().chain(&shared).min_by(|a, b| {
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

    let mut best: Option<(f32, Action)> = None;
    let mut consider = |score: f32, action: Action| {
        if score.is_finite() && best.as_ref().is_none_or(|(bs, _)| score > *bs) {
            best = Some((score, action));
        }
    };

    // Score shoot candidates via dedicated Shoot Head
    for enemy in &enemies {
        let d2 = dist_sq(ax, ay, enemy.x, enemy.y);
        if d2 > wr_sq {
            continue;
        }
        let is_lethal = if enemy.shield <= my_damage { 1.0 } else { 0.0 };
        let wound = (3 - enemy.shield.clamp(0, 3)) as f32 / 3.0;
        let allies_in_range = allies
            .iter()
            .filter(|a| dist_sq(a.x, a.y, enemy.x, enemy.y) <= wr_sq)
            .count() as f32;
        let allies_in_range_norm = (allies_in_range / 3.0).min(1.0);
        let features = [
            my_shield_norm,
            has_healthier_ally,
            curr_threats_norm,
            local_outnumber,
            tick_urgency,
            squad_density,
            radar_balance,
            dist_to_zone_norm,
            is_lethal,
            wound,
            allies_in_range_norm,
            -(d2 as f32) / 9.0,
        ];
        consider(
            policy.score_shoot(&features),
            Action {
                actor: agent.id.clone(),
                capability: "shoot".into(),
                payload: json!({"target": enemy.id}),
            },
        );
    }

    // Score move candidates via dedicated Move Head
    let x_first = seed
        .wrapping_add(observation.tick)
        .wrapping_add(agent.id.bytes().map(u64::from).sum::<u64>())
        .is_multiple_of(2);
    let dirs: [(i64, i64); 4] = if x_first {
        [(1, 0), (-1, 0), (0, 1), (0, -1)]
    } else {
        [(0, 1), (0, -1), (1, 0), (-1, 0)]
    };

    let has_free_cell = dirs.iter().any(|&(dx, dy)| {
        let (nx, ny) = (ax + dx, ay + dy);
        nx >= 0 && ny >= 0 && nx < width && ny < height && !occupied.contains(&(nx, ny))
    });

    // Precompute anti-kiter geometry for primary_enemy
    let enemy_near_edge = primary_enemy
        .map(|e| {
            let edge_d = e
                .x
                .min(width - 1 - e.x)
                .min(e.y)
                .min(height - 1 - e.y)
                .max(0);
            (1.0 - (edge_d as f32 / 6.0)).clamp(0.0, 1.0)
        })
        .unwrap_or(0.0);
    let allies_ready_for_breach = primary_enemy
        .map(|e| {
            allies
                .iter()
                .filter(|a| dist_sq(a.x, a.y, e.x, e.y) <= wr_plus1_sq)
                .count()
        })
        .unwrap_or(0);

    for (dx, dy) in dirs {
        let (nx, ny) = (ax + dx, ay + dy);
        if nx < 0 || ny < 0 || nx >= width || ny >= height {
            continue;
        }
        if has_free_cell && occupied.contains(&(nx, ny)) {
            continue;
        }
        let next_threats = enemies
            .iter()
            .filter(|e| dist_sq(nx, ny, e.x, e.y) <= wr_sq)
            .count() as i64;
        let threat_delta = ((curr_threats - next_threats) as f32 / 3.0).clamp(-1.0, 1.0);
        let raw_enemy_delta = primary_enemy
            .map(|e| (manhattan(ax, ay, e.x, e.y) - manhattan(nx, ny, e.x, e.y)) as f32)
            .unwrap_or(0.0);
        let enemy_prog = primary_enemy
            .map(|_| {
                let enter = if curr_threats == 0 && next_threats > 0 {
                    0.5
                } else {
                    0.0
                };
                (raw_enemy_delta + enter).clamp(-1.0, 1.5)
            })
            .unwrap_or(0.0);
        let ally_prog = nearest_ally
            .map(|a| (manhattan(ax, ay, a.x, a.y) - manhattan(nx, ny, a.x, a.y)) as f32)
            .unwrap_or(0.0);
        let cohesion = if squad_mates.is_empty() {
            ally_prog
        } else {
            let min_d = squad_mates
                .iter()
                .map(|a| manhattan(nx, ny, a.x, a.y))
                .min()
                .unwrap_or(0);
            if min_d <= SQUAD_COHESION_DIST {
                1.0
            } else {
                -((min_d - SQUAD_COHESION_DIST) as f32 * 0.5).min(1.5)
            }
        };
        let obj_prog = if let Some(mem) = recent_mem {
            (manhattan(ax, ay, mem.x, mem.y) - manhattan(nx, ny, mem.x, mem.y)) as f32
        } else if let Some((zx, zy)) = zone {
            (manhattan(ax, ay, zx, zy) - manhattan(nx, ny, zx, zy)) as f32
        } else {
            0.0
        };

        // 1. Flank / encirclement bonus: -cos(angle between candidate->enemy and ally->enemy)
        let flank_bonus = match (primary_enemy, nearest_ally) {
            (Some(e), Some(a)) => {
                let vx = (nx - e.x) as f32;
                let vy = (ny - e.y) as f32;
                let ux = (a.x - e.x) as f32;
                let uy = (a.y - e.y) as f32;
                let denom = ((vx * vx + vy * vy) * (ux * ux + uy * uy)).sqrt();
                if denom > 1e-3 {
                    -((vx * ux + vy * uy) / denom).clamp(-1.0, 1.0)
                } else {
                    0.0
                }
            }
            _ => 0.0,
        };
        // 2. Corner pressure: rewards closing in when target kiter is pinned near a wall/corner
        let corner_pressure = (enemy_near_edge * raw_enemy_delta).clamp(-1.0, 1.0);
        // 3. Coordinated entry: rewards stepping into weapon range with allies, discourages solo trickle
        let coordinated_entry = if next_threats > 0 {
            if allies_ready_for_breach >= 1 {
                (allies_ready_for_breach as f32 / 3.0).min(1.0)
            } else {
                -0.75
            }
        } else {
            0.0
        };

        let features = [
            my_shield_norm,
            has_healthier_ally,
            curr_threats_norm,
            local_outnumber,
            tick_urgency,
            squad_density,
            radar_balance,
            dist_to_zone_norm,
            threat_delta,
            enemy_prog,
            ally_prog,
            cohesion,
            obj_prog,
            flank_bonus,
            corner_pressure,
            coordinated_entry,
        ];
        consider(
            policy.score_move(&features),
            Action {
                actor: agent.id.clone(),
                capability: "move".into(),
                payload: json!({"dx": dx, "dy": dy}),
            },
        );
    }

    best.map(|(_, action)| action)
}
