//! Adaptive offline trainer for GroundSim's third local neural AI:
//! `MlpV3Policy` (Dual-Head Residual Net: Shoot 12->16->1 + skip, Move 16->20->12->1 + skip,
//! 858 f32 params, pure Rust, zero external ML dependencies).
//!
//! Phase 1: 10v10 warm-start against frozen MLP-v1 AND MLP-v2 with strong anti-draw shaping.
//! Phase 2: Adaptive 25v25 training rounds against BOTH MLP-v1 and MLP-v2 with a 20-game
//!          validation gate after each round, stopping automatically once MLP-v3 beats BOTH
//!          with >55% outright win rate (up to `--max-rounds`).
//! Phase 3: Held-out 25v25 Championship (100 games vs MLP-v1, 100 games vs MLP-v2) and
//!          68-game reference benchmarks vs Utility AI, tuned linear RL, and BT.
use digitalrust_simulation::{Bounds, Entity, Goal, GoalStatus, Metamodel, Scenario};
use groundsim::{
    doctrine::{Doctrine, PolicyBundle, PolicyWeights, run_comparison_with_bundle},
    load_ground_metamodel,
    mlp::{MlpPolicy, MlpV2Policy, MlpV3Policy, V3_PARAM_COUNT},
};
use serde_json::json;
use std::{
    collections::BTreeMap,
    env, fs,
    path::PathBuf,
    sync::{Arc, Mutex},
    thread,
    time::Instant,
};

const TOURNAMENT_RL_WEIGHTS: PolicyWeights = PolicyWeights {
    base_shoot: 75,
    kill_bonus: 58,
    wound_weight: 7,
    focus_synergy: 4,
    low_shield_shoot_penalty: -41,
    retreat_threat_weight: 61,
    retreat_dist_weight: 15,
    retreat_ally_weight: 14,
    crossfire_penalty: -12,
    close_enemy_weight: 32,
    enter_range_bonus: 8,
    cohesion_bonus: 10,
    cohesion_leash: -2,
    regroup_weight: 17,
};

fn build_symmetric_scenario(
    id: &str,
    grid_size: i64,
    cols: usize,
    rows: usize,
    x_margin: i64,
    duration_ticks: u64,
) -> Result<(Metamodel, Scenario), String> {
    let mut model = load_ground_metamodel()?;
    let gu = model
        .types
        .get_mut("GroundUnit")
        .ok_or("missing GroundUnit type")?;
    gu.constraints.insert(
        "x".into(),
        Bounds {
            minimum: Some(0),
            maximum: Some(grid_size - 1),
        },
    );
    gu.constraints.insert(
        "y".into(),
        Bounds {
            minimum: Some(0),
            maximum: Some(grid_size - 1),
        },
    );

    let center = grid_size / 2;
    let mut entities = vec![
        Entity {
            id: "side-red".into(),
            kind: "ForceSide".into(),
            properties: BTreeMap::from([
                ("name".into(), json!("Red Force")),
                ("hostility".into(), json!("HO")),
            ]),
            relationships: BTreeMap::from([("hostile_to".into(), vec!["side-blue".into()])]),
            resources: BTreeMap::new(),
            capabilities: vec![],
            beliefs: BTreeMap::new(),
            intention: None,
        },
        Entity {
            id: "side-blue".into(),
            kind: "ForceSide".into(),
            properties: BTreeMap::from([
                ("name".into(), json!("Blue Force")),
                ("hostility".into(), json!("FR")),
            ]),
            relationships: BTreeMap::from([("hostile_to".into(), vec!["side-red".into()])]),
            resources: BTreeMap::new(),
            capabilities: vec![],
            beliefs: BTreeMap::new(),
            intention: None,
        },
        Entity {
            id: "map".into(),
            kind: "Environment".into(),
            properties: BTreeMap::from([
                ("width".into(), json!(grid_size)),
                ("height".into(), json!(grid_size)),
            ]),
            relationships: BTreeMap::new(),
            resources: BTreeMap::new(),
            capabilities: vec![],
            beliefs: BTreeMap::new(),
            intention: None,
        },
        Entity {
            id: "zone".into(),
            kind: "GameZone".into(),
            properties: BTreeMap::from([("x".into(), json!(center)), ("y".into(), json!(center))]),
            relationships: BTreeMap::new(),
            resources: BTreeMap::new(),
            capabilities: vec![],
            beliefs: BTreeMap::new(),
            intention: None,
        },
    ];

    let units_per_side = cols * rows;
    let mut red_ids = Vec::with_capacity(units_per_side);
    let mut blue_ids = Vec::with_capacity(units_per_side);
    let mut goals = Vec::with_capacity(units_per_side * 2 + 2);
    let y_start = center - (rows as i64) / 2;

    for idx in 0..units_per_side {
        let row = (idx / cols) as i64;
        let col = (idx % cols) as i64;
        let y = y_start + row;
        for (team, side, group, x) in [
            ("red", "side-red", "red", x_margin + col),
            (
                "blue",
                "side-blue",
                "blue",
                (grid_size - 1 - x_margin) - col,
            ),
        ] {
            let uid = format!("{team}-{idx}");
            if team == "red" {
                red_ids.push(uid.clone());
            } else {
                blue_ids.push(uid.clone());
            }
            entities.push(Entity {
                id: uid.clone(),
                kind: "GroundUnit".into(),
                properties: BTreeMap::from([
                    ("team".into(), json!(team)),
                    ("echelon".into(), json!("TEAM")),
                    ("operational_status".into(), json!("OPR")),
                    ("x".into(), json!(x)),
                    ("y".into(), json!(y)),
                    ("score".into(), json!(0)),
                    ("shield".into(), json!(3)),
                    ("radar".into(), json!(6)),
                    ("weapon_range".into(), json!(2)),
                    ("effectiveness".into(), json!(60)),
                    ("damage".into(), json!(1)),
                    ("initiative".into(), json!(1)),
                    ("destroyed".into(), json!(false)),
                ]),
                relationships: BTreeMap::from([
                    ("group".into(), vec![group.into()]),
                    ("side".into(), vec![side.into()]),
                ]),
                resources: BTreeMap::new(),
                capabilities: vec!["move".into(), "shoot".into()],
                beliefs: BTreeMap::new(),
                intention: None,
            });
            goals.push(Goal {
                id: format!("{uid}-goal"),
                owner: uid,
                priority: 1,
                target: json!({"zone": "zone"}),
                success: json!({"score_at_least": 100}),
                deadline: None,
                progress: 0,
                status: GoalStatus::Active,
                dependencies: vec![],
                subgoals: vec![],
            });
        }
    }

    entities.push(Entity {
        id: "red".into(),
        kind: "Group".into(),
        properties: BTreeMap::from([("team".into(), json!("red")), ("score".into(), json!(0))]),
        relationships: BTreeMap::from([("subordinates".into(), red_ids.clone())]),
        resources: BTreeMap::new(),
        capabilities: vec![],
        beliefs: BTreeMap::new(),
        intention: None,
    });
    entities.push(Entity {
        id: "blue".into(),
        kind: "Group".into(),
        properties: BTreeMap::from([("team".into(), json!("blue")), ("score".into(), json!(0))]),
        relationships: BTreeMap::from([("subordinates".into(), blue_ids.clone())]),
        resources: BTreeMap::new(),
        capabilities: vec![],
        beliefs: BTreeMap::new(),
        intention: None,
    });

    let score_target = (units_per_side as i64) * 20;
    goals.push(Goal {
        id: "red-goal".into(),
        owner: "red".into(),
        priority: 2,
        target: json!({"zone": "zone"}),
        success: json!({"score_at_least": score_target}),
        deadline: None,
        progress: 0,
        status: GoalStatus::Active,
        dependencies: vec![],
        subgoals: red_ids.into_iter().map(|id| format!("{id}-goal")).collect(),
    });
    goals.push(Goal {
        id: "blue-goal".into(),
        owner: "blue".into(),
        priority: 2,
        target: json!({"zone": "zone"}),
        success: json!({"score_at_least": score_target}),
        deadline: None,
        progress: 0,
        status: GoalStatus::Active,
        dependencies: vec![],
        subgoals: blue_ids.into_iter().map(|id| format!("{id}-goal")).collect(),
    });

    let scenario = Scenario {
        id: id.into(),
        seed: 1,
        tick_ms: 1000,
        duration_ticks,
        entities,
        goals,
    };
    model.validate(&scenario)?;
    Ok((model, scenario))
}

struct Rng(u64);
impl Rng {
    fn new(seed: u64) -> Self {
        Self(seed ^ 0x94d049bb133111eb)
    }
    fn next_u64(&mut self) -> u64 {
        let mut x = self.0;
        x ^= x << 13;
        x ^= x >> 7;
        x ^= x << 17;
        self.0 = x;
        x
    }
    fn next_f64(&mut self) -> f64 {
        ((self.next_u64() >> 11) as f64 + 0.5) / ((1u64 << 53) as f64)
    }
    fn next_normal(&mut self) -> f32 {
        let u1 = self.next_f64().max(1e-12);
        let u2 = self.next_f64();
        ((-2.0 * u1.ln()).sqrt() * (std::f64::consts::TAU * u2).cos()) as f32
    }
}

#[derive(Clone, Copy, Debug)]
struct EvalOutcome {
    fitness: f64,
    wins: u64,
    losses: u64,
    draws: u64,
    surv_diff: f64,
}

#[allow(clippy::too_many_arguments)]
fn score_single_game(
    my_win: bool,
    opp_win: bool,
    my_surv: u64,
    opp_surv: u64,
    my_score: i64,
    opp_score: i64,
    ticks: u64,
    duration_ticks: u64,
) -> f64 {
    let outcome_pts = if my_win {
        100.0 + 0.4 * duration_ticks.saturating_sub(ticks) as f64
    } else if opp_win {
        -100.0
    } else {
        -35.0
    };
    outcome_pts
        + (my_surv as f64 - opp_surv as f64) * 4.0
        + (my_score - opp_score) as f64 * 1.5
}

/// Evaluate candidate MLP-v3 against BOTH MLP-v1 and MLP-v2 in the same generation
/// (alternating Red/Blue sides by `flip_sides`), with adaptive opponent weights.
#[allow(clippy::too_many_arguments)]
fn eval_candidate_dual(
    model: &Metamodel,
    base: &Scenario,
    bundle: &PolicyBundle,
    seed: u64,
    flip_sides: bool,
    w_v1: f64,
    w_v2: f64,
) -> Result<EvalOutcome, String> {
    let mut sc = base.clone();
    sc.seed = seed;

    let (g1_red, g1_blue, v3_is_red_1) = if !flip_sides {
        (Doctrine::Mlp3, Doctrine::Mlp, true)
    } else {
        (Doctrine::Mlp, Doctrine::Mlp3, false)
    };
    let (g2_red, g2_blue, v3_is_red_2) = if !flip_sides {
        (Doctrine::Mlp2, Doctrine::Mlp3, false)
    } else {
        (Doctrine::Mlp3, Doctrine::Mlp2, true)
    };

    let s1 = run_comparison_with_bundle(model, &sc, g1_red, g1_blue, 1, bundle)?;
    let s2 = run_comparison_with_bundle(model, &sc, g2_red, g2_blue, 1, bundle)?;

    let extract = |s: &groundsim::doctrine::MatchSummary, v3_red: bool| {
        if v3_red {
            (
                s.red_wins,
                s.blue_wins,
                s.draws,
                s.red_survivors,
                s.blue_survivors,
                s.red_score,
                s.blue_score,
                s.total_ticks,
            )
        } else {
            (
                s.blue_wins,
                s.red_wins,
                s.draws,
                s.blue_survivors,
                s.red_survivors,
                s.blue_score,
                s.red_score,
                s.total_ticks,
            )
        }
    };

    let (w1, l1, d1, ms1, os1, sc1, osc1, t1) = extract(&s1, v3_is_red_1);
    let (w2, l2, d2, ms2, os2, sc2, osc2, t2) = extract(&s2, v3_is_red_2);

    let f1 = score_single_game(w1 > 0, l1 > 0, ms1, os1, sc1, osc1, t1, base.duration_ticks);
    let f2 = score_single_game(w2 > 0, l2 > 0, ms2, os2, sc2, osc2, t2, base.duration_ticks);

    Ok(EvalOutcome {
        fitness: w_v1 * f1 + w_v2 * f2,
        wins: w1 + w2,
        losses: l1 + l2,
        draws: d1 + d2,
        surv_diff: ((ms1 as f64 - os1 as f64) + (ms2 as f64 - os2 as f64)) / 2.0,
    })
}

fn centered_ranks(scores: &[f64]) -> Vec<f64> {
    let n = scores.len();
    let mut idx: Vec<usize> = (0..n).collect();
    idx.sort_by(|&a, &b| scores[a].total_cmp(&scores[b]));
    let mut ranks = vec![0.0; n];
    for (rank, &i) in idx.iter().enumerate() {
        ranks[i] = (rank as f64 / (n.saturating_sub(1).max(1) as f64)) - 0.5;
    }
    ranks
}

struct Adam {
    m: Vec<f64>,
    v: Vec<f64>,
    t: u64,
    lr: f64,
    weight_decay: f64,
}
impl Adam {
    fn new(dim: usize, lr: f64, weight_decay: f64) -> Self {
        Self {
            m: vec![0.0; dim],
            v: vec![0.0; dim],
            t: 0,
            lr,
            weight_decay,
        }
    }
    fn step(&mut self, theta: &mut [f32], grad_ascent: &[f64]) {
        self.t += 1;
        let b1: f64 = 0.9;
        let b2: f64 = 0.999;
        let eps: f64 = 1e-8;
        let bc1 = 1.0 - b1.powi(self.t as i32);
        let bc2 = 1.0 - b2.powi(self.t as i32);
        for i in 0..theta.len() {
            let g = grad_ascent[i] - self.weight_decay * f64::from(theta[i]);
            self.m[i] = b1 * self.m[i] + (1.0 - b1) * g;
            self.v[i] = b2 * self.v[i] + (1.0 - b2) * g * g;
            let m_hat = self.m[i] / bc1;
            let v_hat = self.v[i] / bc2;
            theta[i] += (self.lr * m_hat / (v_hat.sqrt() + eps)) as f32;
        }
    }
}

struct NesRoundConfig<'a> {
    label: &'a str,
    generations: usize,
    pairs: usize,
    sigma: f32,
    lr: f64,
    seed_base: u64,
    w_v1: f64,
    w_v2: f64,
    threads: usize,
}

fn run_nes_round(
    model: &Metamodel,
    scenario: &Scenario,
    mlp1: Arc<MlpPolicy>,
    mlp2: Arc<MlpV2Policy>,
    theta: &mut [f32],
    rng: &mut Rng,
    cfg: &NesRoundConfig<'_>,
) -> Result<(Vec<f32>, f64), String> {
    let mut adam = Adam::new(theta.len(), cfg.lr, 1e-4);
    let mut best_theta = theta.to_vec();
    let mut best_mean_fit = f64::NEG_INFINITY;
    let stage_start = Instant::now();

    println!(
        "\n=== {} ({} gens x {} pairs, sigma={:.3}, lr={:.3}, w_v1={:.2}, w_v2={:.2}) ===",
        cfg.label, cfg.generations, cfg.pairs, cfg.sigma, cfg.lr, cfg.w_v1, cfg.w_v2
    );

    for generation in 0..cfg.generations {
        let gen_start = Instant::now();
        let gen_seed = cfg.seed_base.wrapping_add(generation as u64);
        let flip_sides = generation % 2 == 1;

        let mut noises: Vec<Vec<f32>> = Vec::with_capacity(cfg.pairs);
        let mut candidates: Vec<(usize, Vec<f32>)> = Vec::with_capacity(cfg.pairs * 2);
        for p in 0..cfg.pairs {
            let eps: Vec<f32> = (0..theta.len()).map(|_| rng.next_normal()).collect();
            let plus: Vec<f32> = theta
                .iter()
                .zip(&eps)
                .map(|(&w, &e)| w + cfg.sigma * e)
                .collect();
            let minus: Vec<f32> = theta
                .iter()
                .zip(&eps)
                .map(|(&w, &e)| w - cfg.sigma * e)
                .collect();
            candidates.push((2 * p, plus));
            candidates.push((2 * p + 1, minus));
            noises.push(eps);
        }

        let work = Mutex::new(candidates);
        let results: Mutex<Vec<(usize, EvalOutcome)>> =
            Mutex::new(Vec::with_capacity(cfg.pairs * 2));
        let first_err: Mutex<Option<String>> = Mutex::new(None);

        thread::scope(|s| {
            for _ in 0..cfg.threads.min(cfg.pairs * 2) {
                s.spawn(|| {
                    loop {
                        let item = match work.lock() {
                            Ok(mut q) => q.pop(),
                            Err(_) => break,
                        };
                        let Some((idx, weights)) = item else {
                            break;
                        };
                        let outcome = MlpV3Policy::from_flat(&weights).and_then(|pol| {
                            let bundle = PolicyBundle {
                                rl_weights: TOURNAMENT_RL_WEIGHTS,
                                mlp1: mlp1.clone(),
                                mlp2: mlp2.clone(),
                                mlp3: Arc::new(pol),
                            };
                            eval_candidate_dual(
                                model,
                                scenario,
                                &bundle,
                                gen_seed,
                                flip_sides,
                                cfg.w_v1,
                                cfg.w_v2,
                            )
                        });
                        match outcome {
                            Ok(o) => {
                                if let Ok(mut out) = results.lock() {
                                    out.push((idx, o));
                                }
                            }
                            Err(e) => {
                                if let Ok(mut fe) = first_err.lock() {
                                    *fe = Some(e);
                                }
                                break;
                            }
                        }
                    }
                });
            }
        });

        if let Some(err) = first_err.into_inner().map_err(|_| "err lock poisoned")? {
            return Err(err);
        }
        let mut outcomes = vec![
            EvalOutcome {
                fitness: 0.0,
                wins: 0,
                losses: 0,
                draws: 0,
                surv_diff: 0.0,
            };
            cfg.pairs * 2
        ];
        for (idx, o) in results.into_inner().map_err(|_| "results lock poisoned")? {
            outcomes[idx] = o;
        }

        let raw_scores: Vec<f64> = outcomes.iter().map(|o| o.fitness).collect();
        let shaped = centered_ranks(&raw_scores);
        let mut grad = vec![0.0f64; theta.len()];
        let scale = 1.0 / (2.0 * cfg.pairs as f64 * f64::from(cfg.sigma));
        for p in 0..cfg.pairs {
            let diff = shaped[2 * p] - shaped[2 * p + 1];
            let eps = &noises[p];
            for i in 0..theta.len() {
                grad[i] += diff * f64::from(eps[i]);
            }
        }
        for g in &mut grad {
            *g *= scale;
        }
        adam.step(theta, &grad);

        let mean_fit = raw_scores.iter().sum::<f64>() / raw_scores.len() as f64;
        let max_fit = raw_scores
            .iter()
            .copied()
            .fold(f64::NEG_INFINITY, f64::max);
        let total_wins: u64 = outcomes.iter().map(|o| o.wins).sum();
        let total_losses: u64 = outcomes.iter().map(|o| o.losses).sum();
        let total_draws: u64 = outcomes.iter().map(|o| o.draws).sum();
        let total_games = (total_wins + total_losses + total_draws).max(1) as f64;
        let mean_surv_diff =
            outcomes.iter().map(|o| o.surv_diff).sum::<f64>() / outcomes.len() as f64;

        if mean_fit > best_mean_fit {
            best_mean_fit = mean_fit;
            best_theta = theta.to_vec();
        }

        println!(
            "  gen {:>2}/{:<2} | win {:>5.1}% ({:>2}W/{:>2}L/{:>2}D) | fit mean {:>+6.1} max {:>+6.1} | surv {:>+5.2} | {:.1}s",
            generation + 1,
            cfg.generations,
            100.0 * total_wins as f64 / total_games,
            total_wins,
            total_losses,
            total_draws,
            mean_fit,
            max_fit,
            mean_surv_diff,
            gen_start.elapsed().as_secs_f64()
        );
    }

    println!(
        "  -> {} finished in {:.1}s (best gen mean fitness {:+.1})",
        cfg.label,
        stage_start.elapsed().as_secs_f64(),
        best_mean_fit
    );
    Ok((best_theta, best_mean_fit))
}

#[derive(Clone, Copy, Debug)]
struct MatchupStats {
    wins: u64,
    losses: u64,
    draws: u64,
    my_surv: f64,
    opp_surv: f64,
    avg_ticks: f64,
    my_score: f64,
    opp_score: f64,
    my_zone: f64,
    opp_zone: f64,
}
impl MatchupStats {
    fn win_pct(&self) -> f64 {
        let g = (self.wins + self.losses + self.draws).max(1) as f64;
        100.0 * self.wins as f64 / g
    }
    fn composite_score(&self) -> f64 {
        (self.wins as f64) * 100.0 - (self.losses as f64) * 100.0 - (self.draws as f64) * 45.0
            + (self.my_surv - self.opp_surv) * 5.0
    }
}

fn eval_matchup(
    model: &Metamodel,
    scenario: &Scenario,
    bundle: &PolicyBundle,
    opponent: Doctrine,
    seeds_per_side: u64,
    seed_start: u64,
    threads: usize,
) -> Result<MatchupStats, String> {
    let mut jobs = Vec::with_capacity((seeds_per_side * 2) as usize);
    for offset in 0..seeds_per_side {
        let seed = seed_start + offset;
        jobs.push((true, seed));
        jobs.push((false, seed));
    }
    let work = Mutex::new(jobs);
    #[derive(Default)]
    struct Agg {
        wins: u64,
        losses: u64,
        draws: u64,
        my_surv: u64,
        opp_surv: u64,
        ticks: u64,
        my_shots: u64,
        opp_shots: u64,
        my_score: i64,
        opp_score: i64,
        my_zone: i64,
        opp_zone: i64,
    }
    let agg = Mutex::new(Agg::default());
    let first_err: Mutex<Option<String>> = Mutex::new(None);

    thread::scope(|s| {
        for _ in 0..threads.min((seeds_per_side * 2) as usize) {
            s.spawn(|| {
                loop {
                    let job = match work.lock() {
                        Ok(mut q) => q.pop(),
                        Err(_) => break,
                    };
                    let Some((v3_is_red, seed)) = job else {
                        break;
                    };
                    let mut sc = scenario.clone();
                    sc.seed = seed;
                    let (red, blue) = if v3_is_red {
                        (Doctrine::Mlp3, opponent)
                    } else {
                        (opponent, Doctrine::Mlp3)
                    };
                    match run_comparison_with_bundle(model, &sc, red, blue, 1, bundle) {
                        Ok(res) => {
                            if let Ok(mut a) = agg.lock() {
                                if v3_is_red {
                                    a.wins += res.red_wins;
                                    a.losses += res.blue_wins;
                                    a.draws += res.draws;
                                    a.my_surv += res.red_survivors;
                                    a.opp_surv += res.blue_survivors;
                                    a.ticks += res.total_ticks;
                                    a.my_shots += res.red_shots;
                                    a.opp_shots += res.blue_shots;
                                    a.my_score += res.red_score;
                                    a.opp_score += res.blue_score;
                                    a.my_zone += res.red_zone_score;
                                    a.opp_zone += res.blue_zone_score;
                                } else {
                                    a.wins += res.blue_wins;
                                    a.losses += res.red_wins;
                                    a.draws += res.draws;
                                    a.my_surv += res.blue_survivors;
                                    a.opp_surv += res.red_survivors;
                                    a.ticks += res.total_ticks;
                                    a.my_shots += res.blue_shots;
                                    a.opp_shots += res.red_shots;
                                    a.my_score += res.blue_score;
                                    a.opp_score += res.red_score;
                                    a.my_zone += res.blue_zone_score;
                                    a.opp_zone += res.red_zone_score;
                                }
                            }
                        }
                        Err(e) => {
                            if let Ok(mut fe) = first_err.lock() {
                                *fe = Some(e);
                            }
                            break;
                        }
                    }
                }
            });
        }
    });

    if let Some(err) = first_err.into_inner().map_err(|_| "err lock poisoned")? {
        return Err(err);
    }
    let a = agg.into_inner().map_err(|_| "agg lock poisoned")?;
    let games = (seeds_per_side * 2) as f64;
    Ok(MatchupStats {
        wins: a.wins,
        losses: a.losses,
        draws: a.draws,
        my_surv: a.my_surv as f64 / games,
        opp_surv: a.opp_surv as f64 / games,
        avg_ticks: a.ticks as f64 / games,
        my_score: a.my_score as f64 / games,
        opp_score: a.opp_score as f64 / games,
        my_zone: a.my_zone as f64 / games,
        opp_zone: a.opp_zone as f64 / games,
    })
}

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let args: Vec<String> = env::args().skip(1).collect();
    let option = |name: &str| -> Result<Option<String>, String> {
        match args.iter().position(|a| a == name) {
            Some(i) => args
                .get(i + 1)
                .cloned()
                .filter(|x| !x.starts_with("--"))
                .map(Some)
                .ok_or_else(|| format!("{name} needs a value")),
            None => Ok(None),
        }
    };

    let phase1_gens: usize = option("--phase1-gens")?
        .map(|v| v.parse())
        .transpose()?
        .unwrap_or(20);
    let max_rounds: usize = option("--max-rounds")?
        .map(|v| v.parse())
        .transpose()?
        .unwrap_or(4);
    let gens_per_round: usize = option("--gens-per-round")?
        .map(|v| v.parse())
        .transpose()?
        .unwrap_or(5);
    let match_seeds: u64 = option("--match-seeds")?
        .map(|v| v.parse())
        .transpose()?
        .unwrap_or(50);
    let eval_seeds: u64 = option("--eval-seeds")?
        .map(|v| v.parse())
        .transpose()?
        .unwrap_or(34);
    let mlp1_path = PathBuf::from(option("--mlp1-weights")?.unwrap_or_else(|| {
        format!("{}/data/mlp-policy.json", env!("CARGO_MANIFEST_DIR"))
    }));
    let mlp2_path = PathBuf::from(option("--mlp2-weights")?.unwrap_or_else(|| {
        format!("{}/data/mlp2-policy.json", env!("CARGO_MANIFEST_DIR"))
    }));
    let out_path = PathBuf::from(option("--out")?.unwrap_or_else(|| {
        format!("{}/data/mlp3-policy.json", env!("CARGO_MANIFEST_DIR"))
    }));

    let mlp1 = Arc::new(serde_json::from_str::<MlpPolicy>(&fs::read_to_string(
        &mlp1_path,
    )?)?);
    let mlp2 = Arc::new(serde_json::from_str::<MlpV2Policy>(&fs::read_to_string(
        &mlp2_path,
    )?)?);

    let threads = thread::available_parallelism()
        .map(|n| n.get())
        .unwrap_or(4);
    let pairs = (threads / 2).clamp(4, 11);

    let (model_10, scen_10) = build_symmetric_scenario("mlp3-10v10", 16, 2, 5, 2, 100)?;
    let (model_25, scen_25) = build_symmetric_scenario("groundsim-25v25", 24, 5, 5, 2, 100)?;

    let total_start = Instant::now();
    println!(
        "GroundSim Local AI #3 Trainer: Dual-Head Encirclement & Breach MLP-v3 ({} params, {} threads, {} pairs)",
        V3_PARAM_COUNT, threads, pairs
    );
    println!("  Loaded MLP-v1 from {}", mlp1_path.display());
    println!("  Loaded MLP-v2 from {}", mlp2_path.display());

    let mut theta = MlpV3Policy::seeded(9001).to_flat();
    let mut rng = Rng::new(20261213);

    // Phase 1: 10v10 warm-start against BOTH MLP-v1 and MLP-v2.
    let (best_p1, _) = run_nes_round(
        &model_10,
        &scen_10,
        mlp1.clone(),
        mlp2.clone(),
        &mut theta,
        &mut rng,
        &NesRoundConfig {
            label: "Phase 1: 10v10 Warm-Start vs MLP-v1 & MLP-v2",
            generations: phase1_gens,
            pairs,
            sigma: 0.14,
            lr: 0.05,
            seed_base: 100_000,
            w_v1: 1.15,
            w_v2: 1.0,
            threads,
        },
    )?;

    let validate = |label: &str, vec_w: &[f32]| -> Result<(MatchupStats, MatchupStats, f64), String> {
        let pol = Arc::new(MlpV3Policy::from_flat(vec_w)?);
        let bundle = PolicyBundle {
            rl_weights: TOURNAMENT_RL_WEIGHTS,
            mlp1: mlp1.clone(),
            mlp2: mlp2.clone(),
            mlp3: pol,
        };
        let st_v1 = eval_matchup(&model_25, &scen_25, &bundle, Doctrine::Mlp, 5, 150_000, threads)?;
        let st_v2 = eval_matchup(&model_25, &scen_25, &bundle, Doctrine::Mlp2, 5, 150_000, threads)?;
        // Min-boosted composite rewards beating BOTH opponents rather than crushing only one.
        let s1 = st_v1.composite_score();
        let s2 = st_v2.composite_score();
        let combined = s1 + s2 + 0.5 * s1.min(s2);
        println!(
            "  [Val {label:<14}] vs v1: {:>2}W/{:>2}L/{:>2}D ({:>5.1}%, surv {:.1}v{:.1}) | vs v2: {:>2}W/{:>2}L/{:>2}D ({:>5.1}%, surv {:.1}v{:.1}) | gate {:+.0}",
            st_v1.wins,
            st_v1.losses,
            st_v1.draws,
            st_v1.win_pct(),
            st_v1.my_surv,
            st_v1.opp_surv,
            st_v2.wins,
            st_v2.losses,
            st_v2.draws,
            st_v2.win_pct(),
            st_v2.my_surv,
            st_v2.opp_surv,
            combined
        );
        Ok((st_v1, st_v2, combined))
    };

    println!("\n=== Phase 1 Validation Gate (20 mirrored 25v25 games: 10 vs v1 + 10 vs v2) ===");
    let (v1_init, v2_init, sc_init) = validate("phase1-mean", &theta)?;
    let mut best_validated_score = sc_init;
    let mut best_validated_theta = theta.clone();
    let mut best_validated_label = String::from("phase1-mean");
    let (v1_b, v2_b, sc_b) = validate("phase1-best", &best_p1)?;
    if sc_b > best_validated_score {
        best_validated_score = sc_b;
        best_validated_theta = best_p1;
        best_validated_label = "phase1-best".into();
    }

    let mut last_v1 = if sc_b > sc_init { v1_b } else { v1_init };
    let mut last_v2 = if sc_b > sc_init { v2_b } else { v2_init };

    // Phase 2: Adaptive 25v25 rounds against BOTH v1 & v2 until v3 beats both (>55% outright).
    let sigmas = [0.075f32, 0.055, 0.04, 0.03];
    let lrs = [0.025f64, 0.018, 0.013, 0.009];
    for round in 0..max_rounds {
        let target_met = last_v1.win_pct() > 55.0
            && last_v1.wins > last_v1.losses
            && last_v2.win_pct() > 55.0
            && last_v2.wins > last_v2.losses;
        if target_met {
            println!(
                "\n*** Victory gate satisfied (>55% outright vs BOTH v1 and v2)! Stopping early after round {round}. ***"
            );
            break;
        }

        // Adapt opponent weights toward whichever opponent v3 currently struggles more against.
        let (w_v1, w_v2) = if last_v1.win_pct() + 10.0 < last_v2.win_pct() {
            (1.6, 0.8)
        } else if last_v2.win_pct() + 10.0 < last_v1.win_pct() {
            (0.8, 1.6)
        } else {
            (1.1, 1.0)
        };

        let sigma = sigmas[round.min(sigmas.len() - 1)];
        let lr = lrs[round.min(lrs.len() - 1)];
        let label = format!("Phase 2 Round {}/{max_rounds} (25v25 vs v1 & v2)", round + 1);
        let (round_best, _) = run_nes_round(
            &model_25,
            &scen_25,
            mlp1.clone(),
            mlp2.clone(),
            &mut theta,
            &mut rng,
            &NesRoundConfig {
                label: &label,
                generations: gens_per_round,
                pairs,
                sigma,
                lr,
                seed_base: 110_000 + (round as u64) * 100,
                w_v1,
                w_v2,
                threads,
            },
        )?;

        println!(
            "\n=== Validation Gate after Round {} (20 mirrored 25v25 games) ===",
            round + 1
        );
        let m_label = format!("r{}-mean", round + 1);
        let b_label = format!("r{}-best", round + 1);
        let (m_v1, m_v2, m_sc) = validate(&m_label, &theta)?;
        let (b_v1, b_v2, b_sc) = validate(&b_label, &round_best)?;
        if m_sc > best_validated_score {
            best_validated_score = m_sc;
            best_validated_theta = theta.clone();
            best_validated_label = m_label;
        }
        if b_sc > best_validated_score {
            best_validated_score = b_sc;
            best_validated_theta = round_best;
            best_validated_label = b_label;
        }
        // Keep training from the best validated weights if mean drifted backward.
        if m_sc < best_validated_score - 150.0 {
            theta = best_validated_theta.clone();
        }
        if b_sc > m_sc {
            last_v1 = b_v1;
            last_v2 = b_v2;
        } else {
            last_v1 = m_v1;
            last_v2 = m_v2;
        }
    }

    let chosen_policy = MlpV3Policy::from_flat(&best_validated_theta)?;
    if let Some(parent) = out_path.parent() {
        fs::create_dir_all(parent)?;
    }
    let json_bytes = serde_json::to_string_pretty(&chosen_policy)?;
    fs::write(&out_path, &json_bytes)?;
    println!(
        "\nSaved winning MLP-v3 checkpoint '{best_validated_label}' to {} ({} bytes)",
        out_path.display(),
        json_bytes.len()
    );

    let final_bundle = PolicyBundle {
        rl_weights: TOURNAMENT_RL_WEIGHTS,
        mlp1: mlp1.clone(),
        mlp2: mlp2.clone(),
        mlp3: Arc::new(chosen_policy),
    };

    // Phase 3: Final Held-Out Championship Matches (100 mirrored 25v25 games vs v1 and vs v2).
    println!(
        "\n=== CHAMPIONSHIP MATCHES: MLP-v3 vs MLP-v1 & MLP-v2 ({} mirrored 25v25 games each, seeds 1..={}) ===",
        match_seeds * 2,
        match_seeds
    );
    for (name, opp) in [("MLP-v1", Doctrine::Mlp), ("MLP-v2", Doctrine::Mlp2)] {
        let t0 = Instant::now();
        let st = eval_matchup(&model_25, &scen_25, &final_bundle, opp, match_seeds, 1, threads)?;
        println!(
            "  MLP-v3 vs {name}: {:>2}W / {:>2}L / {:>2}D | {:>5.1}% win | score {:.1} ({:.1}c+{:.1}z) vs {:.1} ({:.1}c+{:.1}z) | surv {:.2} vs {:.2} | ticks {:.1} ({:.1}s)",
            st.wins,
            st.losses,
            st.draws,
            st.win_pct(),
            st.my_score,
            st.my_score - st.my_zone,
            st.my_zone,
            st.opp_score,
            st.opp_score - st.opp_zone,
            st.opp_zone,
            st.my_surv,
            st.opp_surv,
            st.avg_ticks,
            t0.elapsed().as_secs_f64()
        );
    }

    // Reference Benchmarks: MLP-v3 vs Utility AI, RL, BT (68 mirrored 25v25 games each, seeds 1..=34).
    println!(
        "\n=== Reference 25v25 Benchmark: MLP-v3 vs Baselines ({} mirrored games each, seeds 1..={}) ===",
        eval_seeds * 2,
        eval_seeds
    );
    println!(
        "{:<10} | {:>9} | {:>7} | {:>11} | {:>11} | {:>8} | {:>9}",
        "Opponent", "W/L/D", "MLP3 %", "MLP3 Surv", "Opp Surv", "AvgTicks", "MLP3Shots"
    );
    println!("{}", "-".repeat(80));
    for opp in [Doctrine::Utility, Doctrine::Rl, Doctrine::BehaviourTree] {
        let t0 = Instant::now();
        let st = eval_matchup(&model_25, &scen_25, &final_bundle, opp, eval_seeds, 1, threads)?;
        println!(
            "{:<10} | {:>2}/{:>2}/{:>2}  | {:>6.1}% | {:>5.1} ({:>4.1}c+{:>4.1}z) vs {:>5.1} | surv {:>5.2} vs {:>5.2} | ticks {:>5.1} ({:.1}s)",
            opp.as_str(),
            st.wins,
            st.losses,
            st.draws,
            st.win_pct(),
            st.my_score,
            st.my_score - st.my_zone,
            st.my_zone,
            st.opp_score,
            st.my_surv,
            st.opp_surv,
            st.avg_ticks,
            t0.elapsed().as_secs_f64()
        );
    }

    println!(
        "\nTotal training + championship + benchmark elapsed: {:.1}s",
        total_start.elapsed().as_secs_f64()
    );
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use groundsim::mlp::{V3_MOVE_IN, V3_SHOOT_IN};

    #[test]
    fn mlp3_dual_head_and_scenarios_validate() {
        let (m10, s10) = build_symmetric_scenario("test-v3-10v10", 16, 2, 5, 2, 100).unwrap();
        m10.validate(&s10).unwrap();
        let (m25, s25) = build_symmetric_scenario("test-v3-25v25", 24, 5, 5, 2, 100).unwrap();
        m25.validate(&s25).unwrap();

        let pol = MlpV3Policy::seeded(77);
        let flat = pol.to_flat();
        assert_eq!(flat.len(), V3_PARAM_COUNT);
        let restored = MlpV3Policy::from_flat(&flat).unwrap();
        assert_eq!(
            pol.score_shoot(&[0.25; V3_SHOOT_IN]),
            restored.score_shoot(&[0.25; V3_SHOOT_IN])
        );
        assert_eq!(
            pol.score_move(&[0.25; V3_MOVE_IN]),
            restored.score_move(&[0.25; V3_MOVE_IN])
        );
        let json = serde_json::to_string(&pol).unwrap();
        let from_json: MlpV3Policy = serde_json::from_str(&json).unwrap();
        assert_eq!(
            pol.score_move(&[0.25; V3_MOVE_IN]),
            from_json.score_move(&[0.25; V3_MOVE_IN])
        );
    }
}
