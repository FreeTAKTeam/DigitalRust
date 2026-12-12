//! Offline trainer for GroundSim's second local neural AI:
//! `MlpV2Policy` (16 -> 20 -> 12 -> 1 + linear residual skip, 609 f32 params, pure Rust).
//!
//! Trained with an aggressive anti-draw fitness function directly against BT, Utility AI,
//! and the frozen first local AI (`mlp-policy.json`), followed by a 100-game mirrored 25v25
//! championship match (`MLP-v2` vs. `MLP-v1`) and 68-game reference benchmarks vs. Utility, RL, BT.
use digitalrust_simulation::{Bounds, Entity, Goal, GoalStatus, Metamodel, Scenario};
use groundsim::{
    doctrine::{Doctrine, PolicyWeights, run_comparison_with_all_policies},
    load_ground_metamodel,
    mlp::{MlpPolicy, MlpV2Policy, V2_PARAM_COUNT},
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
        Self(seed ^ 0xd1b54a32d192ed03)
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

/// Aggressive anti-draw fitness: rewards fast decisive wins, penalizes draws and passive play.
fn eval_candidate(
    model: &Metamodel,
    base: &Scenario,
    mlp1: Arc<MlpPolicy>,
    mlp2: Arc<MlpV2Policy>,
    opp_when_red: Doctrine,
    opp_when_blue: Doctrine,
    seed: u64,
) -> Result<EvalOutcome, String> {
    let mut sc = base.clone();
    sc.seed = seed;
    let s_red = run_comparison_with_all_policies(
        model,
        &sc,
        Doctrine::Mlp2,
        opp_when_red,
        1,
        TOURNAMENT_RL_WEIGHTS,
        mlp1.clone(),
        mlp2.clone(),
    )?;
    let s_blue = run_comparison_with_all_policies(
        model,
        &sc,
        opp_when_blue,
        Doctrine::Mlp2,
        1,
        TOURNAMENT_RL_WEIGHTS,
        mlp1,
        mlp2,
    )?;

    let wins = s_red.red_wins + s_blue.blue_wins;
    let losses = s_red.blue_wins + s_blue.red_wins;
    let draws = s_red.draws + s_blue.draws;
    let my_surv = (s_red.red_survivors + s_blue.blue_survivors) as f64;
    let opp_surv = (s_red.blue_survivors + s_blue.red_survivors) as f64;
    let my_hits = (s_red.red_hits + s_blue.blue_hits) as f64;
    let opp_hits = (s_red.blue_hits + s_blue.red_hits) as f64;
    let surv_diff = (my_surv - opp_surv) / 2.0;

    // Speed bonus on wins to encourage decisive finishes instead of kiting to tick 100.
    let speed_bonus = if s_red.red_wins > 0 {
        0.4 * base.duration_ticks.saturating_sub(s_red.total_ticks) as f64
    } else {
        0.0
    } + if s_blue.blue_wins > 0 {
        0.4 * base.duration_ticks.saturating_sub(s_blue.total_ticks) as f64
    } else {
        0.0
    };

    let fitness = (wins as f64) * 80.0
        - (losses as f64) * 80.0
        - (draws as f64) * 25.0
        + speed_bonus
        + (my_surv - opp_surv) * 4.5
        + (my_hits - opp_hits) * 0.6;

    Ok(EvalOutcome {
        fitness,
        wins,
        losses,
        draws,
        surv_diff,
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

struct NesStageConfig<'a> {
    label: &'a str,
    generations: usize,
    pairs: usize,
    sigma: f32,
    lr: f64,
    seed_base: u64,
    opp_when_red: Doctrine,
    opp_when_blue: Doctrine,
    threads: usize,
}

fn run_nes_stage(
    model: &Metamodel,
    scenario: &Scenario,
    mlp1: Arc<MlpPolicy>,
    theta: &mut [f32],
    rng: &mut Rng,
    cfg: &NesStageConfig<'_>,
) -> Result<(Vec<f32>, f64), String> {
    let mut adam = Adam::new(theta.len(), cfg.lr, 1e-4);
    let mut best_theta = theta.to_vec();
    let mut best_mean_fit = f64::NEG_INFINITY;
    let stage_start = Instant::now();

    println!(
        "\n=== {} ({} gens x {} antithetic pairs = {} candidates/gen, sigma={:.3}, lr={:.3}) ===",
        cfg.label,
        cfg.generations,
        cfg.pairs,
        cfg.pairs * 2,
        cfg.sigma,
        cfg.lr
    );

    for generation in 0..cfg.generations {
        let gen_start = Instant::now();
        let gen_seed = cfg.seed_base.wrapping_add(generation as u64);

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
                        let outcome = MlpV2Policy::from_flat(&weights).and_then(|pol| {
                            eval_candidate(
                                model,
                                scenario,
                                mlp1.clone(),
                                Arc::new(pol),
                                cfg.opp_when_red,
                                cfg.opp_when_blue,
                                gen_seed,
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

struct MatchupStats {
    wins: u64,
    losses: u64,
    draws: u64,
    my_surv: f64,
    opp_surv: f64,
    avg_ticks: f64,
    my_shots: f64,
    opp_shots: f64,
}

#[allow(clippy::too_many_arguments)]
fn eval_matchup(
    model: &Metamodel,
    scenario: &Scenario,
    mlp1: Arc<MlpPolicy>,
    mlp2: Arc<MlpV2Policy>,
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
    let agg = Mutex::new((0u64, 0u64, 0u64, 0u64, 0u64, 0u64, 0u64, 0u64));
    let first_err: Mutex<Option<String>> = Mutex::new(None);

    thread::scope(|s| {
        for _ in 0..threads.min((seeds_per_side * 2) as usize) {
            s.spawn(|| {
                loop {
                    let job = match work.lock() {
                        Ok(mut q) => q.pop(),
                        Err(_) => break,
                    };
                    let Some((mlp2_is_red, seed)) = job else {
                        break;
                    };
                    let mut sc = scenario.clone();
                    sc.seed = seed;
                    let (red, blue) = if mlp2_is_red {
                        (Doctrine::Mlp2, opponent)
                    } else {
                        (opponent, Doctrine::Mlp2)
                    };
                    match run_comparison_with_all_policies(
                        model,
                        &sc,
                        red,
                        blue,
                        1,
                        TOURNAMENT_RL_WEIGHTS,
                        mlp1.clone(),
                        mlp2.clone(),
                    ) {
                        Ok(res) => {
                            if let Ok(mut a) = agg.lock() {
                                if mlp2_is_red {
                                    a.0 += res.red_wins;
                                    a.1 += res.blue_wins;
                                    a.2 += res.draws;
                                    a.3 += res.red_survivors;
                                    a.4 += res.blue_survivors;
                                    a.5 += res.total_ticks;
                                    a.6 += res.red_shots;
                                    a.7 += res.blue_shots;
                                } else {
                                    a.0 += res.blue_wins;
                                    a.1 += res.red_wins;
                                    a.2 += res.draws;
                                    a.3 += res.blue_survivors;
                                    a.4 += res.red_survivors;
                                    a.5 += res.total_ticks;
                                    a.6 += res.blue_shots;
                                    a.7 += res.red_shots;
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
    let (wins, losses, draws, my_surv, opp_surv, ticks, my_shots, opp_shots) =
        agg.into_inner().map_err(|_| "agg lock poisoned")?;
    let games = (seeds_per_side * 2) as f64;
    Ok(MatchupStats {
        wins,
        losses,
        draws,
        my_surv: my_surv as f64 / games,
        opp_surv: opp_surv as f64 / games,
        avg_ticks: ticks as f64 / games,
        my_shots: my_shots as f64 / games,
        opp_shots: opp_shots as f64 / games,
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

    let stage1_gens: usize = option("--stage1-gens")?
        .map(|v| v.parse())
        .transpose()?
        .unwrap_or(16);
    let stage2a_gens: usize = option("--stage2a-gens")?
        .map(|v| v.parse())
        .transpose()?
        .unwrap_or(18);
    let stage2b_gens: usize = option("--stage2b-gens")?
        .map(|v| v.parse())
        .transpose()?
        .unwrap_or(6);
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
    let out_path = PathBuf::from(option("--out")?.unwrap_or_else(|| {
        format!("{}/data/mlp2-policy.json", env!("CARGO_MANIFEST_DIR"))
    }));

    let mlp1 = Arc::new(serde_json::from_str::<MlpPolicy>(&fs::read_to_string(
        &mlp1_path,
    )?)?);

    let threads = thread::available_parallelism()
        .map(|n| n.get())
        .unwrap_or(4);
    let pairs = (threads / 2).clamp(4, 11);

    let (model_10, scen_10) = build_symmetric_scenario("mlp2-10v10", 16, 2, 5, 2, 100)?;
    let (model_25, scen_25) = build_symmetric_scenario("groundsim-25v25", 24, 5, 5, 2, 100)?;

    let total_start = Instant::now();
    println!(
        "GroundSim Local AI #2 Trainer: Residual MLP-v2 (16 -> 20 -> 12 -> 1 + skip, {} params, {} threads, {} pairs)",
        V2_PARAM_COUNT, threads, pairs
    );
    println!("Loaded Local AI #1 (MLP-v1) from {}", mlp1_path.display());

    let mut theta = MlpV2Policy::seeded(7331).to_flat();
    let mut rng = Rng::new(20261212);

    // Stage 1: Bootstrap vs BT & Utility AI (10v10) with aggressive anti-draw fitness.
    let (best_s1, _) = run_nes_stage(
        &model_10,
        &scen_10,
        mlp1.clone(),
        &mut theta,
        &mut rng,
        &NesStageConfig {
            label: "Stage 1: Bootstrap vs BT & Utility AI (10v10)",
            generations: stage1_gens,
            pairs,
            sigma: 0.14,
            lr: 0.05,
            seed_base: 60_000,
            opp_when_red: Doctrine::BehaviourTree,
            opp_when_blue: Doctrine::Utility,
            threads,
        },
    )?;

    // Stage 2a: Co-Training directly vs Local AI #1 (MLP-v1) on 10v10.
    let (best_s2a, _) = run_nes_stage(
        &model_10,
        &scen_10,
        mlp1.clone(),
        &mut theta,
        &mut rng,
        &NesStageConfig {
            label: "Stage 2a: Training vs Local AI #1 (MLP-v1, 10v10)",
            generations: stage2a_gens,
            pairs,
            sigma: 0.09,
            lr: 0.035,
            seed_base: 70_000,
            opp_when_red: Doctrine::Mlp,
            opp_when_blue: Doctrine::Mlp,
            threads,
        },
    )?;

    // Stage 2b: Full-scale 25v25 Fine-Tuning directly vs Local AI #1 (MLP-v1).
    let (best_s2b, _) = run_nes_stage(
        &model_25,
        &scen_25,
        mlp1.clone(),
        &mut theta,
        &mut rng,
        &NesStageConfig {
            label: "Stage 2b: Fine-Tuning vs Local AI #1 (MLP-v1, 25v25)",
            generations: stage2b_gens,
            pairs,
            sigma: 0.05,
            lr: 0.02,
            seed_base: 80_000,
            opp_when_red: Doctrine::Mlp,
            opp_when_blue: Doctrine::Mlp,
            threads,
        },
    )?;

    // Checkpoint selection on 6 mirrored 25v25 games vs MLP-v1 (disjoint seeds 90_000..90_002).
    println!("\n=== Checkpoint Selection vs Local AI #1 (25v25 validation, 6 mirrored games) ===");
    let checkpoints = [
        ("final-mean", theta),
        ("stage2b-best", best_s2b),
        ("stage2a-best", best_s2a),
        ("stage1-best", best_s1),
    ];
    let mut chosen_name = "final-mean";
    let mut chosen_policy = MlpV2Policy::from_flat(&checkpoints[0].1)?;
    let mut chosen_score = f64::NEG_INFINITY;
    for (name, vec_w) in &checkpoints {
        let pol = Arc::new(MlpV2Policy::from_flat(vec_w)?);
        let st = eval_matchup(
            &model_25,
            &scen_25,
            mlp1.clone(),
            pol.clone(),
            Doctrine::Mlp,
            3,
            90_000,
            threads,
        )?;
        let score = (st.wins as f64) * 80.0 - (st.losses as f64) * 80.0 - (st.draws as f64) * 25.0
            + (st.my_surv - st.opp_surv) * 4.5;
        println!(
            "  {name:<14} | {}W/{}L/{}D ({:>5.1}%) | surv {:.2} vs {:.2} | score {score:+.1}",
            st.wins,
            st.losses,
            st.draws,
            100.0 * st.wins as f64 / 6.0,
            st.my_surv,
            st.opp_surv
        );
        if score > chosen_score {
            chosen_score = score;
            chosen_name = name;
            chosen_policy = (*pol).clone();
        }
    }

    if let Some(parent) = out_path.parent() {
        fs::create_dir_all(parent)?;
    }
    let json_bytes = serde_json::to_string_pretty(&chosen_policy)?;
    fs::write(&out_path, &json_bytes)?;
    println!(
        "\nSaved winning MLP-v2 checkpoint '{chosen_name}' to {} ({} bytes)",
        out_path.display(),
        json_bytes.len()
    );

    let frozen2 = Arc::new(chosen_policy);

    // Championship Match: Local AI #2 (MLP-v2) vs Local AI #1 (MLP-v1) — 100 mirrored 25v25 games.
    println!(
        "\n=== CHAMPIONSHIP MATCH: Local AI #2 (MLP-v2) vs Local AI #1 (MLP-v1) ({} mirrored 25v25 games, seeds 1..={}) ===",
        match_seeds * 2,
        match_seeds
    );
    let t_match = Instant::now();
    let champ = eval_matchup(
        &model_25,
        &scen_25,
        mlp1.clone(),
        frozen2.clone(),
        Doctrine::Mlp,
        match_seeds,
        1,
        threads,
    )?;
    let champ_games = (match_seeds * 2) as f64;
    let decisive = (champ.wins + champ.losses).max(1) as f64;
    println!(
        "  MLP-v2 Wins: {:>3} ({:>5.1}% overall | {:>5.1}% decisive)",
        champ.wins,
        100.0 * champ.wins as f64 / champ_games,
        100.0 * champ.wins as f64 / decisive
    );
    println!(
        "  MLP-v1 Wins: {:>3} ({:>5.1}% overall | {:>5.1}% decisive)",
        champ.losses,
        100.0 * champ.losses as f64 / champ_games,
        100.0 * champ.losses as f64 / decisive
    );
    println!(
        "  Draws:       {:>3} ({:>5.1}%)",
        champ.draws,
        100.0 * champ.draws as f64 / champ_games
    );
    println!(
        "  Avg Surv:    MLP-v2 {:.2} vs MLP-v1 {:.2} | Avg Ticks: {:.1} | Avg Shots: {:.1} vs {:.1} ({:.1}s)",
        champ.my_surv,
        champ.opp_surv,
        champ.avg_ticks,
        champ.my_shots,
        champ.opp_shots,
        t_match.elapsed().as_secs_f64()
    );

    // Reference Benchmarks: MLP-v2 vs Utility AI, RL, BT (68 mirrored 25v25 games each, seeds 1..=34).
    println!(
        "\n=== Reference 25v25 Benchmark: MLP-v2 vs Baselines ({} mirrored games each, seeds 1..={}) ===",
        eval_seeds * 2,
        eval_seeds
    );
    println!(
        "{:<10} | {:>9} | {:>7} | {:>11} | {:>11} | {:>8} | {:>9}",
        "Opponent", "W/L/D", "MLP2 %", "MLP2 Surv", "Opp Surv", "AvgTicks", "MLP2Shots"
    );
    println!("{}", "-".repeat(80));
    for opp in [Doctrine::Utility, Doctrine::Rl, Doctrine::BehaviourTree] {
        let t0 = Instant::now();
        let st = eval_matchup(
            &model_25,
            &scen_25,
            mlp1.clone(),
            frozen2.clone(),
            opp,
            eval_seeds,
            1,
            threads,
        )?;
        let games = (eval_seeds * 2) as f64;
        println!(
            "{:<10} | {:>2}/{:>2}/{:>2}  | {:>6.1}% | {:>11.2} | {:>11.2} | {:>8.1} | {:>9.1}  ({:.1}s)",
            opp.as_str(),
            st.wins,
            st.losses,
            st.draws,
            100.0 * st.wins as f64 / games,
            st.my_surv,
            st.opp_surv,
            st.avg_ticks,
            st.my_shots,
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
    use groundsim::mlp::V2_INPUT_DIM;

    #[test]
    fn mlp2_policy_and_scenarios_validate() {
        let (m10, s10) = build_symmetric_scenario("test-v2-10v10", 16, 2, 5, 2, 100).unwrap();
        m10.validate(&s10).unwrap();
        let (m25, s25) = build_symmetric_scenario("test-v2-25v25", 24, 5, 5, 2, 100).unwrap();
        m25.validate(&s25).unwrap();

        let pol = MlpV2Policy::seeded(99);
        let flat = pol.to_flat();
        assert_eq!(flat.len(), V2_PARAM_COUNT);
        let restored = MlpV2Policy::from_flat(&flat).unwrap();
        assert_eq!(
            pol.score(&[0.25; V2_INPUT_DIM]),
            restored.score(&[0.25; V2_INPUT_DIM])
        );
        let json = serde_json::to_string(&pol).unwrap();
        let from_json: MlpV2Policy = serde_json::from_str(&json).unwrap();
        assert_eq!(
            pol.score(&[0.25; V2_INPUT_DIM]),
            from_json.score(&[0.25; V2_INPUT_DIM])
        );
    }
}
