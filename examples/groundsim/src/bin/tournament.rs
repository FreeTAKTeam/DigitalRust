//! Headless 25 vs. 25 round-robin tournament binary for evaluating AI decision doctrines.
//! No wall-clock delays, no Fabric journal, and no RCH network output.
use digitalrust_simulation::{Bounds, Entity, Goal, GoalStatus, Metamodel, Scenario};
use groundsim::{
    doctrine::{Doctrine, PolicyWeights, run_comparison_with_rl},
    load_ground_metamodel,
};
use serde_json::json;
use std::{
    collections::BTreeMap,
    env,
    sync::Mutex,
    thread,
    time::Instant,
};

fn build_25v25_model_and_scenario() -> Result<(Metamodel, Scenario), String> {
    let mut model = load_ground_metamodel()?;
    // Expand spatial bounds to 24x24 so 25 vs. 25 units have room to maneuver and form squads.
    let gu = model
        .types
        .get_mut("GroundUnit")
        .ok_or("missing GroundUnit type")?;
    gu.constraints.insert(
        "x".into(),
        Bounds {
            minimum: Some(0),
            maximum: Some(23),
        },
    );
    gu.constraints.insert(
        "y".into(),
        Bounds {
            minimum: Some(0),
            maximum: Some(23),
        },
    );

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
            properties: BTreeMap::from([("width".into(), json!(24)), ("height".into(), json!(24))]),
            relationships: BTreeMap::new(),
            resources: BTreeMap::new(),
            capabilities: vec![],
            beliefs: BTreeMap::new(),
            intention: None,
        },
        Entity {
            id: "zone".into(),
            kind: "GameZone".into(),
            properties: BTreeMap::from([("x".into(), json!(12)), ("y".into(), json!(12))]),
            relationships: BTreeMap::new(),
            resources: BTreeMap::new(),
            capabilities: vec![],
            beliefs: BTreeMap::new(),
            intention: None,
        },
    ];

    let mut red_ids = Vec::with_capacity(25);
    let mut blue_ids = Vec::with_capacity(25);
    let mut goals = Vec::with_capacity(52);

    // 5x5 mirror-symmetric formations centered on y=12 around zone (12, 12):
    // Red:  x in 2..=6,  y in 10..=14 (distance 6..10 west of center)
    // Blue: x in 18..=22, y in 10..=14 (distance 6..10 east of center)
    for idx in 0..25usize {
        let row = (idx / 5) as i64;
        let col = (idx % 5) as i64;
        let y = 10 + row;
        for (team, side, group, x) in [
            ("red", "side-red", "red", 2 + col),
            ("blue", "side-blue", "blue", 22 - col),
        ] {
            let id = format!("{team}-{idx}");
            if team == "red" {
                red_ids.push(id.clone());
            } else {
                blue_ids.push(id.clone());
            }
            entities.push(Entity {
                id: id.clone(),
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
                id: format!("{id}-goal"),
                owner: id,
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
    goals.push(Goal {
        id: "red-goal".into(),
        owner: "red".into(),
        priority: 2,
        target: json!({"zone": "zone"}),
        success: json!({"score_at_least": 500}),
        deadline: None,
        progress: 0,
        status: GoalStatus::Active,
        dependencies: vec![],
        subgoals: red_ids.iter().map(|id| format!("{id}-goal")).collect(),
    });
    goals.push(Goal {
        id: "blue-goal".into(),
        owner: "blue".into(),
        priority: 2,
        target: json!({"zone": "zone"}),
        success: json!({"score_at_least": 500}),
        deadline: None,
        progress: 0,
        status: GoalStatus::Active,
        dependencies: vec![],
        subgoals: blue_ids.iter().map(|id| format!("{id}-goal")).collect(),
    });

    let scenario = Scenario {
        id: "groundsim-25v25".into(),
        seed: 1,
        tick_ms: 1000,
        duration_ticks: 100,
        entities,
        goals,
    };
    model.validate(&scenario)?;
    Ok((model, scenario))
}

fn mutate_weights(base: PolicyWeights, seed: u64) -> PolicyWeights {
    let mut s = seed ^ 0x9e3779b97f4a7c15;
    let mut delta = |scale: i64| -> i64 {
        s ^= s << 13;
        s ^= s >> 7;
        s ^= s << 17;
        let r = (s % 5) as i64 - 2; // -2..=+2
        r * scale
    };
    PolicyWeights {
        base_shoot: (base.base_shoot + delta(5)).clamp(20, 120),
        kill_bonus: (base.kill_bonus + delta(8)).clamp(0, 120),
        wound_weight: (base.wound_weight + delta(4)).clamp(0, 50),
        focus_synergy: (base.focus_synergy + delta(4)).clamp(0, 50),
        low_shield_shoot_penalty: (base.low_shield_shoot_penalty + delta(6)).clamp(-80, 20),
        retreat_threat_weight: (base.retreat_threat_weight + delta(8)).clamp(0, 100),
        retreat_dist_weight: (base.retreat_dist_weight + delta(5)).clamp(0, 60),
        retreat_ally_weight: (base.retreat_ally_weight + delta(4)).clamp(0, 50),
        crossfire_penalty: (base.crossfire_penalty + delta(4)).clamp(-50, 0),
        close_enemy_weight: (base.close_enemy_weight + delta(4)).clamp(5, 60),
        enter_range_bonus: (base.enter_range_bonus + delta(5)).clamp(0, 60),
        cohesion_bonus: (base.cohesion_bonus + delta(4)).clamp(0, 40),
        cohesion_leash: (base.cohesion_leash + delta(3)).clamp(-30, 0),
        regroup_weight: (base.regroup_weight + delta(5)).clamp(0, 60),
    }
}

/// Offline (1+lambda) evolutionary policy search on disjoint training seeds (10_000..).
fn train_rl_policy(model: &Metamodel, base_scenario: &Scenario) -> Result<PolicyWeights, String> {
    let mut train_scenario = base_scenario.clone();
    train_scenario.seed = 10_000;
    let opponents = [Doctrine::BehaviourTree, Doctrine::Utility, Doctrine::Bdi];
    let eval = |weights: PolicyWeights| -> Result<i64, String> {
        let mut fitness: i64 = 0;
        for &opp in &opponents {
            let as_red =
                run_comparison_with_rl(model, &train_scenario, Doctrine::Rl, opp, 2, weights)?;
            let as_blue =
                run_comparison_with_rl(model, &train_scenario, opp, Doctrine::Rl, 2, weights)?;
            let wins = (as_red.red_wins + as_blue.blue_wins) as i64;
            let losses = (as_red.blue_wins + as_blue.red_wins) as i64;
            let surv_diff = (as_red.red_survivors as i64 - as_red.blue_survivors as i64)
                + (as_blue.blue_survivors as i64 - as_blue.red_survivors as i64);
            fitness += (wins - losses) * 100 + surv_diff;
        }
        Ok(fitness)
    };

    let mut best = PolicyWeights::HANDCRAFTED_UTILITY;
    let mut best_fit = eval(best)?;
    for generation in 0..2u64 {
        let candidates: Vec<PolicyWeights> = (0..4u64)
            .map(|k| mutate_weights(best, generation * 100 + k + 7))
            .collect();
        let results: Mutex<Vec<(i64, PolicyWeights)>> = Mutex::new(Vec::new());
        thread::scope(|s| {
            for cand in candidates {
                let results = &results;
                s.spawn(move || {
                    if let Ok(fit) = eval(cand) {
                        results.lock().unwrap().push((fit, cand));
                    }
                });
            }
        });
        for (fit, cand) in results.into_inner().unwrap() {
            if fit > best_fit {
                best_fit = fit;
                best = cand;
            }
        }
    }
    eprintln!("RL offline training complete (fitness={best_fit}): {best:?}");
    Ok(best)
}

#[derive(Default, Clone)]
struct Aggregate {
    games: u64,
    wins: u64,
    losses: u64,
    draws: u64,
    survivors: u64,
    ticks: u64,
    shots: u64,
    hits: u64,
}

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let args: Vec<String> = env::args().skip(1).collect();
    let seeds_per_pair: u64 = args
        .first()
        .and_then(|s| s.parse().ok())
        .unwrap_or(34); // 30 ordered pairs * 34 = 1,020 simulations

    let t0 = Instant::now();
    let (model, scenario) = build_25v25_model_and_scenario()?;
    eprintln!("Training RL policy offline on disjoint seeds 10000..10002 (25v25)...");
    let rl_weights = train_rl_policy(&model, &scenario)?;

    let mut tasks = Vec::new();
    for &red in &Doctrine::ALL {
        for &blue in &Doctrine::ALL {
            if red != blue {
                tasks.push((red, blue));
            }
        }
    }
    let total_sims = tasks.len() as u64 * seeds_per_pair;
    let workers = thread::available_parallelism().map(|n| n.get()).unwrap_or(4);
    eprintln!(
        "Running {total_sims} headless 25v25 simulations ({} ordered pairs x {seeds_per_pair} held-out seeds) on {workers} threads...",
        tasks.len()
    );

    let queue = Mutex::new(tasks);
    let results = Mutex::new(Vec::new());
    let done = std::sync::atomic::AtomicUsize::new(0);
    let total_pairs = 30usize;
    let t_run = Instant::now();
    thread::scope(|s| {
        for _ in 0..workers {
            let queue = &queue;
            let results = &results;
            let done = &done;
            let model = &model;
            let scenario = &scenario;
            s.spawn(move || loop {
                let next = queue.lock().unwrap().pop();
                let Some((red, blue)) = next else { break };
                let res =
                    run_comparison_with_rl(model, scenario, red, blue, seeds_per_pair, rl_weights)
                        .expect("comparison failed");
                let n = done.fetch_add(1, std::sync::atomic::Ordering::Relaxed) + 1;
                if n.is_multiple_of(5) || n == total_pairs {
                    eprintln!(
                        "Progress: {n}/{total_pairs} pairs ({} / {total_sims} sims) in {:.1}s",
                        n as u64 * seeds_per_pair,
                        t_run.elapsed().as_secs_f64()
                    );
                }
                results.lock().unwrap().push(res);
            });
        }
    });
    let elapsed = t_run.elapsed();
    let summaries = results.into_inner().unwrap();

    let mut totals: BTreeMap<Doctrine, Aggregate> = BTreeMap::new();
    let mut head_to_head: BTreeMap<(Doctrine, Doctrine), (u64, u64, u64)> = BTreeMap::new();
    for s in &summaries {
        let r = totals.entry(s.red_doctrine).or_default();
        r.games += s.seeds;
        r.wins += s.red_wins;
        r.losses += s.blue_wins;
        r.draws += s.draws;
        r.survivors += s.red_survivors;
        r.ticks += s.total_ticks;
        r.shots += s.red_shots;
        r.hits += s.red_hits;

        let b = totals.entry(s.blue_doctrine).or_default();
        b.games += s.seeds;
        b.wins += s.blue_wins;
        b.losses += s.red_wins;
        b.draws += s.draws;
        b.survivors += s.blue_survivors;
        b.ticks += s.total_ticks;
        b.shots += s.blue_shots;
        b.hits += s.blue_hits;

        let e1 = head_to_head
            .entry((s.red_doctrine, s.blue_doctrine))
            .or_default();
        e1.0 += s.red_wins;
        e1.1 += s.blue_wins;
        e1.2 += s.draws;
        let e2 = head_to_head
            .entry((s.blue_doctrine, s.red_doctrine))
            .or_default();
        e2.0 += s.blue_wins;
        e2.1 += s.red_wins;
        e2.2 += s.draws;
    }

    let mut ranked: Vec<(Doctrine, Aggregate)> = totals.into_iter().collect();
    ranked.sort_by(|a, b| {
        b.1.wins
            .cmp(&a.1.wins)
            .then_with(|| b.1.survivors.cmp(&a.1.survivors))
    });

    println!(
        "\n=== 25v25 ROUND-ROBIN TOURNAMENT ({total_sims} simulations in {:.2}s; total {:.2}s) ===",
        elapsed.as_secs_f64(),
        t0.elapsed().as_secs_f64()
    );
    println!(
        "{:<8} {:>6} {:>6} {:>6} {:>7} {:>10} {:>9} {:>11}",
        "Model", "Wins", "Loss", "Draw", "Win%", "AvgSurv", "AvgTicks", "AvgShots"
    );
    for (d, a) in &ranked {
        let g = a.games as f64;
        println!(
            "{:<8} {:>6} {:>6} {:>6} {:>6.1}% {:>10.2} {:>9.1} {:>11.1}",
            d.as_str(),
            a.wins,
            a.losses,
            a.draws,
            100.0 * a.wins as f64 / g,
            a.survivors as f64 / g,
            a.ticks as f64 / g,
            a.shots as f64 / g
        );
    }

    println!("\n=== HEAD-TO-HEAD WIN% MATRIX (row vs col, mirrored) ===");
    print!("{:<8}", "Row\\Col");
    for (d, _) in &ranked {
        print!(" {:>8}", d.as_str());
    }
    println!();
    for (r, _) in &ranked {
        print!("{:<8}", r.as_str());
        for (c, _) in &ranked {
            if r == c {
                print!(" {:>8}", "-");
            } else {
                let (w, l, dr) = head_to_head[&(*r, *c)];
                let tot = (w + l + dr) as f64;
                print!(" {:>7.1}%", 100.0 * w as f64 / tot);
            }
        }
        println!();
    }
    Ok(())
}
