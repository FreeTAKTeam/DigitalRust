use digitalrust_simulation::{
    Behaviour, Engine, Event, Lifecycle, Metamodel, Publisher, Rules, Scenario, Simulation,
};
use digitalrust_simulation_fabric::Fabric;
use digitalrust_simulation_krabmaga::Krabmaga;
use groundsim::{
    DafBehaviour, DafRules, GroundRules,
    doctrine::{Doctrine, PolicyBundle, PolicyWeights, TeamBehaviour, run_comparison_with_bundle},
    load_ground_metamodel,
    mlp::{MlpPolicy, MlpV2Policy, MlpV3Policy},
};
use std::{
    env, fs,
    io::{self, BufRead, Write},
    sync::{Arc, mpsc},
    thread,
    time::{Duration, Instant, SystemTime, UNIX_EPOCH},
};

enum Output {
    Fabric(Box<Fabric>),
    Console { active: bool },
}
impl Publisher for Output {
    fn publish(&mut self, event: &Event) -> Result<(), String> {
        if !event.synthetic_exercise {
            return Err("GroundSim accepts synthetic events only".into());
        }
        match self {
            Self::Fabric(fabric) => match fabric.publish(event) {
                Ok(()) => Ok(()),
                Err(reason) => {
                    let _ = writeln!(
                        io::stderr().lock(),
                        "Fabric publication failed at sequence {}: {reason}; continuing in console-only mode, subsequent events will not reach Fabric",
                        event.sequence
                    );
                    *self = Self::Console { active: true };
                    self.publish(event)
                }
            },
            Self::Console { active } => {
                if *active {
                    let line = serde_json::to_string(event).map_err(|e| e.to_string())?;
                    if let Err(error) = writeln!(io::stdout().lock(), "{line}") {
                        *active = false;
                        let _ = writeln!(
                            io::stderr().lock(),
                            "console output disconnected: {error}; simulation continues"
                        );
                    }
                }
                Ok(())
            }
        }
    }
}

struct PacedOutput {
    inner: Output,
    move_delay: Duration,
}
impl Publisher for PacedOutput {
    fn publish(&mut self, event: &Event) -> Result<(), String> {
        self.inner.publish(event)?;
        if !self.move_delay.is_zero()
            && matches!(
                event.event_type.as_str(),
                "entity.position" | "entity.destroyed" | "exercise.mecp"
            )
        {
            thread::sleep(self.move_delay);
        }
        Ok(())
    }
}

fn scaled_duration(base_ms: u64, time_scale: f64) -> Result<Duration, String> {
    if !time_scale.is_finite() || time_scale <= 0.0 {
        return Err("--time-scale must be a positive finite number".into());
    }
    let scaled_secs = (base_ms as f64 / 1000.0) / time_scale;
    if !scaled_secs.is_finite() || scaled_secs < 0.0 {
        return Err("scaled duration out of range".into());
    }
    Ok(Duration::from_secs_f64(scaled_secs))
}

fn run<E: Engine, B: Behaviour, R: Rules, P: Publisher>(
    mut simulation: Simulation<E, B, R, P>,
    fast: bool,
    tick_interval: Duration,
) -> Result<(), String> {
    let (sender, receiver) = mpsc::channel();
    thread::spawn(move || {
        for line in io::stdin().lock().lines() {
            match line {
                Ok(line) => {
                    if sender.send(line).is_err() {
                        break;
                    }
                }
                Err(_) => break,
            }
        }
    });
    simulation.start()?;
    let mut next = Instant::now() + tick_interval;
    while simulation.lifecycle != Lifecycle::Stopped {
        while let Ok(command) = receiver.try_recv() {
            match command.trim() {
                "pause" if simulation.lifecycle == Lifecycle::Running => simulation.pause()?,
                "resume" if simulation.lifecycle == Lifecycle::Paused => {
                    simulation.resume()?;
                    next = Instant::now() + tick_interval;
                }
                "stop" => simulation.stop()?,
                _ => {}
            }
        }
        if simulation.lifecycle == Lifecycle::Stopped {
            break;
        }
        if simulation.lifecycle == Lifecycle::Running && (fast || Instant::now() >= next) {
            simulation.tick()?;
            next = Instant::now() + tick_interval;
        } else {
            let sleep_for = next
                .saturating_duration_since(Instant::now())
                .min(Duration::from_millis(20));
            thread::sleep(sleep_for);
        }
    }
    Ok(())
}
fn main() -> Result<(), Box<dyn std::error::Error>> {
    let args: Vec<String> = env::args().skip(1).collect();
    if args.iter().any(|a| a == "--help") {
        println!(
            "groundsim [--daf] [--fast] [--console-only] [--red-ai fsm|bt|utility|goap|bdi|rl|mlp|mlp2|mlp3] [--blue-ai fsm|bt|utility|goap|bdi|rl|mlp|mlp2|mlp3] [--mlp-weights FILE] [--mlp2-weights FILE] [--mlp3-weights FILE] [--compare N] [--tick-ms MS] [--time-scale FACTOR] [--move-delay-ms MS] [--model FILE] [--scenario FILE] [--journal FILE] [--run-id ID]\nCommands on stdin: pause, resume, stop"
        );
        return Ok(());
    }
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
    const VALUE_OPTIONS: &[&str] = &[
        "--model",
        "--scenario",
        "--journal",
        "--run-id",
        "--tick-ms",
        "--time-scale",
        "--move-delay-ms",
        "--red-ai",
        "--blue-ai",
        "--mlp-weights",
        "--mlp2-weights",
        "--mlp3-weights",
        "--compare",
    ];
    for (i, arg) in args.iter().enumerate() {
        if arg.starts_with("--")
            && !["--daf", "--fast", "--console-only"].contains(&arg.as_str())
            && !VALUE_OPTIONS.contains(&arg.as_str())
        {
            return Err(format!("unknown option {arg}").into());
        }
        if !arg.starts_with("--") && (i == 0 || !VALUE_OPTIONS.contains(&args[i - 1].as_str())) {
            return Err(format!("unexpected argument {arg}").into());
        }
    }
    let fast = args.iter().any(|a| a == "--fast");
    let tick_ms_override: Option<u64> = option("--tick-ms")?
        .map(|v| v.parse::<u64>())
        .transpose()
        .map_err(|_| "--tick-ms must be a positive integer")?;
    if tick_ms_override == Some(0) {
        return Err("--tick-ms must be greater than 0".into());
    }
    let time_scale: Option<f64> = option("--time-scale")?
        .map(|v| v.parse::<f64>())
        .transpose()
        .map_err(|_| "--time-scale must be a positive number")?;
    let move_delay_ms: Option<u64> = option("--move-delay-ms")?
        .map(|v| v.parse::<u64>())
        .transpose()
        .map_err(|_| "--move-delay-ms must be a non-negative integer")?;
    if fast && (tick_ms_override.is_some() || time_scale.is_some() || move_delay_ms.is_some()) {
        return Err(
            "--fast cannot be combined with --tick-ms, --time-scale, or --move-delay-ms".into(),
        );
    }
    let scale = time_scale.unwrap_or(1.0);
    let move_delay = scaled_duration(move_delay_ms.unwrap_or(0), scale)?;
    let red_ai = option("--red-ai")?
        .map(|v| Doctrine::parse(&v))
        .transpose()?
        .unwrap_or(Doctrine::BehaviourTree);
    let blue_ai = option("--blue-ai")?
        .map(|v| Doctrine::parse(&v))
        .transpose()?
        .unwrap_or(Doctrine::BehaviourTree);
    let compare_seeds: Option<u64> = option("--compare")?
        .map(|v| v.parse::<u64>())
        .transpose()
        .map_err(|_| "--compare must be a positive integer")?;
    let daf = args.iter().any(|a| a == "--daf");
    let prefix = if daf { "daf" } else { "ground" };
    let model: Metamodel = match option("--model")? {
        Some(path) => serde_json::from_str(&fs::read_to_string(path)?)?,
        None if daf => serde_json::from_str(&fs::read_to_string(format!(
            "{}/data/daf-metamodel.json",
            env!("CARGO_MANIFEST_DIR")
        ))?)?,
        None => load_ground_metamodel()?,
    };
    let scenario_path = option("--scenario")?
        .unwrap_or_else(|| format!("{}/data/{prefix}-scenario.json", env!("CARGO_MANIFEST_DIR")));
    let scenario: Scenario = serde_json::from_str(&fs::read_to_string(scenario_path)?)?;
    model.validate(&scenario)?;
    let mlp_policy = if red_ai == Doctrine::Mlp || blue_ai == Doctrine::Mlp {
        let path = option("--mlp-weights")?.unwrap_or_else(|| {
            format!("{}/data/mlp-policy.json", env!("CARGO_MANIFEST_DIR"))
        });
        let raw = fs::read_to_string(&path).map_err(|e| {
            format!("failed to read MLP weights at '{path}': {e} (run `cargo run --release --bin train_mlp` first)")
        })?;
        Arc::new(serde_json::from_str::<MlpPolicy>(&raw)?)
    } else {
        Arc::new(MlpPolicy::default())
    };
    let mlp2_policy = if red_ai == Doctrine::Mlp2 || blue_ai == Doctrine::Mlp2 {
        let path = option("--mlp2-weights")?.unwrap_or_else(|| {
            format!("{}/data/mlp2-policy.json", env!("CARGO_MANIFEST_DIR"))
        });
        let raw = fs::read_to_string(&path).map_err(|e| {
            format!("failed to read MLP-v2 weights at '{path}': {e} (run `cargo run --release --bin train_mlp2` first)")
        })?;
        Arc::new(serde_json::from_str::<MlpV2Policy>(&raw)?)
    } else {
        Arc::new(MlpV2Policy::default())
    };
    let mlp3_policy = if red_ai == Doctrine::Mlp3 || blue_ai == Doctrine::Mlp3 {
        let path = option("--mlp3-weights")?.unwrap_or_else(|| {
            format!("{}/data/mlp3-policy.json", env!("CARGO_MANIFEST_DIR"))
        });
        let raw = fs::read_to_string(&path).map_err(|e| {
            format!("failed to read MLP-v3 weights at '{path}': {e} (run `cargo run --release --bin train_mlp3` first)")
        })?;
        Arc::new(serde_json::from_str::<MlpV3Policy>(&raw)?)
    } else {
        Arc::new(MlpV3Policy::default())
    };
    if let Some(seeds) = compare_seeds {
        if daf {
            return Err("--compare is only supported for GroundSim scenarios".into());
        }
        let s = run_comparison_with_bundle(
            &model,
            &scenario,
            red_ai,
            blue_ai,
            seeds,
            &PolicyBundle {
                rl_weights: PolicyWeights::HANDCRAFTED_UTILITY,
                mlp1: mlp_policy,
                mlp2: mlp2_policy,
                mlp3: mlp3_policy,
            },
        )?;
        let n = s.seeds as f64;
        println!(
            "Comparison over {} seeds: Red ({}) vs Blue ({})",
            s.seeds,
            s.red_doctrine.as_str(),
            s.blue_doctrine.as_str()
        );
        println!(
            "  Red  wins: {:>3} ({:>5.1}%) | avg surv: {:.2} | avg score: {:.1} (combat {:.1} + zone {:.1}) | shots: {} (hits: {})",
            s.red_wins,
            100.0 * s.red_wins as f64 / n,
            s.red_survivors as f64 / n,
            s.red_score as f64 / n,
            (s.red_score - s.red_zone_score) as f64 / n,
            s.red_zone_score as f64 / n,
            s.red_shots,
            s.red_hits
        );
        println!(
            "  Blue wins: {:>3} ({:>5.1}%) | avg surv: {:.2} | avg score: {:.1} (combat {:.1} + zone {:.1}) | shots: {} (hits: {})",
            s.blue_wins,
            100.0 * s.blue_wins as f64 / n,
            s.blue_survivors as f64 / n,
            s.blue_score as f64 / n,
            (s.blue_score - s.blue_zone_score) as f64 / n,
            s.blue_zone_score as f64 / n,
            s.blue_shots,
            s.blue_hits
        );
        println!(
            "  Draws:     {:>3}          | avg ticks:     {:.1}",
            s.draws,
            s.total_ticks as f64 / n
        );
        return Ok(());
    }
    let tick_interval = scaled_duration(tick_ms_override.unwrap_or(scenario.tick_ms), scale)?;
    let engine = Krabmaga::new(model.autonomous(&scenario));
    let output = if args.iter().any(|a| a == "--console-only") {
        if option("--journal")?.is_some() || option("--run-id")?.is_some() {
            return Err("--console-only cannot be combined with --journal or --run-id".into());
        }
        Output::Console { active: true }
    } else {
        let id = option("--run-id")?.unwrap_or_else(|| {
            format!(
                "{}-{}-{}",
                scenario.id,
                SystemTime::now()
                    .duration_since(UNIX_EPOCH)
                    .unwrap_or_default()
                    .as_nanos(),
                std::process::id()
            )
        });
        let journal = option("--journal")?.unwrap_or_else(|| format!("{id}.sqlite"));
        Output::Fabric(Box::new(Fabric::open(journal, id, true)?))
    };
    let publisher = PacedOutput {
        inner: output,
        move_delay,
    };
    if daf {
        run(
            Simulation::new(&model, scenario, engine, DafBehaviour, DafRules, publisher)?,
            fast,
            tick_interval,
        )?;
    } else {
        run(
            Simulation::new(
                &model,
                scenario,
                engine,
                TeamBehaviour::new(red_ai, blue_ai)
                    .with_mlp_policy(mlp_policy)
                    .with_mlp2_policy(mlp2_policy)
                    .with_mlp3_policy(mlp3_policy),
                GroundRules,
                publisher,
            )?,
            fast,
            tick_interval,
        )?;
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn broker_failure_reports_loss_and_keeps_publishing_to_console() {
        let dir = tempfile::tempdir().unwrap();
        let mut output = Output::Fabric(Box::new(
            Fabric::open(dir.path().join("broker.sqlite"), "test".into(), false).unwrap(),
        ));
        let mut event = Event {
            simulation_id: "sim".into(),
            entity_id: None,
            event_type: "state".into(),
            simulation_time_ms: 0,
            sequence: 1,
            synthetic_exercise: true,
            payload: serde_json::json!({"value": 1}),
        };
        output.publish(&event).unwrap();
        event.synthetic_exercise = false;
        assert!(output.publish(&event).is_err());
        assert!(matches!(output, Output::Fabric(_)));
        event.synthetic_exercise = true;
        event.payload = serde_json::json!({"value": 2});
        output.publish(&event).unwrap();
        assert!(matches!(output, Output::Console { .. }));
        event.sequence = 2;
        output.publish(&event).unwrap();
    }

    #[test]
    fn simulation_advances_after_fabric_rejects_publication() {
        let dir = tempfile::tempdir().unwrap();
        let mut fabric =
            Fabric::open(dir.path().join("broker.sqlite"), "exercise".into(), false).unwrap();
        fabric
            .publish(&Event {
                simulation_id: "other".into(),
                entity_id: None,
                event_type: "other".into(),
                simulation_time_ms: 0,
                sequence: 1,
                synthetic_exercise: true,
                payload: serde_json::Value::Null,
            })
            .unwrap();
        let model: Metamodel =
            serde_json::from_str(include_str!("../data/daf-metamodel.json")).unwrap();
        let scenario: Scenario =
            serde_json::from_str(include_str!("../data/daf-scenario.json")).unwrap();
        let engine = Krabmaga::new(model.autonomous(&scenario));
        let mut sim = Simulation::new(
            &model,
            scenario,
            engine,
            DafBehaviour,
            DafRules,
            Output::Fabric(Box::new(fabric)),
        )
        .unwrap();
        sim.start().unwrap();
        sim.tick().unwrap();
        assert_eq!(sim.world.tick, 1);
        assert_eq!(sim.world.entities["actor"].properties["work"], 1);
    }

    #[test]
    fn scaled_duration_validates_and_scales_time() {
        assert_eq!(scaled_duration(1000, 1.0).unwrap(), Duration::from_secs(1));
        assert_eq!(scaled_duration(1000, 0.5).unwrap(), Duration::from_secs(2));
        assert_eq!(
            scaled_duration(1000, 2.0).unwrap(),
            Duration::from_millis(500)
        );
        assert!(scaled_duration(1000, 0.0).is_err());
        assert!(scaled_duration(1000, -1.0).is_err());
        assert!(scaled_duration(1000, f64::NAN).is_err());
    }
}
