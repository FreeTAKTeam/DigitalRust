use digitalrust_simulation::{
    Behaviour, Engine, Event, Lifecycle, Metamodel, Publisher, Rules, Scenario, Simulation,
};
use digitalrust_simulation_krabmaga::Krabmaga;
use groundsim::{DafBehaviour, DafRules, GroundBehaviour, GroundRules};
use std::sync::{Arc, Mutex};

#[derive(Clone, Default)]
struct Capture(Arc<Mutex<Vec<Event>>>);
impl Publisher for Capture {
    fn publish(&mut self, event: &Event) -> Result<(), String> {
        self.0.lock().unwrap().push(event.clone());
        Ok(())
    }
}
fn fixture(prefix: &str) -> (Metamodel, Scenario) {
    let dir = format!("{}/data/{prefix}", env!("CARGO_MANIFEST_DIR"));
    let model = if prefix == "ground" {
        groundsim::load_ground_metamodel().unwrap()
    } else {
        serde_json::from_str(&std::fs::read_to_string(format!("{dir}-metamodel.json")).unwrap())
            .unwrap()
    };
    (
        model,
        serde_json::from_str(&std::fs::read_to_string(format!("{dir}-scenario.json")).unwrap())
            .unwrap(),
    )
}
fn execute<E: Engine, B: Behaviour, R: Rules>(mut sim: Simulation<E, B, R, Capture>) {
    sim.start().unwrap();
    while sim.lifecycle == Lifecycle::Running {
        sim.tick().unwrap();
    }
}
fn ground(seed: u64) -> Vec<Event> {
    let (model, mut scenario) = fixture("ground");
    scenario.seed = seed;
    scenario.duration_ticks = 30;
    assert_eq!(model.autonomous(&scenario).len(), 10);
    let output = Capture::default();
    let reader = output.clone();
    execute(
        Simulation::new(
            &model,
            scenario.clone(),
            Krabmaga::new(model.autonomous(&scenario)),
            GroundBehaviour,
            GroundRules,
            output,
        )
        .unwrap(),
    );
    reader.0.lock().unwrap().clone()
}
#[test]
fn ground_agents_move_interact_and_are_seed_reproducible() {
    let events = ground(42);
    assert_eq!(events, ground(42));
    assert_ne!(events, ground(43));
    assert!(
        events
            .iter()
            .any(|e| e.event_type == "agent.beliefs" && e.payload["zones"]["zone"]["x"] == 5)
    );
    assert!(
        events
            .iter()
            .any(|e| e.event_type == "action.proposed" && e.payload["capability"] == "move")
    );
    assert!(events.iter().any(|e| e.event_type == "action.completed"));
    assert!(events.iter().any(|e| e.event_type == "entity.position"));
    assert!(events.iter().any(|e| e.event_type == "interaction.shot"));
    assert!(
        events
            .iter()
            .any(|e| e.event_type == "metric.updated" && e.payload["unit"] == "points")
    );
    assert!(
        events
            .iter()
            .any(|e| e.event_type == "goal.progress" && e.payload["status"] == "achieved")
    );
    assert!(events.iter().all(|e| e.synthetic_exercise));
    assert!(
        events
            .windows(2)
            .all(|w| w[1].sequence == w[0].sequence + 1)
    );
}
#[test]
fn second_domain_runs_without_ground_rules() {
    let (model, scenario) = fixture("daf");
    let output = Capture::default();
    let reader = output.clone();
    execute(
        Simulation::new(
            &model,
            scenario.clone(),
            Krabmaga::new(model.autonomous(&scenario)),
            DafBehaviour,
            DafRules,
            output,
        )
        .unwrap(),
    );
    let events = reader.0.lock().unwrap();
    assert!(
        events
            .iter()
            .any(|e| e.event_type == "goal.progress" && e.payload["status"] == "achieved")
    );
}
#[test]
fn lifecycle_blocks_paused_ticks_and_resume_advances() {
    let (model, scenario) = fixture("daf");
    let mut sim = Simulation::new(
        &model,
        scenario.clone(),
        Krabmaga::new(model.autonomous(&scenario)),
        DafBehaviour,
        DafRules,
        Capture::default(),
    )
    .unwrap();
    sim.start().unwrap();
    sim.pause().unwrap();
    assert!(sim.tick().is_err());
    assert_eq!(sim.world.tick, 0);
    sim.resume().unwrap();
    sim.tick().unwrap();
    assert_eq!(sim.world.tick, 1);
    sim.stop().unwrap();
    assert!(sim.tick().is_err());
}
#[test]
fn invalid_scenarios_are_rejected() {
    let (model, mut scenario) = fixture("ground");
    scenario.entities[0].kind = "missing".into();
    assert!(model.validate(&scenario).is_err());
    let (model, mut scenario) = fixture("ground");
    scenario.entities[0].id = scenario.entities[1].id.clone();
    assert!(model.validate(&scenario).is_err());
}

#[test]
fn external_bounds_reject_initial_values() {
    let (model, mut scenario) = fixture("ground");
    scenario
        .entities
        .iter_mut()
        .find(|e| e.kind == "GroundUnit")
        .unwrap()
        .properties
        .insert("x".into(), serde_json::json!(10));
    assert!(
        model
            .validate(&scenario)
            .unwrap_err()
            .contains("constraint violated")
    );
}

#[test]
fn rejected_rule_cannot_leave_a_partial_transition() {
    use digitalrust_simulation::{Action, Entity, Goal, Observation, World};
    struct BadBehaviour;
    impl Behaviour for BadBehaviour {
        fn propose(&self, agent: &Entity, _: &Observation, _: &[Goal], _: u64) -> Option<Action> {
            Some(Action {
                actor: agent.id.clone(),
                capability: "move".into(),
                payload: serde_json::Value::Null,
            })
        }
    }
    struct BadRule;
    impl Rules for BadRule {
        fn apply(
            &mut self,
            world: &mut World,
            action: Action,
            _: u64,
        ) -> Result<Vec<(String, Option<String>, serde_json::Value)>, String> {
            assert_eq!(
                world.entities[&action.actor].intention.as_ref(),
                Some(&action)
            );
            world
                .entities
                .get_mut(&action.actor)
                .unwrap()
                .properties
                .insert("x".into(), serde_json::json!(50));
            Ok(vec![])
        }
        fn evaluate_goals(
            &mut self,
            _: &mut World,
        ) -> Vec<(String, Option<String>, serde_json::Value)> {
            vec![]
        }
    }
    let (model, scenario) = fixture("ground");
    let before = scenario
        .entities
        .iter()
        .find(|e| e.id == "red-0")
        .unwrap()
        .clone();
    let output = Capture::default();
    let reader = output.clone();
    let mut sim = Simulation::new(
        &model,
        scenario,
        Krabmaga::new(vec!["red-0".into()]),
        BadBehaviour,
        BadRule,
        output,
    )
    .unwrap();
    sim.start().unwrap();
    sim.tick().unwrap();
    assert_eq!(sim.world.entities["red-0"], before);
    assert!(
        reader
            .0
            .lock()
            .unwrap()
            .iter()
            .any(|e| e.event_type == "action.rejected")
    );
}

#[test]
fn unit_continues_when_another_goal_is_active() {
    use digitalrust_simulation::{GoalStatus, Observation};
    let (model, mut scenario) = fixture("ground");
    let unit = scenario
        .entities
        .iter()
        .find(|e| e.id == "red-0")
        .unwrap()
        .clone();
    let mut finished = scenario
        .goals
        .iter()
        .find(|g| g.owner == unit.id)
        .unwrap()
        .clone();
    finished.id = "finished-goal".into();
    finished.status = GoalStatus::Achieved;
    scenario.goals.push(finished);
    model.validate(&scenario).unwrap();
    let observation = Observation {
        entities: scenario.entities,
        tick: 1,
        co_located: vec![],
    };
    let mut unit = unit;
    unit.beliefs = GroundBehaviour.observe(&unit, &observation);
    let proposal = GroundBehaviour.propose(&unit, &observation, &scenario.goals, scenario.seed);
    assert_eq!(proposal.unwrap().capability, "move");
}

#[test]
fn extreme_move_proposals_are_rejected_without_overflow() {
    use digitalrust_simulation::{Action, World};
    let (_, scenario) = fixture("ground");
    let mut world = World {
        entities: scenario
            .entities
            .into_iter()
            .map(|e| (e.id.clone(), e))
            .collect(),
        goals: scenario.goals,
        tick: 0,
    };
    let action = Action {
        actor: "red-0".into(),
        capability: "move".into(),
        payload: serde_json::json!({"dx": i64::MIN, "dy": 0}),
    };
    assert!(GroundRules.apply(&mut world, action, 42).is_err());
}

#[test]
fn invalid_goal_evaluation_restores_the_world() {
    use digitalrust_simulation::{Action, Entity, Goal, Observation, World};
    struct NoAction;
    impl Behaviour for NoAction {
        fn propose(&self, _: &Entity, _: &Observation, _: &[Goal], _: u64) -> Option<Action> {
            None
        }
    }
    struct InvalidEvaluation;
    impl Rules for InvalidEvaluation {
        fn apply(
            &mut self,
            _: &mut World,
            _: Action,
            _: u64,
        ) -> Result<Vec<(String, Option<String>, serde_json::Value)>, String> {
            unreachable!()
        }
        fn evaluate_goals(
            &mut self,
            world: &mut World,
        ) -> Vec<(String, Option<String>, serde_json::Value)> {
            world
                .entities
                .get_mut("red-0")
                .unwrap()
                .properties
                .insert("x".into(), serde_json::json!(50));
            vec![]
        }
    }
    let (model, scenario) = fixture("ground");
    let mut sim = Simulation::new(
        &model,
        scenario.clone(),
        Krabmaga::new(model.autonomous(&scenario)),
        NoAction,
        InvalidEvaluation,
        Capture::default(),
    )
    .unwrap();
    sim.start().unwrap();
    assert!(sim.tick().unwrap_err().contains("goal evaluation violated"));
    assert_eq!(sim.world.entities["red-0"].properties["x"], 1);
}

#[test]
fn console_only_runs_without_creating_a_journal() {
    use std::{
        fs,
        process::Command,
        time::{SystemTime, UNIX_EPOCH},
    };
    let dir = std::env::temp_dir().join(format!(
        "digitalrust-console-{}-{}",
        std::process::id(),
        SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .unwrap()
            .as_nanos()
    ));
    fs::create_dir(&dir).unwrap();
    let output = Command::new(env!("CARGO_BIN_EXE_groundsim"))
        .args(["--daf", "--fast", "--console-only"])
        .current_dir(&dir)
        .output()
        .unwrap();
    assert!(
        output.status.success(),
        "{}",
        String::from_utf8_lossy(&output.stderr)
    );
    let lines: Vec<serde_json::Value> = String::from_utf8(output.stdout)
        .unwrap()
        .lines()
        .map(|line| serde_json::from_str(line).unwrap())
        .collect();
    assert!(
        lines
            .iter()
            .any(|e| e["event_type"] == "simulation.stopped")
    );
    assert_eq!(fs::read_dir(&dir).unwrap().count(), 0);
    fs::remove_dir(&dir).unwrap();
}

#[test]
fn unit_pursues_the_highest_priority_unblocked_goal_target() {
    use digitalrust_simulation::Observation;
    let (_, mut scenario) = fixture("ground");
    scenario
        .entities
        .iter_mut()
        .find(|e| e.id == "zone")
        .unwrap()
        .properties
        .insert("y".into(), serde_json::json!(3));
    let mut second_zone = scenario
        .entities
        .iter()
        .find(|e| e.id == "zone")
        .unwrap()
        .clone();
    second_zone.id = "second-zone".into();
    second_zone
        .properties
        .insert("x".into(), serde_json::json!(0));
    second_zone
        .properties
        .insert("y".into(), serde_json::json!(3));
    scenario.entities.push(second_zone);
    let mut high = scenario
        .goals
        .iter()
        .find(|g| g.owner == "red-0")
        .unwrap()
        .clone();
    high.id = "high".into();
    high.priority = 10;
    high.target = serde_json::json!({"zone":"second-zone"});
    scenario.goals.push(high);
    let observation = Observation {
        entities: scenario.entities.clone(),
        tick: 1,
        co_located: vec![],
    };
    let mut unit = scenario
        .entities
        .iter()
        .find(|e| e.id == "red-0")
        .unwrap()
        .clone();
    unit.beliefs = GroundBehaviour.observe(&unit, &observation);
    let action = GroundBehaviour
        .propose(&unit, &observation, &scenario.goals, scenario.seed)
        .unwrap();
    assert_eq!(action.payload["dx"], -1);
    scenario
        .goals
        .iter_mut()
        .find(|g| g.id == "high")
        .unwrap()
        .dependencies
        .push("red-1-goal".into());
    let action = GroundBehaviour
        .propose(&unit, &observation, &scenario.goals, scenario.seed)
        .unwrap();
    assert_eq!(action.payload["dx"], 1);
}

#[test]
fn group_goal_waits_for_its_subordinate_goals() {
    use digitalrust_simulation::{GoalStatus, World};
    let (_, scenario) = fixture("ground");
    let mut world = World {
        entities: scenario
            .entities
            .into_iter()
            .map(|e| (e.id.clone(), e))
            .collect(),
        goals: scenario.goals,
        tick: 1,
    };
    world
        .entities
        .get_mut("red")
        .unwrap()
        .properties
        .insert("score".into(), serde_json::json!(100));
    GroundRules.evaluate_goals(&mut world);
    assert_eq!(
        world
            .goals
            .iter()
            .find(|g| g.id == "red-goal")
            .unwrap()
            .status,
        GoalStatus::Active
    );
    for goal in &mut world.goals {
        if goal.owner.starts_with("red-") {
            goal.status = GoalStatus::Achieved;
        }
    }
    GroundRules.evaluate_goals(&mut world);
    assert_eq!(
        world
            .goals
            .iter()
            .find(|g| g.id == "red-goal")
            .unwrap()
            .status,
        GoalStatus::Achieved
    );
}

#[test]
fn successful_intention_is_cleared_after_the_rule_outcome() {
    let (model, scenario) = fixture("ground");
    let mut sim = Simulation::new(
        &model,
        scenario.clone(),
        Krabmaga::new(model.autonomous(&scenario)),
        GroundBehaviour,
        GroundRules,
        Capture::default(),
    )
    .unwrap();
    sim.start().unwrap();
    sim.tick().unwrap();
    let agent = &sim.world.entities["red-0"];
    assert!(agent.intention.is_none());
    assert_eq!(agent.beliefs["zones"]["zone"]["x"], 5);
    assert_ne!(
        (
            agent.properties["x"].as_i64().unwrap(),
            agent.properties["y"].as_i64().unwrap()
        ),
        (1, 3)
    );
}

#[test]
fn game_hits_deplete_shield_and_destroyed_units_cannot_act() {
    use digitalrust_simulation::{Action, World};
    use serde_json::json;
    let (_, scenario) = fixture("ground");
    let mut world = World {
        entities: scenario
            .entities
            .into_iter()
            .map(|e| (e.id.clone(), e))
            .collect(),
        goals: Vec::new(),
        tick: 1,
    };
    for id in ["red-0", "blue-0"] {
        let unit = world.entities.get_mut(id).unwrap();
        unit.properties.insert("x".into(), json!(5));
        unit.properties.insert("y".into(), json!(5));
    }
    world
        .entities
        .get_mut("red-0")
        .unwrap()
        .properties
        .insert("effectiveness".into(), json!(0));
    let action = Action {
        actor: "red-0".into(),
        capability: "shoot".into(),
        payload: json!({"target":"blue-0"}),
    };
    GroundRules.apply(&mut world, action.clone(), 42).unwrap();
    assert_eq!(world.entities["blue-0"].properties["shield"], 3);
    world
        .entities
        .get_mut("red-0")
        .unwrap()
        .properties
        .insert("effectiveness".into(), json!(100));
    for remaining in [2, 1, 0] {
        let events = GroundRules.apply(&mut world, action.clone(), 42).unwrap();
        assert_eq!(world.entities["blue-0"].properties["shield"], remaining);
        let expected_status = match remaining {
            0 => "NOP",
            1 => "MOPS",
            _ => "OPR",
        };
        assert_eq!(
            world.entities["blue-0"].properties["operational_status"],
            expected_status
        );
        if remaining == 0 {
            assert!(events.iter().any(|(k, _, _)| k == "entity.destroyed"));
            assert!(events.iter().any(|(k, _, p)| k == "exercise.mecp"
                && p["content"].as_str() == Some("MECP/2/X03 SIMBlue0 destroyed")));
        }
    }
    assert!(!GroundBehaviour.can_act(&world.entities["blue-0"]));
    assert!(GroundRules.apply(&mut world, action, 42).is_err());

    // Destroying a red unit emits Mayday (MECP/0/X03).
    world
        .entities
        .get_mut("blue-1")
        .unwrap()
        .properties
        .insert("x".into(), json!(5));
    world
        .entities
        .get_mut("blue-1")
        .unwrap()
        .properties
        .insert("y".into(), json!(5));
    world
        .entities
        .get_mut("blue-1")
        .unwrap()
        .properties
        .insert("effectiveness".into(), json!(100));
    world
        .entities
        .get_mut("blue-1")
        .unwrap()
        .properties
        .insert("damage".into(), json!(3));
    let kill_red = Action {
        actor: "blue-1".into(),
        capability: "shoot".into(),
        payload: json!({"target": "red-0"}),
    };
    let red_events = GroundRules.apply(&mut world, kill_red, 42).unwrap();
    assert!(red_events.iter().any(|(k, _, p)| k == "exercise.mecp"
        && p["content"].as_str() == Some("MECP/0/X03 SIMRed0 destroyed")));
}

#[test]
fn initiative_draws_are_seeded_and_sort_highest_first() {
    use digitalrust_simulation::World;
    let (_, scenario) = fixture("ground");
    let mut world = World {
        entities: scenario
            .entities
            .into_iter()
            .map(|e| (e.id.clone(), e))
            .collect(),
        goals: Vec::new(),
        tick: 1,
    };
    let mut copy = world.clone();
    assert_eq!(
        GroundRules.begin_round(&mut world, 42),
        GroundRules.begin_round(&mut copy, 42)
    );
    let ids = vec!["red-0".to_owned(), "blue-0".to_owned(), "red-1".to_owned()];
    let ordered = GroundBehaviour.order(ids, &world);
    assert!(ordered.windows(2).all(|w| {
        world.entities[&w[0]].properties["initiative"]
            .as_i64()
            .unwrap()
            >= world.entities[&w[1]].properties["initiative"]
                .as_i64()
                .unwrap()
    }));
    assert!(ordered.iter().all(|id| {
        (1..=100).contains(
            &world.entities[id].properties["initiative"]
                .as_i64()
                .unwrap(),
        )
    }));
}

#[test]
fn radar_and_weapon_range_both_bound_a_shot() {
    use digitalrust_simulation::{Action, World};
    use serde_json::json;
    let (_, scenario) = fixture("ground");
    let mut world = World {
        entities: scenario
            .entities
            .into_iter()
            .map(|e| (e.id.clone(), e))
            .collect(),
        goals: Vec::new(),
        tick: 1,
    };
    let a = world.entities.get_mut("red-0").unwrap();
    a.properties.insert("x".into(), json!(1));
    a.properties.insert("y".into(), json!(1));
    a.properties.insert("radar".into(), json!(2));
    a.properties.insert("weapon_range".into(), json!(4));
    let b = world.entities.get_mut("blue-0").unwrap();
    b.properties.insert("x".into(), json!(4));
    b.properties.insert("y".into(), json!(1));
    let action = Action {
        actor: "red-0".into(),
        capability: "shoot".into(),
        payload: json!({"target":"blue-0"}),
    };
    assert!(GroundRules.apply(&mut world, action.clone(), 42).is_err());
    let a = world.entities.get_mut("red-0").unwrap();
    a.properties.insert("radar".into(), json!(4));
    a.properties.insert("weapon_range".into(), json!(2));
    assert!(GroundRules.apply(&mut world, action.clone(), 42).is_err());
    world
        .entities
        .get_mut("red-0")
        .unwrap()
        .properties
        .insert("weapon_range".into(), json!(3));
    assert!(GroundRules.apply(&mut world, action, 42).is_ok());
}

#[test]
fn initiative_orders_real_turns_and_a_destroyed_unit_loses_its_turn() {
    use digitalrust_simulation::World;
    use serde_json::json;
    let (model, mut scenario) = fixture("ground");
    for entity in scenario
        .entities
        .iter_mut()
        .filter(|e| e.kind == "GroundUnit")
    {
        if entity.id == "red-0" || entity.id == "blue-0" {
            entity.properties.insert("x".into(), json!(5));
            entity.properties.insert("y".into(), json!(5));
            entity.properties.insert("effectiveness".into(), json!(100));
            entity.properties.insert("damage".into(), json!(3));
        } else {
            entity.properties.insert("destroyed".into(), json!(true));
            entity.properties.insert("shield".into(), json!(0));
        }
    }
    let mut snapshot = World {
        entities: scenario
            .entities
            .iter()
            .cloned()
            .map(|e| (e.id.clone(), e))
            .collect(),
        goals: scenario.goals.clone(),
        tick: 1,
    };
    for seed in 0..100 {
        GroundRules.begin_round(&mut snapshot, seed);
        if snapshot.entities["red-0"].properties["initiative"].as_i64()
            > snapshot.entities["blue-0"].properties["initiative"].as_i64()
        {
            scenario.seed = seed;
            break;
        }
    }
    let output = Capture::default();
    let reader = output.clone();
    let mut sim = Simulation::new(
        &model,
        scenario.clone(),
        Krabmaga::new(model.autonomous(&scenario)),
        GroundBehaviour,
        GroundRules,
        output,
    )
    .unwrap();
    sim.start().unwrap();
    sim.tick().unwrap();
    let events = reader.0.lock().unwrap();
    let actions: Vec<_> = events
        .iter()
        .filter(|e| e.event_type == "action.proposed")
        .map(|e| e.entity_id.as_deref().unwrap())
        .collect();
    assert_eq!(actions, vec!["red-0"]);
    assert_eq!(sim.world.entities["blue-0"].properties["destroyed"], true);
}

#[test]
fn unit_intercepts_radar_contact_and_focuses_lowest_shield_target() {
    use digitalrust_simulation::Observation;
    use serde_json::json;
    let (_, mut scenario) = fixture("ground");
    for e in scenario
        .entities
        .iter_mut()
        .filter(|e| e.kind == "GroundUnit")
    {
        e.properties.insert("destroyed".into(), json!(true));
    }
    let set = |entities: &mut [digitalrust_simulation::Entity],
               id: &str,
               x: i64,
               y: i64,
               shield: i64| {
        let e = entities.iter_mut().find(|e| e.id == id).unwrap();
        e.properties.insert("destroyed".into(), json!(false));
        e.properties.insert("x".into(), json!(x));
        e.properties.insert("y".into(), json!(y));
        e.properties.insert("shield".into(), json!(shield));
    };
    // Zone is at (5, 5), but blue-0 is spotted north at (2, 5) within radar=5, outside weapon_range=2.
    set(&mut scenario.entities, "red-0", 2, 2, 3);
    set(&mut scenario.entities, "blue-0", 2, 5, 3);
    let obs = Observation {
        entities: scenario.entities.clone(),
        tick: 1,
        co_located: vec![],
    };
    let mut red0 = scenario
        .entities
        .iter()
        .find(|e| e.id == "red-0")
        .unwrap()
        .clone();
    red0.beliefs = GroundBehaviour.observe(&red0, &obs);
    assert_eq!(red0.beliefs["posture"], "intercept");
    let action = GroundBehaviour
        .propose(&red0, &obs, &scenario.goals, scenario.seed)
        .unwrap();
    assert_eq!(action.capability, "move");
    assert_eq!(action.payload, json!({"dx": 0, "dy": 1}));

    // Bring blue-0 (shield 3) and blue-1 (shield 1) into weapon range: should focus blue-1.
    set(&mut scenario.entities, "blue-0", 3, 2, 3);
    set(&mut scenario.entities, "blue-1", 2, 3, 1);
    let obs = Observation {
        entities: scenario.entities.clone(),
        tick: 2,
        co_located: vec![],
    };
    red0.beliefs = GroundBehaviour.observe(&red0, &obs);
    assert_eq!(red0.beliefs["posture"], "engage");
    let action = GroundBehaviour
        .propose(&red0, &obs, &scenario.goals, scenario.seed)
        .unwrap();
    assert_eq!(action.capability, "shoot");
    assert_eq!(action.payload["target"], "blue-1");
}

#[test]
fn wounded_unit_retreats_toward_healthy_ally_and_avoids_stacking() {
    use digitalrust_simulation::Observation;
    use serde_json::json;
    let (_, mut scenario) = fixture("ground");
    for e in scenario
        .entities
        .iter_mut()
        .filter(|e| e.kind == "GroundUnit")
    {
        e.properties.insert("destroyed".into(), json!(true));
    }
    let set = |entities: &mut [digitalrust_simulation::Entity],
               id: &str,
               x: i64,
               y: i64,
               shield: i64| {
        let e = entities.iter_mut().find(|e| e.id == id).unwrap();
        e.properties.insert("destroyed".into(), json!(false));
        e.properties.insert("x".into(), json!(x));
        e.properties.insert("y".into(), json!(y));
        e.properties.insert("shield".into(), json!(shield));
    };
    // Wounded red-0 at (4, 4) sees blue-0 at (5, 4) and healthy ally red-1 at (2, 4).
    set(&mut scenario.entities, "red-0", 4, 4, 1);
    set(&mut scenario.entities, "red-1", 2, 4, 3);
    set(&mut scenario.entities, "blue-0", 5, 4, 3);
    let obs = Observation {
        entities: scenario.entities.clone(),
        tick: 1,
        co_located: vec![],
    };
    let mut red0 = scenario
        .entities
        .iter()
        .find(|e| e.id == "red-0")
        .unwrap()
        .clone();
    red0.beliefs = GroundBehaviour.observe(&red0, &obs);
    assert_eq!(red0.beliefs["posture"], "retreat");
    let action = GroundBehaviour
        .propose(&red0, &obs, &scenario.goals, scenario.seed)
        .unwrap();
    assert_eq!(action.capability, "move");
    assert_eq!(action.payload, json!({"dx": -1, "dy": 0}));

    // Anti-stacking: when red-1 occupies (3, 4) directly ahead of red-0 (2, 4) advancing to (5, 4),
    // red-0 sidesteps around red-1 rather than stepping onto (3, 4).
    set(&mut scenario.entities, "blue-0", 9, 9, 3); // outside radar
    set(&mut scenario.entities, "red-0", 2, 4, 3);
    set(&mut scenario.entities, "red-1", 3, 4, 3);
    scenario
        .entities
        .iter_mut()
        .find(|e| e.id == "zone")
        .unwrap()
        .properties
        .insert("y".into(), json!(4));
    let obs = Observation {
        entities: scenario.entities.clone(),
        tick: 10,
        co_located: vec![],
    };
    let mut red0 = scenario
        .entities
        .iter()
        .find(|e| e.id == "red-0")
        .unwrap()
        .clone();
    red0.beliefs = GroundBehaviour.observe(&red0, &obs);
    assert_eq!(red0.beliefs["posture"], "advance");
    let action = GroundBehaviour
        .propose(&red0, &obs, &scenario.goals, scenario.seed)
        .unwrap();
    assert_eq!(action.capability, "move");
    assert_ne!(action.payload, json!({"dx": 1, "dy": 0}));
}

#[test]
fn unit_investigates_last_seen_contact_until_memory_decays() {
    use digitalrust_simulation::Observation;
    use serde_json::json;
    let (_, mut scenario) = fixture("ground");
    for e in scenario
        .entities
        .iter_mut()
        .filter(|e| e.kind == "GroundUnit")
    {
        e.properties.insert("destroyed".into(), json!(true));
    }
    let set = |entities: &mut [digitalrust_simulation::Entity], id: &str, x: i64, y: i64| {
        let e = entities.iter_mut().find(|e| e.id == id).unwrap();
        e.properties.insert("destroyed".into(), json!(false));
        e.properties.insert("x".into(), json!(x));
        e.properties.insert("y".into(), json!(y));
    };
    set(&mut scenario.entities, "red-0", 2, 2);
    set(&mut scenario.entities, "blue-0", 2, 6);
    let obs1 = Observation {
        entities: scenario.entities.clone(),
        tick: 1,
        co_located: vec![],
    };
    let mut red0 = scenario
        .entities
        .iter()
        .find(|e| e.id == "red-0")
        .unwrap()
        .clone();
    red0.beliefs = GroundBehaviour.observe(&red0, &obs1);
    assert_eq!(red0.beliefs["posture"], "intercept");

    // Blue-0 leaves radar range on tick 2: red-0 remembers last_seen (2, 6) and investigates.
    set(&mut scenario.entities, "blue-0", 9, 9);
    let obs2 = Observation {
        entities: scenario.entities.clone(),
        tick: 2,
        co_located: vec![],
    };
    red0.beliefs = GroundBehaviour.observe(&red0, &obs2);
    assert_eq!(red0.beliefs["posture"], "investigate");
    let action = GroundBehaviour
        .propose(&red0, &obs2, &scenario.goals, scenario.seed)
        .unwrap();
    assert_eq!(action.payload, json!({"dx": 0, "dy": 1}));

    // After memory decays (tick 10), red-0 returns to advance posture.
    let obs_late = Observation {
        entities: scenario.entities.clone(),
        tick: 10,
        co_located: vec![],
    };
    red0.beliefs = GroundBehaviour.observe(&red0, &obs_late);
    assert_eq!(red0.beliefs["posture"], "advance");
}

#[test]
fn isolated_unit_regroups_with_friend_and_shares_radar_contacts() {
    use digitalrust_simulation::Observation;
    use serde_json::json;
    let (_, mut scenario) = fixture("ground");
    for e in scenario
        .entities
        .iter_mut()
        .filter(|e| e.kind == "GroundUnit")
    {
        e.properties.insert("destroyed".into(), json!(true));
    }
    let set = |entities: &mut [digitalrust_simulation::Entity], id: &str, x: i64, y: i64| {
        let e = entities.iter_mut().find(|e| e.id == id).unwrap();
        e.properties.insert("destroyed".into(), json!(false));
        e.properties.insert("x".into(), json!(x));
        e.properties.insert("y".into(), json!(y));
    };
    // red-0 at (1, 1) sees friend red-1 at (1, 5) on radar=5, outside cohesion distance 2 -> regroups.
    set(&mut scenario.entities, "red-0", 1, 1);
    set(&mut scenario.entities, "red-1", 1, 5);
    let obs1 = Observation {
        entities: scenario.entities.clone(),
        tick: 1,
        co_located: vec![],
    };
    let mut red0 = scenario
        .entities
        .iter()
        .find(|e| e.id == "red-0")
        .unwrap()
        .clone();
    red0.beliefs = GroundBehaviour.observe(&red0, &obs1);
    assert_eq!(red0.beliefs["posture"], "regroup");
    assert_eq!(red0.beliefs["squad_mates"], json!([]));
    let action = GroundBehaviour
        .propose(&red0, &obs1, &scenario.goals, scenario.seed)
        .unwrap();
    assert_eq!(action.payload, json!({"dx": 0, "dy": 1}));

    // Once red-0 is at (1, 3) within cohesion distance 2 of red-1 at (1, 5), they form a squad.
    // Place blue-0 at (5, 7): outside red-0's radar (dist^2 = 16+16 = 32 > 25),
    // but inside red-1's radar (dist^2 = 16+4 = 20 <= 25). red-0 acknowledges shared_enemies and intercepts.
    set(&mut scenario.entities, "red-0", 1, 3);
    set(&mut scenario.entities, "blue-0", 5, 7);
    let obs2 = Observation {
        entities: scenario.entities.clone(),
        tick: 2,
        co_located: vec![],
    };
    let mut red0 = scenario
        .entities
        .iter()
        .find(|e| e.id == "red-0")
        .unwrap()
        .clone();
    red0.beliefs = GroundBehaviour.observe(&red0, &obs2);
    assert_eq!(red0.beliefs["squad_mates"], json!(["red-1"]));
    assert_eq!(red0.beliefs["squad_leader"], "red-0");
    assert_eq!(red0.beliefs["shared_enemies"][0]["id"], "blue-0");
    assert_eq!(red0.beliefs["posture"], "intercept");
    let action = GroundBehaviour
        .propose(&red0, &obs2, &scenario.goals, scenario.seed)
        .unwrap();
    assert_eq!(action.capability, "move");
    assert!(action.payload["dx"] == 1 || action.payload["dy"] == 1);
}

#[test]
fn red_bt_vs_blue_utility_runs_deterministically_and_compares_cleanly() {
    use groundsim::doctrine::{Doctrine, run_comparison};
    let (model, scenario) = fixture("ground");
    let a = run_comparison(
        &model,
        &scenario,
        Doctrine::BehaviourTree,
        Doctrine::Utility,
        5,
    )
    .unwrap();
    let b = run_comparison(
        &model,
        &scenario,
        Doctrine::BehaviourTree,
        Doctrine::Utility,
        5,
    )
    .unwrap();
    assert_eq!(a.red_wins, b.red_wins);
    assert_eq!(a.blue_wins, b.blue_wins);
    assert_eq!(a.total_ticks, b.total_ticks);
    assert_eq!(a.red_wins + a.blue_wins + a.draws, 5);
    assert!(a.red_shots > 0 && a.blue_shots > 0);
}

#[test]
fn c2sim_three_layer_metamodel_enforces_enums_sides_and_abstract_types() {
    use serde_json::json;
    let (model, mut scenario) = fixture("ground");
    assert!(model.is_subtype("GroundUnit", "MilitaryUnit"));
    assert!(model.is_subtype("GroundUnit", "ActorEntity"));
    assert!(model.is_subtype("GroundUnit", "Entity"));
    model.validate(&scenario).unwrap();

    // Invalid echelon enum value rejected
    scenario
        .entities
        .iter_mut()
        .find(|e| e.id == "red-0")
        .unwrap()
        .properties
        .insert("echelon".into(), json!("GALAXY"));
    assert!(
        model
            .validate(&scenario)
            .unwrap_err()
            .contains("invalid enum value")
    );

    // Wrong target type on side relationship rejected
    let (model, mut scenario) = fixture("ground");
    scenario
        .entities
        .iter_mut()
        .find(|e| e.id == "red-0")
        .unwrap()
        .relationships
        .insert("side".into(), vec!["red".into()]);
    assert!(
        model
            .validate(&scenario)
            .unwrap_err()
            .contains("expected ForceSide")
    );

    // Abstract MilitaryUnit cannot be instantiated directly
    let (model, mut scenario) = fixture("ground");
    scenario
        .entities
        .iter_mut()
        .find(|e| e.id == "red-0")
        .unwrap()
        .kind = "MilitaryUnit".into();
    assert!(model.validate(&scenario).unwrap_err().contains("abstract"));
}

#[test]
fn force_side_hostility_and_operational_status_govern_combat() {
    use digitalrust_simulation::{Action, Entity, Observation, World};
    use serde_json::json;
    use std::collections::BTreeMap;

    let (model, mut scenario) = fixture("ground");
    // Add a neutral ForceSide not listed in side-red's hostile_to.
    scenario.entities.push(Entity {
        id: "side-neutral".into(),
        kind: "ForceSide".into(),
        properties: BTreeMap::from([
            ("name".into(), json!("Neutral Observers")),
            ("hostility".into(), json!("NEUTRL")),
        ]),
        relationships: BTreeMap::new(),
        resources: BTreeMap::new(),
        capabilities: vec![],
        beliefs: BTreeMap::new(),
        intention: None,
    });
    // Move blue-0 onto side-neutral right next to red-0 at (2, 3).
    {
        let r = scenario.entities.iter_mut().find(|e| e.id == "red-0").unwrap();
        r.properties.insert("x".into(), json!(2));
        r.properties.insert("y".into(), json!(3));
    }
    {
        let b = scenario.entities.iter_mut().find(|e| e.id == "blue-0").unwrap();
        b.properties.insert("x".into(), json!(3));
        b.properties.insert("y".into(), json!(3));
        b.relationships
            .insert("side".into(), vec!["side-neutral".into()]);
    }
    model.validate(&scenario).unwrap();

    // GroundBehaviour must not treat neutral side as a hostile enemy.
    let obs = Observation {
        entities: scenario.entities.clone(),
        tick: 1,
        co_located: vec![],
    };
    let red0 = scenario.entities.iter().find(|e| e.id == "red-0").unwrap();
    let beliefs = GroundBehaviour.observe(red0, &obs);
    assert_eq!(beliefs["visible_enemies"], json!([]));

    // GroundRules must reject shooting a non-hostile ForceSide.
    let mut world = World {
        entities: scenario
            .entities
            .into_iter()
            .map(|e| (e.id.clone(), e))
            .collect(),
        goals: vec![],
        tick: 1,
    };
    let shoot_neutral = Action {
        actor: "red-0".into(),
        capability: "shoot".into(),
        payload: json!({"target": "blue-0"}),
    };
    assert!(GroundRules.apply(&mut world, shoot_neutral, 42).is_err());

    // A unit with operational_status == "NOP" cannot act even if destroyed == false.
    world
        .entities
        .get_mut("red-0")
        .unwrap()
        .properties
        .insert("operational_status".into(), json!("NOP"));
    assert!(!GroundBehaviour.can_act(&world.entities["red-0"]));
}

#[test]
fn objective_zone_control_is_balanced_and_capped_against_combat() {
    use digitalrust_simulation::{Rules, World};
    use serde_json::json;

    let (_, scenario) = fixture("ground");
    let mut world = World {
        entities: scenario
            .entities
            .into_iter()
            .map(|e| (e.id.clone(), e))
            .collect(),
        goals: vec![],
        tick: 1,
    };

    // Place 1 red unit and 1 blue unit inside zone (5, 5): contested tie awards 0 zone points.
    for (id, x, y) in [("red-0", 5, 5), ("blue-0", 5, 6)] {
        let u = world.entities.get_mut(id).unwrap();
        u.properties.insert("x".into(), json!(x));
        u.properties.insert("y".into(), json!(y));
    }
    let events = GroundRules.evaluate_goals(&mut world);
    assert!(
        !events.iter().any(|(kind, _, _)| kind == "zone.controlled"),
        "contested zone must not award control points"
    );
    assert_eq!(world.entities["red"].properties["score"], json!(0));

    // Move blue-0 outside zone radius so red-0 holds strict majority: awards +1/tick up to cap.
    // On 5v5, enemy combat value = 5 * (3 + 3) = 30, so zone cap = 50% = 15 points.
    world
        .entities
        .get_mut("blue-0")
        .unwrap()
        .properties
        .insert("x".into(), json!(9));
    for _ in 0..25 {
        GroundRules.evaluate_goals(&mut world);
    }
    assert_eq!(
        world.entities["red"].beliefs["zone_score"],
        json!(15),
        "zone control score must be capped at 50% of opposing combat value"
    );
    assert_eq!(world.entities["red"].properties["score"], json!(15));
    assert_eq!(world.entities["blue"].properties["score"], json!(0));
}
