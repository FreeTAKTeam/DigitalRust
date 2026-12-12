use std::{
    fs,
    process::{Child, Command, ExitStatus, Stdio},
    thread,
    time::{Duration, Instant},
};

struct Managed(Child);
impl Drop for Managed {
    fn drop(&mut self) {
        if self.0.try_wait().ok().flatten().is_none() {
            let _ = self.0.kill();
            let _ = self.0.wait();
        }
    }
}

fn wait_for_exit(child: &mut Child, timeout: Duration) -> ExitStatus {
    let deadline = Instant::now() + timeout;
    loop {
        if let Some(status) = child.try_wait().unwrap() {
            return status;
        }
        if Instant::now() >= deadline {
            child.kill().unwrap();
            child.wait().unwrap();
            panic!("process did not stop within {timeout:?}");
        }
        thread::sleep(Duration::from_millis(50));
    }
}

#[test]
fn real_time_simulation_survives_observer_disconnect() {
    let dir = tempfile::tempdir().unwrap();
    let journal = dir.path().join("exercise.sqlite");
    let producer_log = dir.path().join("producer.jsonl");
    let producer_out = fs::File::create(&producer_log).unwrap();
    let producer_err = fs::File::create(dir.path().join("producer.err")).unwrap();
    let start = Instant::now();
    let mut producer = Managed(
        Command::new(env!("CARGO_BIN_EXE_groundsim"))
            .args([
                "--journal",
                journal.to_str().unwrap(),
                "--run-id",
                "live-disconnect",
            ])
            .stdin(Stdio::null())
            .stdout(producer_out)
            .stderr(producer_err)
            .spawn()
            .unwrap(),
    );
    let ready_deadline = Instant::now() + Duration::from_secs(10);
    loop {
        if fs::read_to_string(&producer_log)
            .unwrap()
            .contains("simulation.started")
        {
            break;
        }
        if Instant::now() >= ready_deadline || producer.0.try_wait().unwrap().is_some() {
            let _ = producer.0.kill();
            let _ = producer.0.wait();
            panic!("producer failed to publish startup");
        }
        thread::sleep(Duration::from_millis(50));
    }
    let observer_out = fs::File::create(dir.path().join("observer.jsonl")).unwrap();
    let mut observer = Managed(
        Command::new(env!("CARGO_BIN_EXE_observe"))
            .arg(&journal)
            .arg("live-disconnect")
            .stdout(observer_out)
            .stderr(Stdio::null())
            .spawn()
            .unwrap(),
    );
    thread::sleep(Duration::from_millis(3200));
    assert!(
        observer.0.try_wait().unwrap().is_none(),
        "observer exited before disconnect"
    );
    observer.0.kill().unwrap();
    observer.0.wait().unwrap();
    assert!(
        !fs::read_to_string(dir.path().join("observer.jsonl"))
            .unwrap()
            .is_empty(),
        "observer received no events before disconnect"
    );
    assert!(
        producer.0.try_wait().unwrap().is_none(),
        "simulation ended before disconnect"
    );
    let status = wait_for_exit(&mut producer.0, Duration::from_secs(30));
    let elapsed = start.elapsed();
    assert!(
        status.success(),
        "{}",
        fs::read_to_string(dir.path().join("producer.err")).unwrap()
    );
    let events: Vec<serde_json::Value> = fs::read_to_string(&producer_log)
        .unwrap()
        .lines()
        .map(|line| serde_json::from_str(line).unwrap())
        .collect();
    assert!(
        events
            .iter()
            .filter(|e| e["event_type"] == "entity.created" && e["payload"]["kind"] == "GroundUnit")
            .count()
            == 10
    );
    assert!(events.iter().any(|e| e["event_type"] == "interaction.shot"
        && e["simulation_time_ms"].as_u64().unwrap() >= 4000));
    let simulated = Duration::from_millis(
        events.last().unwrap()["simulation_time_ms"]
            .as_u64()
            .unwrap(),
    );
    assert!(
        elapsed + Duration::from_millis(200) >= simulated,
        "simulation advanced faster than real time: {elapsed:?} for {simulated:?}"
    );
    assert_eq!(events.last().unwrap()["event_type"], "simulation.stopped");
    let later = Command::new(env!("CARGO_BIN_EXE_observe"))
        .arg(&journal)
        .arg("live-disconnect")
        .output()
        .unwrap();
    assert!(
        later.status.success(),
        "{}",
        String::from_utf8_lossy(&later.stderr)
    );
    let tail: Vec<serde_json::Value> = String::from_utf8(later.stdout)
        .unwrap()
        .lines()
        .map(|line| serde_json::from_str(line).unwrap())
        .collect();
    assert!(!tail.is_empty());
    assert_eq!(tail.last().unwrap()["event_type"], "simulation.stopped");
}

#[test]
fn closed_console_pipe_does_not_stop_the_simulation() {
    let dir = tempfile::tempdir().unwrap();
    for mode in ["console", "fabric"] {
        let mut command = Command::new(env!("CARGO_BIN_EXE_groundsim"));
        command.arg("--fast");
        if mode == "console" {
            command.arg("--console-only");
        } else {
            command
                .arg("--journal")
                .arg(dir.path().join("closed-pipe.sqlite"))
                .arg("--run-id")
                .arg("closed-pipe");
        }
        let mut child = Managed(
            command
                .stdin(Stdio::null())
                .stdout(Stdio::piped())
                .stderr(Stdio::piped())
                .spawn()
                .unwrap(),
        );
        drop(child.0.stdout.take());
        drop(child.0.stderr.take());
        assert!(
            wait_for_exit(&mut child.0, Duration::from_secs(30)).success(),
            "{mode} stopped after console closed"
        );
    }
}
