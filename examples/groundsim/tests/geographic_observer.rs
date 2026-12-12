use std::{
    io::{BufRead, BufReader},
    process::{Command, Stdio},
};

#[test]
fn projects_initial_and_moving_positions_from_the_fabric_journal() {
    let dir = tempfile::tempdir().unwrap();
    let journal = dir.path().join("exercise.sqlite");
    let mut observer = Command::new(env!("CARGO_BIN_EXE_geoposition"))
        .args([
            journal.to_str().unwrap(),
            "exercise",
            "43.967594",
            "-66.090628",
            "100",
        ])
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .unwrap();
    let mut ready = String::new();
    BufReader::new(observer.stderr.take().unwrap())
        .read_line(&mut ready)
        .unwrap();
    assert!(ready.contains("ready"));
    let simulation = Command::new(env!("CARGO_BIN_EXE_groundsim"))
        .args([
            "--fast",
            "--journal",
            journal.to_str().unwrap(),
            "--run-id",
            "exercise",
        ])
        .stdout(Stdio::null())
        .output()
        .unwrap();
    assert!(
        simulation.status.success(),
        "{}",
        String::from_utf8_lossy(&simulation.stderr)
    );
    let output = observer.wait_with_output().unwrap();
    assert!(output.status.success());
    let positions: Vec<serde_json::Value> = String::from_utf8(output.stdout)
        .unwrap()
        .lines()
        .map(|line| serde_json::from_str(line).unwrap())
        .collect();
    assert_eq!(
        positions
            .iter()
            .filter(|e| e["payload"]["initial"] == true)
            .count(),
        10
    );
    assert!(positions.iter().any(|e| e["payload"]["initial"] == false));
    assert!(
        positions.iter().all(|e| e["synthetic_exercise"] == true
            && e["event_type"] == "simulation.geographic_position")
    );
    let first = positions
        .iter()
        .find(|e| e["entity_id"] == "blue-0")
        .unwrap();
    let (expected_lat, expected_lon) = groundsim::geography::GeoGrid::new(43.967594, -66.090628, 100.0)
        .unwrap()
        .cell_center(9, 3)
        .unwrap();
    assert!((first["payload"]["lat"].as_f64().unwrap() - expected_lat).abs() < 0.000001);
    assert!((first["payload"]["lon"].as_f64().unwrap() - expected_lon).abs() < 0.000001);
}
