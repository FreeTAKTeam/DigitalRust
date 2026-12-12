//! Project a synthetic Fabric journal into geographic positions on stdout.
use digitalrust_simulation_fabric::Observer;
use groundsim::geography::GeoGrid;
use std::{
    env,
    io::{self, Write},
    thread,
    time::Duration,
};

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let args: Vec<_> = env::args().skip(1).collect();
    if args.len() != 5 {
        return Err("usage: geoposition JOURNAL RUN_ID LAT LON CELL_METRES".into());
    }
    let grid = GeoGrid::new(args[2].parse()?, args[3].parse()?, args[4].parse()?)?;
    let mut observer = Observer::open(&args[0], &args[1], &format!("geo-{}", std::process::id()))?;
    eprintln!("geographic observer ready");
    let mut expected = 1;
    loop {
        let batch = observer.fetch_unacked()?;
        if batch.is_empty() {
            thread::sleep(Duration::from_millis(100));
            continue;
        }
        let mut stopped = false;
        let mut next_expected = expected;
        for event in &batch.events {
            if event.sequence != next_expected {
                return Err(format!(
                    "missing simulation events: expected sequence {next_expected}, received {}",
                    event.sequence
                )
                .into());
            }
            next_expected += 1;
            if event.event_type == "simulation.stopped" {
                stopped = true;
            }
            let p = &event.payload;
            let pos = match event.event_type.as_str() {
                "entity.created" if p["kind"] == "GroundUnit" => Some((&p["properties"], true)),
                "entity.position" => Some((p, false)),
                _ => None,
            };
            if let Some((p, created)) = pos {
                let x = p["x"].as_i64().ok_or("missing x")?;
                let y = p["y"].as_i64().ok_or("missing y")?;
                let (lat, lon) = grid.cell_center(x, y)?;
                let team = if created {
                    p["team"].as_str().map(str::to_owned)
                } else {
                    None
                };
                let mut out = event.clone();
                out.event_type = "simulation.geographic_position".into();
                out.payload = serde_json::json!({"x":x,"y":y,"lat":lat,"lon":lon,"team":team,"cell_metres":args[4].parse::<f64>()?,"initial":created});
                println!("{}", serde_json::to_string(&out)?);
                io::stdout().flush()?;
            }
        }
        observer.ack(batch)?;
        expected = next_expected;
        if stopped {
            return Ok(());
        }
    }
}
