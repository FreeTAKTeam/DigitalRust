//! Exercise-only Fabric sender using the shared RCH marker codec and Fabric SDK.
use base64::{Engine as _, engine::general_purpose::STANDARD};
use digitalrust_simulation_fabric::Observer;
use groundsim::{geography::GeoGrid, rch::MarkerProjection};
use lxmf_sdk::{
    Client, DeliveryState, LxmfSdk, LxmfSdkIdentity, SdkConfig, SendRequest, StartRequest,
    ZmqPipelineBackendClient, ZmqPipelineBackendConfig,
};
use serde_json::json;
use std::{
    env, thread,
    time::{Duration, Instant},
};
fn main() -> Result<(), Box<dyn std::error::Error>> {
    let raw_args: Vec<String> = env::args().skip(1).collect();
    let mut args = Vec::new();
    let mut pace_ms: u64 = 0;
    let mut i = 0;
    while i < raw_args.len() {
        if raw_args[i] == "--pace-ms" {
            let val = raw_args
                .get(i + 1)
                .ok_or("--pace-ms needs a millisecond value")?;
            pace_ms = val
                .parse::<u64>()
                .map_err(|_| "--pace-ms must be a non-negative integer")?;
            i += 2;
        } else {
            args.push(raw_args[i].clone());
            i += 1;
        }
    }
    if args.len() != 8 {
        return Err("usage: rch_marker_sender [--pace-ms MS] JOURNAL RUN_ID LAT LON CELL_METRES ZMQ_ENDPOINT SOURCE RCH_DESTINATION".into());
    }
    let pace = Duration::from_millis(pace_ms);
    let mut last_sent: Option<Instant> = None;
    let source = args[6].to_ascii_lowercase();
    let destination = args[7].to_ascii_lowercase();
    if destination.len() != 32 || !destination.bytes().all(|c| c.is_ascii_hexdigit()) {
        return Err("RCH destination must be 32 hex characters".into());
    }
    let mut projection = MarkerProjection::new(
        GeoGrid::new(args[2].parse()?, args[3].parse()?, args[4].parse()?)?,
        source.clone(),
    )?;
    if let Ok(path) = env::var("GROUNDSIM_MARKERS_FILE") {
        let ids = serde_json::from_slice(&std::fs::read(path)?)?;
        projection.reuse_existing(ids)?;
    }
    let client = Client::new(ZmqPipelineBackendClient::new(
        ZmqPipelineBackendConfig::local(&args[5]),
    )?);
    client.start(
        StartRequest::new(SdkConfig::desktop_local_default()).with_requested_capabilities([
            "sdk.capability.identity_multi",
            "sdk.capability.identity_import_export",
        ]),
    )?;
    let identity_file = env::var("GROUNDSIM_IDENTITY_FILE").map_err(
        |_| "GROUNDSIM_IDENTITY_FILE must point to the registered Fabric private identity",
    )?;
    let key = std::fs::read(identity_file).map_err(|_| "cannot read Fabric identity file")?;
    let identity = client
        .identity_import(lxmf_sdk::domain::IdentityImportRequest {
            bundle_base64: STANDARD.encode(key),
            passphrase: None,
            display_name: Some("GroundSim Exercise".into()),
            capabilities: Vec::new(),
            metadata: Default::default(),
            extensions: Default::default(),
        })
        .map_err(|_| "Fabric identity import failed")?;
    if identity
        .delivery_destination
        .as_deref()
        .map(str::to_ascii_lowercase)
        .as_deref()
        != Some(source.as_str())
    {
        return Err("the identity file does not match SOURCE".into());
    }
    let mut observer = Observer::open(&args[0], &args[1], &format!("rch-{}", std::process::id()))?;
    eprintln!("RCH marker sender ready; a queued message does not prove RCH accepted it");
    let mut expected = 1;
    loop {
        let batch = observer.fetch_unacked()?;
        if batch.is_empty() {
            thread::sleep(Duration::from_millis(100));
            continue;
        }
        let mut messages = Vec::new();
        let mut stopped = false;
        let mut next_expected = expected;
        for event in &batch.events {
            if event.sequence != next_expected {
                return Err(format!(
                    "journal gap: expected {next_expected}, received {}",
                    event.sequence
                )
                .into());
            }
            next_expected += 1;
            if event.event_type == "simulation.stopped" {
                stopped = true;
            }
            if let Some(message) = projection.apply(event)? {
                messages.push(message);
            }
        }
        if !messages.is_empty() {
            const MAX_ATTEMPTS: usize = 3;
            const MAX_IN_FLIGHT: usize = 4;
            let mut pending = messages;
            for attempt in 1..=MAX_ATTEMPTS {
                let mut failed = Vec::new();
                let mut queue = pending.into_iter().peekable();
                let mut in_flight: Vec<(groundsim::rch::MarkerMessage, lxmf_sdk::MessageId, Instant)> =
                    Vec::with_capacity(MAX_IN_FLIGHT);
                loop {
                    // Send the next queued message when a pipeline slot is free and pacing allows.
                    while in_flight.len() < MAX_IN_FLIGHT
                        && queue.peek().is_some()
                        && last_sent.is_none_or(|prev| prev.elapsed() >= pace)
                    {
                        let message = queue.next().expect("peeked Some");
                        let payload = json!({"content":"SIMULATED GroundSim marker", "fields":{"_lxmf_fields_msgpack_b64":STANDARD.encode(&message.fields)}});
                        let idempotency = format!("{}-a{attempt}", message.command_id);
                        let request =
                            SendRequest::new(source.clone(), destination.clone(), payload)
                                .with_correlation_id(message.command_id.clone())
                                .with_idempotency_key(idempotency)
                                .with_delivery_method("direct")
                                .with_ttl_ms(60_000)
                                .with_try_propagation_on_fail(false);
                        let message_id = client.send(request)?;
                        let now = Instant::now();
                        last_sent = Some(now);
                        eprintln!(
                            "queued marker {} as message {}",
                            message.marker_id, message_id.0
                        );
                        in_flight.push((message, message_id, now));
                    }
                    if in_flight.is_empty() && queue.peek().is_none() {
                        break;
                    }
                    let mut still_waiting = Vec::new();
                    for (message, message_id, sent_at) in in_flight {
                        if let Some(status) = client.status(message_id.clone())?
                            && status.terminal
                        {
                            if status.state != DeliveryState::Delivered {
                                eprintln!(
                                    "marker {} transport failed on attempt {attempt}: {:?} {:?}",
                                    message.marker_id, status.state, status.reason_code
                                );
                                failed.push(message);
                            }
                        } else if sent_at.elapsed() >= Duration::from_secs(30) {
                            eprintln!(
                                "marker {} delivery receipt timed out on attempt {attempt}",
                                message.marker_id
                            );
                            failed.push(message);
                        } else {
                            still_waiting.push((message, message_id, sent_at));
                        }
                    }
                    in_flight = still_waiting;
                    if in_flight.is_empty() && queue.peek().is_none() {
                        break;
                    }
                    thread::sleep(Duration::from_millis(50));
                }
                if failed.is_empty() {
                    break;
                }
                if attempt == MAX_ATTEMPTS {
                    return Err(format!(
                        "{} marker(s) failed delivery after {MAX_ATTEMPTS} attempts; batch left unacknowledged",
                        failed.len()
                    )
                    .into());
                }
                pending = failed;
                thread::sleep(Duration::from_millis(1000));
            }
        }
        observer.ack(batch)?;
        expected = next_expected;
        if stopped {
            return Ok(());
        }
    }
}
