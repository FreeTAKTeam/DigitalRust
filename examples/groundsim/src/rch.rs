//! Translate GroundSim positions to the shared RCH/REM marker wire format.
use crate::{geography::GeoGrid, unit_display_name};
use digitalrust_simulation::Event;
use r3akt_map_core::{
    MarkerDraft, MarkerRecord, Position, marker_wire, time::iso8601_from_unix_ms,
};
use serde_json::{Value, json};
use std::{
    collections::BTreeMap,
    time::{SystemTime, UNIX_EPOCH},
};
use uuid::Uuid;

pub struct MarkerMessage {
    pub fields: Vec<u8>,
    pub command_id: String,
    pub marker_id: String,
}
pub struct MarkerProjection {
    grid: GeoGrid,
    source: String,
    markers: BTreeMap<String, MarkerRecord>,
    sides: BTreeMap<String, String>,
    existing: Option<BTreeMap<String, String>>,
}
impl MarkerProjection {
    pub fn new(grid: GeoGrid, source: String) -> Result<Self, String> {
        if source.len() != 32 || !source.bytes().all(|c| c.is_ascii_hexdigit()) {
            return Err("source must be a 32-hex LXMF delivery destination".into());
        }
        Ok(Self {
            grid,
            source: source.to_ascii_lowercase(),
            markers: BTreeMap::new(),
            sides: BTreeMap::new(),
            existing: None,
        })
    }
    pub fn reuse_existing(&mut self, existing: BTreeMap<String, String>) -> Result<(), String> {
        let unique: std::collections::BTreeSet<_> = existing.values().collect();
        if existing.is_empty()
            || unique.len() != existing.len()
            || existing
                .values()
                .any(|id| id.len() != 32 || !id.bytes().all(|b| b.is_ascii_hexdigit()))
        {
            return Err("existing marker IDs must be distinct 32-character hex strings".into());
        }
        self.existing = Some(existing);
        Ok(())
    }
    pub fn apply(&mut self, event: &Event) -> Result<Option<MarkerMessage>, String> {
        if !event.synthetic_exercise {
            return Err("refusing non-synthetic event".into());
        }
        let id = match &event.entity_id {
            Some(id) => id,
            None => return Ok(None),
        };
        let now = i64::try_from(
            SystemTime::now()
                .duration_since(UNIX_EPOCH)
                .map_err(|e| e.to_string())?
                .as_millis(),
        )
        .map_err(|e| e.to_string())?;
        if event.event_type == "exercise.mecp" {
            let x = event.payload["x"].as_i64().ok_or("missing event x")?;
            let y = event.payload["y"].as_i64().ok_or("missing event y")?;
            let (lat, lon) = self.grid.cell_center(x, y)?;
            let command_id = format!("groundsim-{}", Uuid::new_v4().simple());
            let command = r3akt_profile_rch::MissionCommandEnvelope {
                command_id: command_id.clone(),
                source: r3akt_profile_rch::RchSource::new(&self.source),
                timestamp: iso8601_from_unix_ms(now),
                command_type: "mission.registry.log_entry.upsert".into(),
                args: json!({"content":event.payload["content"],"latitude":lat,"longitude":lon}),
                correlation_id: None,
                topics: Vec::new(),
            };
            let fields =
                r3akt_profile_rch::encode_commands(&[command]).map_err(|e| e.to_string())?;
            return Ok(Some(MarkerMessage {
                fields,
                command_id,
                marker_id: id.clone(),
            }));
        }
        if event.event_type == "entity.destroyed" {
            let (lat, lon) = self.grid.removal_position()?;
            let mut record = self
                .markers
                .get(id)
                .ok_or("destroyed unit has no marker")?
                .clone();
            record.move_to(Position::new(lat, lon).map_err(|e| e.to_string())?, now);
            if record.updated_ts_ms <= self.markers[id].updated_ts_ms {
                record.updated_ts_ms = self.markers[id].updated_ts_ms.saturating_add(1);
            }
            let command_id = format!("groundsim-{}", Uuid::new_v4().simple());
            let cmd = json!({"command_id":command_id,"command_type":"mission.marker.position.patch","timestamp":iso8601_from_unix_ms(record.updated_ts_ms),"source":{"rns_identity":self.source},"args":{"object_destination_hash":record.object_destination_hash,"lat":lat,"lon":lon}});
            let fields = marker_wire::encode_fields(
                "mission.marker.position.updated",
                &record,
                &self.source,
                Some(&json!([cmd])),
            )?;
            let marker_id = record.object_destination_hash.clone();
            self.markers.insert(id.clone(), record);
            return Ok(Some(MarkerMessage {
                fields,
                command_id,
                marker_id,
            }));
        }
        if event.event_type == "entity.created" && event.payload["kind"] == "ForceSide" {
            if let Some(hostility) = event.payload["properties"]["hostility"].as_str() {
                self.sides.insert(id.clone(), hostility.to_owned());
            }
            return Ok(None);
        }
        let (p, create) = match event.event_type.as_str() {
            "entity.created" if event.payload["kind"] == "GroundUnit" => {
                (&event.payload["properties"], true)
            }
            "entity.position" => (&event.payload, false),
            _ => return Ok(None),
        };
        let x = p["x"].as_i64().ok_or("missing x")?;
        let y = p["y"].as_i64().ok_or("missing y")?;
        let (lat, lon) = self.grid.cell_center(x, y)?;
        let position = Position::new(lat, lon).map_err(|e| e.to_string())?;
        let mut record = if create {
            if self.markers.contains_key(id) {
                return Err("duplicate initial unit".into());
            }
            let side_hostility = event.payload["relationships"]["side"]
                .as_array()
                .and_then(|arr| arr.first())
                .and_then(Value::as_str)
                .and_then(|side_id| self.sides.get(side_id))
                .map(String::as_str);
            let symbol = match side_hostility {
                Some("FR" | "AFR") => "friendly",
                Some("HO" | "AHO") => "hostile",
                Some("NEUTRL") => "neutral",
                Some("UNK" | "PENDNG" | "SUSPCT") => "unknown",
                _ => match p["team"].as_str() {
                    Some("blue") => "friendly",
                    Some("red") => "hostile",
                    _ => return Err("unknown unit side or team".into()),
                },
            };
            let object = match &self.existing {
                Some(ids) => ids
                    .get(id)
                    .ok_or("unit missing from existing marker IDs")?
                    .to_ascii_lowercase(),
                None => Uuid::new_v4().simple().to_string(),
            };
            MarkerRecord::create_with_id(
                MarkerDraft {
                    marker_type: symbol.into(),
                    symbol: symbol.into(),
                    name: unit_display_name(id),
                    category: "nato".into(),
                    position,
                    notes: Some("Synthetic GroundSim exercise".into()),
                    origin_rch: String::new(),
                },
                object.clone(),
                object,
                now,
            )
        } else {
            let mut record = self
                .markers
                .get(id)
                .ok_or("movement before initial unit")?
                .clone();
            record.move_to(position, now);
            record
        };
        // Ensure monotonic timestamps when two events arrive in one millisecond.
        if !create && record.updated_ts_ms <= self.markers[id].updated_ts_ms {
            record.updated_ts_ms = self.markers[id].updated_ts_ms.saturating_add(1);
        }
        let command_id = format!("groundsim-{}", Uuid::new_v4().simple());
        let ts = iso8601_from_unix_ms(record.updated_ts_ms);
        let (kind, cmds): (&str, Value) = if create && self.existing.is_none() {
            let cmd = json!({
                "command_id": command_id,
                "command_type": "mission.marker.create",
                "timestamp": ts,
                "source": {"rns_identity": self.source},
                "args": {
                    "object_destination_hash": record.object_destination_hash,
                    "marker_type": record.marker_type,
                    "symbol": record.symbol,
                    "name": record.name,
                    "category": record.category,
                    "lat": record.lat,
                    "lon": record.lon,
                    "notes": record.notes
                }
            });
            ("mission.marker.created", json!([cmd]))
        } else if create {
            let rename_id = format!("groundsim-{}", Uuid::new_v4().simple());
            let rename_cmd = json!({
                "command_id": rename_id,
                "command_type": "mission.marker.patch",
                "timestamp": ts,
                "source": {"rns_identity": self.source},
                "args": {
                    "object_destination_hash": record.object_destination_hash,
                    "name": record.name
                }
            });
            let move_cmd = json!({
                "command_id": command_id,
                "command_type": "mission.marker.position.patch",
                "timestamp": ts,
                "source": {"rns_identity": self.source},
                "args": {
                    "object_destination_hash": record.object_destination_hash,
                    "lat": record.lat,
                    "lon": record.lon
                }
            });
            ("mission.marker.updated", json!([rename_cmd, move_cmd]))
        } else {
            let cmd = json!({
                "command_id": command_id,
                "command_type": "mission.marker.position.patch",
                "timestamp": ts,
                "source": {"rns_identity": self.source},
                "args": {
                    "object_destination_hash": record.object_destination_hash,
                    "lat": record.lat,
                    "lon": record.lon
                }
            });
            ("mission.marker.position.updated", json!([cmd]))
        };
        let fields = marker_wire::encode_fields(kind, &record, &self.source, Some(&cmds))?;
        let marker_id = record.object_destination_hash.clone();
        self.markers.insert(id.clone(), record);
        Ok(Some(MarkerMessage {
            fields,
            command_id,
            marker_id,
        }))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn destruction_moves_same_marker_500km_and_emits_a_located_x03_command() {
        let grid = GeoGrid::new(43.967594, -66.090628, 100.0).unwrap();
        let mut projection =
            MarkerProjection::new(grid, "11223344556677889900aabbccddeeff".into()).unwrap();
        let mut event = Event {
            simulation_id: "sim".into(),
            entity_id: Some("blue-0".into()),
            event_type: "entity.created".into(),
            simulation_time_ms: 0,
            sequence: 1,
            synthetic_exercise: true,
            payload: json!({"kind":"GroundUnit","properties":{"team":"blue","x":1,"y":2}}),
        };
        let original = projection.apply(&event).unwrap().unwrap().marker_id;
        let created_ts = projection.markers["blue-0"].updated_ts_ms;
        event.event_type = "entity.destroyed".into();
        event.payload = json!({"x":1,"y":2});
        let moved = projection.apply(&event).unwrap().unwrap();
        assert!(projection.markers["blue-0"].updated_ts_ms > created_ts);
        let command = r3akt_map_core::msgpack::to_json(&moved.fields).unwrap();
        assert_eq!(moved.marker_id, original);
        assert_eq!(
            command["9"][0]["command_type"],
            "mission.marker.position.patch"
        );
        let pos = command["9"][0]["args"].clone();
        let origin = r3akt_map_core::Position::new(43.967594, -66.090628).unwrap();
        let removed = r3akt_map_core::Position::new(
            pos["lat"].as_f64().unwrap(),
            pos["lon"].as_f64().unwrap(),
        )
        .unwrap();
        let (distance, _) = r3akt_map_core::sensor_geometry::distance_and_bearing(origin, removed);
        assert!((distance - 500_000.0).abs() < 0.1);
        event.event_type = "exercise.mecp".into();
        event.payload = json!({"x":1,"y":2,"content":"MECP/3/X03 SIMULATED unit destroyed"});
        let report = projection.apply(&event).unwrap().unwrap();
        let commands = r3akt_profile_rch::decode_commands(&report.fields).unwrap();
        assert_eq!(
            commands[0].command_type,
            "mission.registry.log_entry.upsert"
        );
        assert_eq!(
            commands[0].args["content"],
            "MECP/3/X03 SIMULATED unit destroyed"
        );
        let (lat, lon) = grid.cell_center(1, 2).unwrap();
        assert_eq!(commands[0].args["latitude"], lat);
        assert_eq!(commands[0].args["longitude"], lon);
    }
    #[test]
    fn reuses_existing_marker_for_initial_position() {
        let mut p = MarkerProjection::new(
            GeoGrid::new(43.967594, -66.090628, 100.0).unwrap(),
            "11223344556677889900aabbccddeeff".into(),
        )
        .unwrap();
        p.reuse_existing(BTreeMap::from([(
            "blue-0".into(),
            "3965f7dbc69b4069adb55c69051f9455".into(),
        )]))
        .unwrap();
        let event = Event {
            simulation_id: "test".into(),
            entity_id: Some("blue-0".into()),
            event_type: "entity.created".into(),
            simulation_time_ms: 0,
            sequence: 1,
            synthetic_exercise: true,
            payload: json!({"kind":"GroundUnit","properties":{"team":"blue","x":1,"y":2}}),
        };
        let result = p.apply(&event).unwrap().unwrap();
        let fields = r3akt_map_core::msgpack::to_json(&result.fields).unwrap();
        assert_eq!(result.marker_id, "3965f7dbc69b4069adb55c69051f9455");
        assert_eq!(fields["9"][0]["command_type"], "mission.marker.patch");
        assert_eq!(fields["9"][0]["args"]["name"], "SIMBlue0");
        assert_eq!(
            fields["9"][1]["command_type"],
            "mission.marker.position.patch"
        );
        assert_eq!(
            fields["9"][1]["args"]["object_destination_hash"],
            result.marker_id
        );
    }
    #[test]
    fn uses_shared_marker_codec_and_keeps_the_marker_id_for_moves() {
        let mut projection = MarkerProjection::new(
            GeoGrid::new(43.967594, -66.090628, 100.0).unwrap(),
            "11223344556677889900aabbccddeeff".into(),
        )
        .unwrap();
        let mut event = Event {
            simulation_id: "test".into(),
            entity_id: Some("blue-0".into()),
            event_type: "entity.created".into(),
            simulation_time_ms: 0,
            sequence: 1,
            synthetic_exercise: true,
            payload: json!({"kind":"GroundUnit","properties":{"team":"blue","x":1,"y":2}}),
        };
        let created = projection.apply(&event).unwrap().unwrap();
        let fields = r3akt_map_core::msgpack::to_json(&created.fields).unwrap();
        assert_eq!(fields["9"][0]["command_type"], "mission.marker.create");
        assert_eq!(fields["9"][0]["args"]["symbol"], "friendly");
        assert_eq!(
            fields["9"][0]["args"]["object_destination_hash"],
            created.marker_id
        );
        assert!(fields.get("3").is_some() && fields.get("13").is_some());
        event.event_type = "entity.position".into();
        event.sequence = 2;
        event.payload = json!({"x":2,"y":2});
        let moved = projection.apply(&event).unwrap().unwrap();
        let fields = r3akt_map_core::msgpack::to_json(&moved.fields).unwrap();
        assert_eq!(
            fields["9"][0]["command_type"],
            "mission.marker.position.patch"
        );
        assert_eq!(
            fields["9"][0]["args"]["object_destination_hash"],
            created.marker_id
        );
        assert_eq!(moved.marker_id, created.marker_id);
        event.synthetic_exercise = false;
        assert!(projection.apply(&event).is_err());
    }

    #[test]
    fn maps_force_side_hostility_code_to_marker_symbol() {
        let mut projection = MarkerProjection::new(
            GeoGrid::new(43.967594, -66.090628, 100.0).unwrap(),
            "11223344556677889900aabbccddeeff".into(),
        )
        .unwrap();
        let side_event = Event {
            simulation_id: "test".into(),
            entity_id: Some("side-neutral".into()),
            event_type: "entity.created".into(),
            simulation_time_ms: 0,
            sequence: 1,
            synthetic_exercise: true,
            payload: json!({"kind":"ForceSide","properties":{"name":"Neutral","hostility":"NEUTRL"}}),
        };
        assert!(projection.apply(&side_event).unwrap().is_none());
        let unit_event = Event {
            simulation_id: "test".into(),
            entity_id: Some("obs-0".into()),
            event_type: "entity.created".into(),
            simulation_time_ms: 0,
            sequence: 2,
            synthetic_exercise: true,
            payload: json!({
                "kind":"GroundUnit",
                "properties":{"team":"other","x":1,"y":2},
                "relationships":{"side":["side-neutral"]}
            }),
        };
        let created = projection.apply(&unit_event).unwrap().unwrap();
        let fields = r3akt_map_core::msgpack::to_json(&created.fields).unwrap();
        assert_eq!(fields["9"][0]["args"]["symbol"], "neutral");
    }
}
