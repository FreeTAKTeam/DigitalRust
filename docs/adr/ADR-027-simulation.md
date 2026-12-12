# ADR-027: Metamodel-driven simulation proof of concept

- Date: 2026-12-11
- Last reviewed revision: 69ef99d
- Owner/approver: DigitalRust owner; approved 2026-12-11
- Decision status: Adopted
- Implementation status: Partial (local proof of concept; see [report](../simulation/README.md))

## Context

The requested GroundSim proof of concept needs reusable, domain-independent simulation, real-time execution and a second DAF-inspired domain. Synthetic exercise data must be distinguished and isolated. ADR-001 preserves the authoritative DAF model and the portable core; ADR-004 separates business events from telemetry; ADR-005 keeps Fabric and its transport at the consumer boundary. Issue #35 tracks qualification with RCH's existing Fabric adapters; [#195](https://github.com/DafrionTech/DigitalRust/issues/195) tracks simulation-specific delivery and load qualification.

## Decision

Keep a simulation library separate from the existing portable core. Model entities and scenario data externally; implement behaviours and rules outside the engine. Expose a replaceable execution boundary and encapsulate krABMaga 0.6.2 in an adapter; keep the authoritative state in the simulation. Put the reference domains and their behavior in applications, with no reverse dependency. Publish explicitly synthetic events using the existing Fabric event-broker envelope in an isolated exercise scope, without changing transport protocols. Runtime and event payload interfaces, including the behavior observation hook, per-agent belief map, transient intention and metric payload; direct dependencies on krABMaga 0.6.2, r3akt-event-broker 0.17.0, serde 1 and serde_json 1; and their transitive dependencies were approved by the owner on 2026-12-11. The broker adapter and GroundSim use tempfile 3 for tests. Serde and serde_json are already used elsewhere in the workspace. Fabric broker storage belongs in its adapter, not the portable core. A local broker is evidence of journal publication, not evidence of radio or mesh delivery. Durable observer checkpoints can pin a bounded journal after disconnect and eventually stop Fabric publication. After startup, the reference app reports a publication failure and continues in console-only mode; subsequent events are not delivered to Fabric. Short local disconnect tests do not qualify indefinite Fabric delivery.

## Alternatives and consequences

- A bespoke scheduler avoids krABMaga's transitive dependencies but does not satisfy the requested engine evaluation; retain a replaceable boundary.
- Using only the in-process DigitalRust event bus would not demonstrate publication through Fabric. A broker journal demonstrates Fabric's event contract but alone is not a live RCH/Reticulum network.
- Adding GroundSim concepts to the generic runtime would make migration harder and invalidate the second-domain test.
- A full DAF model, production simulation infrastructure, replay and realistic interactions are outside this proof of concept.

## Evidence and outstanding decisions

Record commands, actual results and remaining gaps in the simulation documentation. Unit tests do not establish certification, real-peer delivery, production safety, or determinism outside controlled inputs. The owner approved the decision, interfaces and dependencies on 2026-12-11. Implementation remains partial; the open qualification work is tracked in #195.

## Change history

- 2026-12-11: Owner approved adoption of ADR-027, including the stated interfaces and dependencies. Implementation status remains Partial; no verification or certification status changed.

## Proposed geographic observation and RCH integration (owner review pending)

The owner requested real-coordinate, 100-metre square movement displayed on the existing RCH map via Fabric, with abstract game fighting. A local prototype projects integer cell centres using a bounded spherical projection in GroundSim's consumer code and prints synthetic `simulation.geographic_position` records derived from the local exercise journal. The origin and size are supplied by the operator; the user's example origin is 43.967594, -66.090628. This proposed diagnostic output interface is not an adopted RCH wire contract. The separate experimental sender uses the existing RCH marker wire contract. The owner requested game-only radar, weapon range, shield, hit probability, damage and per-round initiative; the example implements those as domain-owned properties and rules, with seeded hit rolls resolved inside `Rules::apply` rather than stored on entities. Destruction produces a synthetic X03 log entry and moves the marker 500 km away as requested. The simulation behaviour, rules, metamodel and Fabric observer interfaces gain default eligibility, ordering, `uses_co_located`, `begin_round`, `Rules::apply(..., seed)`, `Metamodel::validate_world`, and `Observer::fetch_unacked`/`ack`; those interface changes are proposed for review. The proposed reference sender and geographic projection are gated behind the optional `rch-live` Cargo feature on `groundsim` using `r3akt-map-core` pinned to RCH revision `e806f43`, `lxmf-sdk` pinned to `df144171`, `r3akt-profile-rch` pinned to RCH `e806f43` (plus `uuid` and `base64`); these new direct dependencies and their transitives require owner review.

Before treating remote delivery as qualified, review the transport, exercise authorization and isolation, marker lifecycle, recovery/order, and projection accuracy with the RCH owner. The existing RCH durable inbox rejects unknown required event types, and ordinary RCH markers are not isolated merely by labeling them synthetic. Preserve the existing Fabric and RCH wire contracts; do not inject the prototype event into the operational inbox. On 2026-12-11, one exercise run reached the user-confirmed exercise-only RCH over Reticulum TCP: its returned marker events confirmed 10 creations and 49 position updates. A later run returned six X03 log-entry and six 500 km marker-move confirmations. The user did not see timely map changes; inspected RCH UI code polls markers every 60 seconds, but the deployed UI version was not established. These exercises do not qualify mesh/radio delivery, rendered display, recovery, load, or operational use.
