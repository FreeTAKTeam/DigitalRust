# ADR-028: Layered C2SIM-Aligned Simulation Metamodel

- Date: 2026-12-11
- Last reviewed revision: `corvo/groundsim-live`
- Owner/approver: DigitalRust owner; approved 2026-12-11
- Decision status: Adopted
- Implementation status: Implemented (local reference profile and unit/integration tests; not SISO C2SIM certification)

## Context

[ADR-027](ADR-027-simulation.md) established `digitalrust-simulation` as a domain-independent simulation library with external JSON metamodels. The initial metamodel format supported only flat types, untyped relationship lists, and primitive integer bounds. Aligning the simulation metamodel with C2SIM Core (`SISO-STD-019-2020`, `C2SIM_v1.0.0.rdf`) and SMX (`C2SIM_SMX_v1.0.0.rdf`)—while preserving domain independence for future DAF and Dafrion enterprise simulations—requires layered metamodel composition, inheritance, enumerations, typed relationships with cardinalities, and external semantic URI traceability.

## Decision

1. **Extend `digitalrust-simulation::Metamodel` with backwards-compatible generic capabilities (no new dependencies, no OWL reasoner):**
   - Versioning and namespaces: optional `id`, `version`, `namespace`, and `prefixes`.
   - Inheritance and abstraction: optional `extends` (single parent, cycle-checked) and `abstract` flag (preventing direct instantiation).
   - Controlled vocabularies: named `enums` table and `enum` / inline `values` validation on string properties.
   - Typed relationships: structured `RelationshipDef { target, min, max, semantic_uri }` alongside legacy plain-name arrays (`["group"]`), enforcing target subtype compatibility and cardinalities.
   - Classification vs. runtime state separation: optional `mutability: "descriptor" | "state"` enforced by `Metamodel::validate_transition(&before, &after)` so static descriptors cannot be mutated during simulation ticks.
   - Traceability and composition: optional `semantic_uri` on types, properties, and relationships, and `Metamodel::compose(&[...])` to compose ordered metamodel layers.
2. **Adopt a three-layer metamodel architecture:**
   - **Layer 1 (`docs/simulation/c2sim-core-layer.json`):** Domain-independent, DAF-reusable concepts inspired by C2SIM Core (`Entity`, `ActorEntity`, `CollectiveEntity`, `Organization`, `Resource`). Contains zero military terminology.
   - **Layer 2 (`docs/simulation/c2sim-smx-profile.json`):** Military domain classification profile inspired by C2SIM SMX (`ForceSide`, `MilitaryOrganization`, `MilitaryUnit`, `HostilityStatusCode`, `EchelonCode`, `UnitOperationalStatusCode`) with explicit C2SIM/SMX ontology URIs.
   - **Layer 3 (`examples/groundsim/data/ground-metamodel.json`):** Fictional GroundSim game extension (`GroundUnit <: MilitaryUnit`, `Group <: CollectiveEntity`, `GameZone`, `Environment`, `Position`, `GameResource`). Keeps `destroyed: bool` alongside `operational_status` (`OPR` / `MOPS` / `NOP`) for observer/RCH backwards compatibility.
3. **Keep Dafrion strictly design-time:** Dafrion's existing RDF/OWL tooling (`oxrdfxml`, `dafrion-store-rdf`, `dafrion-metamodel`) may author, visualize, and export profiles, but Dafrion is never a runtime dependency of `digitalrust-simulation`.

## Alternatives and consequences

- **Embedding an OWL reasoner:** Rejected; adds heavy dependencies and non-deterministic/complex runtime semantics not needed for bounded scenario validation.
- **Putting military concepts into `digitalrust-simulation`:** Rejected; violates ADR-001 and ADR-027 and breaks reusability for DAF enterprise simulations.
- **Replacing `destroyed: bool` immediately:** Deferred; keeping both `operational_status` and `destroyed` preserves existing RCH/observer compatibility during migration.

## Evidence and outstanding decisions

- Reference ontologies verified from `OpenC2SIM/C2SIMArtifacts` (MIT license): `C2SIM_v1.0.0.rdf`, `C2SIM_SMX_v1.0.0.rdf`, `C2SIM_LOX_v1.0.0.rdf`.
- Detailed gap analysis, UML diagrams, URI mapping, migration guide, and DAF/Dafrion applicability report live in [c2sim-alignment.md](../simulation/c2sim-alignment.md) and [c2sim-uri-mapping.json](../simulation/c2sim-uri-mapping.json).
- This is C2SIM-aligned profile reuse, not SISO-STD-019/020 compliance certification.

## Change history

- 2026-12-11: Owner approved ADR-028 capabilities, 3-layer profile, and `operational_status` + `destroyed` compatibility strategy; implemented and verified with unit/integration tests and Clippy.
