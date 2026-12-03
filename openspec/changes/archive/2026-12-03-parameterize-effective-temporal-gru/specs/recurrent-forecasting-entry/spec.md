## ADDED Requirements

### Requirement: Parameterized T006 GRU plans
The staged entry SHALL support frozen v5 `count/GRU` plans for `r0`, `region`, and `r1`. Plans SHALL bind the allowlisted learning rates, target epoch, diagnostics, tail interval, protocol lineage and normalized identity. Rates SHALL come from `{1e-4, 3e-4, 1e-3, 3e-3, 1e-2}`, with target epochs 200–1200. Formal plans SHALL require the research binding, fresh preflight and existing cost/resource gates. V1-v4 identities and readers SHALL remain compatible.

#### Scenario: A valid T006 plan selects a supported granularity and budget
- **WHEN** a v5 plan declares `r0`, `region`, or `r1`, count mode, GRU, allowlisted learning-rate candidates, and a target epoch from 200 through 1200 with valid diagnostic and tail boundaries
- **THEN** the entry resolves and freezes a canonical plan snapshot/hash and carries it through fitting, selection, diagnostics, recovery, and reporting

#### Scenario: A v5 plan is outside its accepted range
- **WHEN** a v5 plan names another granularity or model, an unsupported mode or learning rate, an out-of-range epoch target, malformed diagnostics, or an invalid tail interval
- **THEN** the entry rejects it before output reservation or worker launch and preserves existing evidence

#### Scenario: A historical profile is invoked
- **WHEN** a caller invokes an existing v1-v4 plan, CLI path, or saved artifact
- **THEN** the entry retains the historical identity, scope, serialized behavior, and compatibility checks without relabeling it as v5

### Requirement: Same-condition trajectories can extend to a higher epoch target
The entry SHALL continue an interrupted or completed v5 trajectory to a strictly higher epoch target in a new child run. It SHALL inherit training, optimizer, RNG, history, best-checkpoint, data, split, source, environment, protocol and billing state, using the same ledger while preserving the parent. Only the target epoch and its derived diagnostics/tail endpoints may differ. Continuation SHALL NOT count as a new seed or independent initialization.

#### Scenario: A completed trajectory is explicitly extended
- **WHEN** a compatible v5 parent completed at epoch 400 and the caller requests continuation to a valid higher target such as 600 with the same remaining training conditions
- **THEN** the child starts from the parent's last complete training state, retains optimizer/RNG/history and cost lineage, records parent and target plan identities, and trains only the additional epochs

#### Scenario: An interrupted trajectory is resumed
- **WHEN** a v5 parent stopped between complete epoch boundaries and the caller requests continuation to the same or a higher target
- **THEN** the child resumes from the last complete checkpoint with matching optimizer/RNG/window state and retains all replayed and newly incurred time in the original ledger

#### Scenario: A continuation changes another effective condition
- **WHEN** the requested child changes data contents or keys, split, model, seed, learning rate, optimizer controls, preprocessing, protocol ancestry, software source, environment, ledger, or any plan field besides the higher target and its derived diagnostics/tail boundaries
- **THEN** the entry rejects continuation before reserving a child run and leaves the parent and ledger intact

#### Scenario: A target does not increase or parent billing is unverifiable
- **WHEN** the requested target is not greater than the parent target, or parent billing contains a running, missing, incomplete, or replaced ledger entry
- **THEN** the entry refuses continuation without resetting cost or changing parent evidence

### Requirement: Continued candidates retain comparable selection and readiness identity
Selection and readiness SHALL bind target epoch, plan, continuation lineage, data, protocol, environment and ledger. Candidates SHALL reach the compared target. A cohort SHALL use one declared fresh or continuation policy, and cost-paused runs SHALL remain incomplete. Existing validation selection, tie, a/b, readiness, test-isolation and reporting gates SHALL remain unchanged.

#### Scenario: Candidates follow one declared continuation policy
- **WHEN** the plan's learning-rate candidates are each complete at the same target under the same declared fresh or continuation policy
- **THEN** selection compares their validation original-unit MSE under the existing tie rule and records the complete parent lineage where continued

#### Scenario: Fresh and continued candidates are mixed
- **WHEN** a candidate set combines a continuation trajectory with a fresh trajectory in a way not declared by the frozen plan
- **THEN** selection rejects the mixed cohort and readiness remains incomplete without reading test observations

#### Scenario: A candidate stopped by a cost gate is supplied
- **WHEN** a selection or readiness request includes a candidate that did not reach its declared target epoch
- **THEN** it reports the candidate as incomplete and does not use it as a complete selection or readiness result

### Requirement: Formal resume resolves model identity from its request or parent
The public resume command SHALL define or safely inherit the model identity before formal scope validation. If a caller provides `--model`, it SHALL match the validated parent configuration. Formal region resume SHALL pass through the public CLI, preflight, protocol/data/source/environment validation, and inherited ledger checks without accessing an undefined parser attribute.

#### Scenario: Formal region parent supplies the model
- **WHEN** a formal region resume command omits an optional model argument and supplies a valid GRU parent
- **THEN** the command resolves GRU from the parent, performs normal preflight and recovery checks, and does not raise `AttributeError`

#### Scenario: Resume model conflicts with parent
- **WHEN** a resume request explicitly names a model that differs from the validated parent plan
- **THEN** it rejects the request before output reservation and preserves parent artifacts and ledger entries

#### Scenario: Historical parent or incompatible region parent is supplied
- **WHEN** formal resume receives an unsupported historical profile, wrong dataset/model, changed source, or mismatched protocol/ledger identity
- **THEN** it returns a specific non-success through the public CLI without creating a child or altering the parent

### Requirement: V5 supports opt-in CUDA with a bound execution environment
The entry SHALL default to CPU and allow explicit CUDA execution only for a resolved v5 GRU plan. CUDA execution SHALL use deterministic float32, a usable-device preflight, and device and library provenance. A new CUDA block SHALL use fresh run identities and cost samples within the original ledger budget. Recovery, selection, readiness and device-bound reporting SHALL require compatible execution identities.

#### Scenario: A compatible CUDA device is explicitly selected
- **WHEN** a new v5 fit requests CUDA and an actual CUDA operation succeeds in preflight
- **THEN** the fit initializes from its registered seed on the selected device, records the CUDA device and PyTorch/CUDA build, and trains in float32 under the existing cost, resource and validation gates

#### Scenario: CUDA is unavailable or incompatible
- **WHEN** a v5 request selects CUDA and the installed build cannot execute a CUDA operation on the selected device
- **THEN** preflight reports the device failure before output reservation or worker launch

#### Scenario: A CUDA run resumes in its original environment
- **WHEN** a CUDA child inherits or explicitly selects its parent's device in a matching environment
- **THEN** recovery restores the parent model, optimizer and selected-device RNG state and retains the run and ledger lineage

#### Scenario: Saved evidence has an incompatible execution identity
- **WHEN** a resume overrides the parent device, a recovered or report device environment differs from the recorded fit, or selection or a/b readiness mixes CPU and CUDA evidence or incompatible CUDA environments
- **THEN** the operation rejects that mismatch before fitting or reading test observations and preserves the saved evidence

#### Scenario: Legacy CPU execution or evidence is used
- **WHEN** a historical profile is invoked, with or without an explicit device, or a historical CPU artifact is read
- **THEN** CPU remains the historical execution device, explicit CUDA is rejected for that profile, and saved evidence retains its CPU identity and compatibility
