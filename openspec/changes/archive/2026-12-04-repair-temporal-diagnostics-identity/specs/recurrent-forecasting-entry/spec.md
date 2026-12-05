## ADDED Requirements

### Requirement: Saved diagnostics identity covers the complete final payload

The recurrent entry SHALL calculate `diagnostics_sha256` over the complete final diagnostics payload, including a configured stage decision, while excluding only the `diagnostics_sha256` field itself. The report entry SHALL accept a newly written diagnostics artifact when this identity matches and SHALL reject one whose diagnostics content has changed.

#### Scenario: A configured diagnose report is consumed by the report entry

- **WHEN** the diagnose stage writes a diagnostics payload containing its stage decision and the report entry loads that report
- **THEN** the saved `diagnostics_sha256` matches every diagnostics field except itself and the report entry accepts the payload

#### Scenario: Diagnostics content changes after its identity is calculated

- **WHEN** any diagnostics field, including the configured stage decision, changes without updating `diagnostics_sha256`
- **THEN** the report entry rejects the saved diagnostics with an invalid content identity error
