## 1. Complete diagnostics identity

- [x] 1.1 Finalize the diagnostics payload, including any configured stage decision, before calculating `diagnostics_sha256`.
- [x] 1.2 Add a synthetic regression that verifies the complete persisted diagnostics content is covered by the identity and that the report-entry loader accepts the newly written report.
- [x] 1.3 Verify tampering with a diagnostics field without updating the digest is still rejected.
- [x] 1.4 Run focused recurrent diagnostics/report tests and applicable legacy regressions without running real-data experiments or changing historical evidence.
