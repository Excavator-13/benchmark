## 1. Preceding Granularity Evidence

- [x] 1.1 Update the preceding-runtime comparison in the T007 staged controller. Test the observed r0 and Region kernel pair, exact runtime equality, and rejection of GPU, dependency, architecture, libc, non-Linux and ambiguous platform mismatches.
- [x] 1.2 Bind the previous and current release to the cost decision only when the exception applies. Verify that a saved exact-match decision stays readable and that changed release evidence, mismatched settings, or missing, failed or tampered preceding receipts cannot admit sampling or fitting.

## 2. Entry-Point Regression Coverage

- [x] 2.1 Exercise the staged cost entry with the unchanged completed r0 receipts and the recorded Region runtime using temporary outputs and mocked training. Verify that it reaches all three local samples, records the release pair, and uses the same batch ledger. Cover the same preceding-evidence rule for `region` to `r1` with a fixture.
- [x] 2.2 Run the T007 staged and guardrail tests with a regression case showing that a changed kernel still fails the current granularity's preflight or resume check. Confirm that the r0 receipts and frozen protocol files retain their original digests.
