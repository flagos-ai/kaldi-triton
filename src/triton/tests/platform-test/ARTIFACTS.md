# Platform Test Artifacts

Platform test source files, manifests, and launchers are tracked in this
repository. Runtime outputs are not tracked in the main code branch.

Ignored runtime artifact directories:

- `platform-test/*/agent-isolation-test/icv-archive/`
- `platform-test/*/agent-isolation-test/runs/`
- `platform-test/*/dispatch-test/dispatch-test-result/`
- `platform-test/*/nsys-test/profiles/`
- `tests/output/`

When a test run needs to be preserved, archive the run directory and publish it
to external artifact storage or to a dedicated artifact-only Git branch. Do not
commit generated reports, profiles, run logs, or historical test output into the
main Kaldi source branch.
