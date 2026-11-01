# SinglePcLocalPilot — build-free prototype

Authorized 2026-09-17: build the prototype first; the user supplies the game build later.

Scope: standalone Avalonia desktop application, build registry, profile controls and recognition assets, list-based route authoring, campaign settings, immutable runs, a deterministic built-in test arena, local vision observation, evidence and local reports. SQLite stores versioned documents. Original W00 source, dirty state, and Wave status are protected.

This milestone's execution target is explicitly BuiltinHarness. It does not claim real OS input, real game capture, or actual game bug discovery. External builds can be registered and fingerprinted now, but cannot be executed until the Windows input/capture Worker is implemented and validated. The test arena applies semantic controls and provides authoritative test state. Model predictions are compared with that test state and never silently replace it.

Acceptance: a user can create/save/reopen a profile and route, configure and run the built-in arena, pause/cancel, inject a test failure, inspect a persisted report and PNG evidence, and test a local-only vision endpoint. Unsupported imported nodes are rejected. Source dependency direction is Core <- Application <- Adapters, Studio as composition root. Output, database and evidence stay outside the original repository.

No W00 approval, W01 advancement, CGW launch, save mutation, or game input is authorized by this implementation milestone. Deliver an honest capability/status matrix with the application.
