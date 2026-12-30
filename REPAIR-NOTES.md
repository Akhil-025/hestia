# Hestia · December 2026 repair build

The original source archive has SHA-256 digest `ccc67c83270febf3b455be57daf88de4ec72bae345a1754296348bd149ee3412`. This build applies all 41 grouped diffs in Hestia-Repair-Guide.md, covering its 68 numbered observations. It also includes the regression checks and regenerated Hecate expectations. The registry remains at 3.539.0.

## Setup and migration

1. Extract to a separate directory. Keep your original installation, database backups, configuration and signing key private. The distribution omits the local YAML, Android signing keystore and old test output. The bundled Android APK is the original build. Preserve your existing signing identity for updates.
2. Follow README.md for dependencies. Restore your own config locally or create it from the template with the commands below. Keep existing production data separate during first-run checks.
3. Back up goal records and forecast storage together. Missing completion timestamps stay unknown. Review outstanding schedules before enabling workers, especially invalid intervals and multi-day rules. Avoid running old and new workers at the same time.
4. Confirm the new policy choices suit your use. Only clear positive confirmations execute pending proposals. Expense writes assume INR. The cooking timer limit is 24 hours. The interval cap is 8,760 hours. Prism side counts must be between 3 and 64.

```powershell
if (-not (Test-Path ./config/laptop_config.yaml)) {
    Copy-Item ./config/laptop_config.example.yaml ./config/laptop_config.yaml
}
python main.py --check-config
```

## Repeatable checks

Use a disposable checkout with test dependencies. The million-prompt harness checks deterministic slots and router outputs across ten balanced families. It does not contact a live language model. The question family checks for unintended expense routing. Replay verification includes the original ten batch hashes.

```powershell
python -m pytest -q tests/test_repair_contracts.py tests/test_hecate_golden.py
python -m tools.check_confirmation
python -m tools.check_beams
python -m tools.check_million | Set-Content -Encoding UTF8 replay.jsonl
python -m tools.verify_replay
node tools/check_worker.cjs
```

## Scope

The 1,168 Hecate digest keys were preserved. The 1,137 changed digests reflect the guide's confidence policy. The earlier comparison found changes confined to confidence. This build retains the dense FEM reference solver and warm-started portfolio grid. The optional sparse experiment and broad maintenance inventories remain follow-up items. The vectorbt runner is isolated and requires the actual dependency. Live integrations, NVENC, Docker startup, physical devices, production databases and real OCR quality were not certified. The service-worker check uses a simulated cache. The Linux test runs used local fixtures and selected modules.

## Build verification

- Main selection including regression contracts, duplicate files and the film export test passed 889 tests. Three Soteria tests required PowerShell.
- Additional selection passed 576 tests with two PowerShell-dependent Tethys skips. Two standalone skills checks failed to import ChromaDB without the fallback. The additional selection was rerun with the supplied tests/_stubs on the test-only import path. Do not enable test stubs in production.
- All ten replay hashes matched. All 1,000,000 deterministic prompt checks, 4,000 cantilever comparisons and 100 synchronized confirmation trials passed. The Node worker simulation passed.
- All 808 Python sources compiled. The example configuration validated and PlutoEngine imported locally. The Docker image and live services were not exercised.
