# Repository tests

Start with the [change map](../../../change-map.md). Extend the existing suite
for the behavior that changes. Keep an individual model's numerical decisions,
asset layout and fixtures with that model.

Exercise the stage wrapper. A test can receive a report through another fixture.

```python
# Bad. A fixture name says nothing about whether a slow run fails.
assert "performance" in source

# Good. The fixture expects 100 FPS. A 50 FPS report must fail.
result = run_model_tests("performance", model_dir, performance_report(tmp_path, 50), "w8a8")
assert result.returncode == 1
assert result.stdout.strip() == "failed"
```

For shared metric comparisons, try both sides of the tolerance and a missing measurement.

## Shared fixtures

Root [conftest.py](../../../../conftest.py) owns pytest options, collection,
script isolation and stage outputs. Before moving a fixture, search for direct
callers, dependent fixtures and sibling models. Move model-specific setup to
the consuming stage files. Run all consumers and check that the case counts
and reasons for skips still match.

`isolated_script_dir` removes and restores a model's top-level script modules,
including `utils` and its submodules. Load two model folders with the same module
names. Check that the second sees only its own helpers and a failed import restores
the original modules.

## Choose the suite

| Change | Where and what to verify |
|---|---|
| Standalone inference | `tests/test_inference_scripts.py` discovers `models/*/scripts/inference.py` and checks naming, imports, standalone loading, the public interface, constructor signatures and fingerprint isolation. Check prediction behavior in the model's tests. |
| Benchmark inputs or reports | `tests/test_model_inputs.py`, `tests/test_model_report.py`, `tests/test_accuracy_selection.py` or `tests/test_speech_models.py`. Exercise real callers with small deterministic inputs. |
| Script names CI checks | Check only the generic public names and minimal command line in [names CI checks](../../models-write-scripts/references/workflow.md#names-ci-checks). Accept any one of the alternatives a row allows. Never fail a model for lacking a feature, and never parse a function body or helper. |
| Stage ownership of a script or helper | `tests/test_compile_matrix.py`, `tests/test_stage_plan.py` and `tests/test_inference_scripts.py`. Hold receipts fixed, edit one file and check which fingerprints move: an `inference.py` or benchmark helper edit moves only the benchmark stages that import it, directly or through a sibling, a compile input moves only the compile fingerprint, and an FP32 baseline edit moves none. Report benchmarks that rerun after a new compile separately. |
| Registry or shared tooling | Use the corresponding module under `tests/`, such as `tests/test_compile_script.py` and `tests/test_fidelity.py` for shared compile and fidelity mechanics. Check the public command or a real model script calling it as well as the helper. Keep a model's sample, audit and precision decisions in that model's tests. |
| Workflow or packaging | Extend the matching `tests/test_*workflow.py` or package suite. Exercise scripts with temporary paths and stub external commands. Check arguments, outputs and failure propagation without publishing. |
| Browser | Run the affected Python checks and `node --test tests/browser/*.test.mjs` for browser behavior. |
| Docs or skills | Run `python -m pytest tests/test_docs.py tests/test_documentation.py`. Verify relative links in both discovery folders, reader isolation and the actual commands readers follow. |

Run affected suites first, then the [repository checks](../../../../AGENTS.md#contributing).
Use fixtures for network, registry and hardware boundaries. State what real
SDK, DevKit or CI behavior remains unverified.
