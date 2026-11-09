# Development

Install the development dependencies and run the source checks:

```bash
pip install -e '.[dev]'
python -m pytest tests
python -m brace_repro release-check
python tools/package_release.py
```

With the model bundles and smoke motions installed, run the finite simulation suite:

```bash
python -m brace_repro doctor --deep
python tools/validate_pipeline.py --run validation-new
```

Add `--gpu` to include IsaacLab inference and one update in each training stage. Full retraining and held-out performance evaluation require the complete dataset and the protocol in [evaluation](docs/evaluation.md).

Keep model weights, datasets, logs, and local environments outside Git. Public model and motion downloads belong in `manifests/artifacts.json` with byte counts and SHA-256 hashes. `release-check --require-public-artifacts` verifies that every required artifact has a public URL; it remains a publication gate until downloads are available.

The `tasks.*` and `protomotions.*` Python namespaces are embedded in existing serialized configs. Changes to observation order, history slicing, action scaling, body order, or model architecture require checkpoint compatibility checks. Both public teacher entrypoints enforce `rich_obs`; student distillation validates both teacher contracts. See [refactoring](docs/refactoring.md) before moving serialized classes or changing the recipe dependency chain.

Compose experiment builders through normal imports and apply settings to fresh config objects. Copy mutable input lists before extending them. `doctor --deep` also checks the full training/inference recipe fingerprints in `manifests/recipe-contracts.json`; inspect config differences before updating a contract for an intentional algorithm change.

GitHub Actions runs source checks on pushes and pull requests. The optional simulation job downloads models and the procedural standing fixture through the public artifact manifest without credentials. External training data is not needed for these execution checks.

Deployment changes also require `pip install -e '.[deploy]'`, `pytest tests/test_deployment.py`, and `python tools/validate_deployment.py` with the testing artifacts installed. The latter opens only MuJoCo and temporary loopback ports. Do not run hardware launchers in CI. Preserve upstream licenses and record framework/native-binding changes in the deployment provenance manifest. For GMR changes, run `tools/validate_pico.py` in the separate Python 3.10 environment.
