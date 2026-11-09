# Hugging Face model release

The public bundle is **[sudarshanharithas/BRACE](https://huggingface.co/sudarshanharithas/BRACE)** and contains the student and both rich-observation wrench teachers. The root model card links [the BRACE paper](https://huggingface.co/papers/2610.07052), enabling Hugging Face's paper/model association. No internal checkpoint-series names are used in the model cards, repository name or public config metadata. The immutable published revision and public download checks are recorded in `configs/huggingface.json`.

`brace_repro/huggingface.py` creates an independent staging directory. The three `last.ckpt` files remain byte-identical to the originals, retaining optimizer and normalizer state. SafeTensors files contain exactly the same model tensors. Only machine paths and run labels in companion configs are rewritten; model, environment, action and wrench settings are preserved. The student ONNX comes from a validated export and retains its observation/action YAML. A source archive provides the companion runtime independently of the GitHub code release.

Prepare and validate locally, using a scientific environment with the optional publishing dependencies:

```bash
pip install -e '.[hub]'
python tools/package_release.py
python -m brace_repro.huggingface prepare \
  --output release/huggingface/BRACE \
  --onnx-dir /path/to/validated/student/compiled_models
python -m brace_repro.huggingface validate --bundle release/huggingface/BRACE
```

The output must be a new directory. Use `--repo-id ORGANIZATION/BRACE` to select the authorized Hugging Face namespace and `--source-archive` to select another audited source snapshot.

Sign in locally with a write-capable account; keep credentials out of source, model cards, command arguments and chat:

```bash
python -c 'from huggingface_hub import login; login()'
python -m brace_repro.huggingface publish --bundle release/huggingface/BRACE
```

Publishing first creates a private staging repository, uploads only the checksum-manifest file set, then makes it public and ungated. Every published file is downloaded without authentication and its byte count and SHA-256 are verified. A successful result, including the immutable Hub revision, is saved to ignored `runs/huggingface-release.json`. Existing Hub repositories are not overwritten by this command.

The release contains model files and runnable source, with their license notices. Original motion libraries, subsets derived from those libraries, robot recordings, authentication files and local run logs are not uploaded. A separately generated procedural standing fixture may be distributed for execution checks. A compatible packed G1 motion library must be supplied separately for sim2sim and training.
