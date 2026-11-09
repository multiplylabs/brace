# RoboJuDo runtime for BRACE

This is the deployment source subset used by BRACE, based on [HansZ8/RoboJuDo](https://github.com/HansZ8/RoboJuDo) with the local integration changes described in [BRACE_CHANGES.md](BRACE_CHANGES.md). The CC-BY-4.0 license is retained in [LICENSE](LICENSE); ProtoMotions utility files retain their Apache-2.0 notices.

Use the BRACE entrypoint from the repository root:

```bash
python -m brace_deploy --help
```

The entrypoint selects this bundled runtime and the included G1 assets. Unrelated pretrained policies and robot models from upstream are outside this source subset. Installation, native `unitree_cpp` builds, and robot bring-up are documented in [the G1 deployment guide](../../docs/sim2real.md).
