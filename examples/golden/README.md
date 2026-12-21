# Golden manifests

`windows.json` is the manifest of the quickstart run on Windows: the training arguments
and the exact results (loss bits, parameter hash, shard checksum). CI replays it after
building the quickstart shard, so any change that alters training results fails the build.

Regenerate it only when a change is meant to alter training results, and say so in the
CHANGELOG:

    powershell -File examples/quickstart.ps1
    cp target/quickstart/transformer.json examples/golden/windows.json

Results are compared bit for bit, so a golden manifest is tied to the platform it was
made on. `linux.json` was recorded on Linux (WSL Ubuntu) and matches `windows.json` in every
result field; only `git_commit` differs. The Linux job in CI replays it.
