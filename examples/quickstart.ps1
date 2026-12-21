# Quickstart: build a shard from the sample corpus, deduplicate it, train a small
# transformer from a config file, sample text, verify the record, and replay the run.
# Run from anywhere: powershell -ExecutionPolicy Bypass -File examples\quickstart.ps1
$ErrorActionPreference = 'Stop'
Set-Location (Join-Path $PSScriptRoot '..')

$out = 'target/quickstart'
New-Item -ItemType Directory -Force $out | Out-Null

function Invoke-Tpt {
    & cargo run -q --release -p tpt-llm -- @args
    if ($LASTEXITCODE -ne 0) { throw "tpt-llm exited with status $LASTEXITCODE" }
}

Write-Host '== 1. build a shard (also writes target/quickstart/sample.tok)'
Invoke-Tpt shard build examples/data/sample.txt "$out/sample.tpts" --vocab 512

Write-Host '== 2. deduplicate'
Invoke-Tpt data dedup "$out/sample.tpts" --minhash

Write-Host '== 3. train from the config file'
Invoke-Tpt train --config examples/configs/transformer.toml

Write-Host '== 4. sample text from the checkpoint'
Invoke-Tpt generate "$out/transformer.ckpt" --tokenizer "$out/sample.tok" --prompt 'The lighthouse' --tokens 40 --seed 1

Write-Host '== 5. check the record against the files, without retraining'
Invoke-Tpt verify "$out/transformer.json"

Write-Host '== 6. replay the manifest'
Invoke-Tpt replay "$out/transformer.json"
