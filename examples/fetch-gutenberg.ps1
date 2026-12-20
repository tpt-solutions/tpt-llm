# Downloads public-domain Project Gutenberg books and writes one paragraph per line
# (the format `shard build` reads) to target/gutenberg/corpus.txt.
# Run from the repository root. Override the book list with $env:IDS = '1342 161 ...'.
$ErrorActionPreference = 'Stop'
Set-Location (Join-Path $PSScriptRoot '..')

$ids = if ($env:IDS) { $env:IDS -split '\s+' } else { @(1342, 161, 158, 98, 730, 1400, 1661, 2852, 2701, 84, 36, 35, 345) }
$out = 'target/gutenberg'
New-Item -ItemType Directory -Force "$out/raw" | Out-Null
$paragraphs = New-Object System.Collections.Generic.List[string]

foreach ($id in $ids) {
    $raw = "$out/raw/$id.txt"
    if (-not (Test-Path $raw) -or (Get-Item $raw).Length -eq 0) {
        Invoke-WebRequest -Uri "https://www.gutenberg.org/cache/epub/$id/pg$id.txt" -OutFile $raw
    }
    $text = [IO.File]::ReadAllText((Resolve-Path $raw)) -replace "`r", ''
    $start = [regex]::Match($text, '\*\*\* ?START OF[^\n]*\n')
    $end = [regex]::Match($text, '\*\*\* ?END OF')
    if (-not $start.Success -or -not $end.Success) { throw "no Gutenberg markers in book $id" }
    $body = $text.Substring($start.Index + $start.Length, $end.Index - ($start.Index + $start.Length))
    foreach ($para in ($body -split '\n\s*\n')) {
        $p = (($para -split '\s+') | Where-Object { $_ }) -join ' '
        if ($p) { $paragraphs.Add($p) }
    }
    Write-Host "book ${id}: $($paragraphs.Count) paragraphs so far"
}
# Write LF line endings, as the bash script does, so both produce identical files.
[IO.File]::WriteAllText((Join-Path (Resolve-Path $out).Path 'corpus.txt'), (($paragraphs -join "`n") + "`n"))
Write-Host "wrote $out/corpus.txt"
