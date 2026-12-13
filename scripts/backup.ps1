param(
    [string]$DestinationRoot = ".\backups"
)

$ErrorActionPreference = "Stop"
$timestamp = Get-Date -Format "yyyy-MM-dd_HHmmss"
$targetDir = Join-Path $DestinationRoot "backup_$timestamp"
New-Item -ItemType Directory -Path $targetDir -Force | Out-Null

# Copy configuration and plain-text notes/profile
Copy-Item ".\config.yaml" -Destination $targetDir -Force
if (Test-Path ".\.assistantignore") {
    Copy-Item ".\.assistantignore" -Destination $targetDir -Force
}
if (Test-Path ".\data\memory") {
    Copy-Item ".\data\memory" -Destination (Join-Path $targetDir "memory") -Recurse -Force
}
if (Test-Path ".\data\notes") {
    Copy-Item ".\data\notes" -Destination (Join-Path $targetDir "notes") -Recurse -Force
}

# Safe SQLite online backup via Python sqlite3.backup()
python -c "import sqlite3; src=sqlite3.connect('data/assistant.db'); dst=sqlite3.connect(r'$targetDir\assistant.db'); src.backup(dst); dst.close(); src.close()"

$zipPath = "$targetDir.zip"
Compress-Archive -Path "$targetDir\*" -DestinationPath $zipPath -Force
Remove-Item -Path $targetDir -Recurse -Force

Write-Host "Backup created at: $zipPath"
