# Push .cas and .inp files from local cfd_locl to remote cfd_dployed

$LOCAL_ROOT = "C:\Users\zduro\cfd_locl"
$REMOTE_ROOT = "sc:/home/gridsan/zdurocher/cfd_dployed"

Write-Host "Local root: $LOCAL_ROOT"
Write-Host "Remote root: $REMOTE_ROOT"
Write-Host ""

Write-Host "Detecting .cas and .inp files..."
$files = Get-ChildItem -Path $LOCAL_ROOT -Include "*.cas", "*.inp" -Recurse -ErrorAction SilentlyContinue
$fileCount = $files.Count

if ($fileCount -eq 0) {
    Write-Host "No .cas or .inp files found in $LOCAL_ROOT"
    exit 0
}

Write-Host "Found $fileCount file(s) to push:"
foreach ($file in $files) {
    Write-Host "  $($file.FullName)"
}

Write-Host ""
Write-Host "Syncing directory structure and matching files to remote..."

rclone sync $LOCAL_ROOT $REMOTE_ROOT `
  --include "*.cas" `
  --include "*.inp" `
  --include "*.sh" `
  --include "*.scr" `
  --include "trajectory.dat" `
  --include "slices_solid.h5" `
  --exclude "*" `
  -v `
  --progress

Write-Host ""
Write-Host "Push complete."