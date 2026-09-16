# Pull .dat files and slurm logs from remote cfd_dployed into local cfd_locl

param(
    [string]$CaseName = ""
)

$LOCAL_ROOT = "C:\Users\zduro\cfd_locl"
$REMOTE_ROOT = "sc:/home/gridsan/zdurocher/cfd_dployed"

if ($CaseName) {
    $REMOTE_PATH = "$REMOTE_ROOT/$CaseName"
    Write-Host "Syncing specific case: $CaseName"
} else {
    $REMOTE_PATH = $REMOTE_ROOT
    Write-Host "Syncing all cases from remote"
}

Write-Host "Local root: $LOCAL_ROOT"
Write-Host "Remote root: $REMOTE_PATH"
Write-Host ""

Write-Host "Syncing result files from remote..."

rclone sync $REMOTE_PATH $LOCAL_ROOT `
  --include "*.inp" `
  --include "*.dat" `
  --include "slurm-*.out" `
  --include "slices_solid.h5" `
  --exclude "*" `
  --progress

Write-Host ""
Write-Host "Pull complete."