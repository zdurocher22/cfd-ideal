# Push entire contents of transporter directory from local cfd_locl to remote cfd_dployed

$LOCAL_ROOT = "C:\Users\zduro\cfd_locl\transporter"
$REMOTE_ROOT = "sc:/home/gridsan/zdurocher/cfd_dployed/transporter"

Write-Host "Local directory: $LOCAL_ROOT"
Write-Host "Remote directory: $REMOTE_ROOT"
Write-Host ""

Write-Host "Syncing transporter directory to remote..."

rclone sync $LOCAL_ROOT $REMOTE_ROOT `
  --progress

Write-Host ""
Write-Host "Push complete."
