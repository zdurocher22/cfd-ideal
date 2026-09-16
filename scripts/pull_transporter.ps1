# Pull entire contents of transporter directory from remote cfd_dployed to local cfd_locl

$LOCAL_ROOT = "C:\Users\zduro\cfd_locl\transporter"
$REMOTE_ROOT = "sc:/home/gridsan/zdurocher/cfd_dployed/transporter"

Write-Host "Local directory: $LOCAL_ROOT"
Write-Host "Remote directory: $REMOTE_ROOT"
Write-Host ""

Write-Host "Syncing transporter directory from remote..."

rclone sync $REMOTE_ROOT $LOCAL_ROOT `
  --progress

Write-Host ""
Write-Host "Pull complete."
