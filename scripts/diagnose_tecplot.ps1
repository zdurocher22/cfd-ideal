# Diagnose Tecplot PATH issues

Write-Host "`n╔════════════════════════════════════════════════════════════════╗" -ForegroundColor Cyan
Write-Host "║  TECPLOT ENVIRONMENT DIAGNOSTIC                               ║" -ForegroundColor Cyan
Write-Host "╚════════════════════════════════════════════════════════════════╝`n" -ForegroundColor Cyan

# Check for problematic PATH entries
Write-Host "Checking PATH environment variable..." -ForegroundColor Yellow
$paths = $env:PATH -split ';'
$problematic = @()

Write-Host "`nPATH entries (first 10):" -ForegroundColor Green
for ($i = 0; $i -lt [Math]::Min(10, $paths.Count); $i++) {
    $path = $paths[$i]
    if ($path) {
        $exists = Test-Path $path -ErrorAction SilentlyContinue
        $status = if ($exists) { "✓" } else { "✗" }
        Write-Host "  [$status] $path"
        if (-not $exists) {
            $problematic += $path
        }
    }
}

if ($problematic.Count -gt 0) {
    Write-Host "`n⚠️  Found $($problematic.Count) non-existent PATH entries:" -ForegroundColor Red
    $problematic | ForEach-Object { Write-Host "    - $_" }
    
    # Try to find the problematic .dotnet entry
    $dotnetIssues = $problematic | Where-Object { $_ -like '*\.dotnet*' }
    if ($dotnetIssues.Count -gt 0) {
        Write-Host "`n🔍 .dotnet PATH issue detected:" -ForegroundColor Yellow
        $dotnetIssues | ForEach-Object {
            Write-Host "    Entry: $_"
            Write-Host "    Status: Directory does not exist"
        }
        
        Write-Host "`n💡 SOLUTION:" -ForegroundColor Cyan
        Write-Host "   The following PATH entries reference non-existent directories:" -ForegroundColor White
        Write-Host "   These likely came from a Tecplot 360 installation and are now stale." -ForegroundColor White
        
        Write-Host "`n   To fix, you have two options:" -ForegroundColor White
        Write-Host "`n   Option 1: Reinstall Tecplot 360" -ForegroundColor Green
        Write-Host "      - Uninstall current Tecplot 360 installation" -ForegroundColor Gray
        Write-Host "      - Install fresh copy" -ForegroundColor Gray
        Write-Host "      - Verify PATH entries are valid during installation" -ForegroundColor Gray
        
        Write-Host "`n   Option 2: Remove stale PATH entries (may affect Tecplot)" -ForegroundColor Green
        Write-Host "      Run as Administrator:" -ForegroundColor White
        Write-Host "      [Environment]::SetEnvironmentVariable('PATH', `$newPath, 'User')" -ForegroundColor Gray
    }
}
else {
    Write-Host "`n✓ All PATH entries exist and are accessible" -ForegroundColor Green
}

# Check Tecplot installation
Write-Host "`n`nChecking Tecplot 360 installation..." -ForegroundColor Yellow
$tecplotPaths = @(
    "C:\Program Files\Tecplot\Tecplot 360 EX 2024 R2",
    "C:\Program Files\Tecplot\Tecplot 360 EX 2024",
    "C:\Program Files\Tecplot\Tecplot 360 EX",
    "C:\Program Files (x86)\Tecplot\Tecplot 360 EX"
)

$found = $false
foreach ($path in $tecplotPaths) {
    if (Test-Path $path) {
        Write-Host "  ✓ Found: $path" -ForegroundColor Green
        $found = $true
    }
}

if (-not $found) {
    Write-Host "  ✗ Tecplot 360 installation not found in standard locations" -ForegroundColor Red
}

# Check PyTecplot
Write-Host "`n`nChecking PyTecplot package..." -ForegroundColor Yellow
try {
    python -c "import tecplot; print(f'  ✓ PyTecplot found: {tecplot.__version__}')" 2>$null
    if ($LASTEXITCODE -ne 0) {
        Write-Host "  ✗ PyTecplot import failed (see venv activation)" -ForegroundColor Red
    }
}
catch {
    Write-Host "  ✗ PyTecplot not available or not in PATH" -ForegroundColor Red
}

Write-Host "`n" -ForegroundColor Cyan
