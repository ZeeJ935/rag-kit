# Checks this PC against the project requirements. Changes nothing.
$ErrorActionPreference = "Continue"

function Report($level, $name, $detail) {
    $colour = @{ OK = "Green"; WARN = "Yellow"; FAIL = "Red" }[$level]
    Write-Host ("{0,-5} {1,-14} {2}" -f $level, $name, $detail) -ForegroundColor $colour
}

$ram = [math]::Round((Get-CimInstance Win32_ComputerSystem).TotalPhysicalMemory / 1GB, 1)
if ($ram -ge 20) { Report OK "RAM" "$ram GB" } else { Report WARN "RAM" "$ram GB, plan assumes 24" }

Get-CimInstance Win32_LogicalDisk -Filter "DriveType=3" | ForEach-Object {
    $free = [math]::Round($_.FreeSpace / 1GB)
    if ($free -ge 80) { Report OK "Disk $($_.DeviceID)" "$free GB free" }
    else { Report WARN "Disk $($_.DeviceID)" "$free GB free, 80 or more recommended" }
}

if (Get-Command nvidia-smi -ErrorAction SilentlyContinue) {
    $line = @(nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv,noheader,nounits)[0]
    $parts = $line -split ",\s*"
    $vram = [math]::Round([double]$parts[1] / 1024, 1)
    $text = "$($parts[0]), $vram GB, driver $($parts[2])"
    if ($vram -ge 11) { Report OK "GPU" "$text. Set RAG_PROFILE=nvidia_12gb" }
    else { Report WARN "GPU" "$text. Set RAG_PROFILE=nvidia_8gb" }
} else { Report FAIL "GPU" "nvidia-smi not found, install the NVIDIA driver" }

$tools = [ordered]@{
    git    = "https://git-scm.com"
    uv     = "https://docs.astral.sh/uv"
    docker = "https://www.docker.com/products/docker-desktop"
    ollama = "https://ollama.com"
}
foreach ($tool in $tools.Keys) {
    if (Get-Command $tool -ErrorAction SilentlyContinue) {
        Report OK $tool ((& $tool --version 2>&1 | Select-Object -First 1) -join "")
    } else { Report FAIL $tool "missing, see $($tools[$tool])" }
}

if (Get-Command docker -ErrorAction SilentlyContinue) {
    $mem = docker info --format "{{.MemTotal}}" 2>$null
    if ($LASTEXITCODE -eq 0 -and $mem) {
        Report OK "Docker engine" ("running, {0} GB" -f [math]::Round([double]$mem / 1GB, 1))
    } else { Report FAIL "Docker engine" "not running, start Docker Desktop" }
}
