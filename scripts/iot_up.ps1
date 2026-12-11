param(
    [switch]$Foreground,
    [switch]$Down
)

$ErrorActionPreference = "Stop"
$root = Split-Path -Parent $PSScriptRoot
Push-Location $root
try {
    if (-not (Get-Command docker -ErrorAction SilentlyContinue)) {
        throw "Docker Desktop is required. Install/start Docker Desktop, then rerun this script."
    }

    if (-not $Down) {
        $python = Get-Command python -ErrorAction SilentlyContinue
        if ($python) {
            & python scripts/iot_up.py --prepare-only
            if ($LASTEXITCODE -ne 0) { throw "IoT environment bootstrap failed with code $LASTEXITCODE" }
        } else {
            $envPath = Join-Path $root ".env"
            $keys = @("API_KEY", "INFLUX_TOKEN", "INFLUX_PASSWORD", "GRAFANA_PASSWORD")
            $values = @{}
            if (Test-Path -LiteralPath $envPath) {
                foreach ($line in Get-Content -LiteralPath $envPath) {
                    if ($line -match '^([A-Z_]+)=(.*)$') { $values[$matches[1]] = $matches[2] }
                }
            }
            foreach ($key in $keys) {
                if (-not $values[$key]) {
                    $bytes = New-Object byte[] 32
                    [System.Security.Cryptography.RandomNumberGenerator]::Create().GetBytes($bytes)
                    $values[$key] = [Convert]::ToBase64String($bytes).TrimEnd('=').Replace('+', '-').Replace('/', '_')
                }
            }
            if (-not $values["INFLUX_USERNAME"]) { $values["INFLUX_USERNAME"] = "iot-admin" }
            if (-not $values["INFLUX_ORG"]) { $values["INFLUX_ORG"] = "vision-lab" }
            if (-not $values["INFLUX_BUCKET"]) { $values["INFLUX_BUCKET"] = "vision" }
            if (-not $values["MQTT_HOST"]) { $values["MQTT_HOST"] = "mosquitto" }
            if (-not $values["API_RATE_LIMIT"]) { $values["API_RATE_LIMIT"] = "120" }
            $output = @("# Local demo credentials; keep this file private and untracked.")
            foreach ($key in $values.Keys | Sort-Object) { $output += "$key=$($values[$key])" }
            Set-Content -LiteralPath $envPath -Value $output -Encoding ASCII
        }
    }

    $composeArgs = @("-f", "docker-compose.iot.yml")
    if ($Down) {
        $composeArgs += @("down")
    } elseif ($Foreground) {
        $composeArgs += @("up", "--build")
    } else {
        $composeArgs += @("up", "--build", "-d")
    }
    & docker compose @composeArgs
    if ($LASTEXITCODE -ne 0) { throw "docker compose exited with code $LASTEXITCODE" }
    if (-not $Down -and -not $Foreground) {
        Write-Host "IoT stack started. Open http://localhost:8501 and select Devices or Events."
    }
} finally {
    Pop-Location
}
