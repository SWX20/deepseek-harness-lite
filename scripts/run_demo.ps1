param(
    [switch]$Real
)

$projectRoot = Split-Path -Parent $PSScriptRoot
if (-not $env:LLM_PROVIDER) {
    $env:LLM_PROVIDER = if ($Real) { "deepseek" } else { "mock" }
}
if (-not $env:API_HOST) {
    $env:API_HOST = "127.0.0.1"
}
if (-not $env:CRAWLER_ALLOW_PRIVATE_NETWORK) {
    $env:CRAWLER_ALLOW_PRIVATE_NETWORK = "true"
}

Push-Location $projectRoot
try {
    python -m harness_agent.entry.api
}
finally {
    Pop-Location
}
