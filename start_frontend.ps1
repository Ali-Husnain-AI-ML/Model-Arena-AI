$ErrorActionPreference = "Stop"
if (-not (Get-Command node -ErrorAction SilentlyContinue)) {
    throw "Node.js is not installed or not on PATH. Install the Node.js LTS release, reopen VS Code, then run node --version."
}
if (-not (Get-Command npm -ErrorAction SilentlyContinue)) {
    throw "npm was not found. Reinstall Node.js LTS with npm included, then reopen VS Code."
}
Set-Location .\frontend
if (-not (Test-Path .\node_modules)) {
    npm install
}
npm run dev
