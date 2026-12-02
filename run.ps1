<#
  Аналог Makefile для Windows PowerShell.
  Использование:  .\run.ps1 <цель>      (окружение: conda activate churn)
  Цели: install, data, checks, calc, train, evaluate, gate, psi, lint, test,
        all (полный конвейер), serve, loadtest, docker
#>
param([Parameter(Position = 0)][string]$Target = "all")
$ErrorActionPreference = "Stop"
Set-Location $PSScriptRoot

function Invoke-Py([string[]]$PyArgs) {
    python @PyArgs
    if ($LASTEXITCODE -ne 0) { throw "python $($PyArgs -join ' ') завершился с кодом $LASTEXITCODE" }
}

switch ($Target) {
    "install"  { Invoke-Py @("-m", "pip", "install", "-r", "requirements.txt") }
    "data"     { Invoke-Py @("-m", "src.download_data") }
    "checks"   { Invoke-Py @("-m", "src.data_checks") }
    "calc"     { Invoke-Py @("calc_variant.py") }
    "train"    { Invoke-Py @("-m", "src.train") }
    "evaluate" { Invoke-Py @("-m", "src.evaluate") }
    "gate"     { Invoke-Py @("-m", "src.quality_gate") }
    "psi"      { Invoke-Py @("-m", "monitoring.psi") }
    "fairness" { Invoke-Py @("-m", "src.fairness") }
    "report"   { Invoke-Py @("-m", "src.build_report") }
    "lint"     { Invoke-Py @("-m", "ruff", "check", ".") }
    "test"     { Invoke-Py @("-m", "pytest", "-q") }
    "serve"    {
        $env:OMP_NUM_THREADS = "1"  # иначе каждый процесс HGB плодит потоки OpenMP
        Invoke-Py @("-m", "uvicorn", "service.app:app", "--port", "8000", "--workers", "5")
    }
    "loadtest" {
        Invoke-Py @("-W", "ignore", "-m", "loadtest.run_loadtest", "--workers", "1", "4", "5",
                    "--omp", "1", "--clients", "4", "--client-check", "--repeat", "2")
    }
    "docker" {
        docker build -t churn-service .
        if ($LASTEXITCODE -ne 0) { throw "docker build завершился с ошибкой" }
        docker run --rm -p 8000:8000 churn-service
    }
    "all" {
        foreach ($t in "data", "checks", "calc", "train", "evaluate", "gate", "psi", "fairness",
                       "lint", "test") {
            & $PSCommandPath $t
        }
    }
    default { throw "Неизвестная цель: $Target" }
}
