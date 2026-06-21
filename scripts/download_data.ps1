$ErrorActionPreference = "Stop"

$root = Resolve-Path (Join-Path $PSScriptRoot "..")
$powerDir = Join-Path $root "data\raw\power"
$weatherDir = Join-Path $root "data\raw\weather"
$powerExtractDir = Join-Path $powerDir "individual_household_electric_power_consumption"

New-Item -ItemType Directory -Force -Path $powerDir, $weatherDir, $powerExtractDir | Out-Null

$downloads = @(
  @{
    Url = "https://archive.ics.uci.edu/ml/machine-learning-databases/00235/household_power_consumption.zip"
    Out = Join-Path $powerDir "individual_household_electric_power_consumption.zip"
  },
  @{
    Url = "https://object.files.data.gouv.fr/meteofrance/data/synchro_ftp/BASE/MENS/MENSQ_75_previous-1950-2024.csv.gz"
    Out = Join-Path $weatherDir "MENSQ_75_previous-1950-2024.csv.gz"
  },
  @{
    Url = "https://object.files.data.gouv.fr/meteofrance/data/synchro_ftp/BASE/MENS/MENSQ_91_previous-1950-2024.csv.gz"
    Out = Join-Path $weatherDir "MENSQ_91_previous-1950-2024.csv.gz"
  },
  @{
    Url = "https://object.files.data.gouv.fr/meteofrance/data/synchro_ftp/BASE/MENS/MENSQ_92_previous-1950-2024.csv.gz"
    Out = Join-Path $weatherDir "MENSQ_92_previous-1950-2024.csv.gz"
  },
  @{
    Url = "https://object.files.data.gouv.fr/meteofrance/data/synchro_ftp/BASE/MENS/MENSQ_94_previous-1950-2024.csv.gz"
    Out = Join-Path $weatherDir "MENSQ_94_previous-1950-2024.csv.gz"
  },
  @{
    Url = "https://object.files.data.gouv.fr/meteofrance/data/synchro_ftp/BASE/MENS/MENSQ_descriptif_champs.csv"
    Out = Join-Path $weatherDir "MENSQ_descriptif_champs.csv"
  }
)

foreach ($item in $downloads) {
  if (-not (Test-Path -LiteralPath $item.Out)) {
    Write-Host "Downloading $($item.Url)"
    Invoke-WebRequest -Uri $item.Url -OutFile $item.Out -UseBasicParsing
  }
}

if (-not (Test-Path -LiteralPath (Join-Path $powerExtractDir "household_power_consumption.txt"))) {
  Expand-Archive -LiteralPath (Join-Path $powerDir "individual_household_electric_power_consumption.zip") -DestinationPath $powerExtractDir -Force
}

Get-ChildItem -Path $weatherDir -Filter "*.gz" | ForEach-Object {
  $csvPath = $_.FullName -replace "\.gz$", ""
  if (-not (Test-Path -LiteralPath $csvPath)) {
    gzip.exe -dkf $_.FullName
  }
}

Write-Host "Raw data is ready under data/raw."
