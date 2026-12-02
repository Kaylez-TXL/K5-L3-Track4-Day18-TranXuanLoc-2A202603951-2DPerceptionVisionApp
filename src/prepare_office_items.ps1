param(
    [Parameter(Mandatory)] [string] $Source,
    [Parameter(Mandatory)] [string] $Output,
    [string[]] $Classes = @('ballpen', 'pencil', 'eraser'),
    [ValidatePattern('^[a-z0-9_-]+$')] [string] $FilePrefix = 'office',
    [switch] $RepartitionValidation
)

$ErrorActionPreference = 'Stop'
Add-Type -AssemblyName System.Drawing

$Source = (Resolve-Path -LiteralPath $Source).Path
$Output = $ExecutionContext.SessionState.Path.GetUnresolvedProviderPathFromPSPath($Output)
if (Test-Path -LiteralPath $Output) {
    throw "Output already exists: $Output. Choose a new directory."
}

$config = Get-Content -LiteralPath (Join-Path $Source 'data.yaml') -Raw
$classList = [regex]::Match($config, '(?m)^names:\s*\[([^\r\n\]]+)\]')
if (-not $classList.Success) { throw 'Expected an inline names list in data.yaml.' }
$names = @($classList.Groups[1].Value.Split(',') | ForEach-Object { $_.Trim().Trim("'`"") })
$classIds = @{}
foreach ($class in $classes) {
    $id = [Array]::IndexOf($names, $class)
    if ($id -lt 0) { throw "Missing class in data.yaml: $class" }
    $classIds[[string] $id] = $class
}

$sourceSplits = @('train', 'valid', 'test')
if ($RepartitionValidation) {
    foreach ($split in 'train', 'test') {
        if (Test-Path -LiteralPath (Join-Path $Source "$split/images")) {
            throw 'RepartitionValidation expects a source with only a valid split.'
        }
    }
    $sourceSplits = @('valid')
}

$records = foreach ($sourceSplit in $sourceSplits) {
    $split = $sourceSplit -replace '^valid$', 'val'
    $splitRoot = Join-Path $Source $sourceSplit
    $images = @{}
    foreach ($imageFile in Get-ChildItem -LiteralPath (Join-Path $splitRoot 'images') -File) {
        if ($imageFile.Extension -in '.jpg', '.jpeg', '.png') { $images[$imageFile.BaseName] = $imageFile }
    }
    foreach ($label in Get-ChildItem -LiteralPath (Join-Path $splitRoot 'labels') -Filter '*.txt' -File | Sort-Object Name) {
        $boxes = @(
            foreach ($line in [System.IO.File]::ReadLines($label.FullName)) {
                $fields = $line.Trim() -split '\s+'
                if ($classIds.ContainsKey($fields[0])) {
                    if ($fields.Length -ne 5 -and ($fields.Length -lt 7 -or $fields.Length % 2 -eq 0)) {
                        throw "Invalid YOLO annotation in $($label.FullName)"
                    }
                    ,$fields
                }
            }
        )
        if ($boxes.Count -eq 0) { continue }
        $imageFile = $images[$label.BaseName]
        if (-not $imageFile) { throw "Missing image for $($label.FullName)" }
        [pscustomobject]@{
            Split = $split
            SourceSplit = $sourceSplit
            Image = $imageFile
            Boxes = $boxes
            Hash = (Get-FileHash -LiteralPath $imageFile.FullName -Algorithm SHA256).Hash
        }
    }
}

$crossSplit = @{}
$sourceGroups = @($records | Group-Object Hash | Sort-Object Name)
foreach ($group in $sourceGroups) {
    if (@($group.Group.Split | Select-Object -Unique).Count -gt 1) { $crossSplit[$group.Name] = $true }
}

if ($RepartitionValidation) {
    if ($sourceGroups.Count -lt 3) { throw 'At least three distinct source images are required.' }
    # Sorting by source hash produces a repeatable partition without filename order bias.
    $trainEnd = [int] [Math]::Max(1, [Math]::Floor($sourceGroups.Count * 0.70))
    $valEnd = [int] [Math]::Max($trainEnd + 1, [Math]::Floor($sourceGroups.Count * 0.85))
    for ($index = 0; $index -lt $sourceGroups.Count; $index++) {
        $split = if ($index -lt $trainEnd) { 'train' } elseif ($index -lt $valEnd) { 'val' } else { 'test' }
        foreach ($record in $sourceGroups[$index].Group) { $record.Split = $split }
    }
}

foreach ($split in 'train', 'val', 'test') {
    foreach ($class in $classes) {
        [void] [System.IO.Directory]::CreateDirectory((Join-Path $Output "$split/$class"))
    }
}

$culture = [Globalization.CultureInfo]::InvariantCulture
$count = 0
$manifest = foreach ($record in $records) {
    if ($crossSplit.ContainsKey($record.Hash)) { continue }
    $bitmap = [System.Drawing.Bitmap]::new($record.Image.FullName)
    try {
        foreach ($box in $record.Boxes) {
            $class = $classIds[$box[0]]
            if ($box.Length -eq 5) {
                $x = [double]::Parse($box[1], $culture)
                $y = [double]::Parse($box[2], $culture)
                $w = [double]::Parse($box[3], $culture)
                $h = [double]::Parse($box[4], $culture)
                $minX = $x - $w / 2
                $minY = $y - $h / 2
                $maxX = $x + $w / 2
                $maxY = $y + $h / 2
            } else {
                # Some exported annotations use polygon vertices instead of a box.
                $minX = $minY = [double]::PositiveInfinity
                $maxX = $maxY = [double]::NegativeInfinity
                for ($index = 1; $index -lt $box.Length; $index += 2) {
                    $x = [double]::Parse($box[$index], $culture)
                    $y = [double]::Parse($box[$index + 1], $culture)
                    $minX = [Math]::Min($minX, $x)
                    $minY = [Math]::Min($minY, $y)
                    $maxX = [Math]::Max($maxX, $x)
                    $maxY = [Math]::Max($maxY, $y)
                }
            }
            $left = [int] [Math]::Max(0, [Math]::Floor($minX * $bitmap.Width))
            $top = [int] [Math]::Max(0, [Math]::Floor($minY * $bitmap.Height))
            $right = [int] [Math]::Min($bitmap.Width, [Math]::Ceiling($maxX * $bitmap.Width))
            $bottom = [int] [Math]::Min($bitmap.Height, [Math]::Ceiling($maxY * $bitmap.Height))
            if ($right -le $left -or $bottom -le $top) {
                throw "Empty crop in $($record.Image.FullName), class $class"
            }

            $count++
            $filename = '{0}-{1:D5}.jpg' -f $FilePrefix, $count
            $relative = "$($record.Split)/$class/$filename"
            $rect = [Drawing.Rectangle]::new($left, $top, $right - $left, $bottom - $top)
            $crop = $bitmap.Clone($rect, [Drawing.Imaging.PixelFormat]::Format24bppRgb)
            try { $crop.Save((Join-Path $Output $relative), [Drawing.Imaging.ImageFormat]::Jpeg) }
            finally { $crop.Dispose() }

            [pscustomobject]@{
                File = $relative
                Split = $record.Split
                Class = $class
                Source = "$($record.SourceSplit)/images/$($record.Image.Name)"
                SourceSHA256 = $record.Hash
                BoxXYXY = "$left $top $right $bottom"
            }
        }
    }
    finally { $bitmap.Dispose() }
}

$manifest | Export-Csv -LiteralPath (Join-Path $Output 'manifest.csv') -Encoding UTF8 -NoTypeInformation
$manifest | Group-Object Split,Class | Select-Object Name,Count | Format-Table -AutoSize
Write-Output "$count crops saved to $Output. Excluded $($crossSplit.Count) cross-split duplicate source images (unique SHA256)."
