$ErrorActionPreference = 'Stop'
$expectedRemote = 'https://github.com/lumaggie814-dotcom/campus_secondhand_agent.git'
$remote = git remote get-url origin
if ($remote -ne $expectedRemote) { throw "Unexpected origin: $remote" }
git fetch origin main
if ($LASTEXITCODE -ne 0) { throw 'Could not reach GitHub over HTTPS. Check network or proxy settings, then retry or use the browser upload folder.' }
$remoteFiles = @(git ls-tree -r --name-only origin/main)
if ($LASTEXITCODE -ne 0) { throw 'Could not inspect origin/main.' }
$starterReadme = (git show origin/main:README.md | Out-String).Trim()
if ($remoteFiles.Count -ne 1 -or $remoteFiles[0] -ne 'README.md' -or $starterReadme -ne '# campus_secondhand_agent') {
    throw 'Remote main has content beyond the original starter README. Stop and inspect it before pushing.'
}
git push --force-with-lease -u origin main
if ($LASTEXITCODE -ne 0) { throw 'Push failed. Check GitHub sign-in and repository write access.' }
Write-Host 'Code pushed to the public GitHub repository.'
