@echo off
REM ===========================================================================
REM  Upload the project to GitHub from the local Windows machine.
REM
REM  Run this from the project directory:
REM      cd c:\Users\zyz\Desktop\LLM
REM      scripts\push_to_github.bat
REM
REM  It asks for the repository address and does the rest.
REM ===========================================================================

setlocal

cd /d "%~dp0.."

echo.
echo === 1/5  the environment ===
where git >nul 2>nul
if errorlevel 1 (
    echo.
    echo   git was not found on this machine.
    echo.
    echo   Install it, then run this script again:
    echo     winget install --id Git.Git -e --source winget
    echo   or download it from https://git-scm.com/download/win
    echo.
    pause
    exit /b 1
)
git --version

echo.
echo === 2/5  the files that will be uploaded ===
git init -q 2>nul
git add -A
git status --short

echo.
echo   The dataset, the runs and the exports are excluded by .gitignore:
echo   they are regenerated on the server with a fixed seed.
echo.

set /p REPO=   Paste the repository address (e.g. https://github.com/you/nl2mp.git): 
if "%REPO%"=="" (
    echo   No address given. Stopping.
    pause
    exit /b 1
)

echo.
echo === 3/5  the first commit ===
git commit -q -m "NL2MP: verifiable-reward modelling framework (first draft)

- the ModelIR, the verification stack and the reward
- SFT + Dr. GRPO with a verifiable reward
- the H100 training manual (docs/h100_training.md)
- 163 tests, including a check of the GPU code paths"
if errorlevel 1 (
    echo   Nothing to commit, or the commit failed.
    echo   If it says 'nothing to commit', the repository is already up to date.
    pause
    exit /b 1
)

echo.
echo === 4/5  the remote ===
git branch -M main
git remote remove origin 2>nul
git remote add origin "%REPO%"

echo.
echo === 5/5  the push ===
git push -u origin main
if errorlevel 1 (
    echo.
    echo   The push failed.  The usual causes:
    echo     - the repository does not exist yet: create it on GitHub first
    echo       (an empty repository is fine)
    echo     - the credentials are wrong
    echo     - the HTTPS port (443) is blocked on this network; use SSH
    echo       instead:  git remote set-url origin git@github.com:OWNER/REPO.git
    echo.
    echo   Everything is committed locally, so nothing is lost.  You can retry
    echo   the push later with:  git push -u origin main
    echo.
    pause
    exit /b 1
)

echo.
echo   Done.  The code is on GitHub.
echo.
echo   On the server:
echo     git clone %REPO% nl2mp
echo     cd nl2mp
echo     and then follow docs/h100_training.md
echo.

pause
endlocal
