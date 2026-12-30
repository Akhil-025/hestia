# Calc + Writer job

Changes existing formulas in a **copy** of an .ods workbook, reopens it to check, writes a one-page summary, and can undo.

## In Hestia chat
    in C:\path\readings.ods sheet Data set C1 to =A1/B1
Hestia shows the change and waits for yes. To remove the latest copy and summary:

    undo the last workbook change

Hestia finds LibreOffice's Python itself; if it can't, set HESTIA_LO_PYTHON to its path.

## Command line on Windows
From the hestia_files folder, with the workbook saved and closed:

    & "C:\Program Files\LibreOffice\program\python.exe" -m modules.tethys.office.calc_job run "C:\path\readings.ods" --sheet Data --set "C1==A1/B1"

`C1==A1/B1` means: set C1 to `=A1/B1`. Repeat `--set` for more cells (up to 15). Separate function arguments with `;`.
Outputs go to data\tethys\made. To undo, use the path printed under "undo":

    & "C:\Program Files\LibreOffice\program\python.exe" -m modules.tethys.office.calc_job undo "data\tethys\made\NAME.json"

## Limits
- Tested on Linux with LibreOffice 24.2. Not tested on Windows.
- Typed or spoken requests must follow the wording above; loose wording may not be understood.
- Hecate team plans do not use it as a step.
- Checks cell formulas and constants, not formatting, charts or whether your formula is scientifically right.
- Works from the saved file, not an open unsaved document.
- A force-killed job can leave a hidden soffice process and a .job-* folder. End or delete them yourself.
- Output drive must support hard links (NTFS does).
