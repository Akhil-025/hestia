# Hestia integrated build · 28 December 2026

This build adds coordinated work, native document creation and an offline PV workflow to the repaired source tree. It is a partial implementation of the 129-item design. The previous repair notes still describe the base distribution. Keep your existing configuration, databases and Android signing identity private. Extract this release separately and back up local data before switching. Never start two copies against the same schedules.

## First run on Windows

From the extracted hestia_files directory, use the existing Hestia Python environment with its dependencies installed. If starting fresh, use the Python and PyTorch installation sequence in README.md before installing the full requirements. The extra dependency for native documents is odfpy.

```powershell
python -m pip install odfpy==1.4.1
python workshop.py doctor
python workshop.py pv examples/pv-demo.csv --pdf
```

The sample uses synthetic measurements. Omit --pdf to use only Python. PDF export looks for soffice on PATH or in the usual Windows installation directories. The worker uses a temporary LibreOffice profile. Outputs go under data/metis/made in the working directory. Use a local drive with hard links, such as NTFS. The writer preserves existing files and gives collisions numbered names. A failed batch can leave already completed outputs. Receipts contain the path, byte count, file type and SHA-256. Verification means the generated package reopened and contained content. Check layout and claims before distribution.

For the full assistant, after installing the dependencies, configure as in README.md and run the following commands.

```powershell
if (-not (Test-Path ./config/laptop_config.yaml)) {
    Copy-Item ./config/laptop_config.example.yaml ./config/laptop_config.yaml
}
python main.py --check-config
python main.py
```

## Commands to try

- “What can Tethys do about LibreOffice?” checks local package and executable detection.
- “Create an ODT called Lab notes: The inlet pressure was 101 kPa.” creates a Writer document.
- “Create an ODP called Progress: ## Results” followed by text on the next line creates an Impress slide. Use ## headings on separate lines to start sections. Draw uses editable text frames.
- “Research entropy and make an ODT about it” requires a working research provider and team processing. This collects brief findings, which can include private results. Treat the output as a local draft.
- For larger inputs use the file commands below. Supply UTF-8 text. Use one header row and a consistent number of columns for CSV. Numbers with leading zeros and formula-like text are kept as strings.

```powershell
python workshop.py ods examples/pv-demo.csv
python workshop.py odt notes.txt --pdf
python workshop.py odp outline.md
python workshop.py odg outline.md
```

The PV command requires setup, tilt_deg, Pm_W and G_W_m2. Use angles from 0 through 90°, nonnegative power and strictly positive irradiance. The workbook contains measurements, inclusion decisions, group statistics and a source digest. Means are unweighted within setup and tilt. SD is the sample SD and is undefined for singletons. Results are static values. Regenerate from the source after editing. This workflow does not infer causality, check instrument calibration, run cross-validation, retrieve literature or send email.

## What changed

- Hecate now has 33 strengths and 46 provider routes representing all 21 intent owners. Seven new read paths cover laptop capabilities, home overview, paired devices, Alexa status, protection status, pantry and game scores. The 1,044-intent registry remains unchanged. Runtime configuration controls availability.
- Graph validation rejects duplicate IDs, dangling references, cycles and excess tasks. Standard dependencies require all successes. Optional links wait for settlement. An alternatives group needs one success. Teaching uses alternative sources. Existing plans with invalid links can now fail explicitly.
- Late workers cannot overwrite accepted task states. The dispatcher rechecks cancellation before calling a provider. Already running OS operations may still finish. Reconcile external effects before repeating a request.
- Plan steps handle empty responses, pending results and failures conservatively. A legacy provider using an unrecognized status may need an adapter. Response text alone still cannot establish that a physical effect occurred.
- Metis routes explicit native output requests to the shared OpenDocument writer. Tethys reports availability. Hephaestus supplies the PV checks through workshop.py. Existing non-native commands retain their usual formats.
- Chronos and the legacy Mnemosyne store handle their own reminder writes.

## Limits

Existing phone, TV, Alexa and Windows controls require compatible hardware, pairing, app permissions and applicable services. No new remote privileges, unrestricted device controller or rebuilt Android client is included. This build does not implement live UNO editing of open documents, Base or Math automation, full-fidelity template conversion, arbitrary GUI control, universal undo, every planned workflow, or exactly-once external delivery. File creation does not authorize sharing. There is no automatic installation of third-party applications.

## Verification · 29 December 2026

Two selected suites ran against byte-identical Python sources on Linux. The environment used the project's tests/_stubs as fallback dependencies. Tests include simulated providers and device responses.

| Suite | Passed | Skipped |
|---|---:|---:|
| Team, integration, boundaries, Metis, platform, agents, events, Aeolus, Tethys, Alexa, devices, Chronos recurrence and reminders, Mnemosyne | 752 | 3 |
| Repair contracts, Hecate golden tests, routing tiers, Hecate, intent contracts and snapshots | 320 | 0 |

Two skipped Windows checks require PowerShell. One semantic search check requires real ChromaDB. The test runs reported deprecation warnings. The million-prompt run from the earlier audit was not repeated for this build.

Separate LibreOfficeDev 26.8 Linux checks exported four sample files to PDF. The Calc summary, Writer report and Impress slides contained the expected mean 0.1275 m² for the two Bare records. One row had zero irradiance and was excluded. Draw exported one page of editable-source text. No live Windows, phone, TV or Alexa session was controlled.
