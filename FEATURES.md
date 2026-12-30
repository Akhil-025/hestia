# The plan's 129 features, one by one

**New** built or completed in steps 0 to 9, with a test. **Had** was in Hestia before; its existing tests pass, and I added nothing. **Part** some of it works; the note says what is missing. **No** isn't built.
I judged **Had** and **Part** from the code and its tests, not by trying every acceptance point in the plan.
Nothing here is confirmed on Windows, a phone, a TV or an Echo.

| ID | State | Note |
|---|---|---|
| T001 target resolution | Part | Workbooks need a full path; the TV and devices ask which one. No common resolver for sheets and selections |
| T002 compound requests | Part | Laptop and home requests run only when every part is understood |
| T003 continuity | Part | "The PV project" is always the latest one. "No, it was 300" corrects the last entry |
| T004 negation, conditions | Part | "Don't", "what if" and "my friend said" stop every ability that changes something. Conditions are refused, not waited for |
| T005 Hinglish, voice | Part | Everyday requests, times and emergencies in Hinglish work without a model; other sentences need it |
| T006 capabilities at runtime | Part | Laptop, office and TV report theirs |
| T007 autonomy | Had | |
| T008 job resume | New | Also fixes finished steps being forgotten after a crash |
| T009 stop and takeover | Had | |
| T010 recovery class | Part | Plans name steps that can't be called back; undo on Windows is compared with the old state. Additions can be undone, and what can't be put back is named |
| T011 resources | Had | |
| T012 offline | Part | PV, study, trips, meals and TV work without a language model |
| T013 crash diagnostics | Part | Reasons are stored with jobs, plans and laptop changes |
| T014 untrusted content | Had | |
| T015 to T021 windows, controls, focus, dialogs, mouse, displays, visual fallback | Had | |
| T022 long tables | No | |
| T023, T024 clipboard, waiting for programs | Part | |
| T025 workspaces | Had | Without monitor layouts |
| T026 teach by showing | Part | Learns steps she did herself, not a recording of yours |
| T027 to T029 office discovery, sessions, bridge | New | |
| T030 open documents | Part | Refuses a workbook that is open; doesn't edit live documents |
| T031 versioned saving | New | |
| T032 formats | Part | OpenDocument and PDF; no round-trip check for Word or Excel files |
| T033 templates | No | |
| T034 links and macros off | New | |
| T035 batch conversion | No | |
| T036 to T043 Writer editing, equations, references, review, Zotero, mail merge | No | New reports have styles, tables, figures and captions |
| T044 proofing | Part | Finds empty pages and text off the page |
| T045 import | Part | CSV only |
| T046, T047 navigation, ranges | No | |
| T048 formulas | Part | Changes existing ones; writes its own in the PV workbook |
| T049 formula audit | Part | Finds error values and compares with Python |
| T050 data quality | New | Counted, excluded and "check" add up to all records |
| T051 presentation | Part | Number formats, header rows, page fit |
| T052 to T054 summaries, charts, statistics | New | For PV data |
| T055 optimisation in Calc | No | Hephaestus has optimisation of its own |
| T056 traceability | New | |
| T057, T058, T060, T061 Impress and Draw | Part | New slides with tables and figures, checked as PDF |
| T059, T062 to T064 presenting, PDF edits, Math, Base | No | |
| T065 to T068, T070 to T074, T076 to T082 files, apps, health, power, network, storage, services, virtual machines | New | All 315 changing operations now have a read-back or a manual step |
| T069 cloud folders | No | |
| T075 ASUS controller | No | |
| T083 to T088, T090, T091 browser, research, forms, mail, calendar, media, dashboards | Had | |
| T089 study | New | |
| T092, T096 to T100, T102, T107, T109 projects, FEM, meshing, CFD cases, thermodynamics, plots, code | Had | Hephaestus's own tools; no Ansys, SolidWorks or AutoCAD |
| T093 to T095 CAD editing, drawings | No | |
| T101 CFD convergence, T103 MATLAB | No | |
| T104 experiments | New | PV readings |
| T105, T106 sweeps, machine learning | Part | Sensitivity and Pareto exist; no resumable sweeps, no grouped validation |
| T108 paper | Part | Report from checked data; no literature |
| T110 to T114 devices, companion, Android, iPhone | Had | |
| T115, T116 TV | New | |
| T117 to T119 Alexa, home, handoff | Had | |
| T120 command centre | Part | Jobs and plans show their state in chat |
| T121 to T125 voice, routines, events, models, preferences | Had | |
| T126 adapter kit | Part | Plugins, without the full adapter contract |
| T127 support export | No | |
| T128 performance | No | |
| T129 accessibility | Part | |
