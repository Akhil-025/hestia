# Step 4: specialists and named questions

A team request can now reach: laptop, home, devices, Alexa, security, pantry, game scores, workbook check, cooking, leisure and evidence check. Every one of these only reads.
Examples: "team: use the groceries I have to plan dinner", "team: check my workbook and my laptop readiness".
The workbook check also works on its own: "check the last workbook change".

The twelve named questions from the plan are published in each module's manifest, for modules to ask through self.queries.
Each answers with a state (ok, unavailable, unknown) and the time. Limits:
- export_review finds blank, tiny or unopenable page images. It does not find clipping.
- decision_constraints, calculation_review and destination_review judge the values they are given.
- activity_options has no durations or costs, because none are recorded.
- pantry_availability checks presence, not amounts.
- Evidence check needs a language model and your document library.
- Not tried with a real home hub, library or Windows.
