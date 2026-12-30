# Coordination risks B1 to B10

| Risk | What Hestia does now | Test (tests/test_reliability.py) |
|---|---|---|
| B1 mixed prerequisites | A task with a failed requirement is skipped | b1 |
| B2 missing, B3 cyclic links | Rejected before anything starts | b2_and_b3 |
| B4 file after failure | The file waits for its requirements | b4 |
| B5 weak success | Answers are done, waiting, pending, failed or unknown; six sends need a status; excuses and questions back aren't done | b5 |
| B6 timeout, late result | Unclear sends stop as "needs check" and are not repeated; plans remember each finished step; a worker that was replaced can't save | b6, tests/test_long_work.py |
| B7 other paths | Team writes wait for your yes; workflows don't retry unclear sends | b7 |
| B8 budgets | Over the task limit is an error | b8 |
| B9 private context | Work built on private results stays private and offline | b9 |
| B10 undo | Undo lists steps that can't be called back | b10 |

When a plan needs a check: "plan <id> step happened" or "plan <id> step did not happen", then "approve plan <id>".

## Limits
- A running operation is not killed on timeout; its late result is ignored.
- Proof comes from the sending handler's reply, not a later lookup of the mailbox or calendar.
- Only send email, create event, book meeting, Todoist add and complete, and Discord/Slack post report that proof.
- Not tried against live accounts.
