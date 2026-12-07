# Test Log

Run these tests on your completed application. Record the actual result; do not mark a test as passed unless you performed it.

| Test | Input / action | Expected result | Actual status |
|---|---|---|---|
| 1 | Load included 40-row CSV | Dataset preview appears | Not run |
| 2 | Upload a valid CSV | Rows load successfully | Not run |
| 3 | Upload CSV missing `agent_id` | Clear missing-column error | Not run |
| 4 | Upload an empty CSV | Clear empty-file error | Not run |
| 5 | Put text in `duration_sec` | Validation error | Not run |
| 6 | Put `Maybe` in `resolved` | Validation error | Not run |
| 7 | Analyse a normal transcript | Summary, checklist and tip appear | Not run |
| 8 | Transcript has no greeting | Greeting should score No | Not run |
| 9 | AI returns a quote not present in transcript | Python changes that criterion to No | Not run |
| 10 | Very short or crosstalk transcript | App handles it without crashing; unsupported criteria score No | Not run |

## Prompt improvement
Initial prompt change: add an explicit instruction that unsupported criteria must be scored No and every Yes must include an exact transcript quote.

Re-test after the prompt change and record honestly whether output quality improved.
