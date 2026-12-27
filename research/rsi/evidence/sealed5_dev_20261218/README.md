# DEV side of SEALED-5 (lane A, report only)

Brief `claude/taisei-rsi-worker-brief-20261218.md`, lane A 3 (supervisor Cycle 122). The agent of SEALED-5 was fixed there before any number existed: **SHORT-143 lineage
48600 with the final stack, Stage 5 Lunatic, 30k cap**. The final stack is FULL + LASER, because M166 is SUPPORTED (T-20261128-555). Here it plays the 16 dev seeds
42152–42167, with an open-loop replay of the lowest-seed clear. Nothing is chosen from these numbers and there is no verdict. No sealed seed is named or played.
Driver `research/rsi/sealed5_dev.py` (M166's pinned child, layers, record checks and loader under new names), tests `test_sealed5_dev.py`.

**Launch (disclosed).** The first run (50113476211) was cancelled by me before any episode: its stop of 319,000 counts every running episode at its worst case (30,015) and would have refused the last ones.
The second has a stop of 365,000; M166 says about 18,100 decisions per episode, so about 289,000 and 18,000 for the replay are expected (budget 350,000).

## Result (2026-12-18, run 50113574472)

| Dev seeds 42152–42167 | Genuine clears | Lives lost | Bombs | Mean value (cap if cleared) | Mean alive frames | Alive when cut |
|---|---|---|---|---|---|---|
| SHORT-143-48600, FULL + LASER, Stage 5 Lunatic, 30k | **16 of 16** | 35 | 138 | 30,000 | 17,968.5 | 0 |

- 1 to 3 lives lost per episode. The lowest-seed clear (42152) replays digest-equal (19,816 steps). `recompute` and a separate count from the raw runner files agree.
- **309,842 decisions** of 350,000, replay included.
- **The row is full on dev seeds**, as on M166's fresh seeds (24 of 24 for this lineage). SEALED-5 can therefore only show a drop, not a gain, and 16 of 16 there would still allow a true rate of about 83 % (one-sided 95 % bound).
