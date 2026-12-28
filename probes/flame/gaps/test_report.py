"""CPU-only checks for the registered decisions."""
from contextlib import redirect_stdout
from io import StringIO
from report import summarize

plain = [{"gap_ms": 1.0}] + [{"gap_ms": .01}] * 127
rounds = []
for i in range(210):
    ready = i % 5 != 0
    rounds.append(dict(burst="a", k=2, accepted=1, kept=2, prepared=str(int(ready)),
                       draft_start_s=0, draft_end_s=.003, check_start_s=.004, check_end_s=.021,
                       next_draft_start_s=".0212" if i < 200 else "", cpu_start_ms=.1,
                       check_to_draft_ms=.2 if i < 200 else "", draft_to_check_ms=.1 if ready else 1.1,
                       round_ms=21, next_draft_to_check_ms=.1))
log = StringIO()
with redirect_stdout(log):
    summarize(plain, rounds)
for row in ("miss_share=0.200000", "gpu_accept ms=0.200000 limit_ms=0.25 KILL",
            "prepare_all ms=0.200000 limit_ms=0.3 KILL", "encode_draft ms=0.100000 limit_ms=0.1 OPEN",
            "first_gap ms=1.000000 limit_ms=0.5 OPEN", "steady_gap ms=0.010000 limit_ms=0.05 KILL",
            "check_to_draft_ms n=200", "both_gaps_ms n=200 median=0.300000 p90=0.300000 sum=60.000000"):
    assert row in log.getvalue(), row
print("Gap summary CPU fixtures passed.")
