# Official comparison summary

- Freeze commit: 2d01172bc8ee688c49a67fdb27ead455576b7b3a  (frozen files clean: True)
- Model: qwen3:4b, digest 359d7dd4bcda…; ngspice 34; Ollama 0.40.19
- Complete: True.  Competitor compute: 0.12 h
- Successes out of five, then each seed (number = calls to first PASS; × = no PASS and why).

## Case A — FEASIBLE (evaluation only: 4503 of 1327104 grid designs pass analytically; ngspice confirmed 5/5; derived label FEASIBLE)
- **baseline** 1/5 — s1:×BUDGET  s2:×BUDGET  s3:×BUDGET  s4:30  s5:×BUDGET; median first-pass call 30 (n=1); budget 4, stalled 0, attempt cap 0, verification failures 0, excluded 0
- **agent** 0/5 — s1:×STALLED  s2:×STALLED  s3:×STALLED  s4:×STALLED  s5:×STALLED; no passes; budget 0, stalled 5, attempt cap 0, verification failures 0, excluded 0
- Seed-1 plot: plots/case_a_seed1.svg

## Case B — FEASIBLE (evaluation only: 40 of 1327104 grid designs pass analytically; ngspice confirmed 5/5; derived label FEASIBLE)
- **baseline** 0/5 — s1:×BUDGET  s2:×BUDGET  s3:×BUDGET  s4:×BUDGET  s5:×BUDGET; no passes; budget 5, stalled 0, attempt cap 0, verification failures 0, excluded 0
- **agent** 0/5 — s1:×STALLED  s2:×STALLED  s3:×STALLED  s4:×STALLED  s5:×STALLED; no passes; budget 0, stalled 5, attempt cap 0, verification failures 0, excluded 0
- Seed-1 plot: plots/case_b_seed1.svg

## Case C — PROVABLY_INFEASIBLE (evaluation only: 0 of 1327104 grid designs pass analytically; ngspice confirmed 0/5; derived label PROVABLY_INFEASIBLE)
- **baseline** 0/5 — s1:×BUDGET  s2:×BUDGET  s3:×BUDGET  s4:×BUDGET  s5:×BUDGET; no passes; budget 5, stalled 0, attempt cap 0, verification failures 0, excluded 0
- **agent** 0/5 — s1:×STALLED  s2:×STALLED  s3:×STALLED  s4:×STALLED  s5:×STALLED; no passes; budget 0, stalled 5, attempt cap 0, verification failures 0, excluded 0
  - Case C check baseline seed 1: ok (max in-tolerance A 7.367406214222442, bound 16.238 dB)
  - Case C check baseline seed 2: ok (max in-tolerance A None, bound 16.238 dB)
  - Case C check baseline seed 3: ok (max in-tolerance A 7.670219687398878, bound 16.238 dB)
  - Case C check baseline seed 4: ok (max in-tolerance A 14.749352097837354, bound 16.238 dB)
  - Case C check baseline seed 5: ok (max in-tolerance A 7.149719566504976, bound 16.238 dB)
  - Case C check agent seed 1: ok (max in-tolerance A None, bound 16.238 dB)
  - Case C check agent seed 2: ok (max in-tolerance A None, bound 16.238 dB)
  - Case C check agent seed 3: ok (max in-tolerance A None, bound 16.238 dB)
  - Case C check agent seed 4: ok (max in-tolerance A None, bound 16.238 dB)
  - Case C check agent seed 5: ok (max in-tolerance A None, bound 16.238 dB)
- Seed-1 plot: plots/case_c_seed1.svg

## Case D — FEASIBLE (evaluation only: 2195 of 1327104 grid designs pass analytically; ngspice confirmed 5/5; derived label FEASIBLE)
- **baseline** 0/5 — s1:×BUDGET  s2:×BUDGET  s3:×BUDGET  s4:×BUDGET  s5:×STALLED; no passes; budget 4, stalled 1, attempt cap 0, verification failures 0, excluded 0
- **agent** 0/5 — s1:×STALLED  s2:×STALLED  s3:×STALLED  s4:×STALLED  s5:×STALLED; no passes; budget 0, stalled 5, attempt cap 0, verification failures 0, excluded 0
- Seed-1 plot: plots/case_d_seed1.svg

## Agent behaviour

- Distinct designs simulated per run: 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1
- Mean model latency 1.5 s per request over 100 requests; timeouts 0

## Reference only

- Chance that 30 distinct uniformly random designs include a pass (from the oracle counts): A 0.097, B 0.001, C 0.000, D 0.048

## Excluded runs

- none
