# Simulator-Verified Analog Filter Design Agent

Can a local language model choose standard components for a second-order low-pass filter using feedback from ngspice? Across four cases and five seeds per case, **the numerical baseline passed 1 of 20 runs. The Qwen agent passed 0 of 20.** Both had a budget of 30 scored simulator calls per run. In every agent run, Qwen proposed one design, received its measured response, then repeated that same design four times until the stall rule ended the run. [All 40 runs](results/official/results.csv) · [Results by case and seed](results/official/summary.md)

## Inspect a design

Case A asked for a 1 kHz half-power cutoff within ±5%, at least 25 dB attenuation at 5 kHz, and at most 1 dB of peaking. On seed 4, the baseline selected **R1 = 1.5 kΩ, R2 = 20 kΩ, C1 = 82 nF and C2 = 10 nF**. On its 30th call, ngspice measured **1,045.85 Hz**, **27.6904 dB** attenuation and **0.0159 dB** peaking. A fresh simulator process verified the pass. [CLI output](results/official/runs/case_a_baseline_seed4.txt) · [Candidate-by-candidate trace](results/official/runs/case_a_baseline_seed4.jsonl)

The plots use seed 1, selected before the experiment. In the Case A plot, the baseline met the cutoff target but reached only 19.85 dB attenuation at 5 kHz. The agent's cutoff lay above the sweep. The shaded band marks the cutoff window and the orange box marks the stopband requirement.

![Case A, seed 1. The baseline curve reaches the cutoff window but misses the stopband target. The agent curve stays near 0 dB at 5 kHz.](results/official/plots/case_a_seed1.svg)

| Case | Cutoff target | Stopband requirement | Passing grid designs out of 1,327,104 | Baseline passes | Agent passes |
|---|---|---|---:|---:|---:|
| A | 1 kHz ±5% | ≥25 dB at 5 kHz | 4,503 | 1/5 | 0/5 |
| B | 1 kHz ±1% | ≥15 dB at 2 kHz | 40 | 0/5 | 0/5 |
| C | 1 kHz ±5% | ≥22 dB at 2 kHz | 0 | 0/5 | 0/5 |
| D | 10 kHz ±5% | ≥22 dB at 40 kHz | 2,195 | 0/5 | 0/5 |

## Reproduce from a fresh Windows clone

**Environment.** The verified setup uses 64-bit Windows 11, Git, Python 3.13.7, NumPy 2.5.5, PySpice 1.5, the shared ngspice 34 DLL, and Ollama 0.40.19. The reference machine had an RTX 4060 Laptop GPU with 8 GB VRAM. The experiment runs locally. The initial dependency and model downloads require internet access. [Official environment](results/official/env.json)

**1. Open the repository.** Clone this repository using the URL in GitHub’s **Code** menu and open PowerShell in the clone. Git attributes preserve the LF file bytes that the freeze check hashes on Windows. If you already have a matching Python environment, set `$python` to its interpreter and skip the installation commands.

```powershell
$env:PYTHONDONTWRITEBYTECODE = "1"
$env:PYTHONIOENCODING = "utf-8"
py -3.13 -m venv .venv
$python = (Resolve-Path .venv/Scripts/python.exe).Path
& $python -m pip install -r requirements.txt
if ($LASTEXITCODE -ne 0) { throw "Python dependency installation failed" }
& ./.venv/Scripts/pyspice-post-installation.exe --install-ngspice-dll
if ($LASTEXITCODE -ne 0) { throw "ngspice DLL installation failed" }
```

PySpice uses the native shared library to simulate the circuit. If you already have ngspice 34 installed separately, set `NGSPICE_LIBRARY_PATH` to the full path to its 64-bit DLL. The [short baseline demo](#shorter-demonstrations) works with just Python and ngspice.

**2. Check the model and run.** Start the local Ollama service. If the model is missing, run `ollama pull qwen3:4b`. The tag can change upstream. The official mode requires the exact digest `359d7dd4bcdab3d86b87d73ac27966f4dbb9f5efdfcc75d34a8764a09474fae7`. A digest mismatch requires a copy of the recorded model for an exact reproduction. [Freeze manifest](freeze.json)

Use a fresh output folder for a new comparison. An interrupted run resumes when you repeat the command with the same folder. Keep the same Git commit until the output check finishes.

```powershell
& $python -m eval.freeze check
if ($LASTEXITCODE -ne 0) { throw "Freeze check failed" }
& $python -m eval.compare --official --out results/rerun
if ($LASTEXITCODE -ne 0) { throw "Comparison ended with exit code $LASTEXITCODE" }
& $python -m eval.check_results --out results/rerun
if ($LASTEXITCODE -ne 0) { throw "Output check failed" }
```

A successful reproduction produces **40 traces** in `results/rerun/runs/` and **11 passing checks** in `results/rerun/checks.json`. Open `results/rerun/summary.md` for outcomes and `results/rerun/plots/` for the four seed-1 response plots. The checker validates the recorded run-start commit against the current commit and writes its report in the specified output folder. The original checks were recorded before the results commit. [Archived official checks](results/official/checks.json)

**3. Compare with the published runs.** The 11 checks validate the rerun against its own traces. Compare the two CSVs to check agreement with the official outcomes. This PowerShell command prints a row for each difference in the listed fields.

```powershell
$official = Import-Csv results/official/results.csv
$rerun = Import-Csv results/rerun/results.csv
Compare-Object $official $rerun -Property case,method,seed,status,first_pass_call,sim_calls,attempts,verify_match
```

On December 7, 2026, a clean clone of results commit `ab4475c` on the original Windows machine passed the freeze check, completed the comparison in 4 min 14 s, and passed all 11 output checks. The CSV comparison above produced no differences. All 20 baseline traces were byte-identical. Of 609 simulator score records across both methods, 608 matched exactly. In Case A, seed 2, the live agent proposed two 10 nF capacitors in place of the original two 1 nF capacitors. Both runs scored one candidate and stalled after four repeats. This test reused the existing Python environment and local model.

## How the experiment works

- **Circuit and scorer.** Both methods choose nominal E24 resistors and E12 capacitors for the same unity-gain Sallen-Key filter with an ideal buffer. The scorer interpolates gain in dB against log frequency. It measures cutoff at half power (−3.0103 dB relative to the exact 0 dB DC gain) and logs the exact −3.0000 dB crossing separately. It also checks attenuation at the specified stopband frequency and maximum sampled peaking against the 1 dB limit.
- **Search.** The baseline starts from a seeded random design and polls neighboring component values, accepting the first improvement in the violation score. The agent uses schema-constrained JSON, with thinking off. Each request includes the public spec, netlist, legal values, remaining simulator budget and the agent's scored history. A repeated proposal returns the cached result and consumes one proposal attempt. Each method stops at its first pass. [Public specs](specs) · [Frozen settings](freeze.json)
- **Independent checks.** The evaluator enumerates the nominal component grid analytically and simulates the five lowest-violation candidates per case. Case C has a 16.24 dB analytical attenuation bound under its cutoff and peaking constraints, below the requested 22 dB. Both competitors failed all five Case C runs. [Case C oracle](results/official/eval/oracle_c.json) · [Frozen test log](evidence/acceptance_final.txt)

## Publication provenance

Ryan Bush led the experiment with implementation and review assistance from Codex and Claude. The original local freeze commit was `2d01172bc8ee688c49a67fdb27ead455576b7b3a`. The results commit was `ab4475c58dbec94cad4f48d79cc00c0f4041db81`. These IDs identify the original experiment in the archived logs. This public repository starts with a separate snapshot. The 26 frozen source/specification files retain their original hashes. The archived environment and 40 timing records use repository-relative paths in place of the original workstation paths. The measured results, solver traces and model replies are preserved.

## What was known before the freeze

Case A was used for development. The baseline had analytical previews on B–D, the five Case C baseline seeds had already run in ngspice for acceptance, and the analytical grid counts and B/D hand-check designs were known. The official comparison ran all 40 case/method/seed combinations afresh. Cases B–D were first run with the agent in the official comparison. The four cases and five seeds support a descriptive comparison of these two implementations on this ideal circuit.

On the two Case A seed-1 diagnostic prompts, Qwen returned the same minimum-valued tuple after shuffling the schema choices and after shuffling the printed lists. Those checks apply to the tested prompts and seed. [Pilot trace](evidence/pilot/agent_case_a_seed1.jsonl) · [Schema-order diagnostic](evidence/diagnostics/enum_order_case_a_seed1.json) · [Visible-order diagnostic](evidence/diagnostics/visible_order_case_a_seed1.json)

## Shorter demonstrations

From the clone, using the same PowerShell variables, run the passing baseline example or replay an archived agent trace with fresh simulations. Replay uses the saved model replies. The full test suite exercises the scorer, search, simulator error handling and comparison pipeline.

```powershell
& $python -m filter_design.baseline --spec specs/case_a.json --seed 4
& $python -m filter_design.agent --replay results/official/runs/case_a_agent_seed1.jsonl
& $python -m unittest discover -s eval -t . -v
```
