# vdw-benchmark

vdw-benchmark compares 11 DFT-D3 dispersion codes (14 builds) under identical conditions: the same damping, parameters and cutoffs, the same aluminium formate cells from 104 to 104,000 atoms, and the same hardware. For each code it records how far its energy, forces and stress are from Grimme's reference program and from VASP, how fast it runs, how large a system it can compute and how much memory it needs. Matched to VASP's cutoffs, every code gives VASP's D3 energy to within 0.05 meV per cell, so speed, the largest system and memory are what separate them.

## Choose a code with your coding agent

Paste this prompt into your coding agent (Claude Code, Codex or another). It reads the `vdw-benchmark` skill in deng-group/agent-skills, asks what you care about (GPU or CPU, system size, agreement with VASP, stress, damping, the program you run), and names the code to use with the measurements behind the choice.

```text
Read the skill at https://github.com/deng-group/agent-skills/blob/main/skills/vdw-benchmark/SKILL.md (clone https://github.com/deng-group/vdw-benchmark for the results it draws on) and follow it to choose a DFT-D3 dispersion code for my simulations. Ask me what I care about before you recommend one.
```

## Speed against accuracy

<p>
<img src="results/2026-11-29-remeasure/figures/speed_zero-vasp.png" width="100%" alt="Force difference against time per call, zero damping, VASP's cutoffs">
</p>

Zero damping at VASP's cutoffs (95 Bohr for pairs, 40 Bohr for coordination numbers). Time per call of energy, forces and stress at 6,656 atoms against the largest force difference from Grimme's dftd3 program. GPU codes ran on one RTX 5090, CPU codes on one 64-core EPYC 9354 node. Grimme's program itself has zero difference and is drawn at $10^{-5}$ meV/$\mathrm{\AA}$.

<p>
<img src="results/2026-11-29-remeasure/figures/speed_bj-short.png" width="100%" alt="Force difference against time per call, BJ damping, 12 angstrom cutoff">
</p>

Becke-Johnson damping at a 12 $\mathrm{\AA}$ pair cutoff, the truncation machine-learning potentials often use for speed. Same axes.

## More

- **[Method](docs/benchmark.md#method)**
- [All results](docs/benchmark.md#results-alf-2026-11-29)
- [Future work](docs/benchmark.md#future-work)
- [What is new](docs/benchmark.md#what-is-new-here)

## Citation and licence

Cite with `CITATION.cff`. MIT licence.
