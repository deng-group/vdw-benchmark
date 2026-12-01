---
name: vdw-benchmark
description: Choose, run and check a DFT-D3 dispersion-correction code for periodic simulations with machine-learning potentials or DFT, from an independent benchmark of 14 builds of D3 code (torch-dftd, simple-dftd3, Grimme's dftd3, SevenNet, LASP-D3, LAMMPS, GPUMD, NVIDIA ALCHEMI nvalchemiops, FourierD3) against each other and against VASP's own D3 energy. Use when the user asks which D3 code to use, why a D3 energy or stress disagrees with VASP, how large a system a D3 code can handle on a GPU, what cutoff to set, or wants to benchmark D3 on their own structures or add a D3 code to the benchmark with d3bench.
---

# vdw-benchmark

This skill comes with the `vdw-benchmark` repository, whose root is two directories above the folder holding this file. The package there is `d3bench`. Its results are in `ROOT/results/2026-11-29-remeasure/`, and every number below comes from those CSVs: aluminium formate (ALF) cells from 104 to 104,000 atoms, GPU codes on one RTX 5090 (32 GB), and CPU codes on whole 64-core AMD EPYC 9354 nodes.

## What the benchmark found

Matched to VASP's cutoffs (95 Bohr for pairs, 40 Bohr for coordination numbers), the nine codes with zero damping all give VASP's `Edisp` to within 0.048 to 0.055 meV per cell. Accuracy therefore does not separate them; speed, the size of system each can compute, and memory do.

## Ask first

Before naming a code, ask the user what they care about, in one message, and wait for the answers. Skip a question the conversation has already answered.

1. **Hardware:** a GPU (which card, how much memory), or CPU only?
2. **System size:** how many atoms per cell, now and at most?
3. **Agreement with DFT:** must the D3 energy match VASP's (`IVDW = 11` or `12`), or is a short cutoff acceptable for speed?
4. **Stress:** is the cell free to move (NPT MD, cell relaxation)?
5. **Damping:** zero (`D3(0)`) or Becke-Johnson (`D3(BJ)`)?
6. **Program:** what calls the D3 term (ASE, LAMMPS, GPUMD, a PyTorch MLIP)?
7. **Gas-phase molecules:** are isolated molecules in vacuum part of the energies (adsorption, binding)?

Then choose from the table below. Give the user the code, how to call it from their program, the cutoff to set, and the measured numbers behind the choice. If two rows conflict (a GPU with a stress requirement at 12 $\mathrm{\AA}$), say which requirement decided.

## Choose a code

Answer from this table, and quote the measured basis with it. These are ALF measurements on one GPU model. Say so when the user's system is very different, for example a dense metal or a much larger unit cell.

| The user's case | Code | Measured basis |
|---|---|---|
| GPU, VASP's cutoffs, under about 20,000 atoms | SevenNet's D3 or LASP-D3 | SevenNet 0.042 s per call at 6,656 atoms, but its time grows as $N^{1.85}$ and it fails at 35,672 atoms; LASP-D3 0.21 s |
| GPU, VASP's cutoffs, above 22,464 atoms | LASP-D3 | reaches 104,000 atoms in 0.55 GiB of GPU memory; torch-dftd runs out of 32 GB at 832 atoms |
| CPU only, VASP's cutoffs | LAMMPS `pair_style dispersion/d3` on MPI ranks, or simple-dftd3 built with OpenMP | 1.04 s and 1.52 s per call at 6,656 atoms on 64 cores; both reach 104,000 atoms |
| GPU, 12 $\mathrm{\AA}$ pair cutoff, BJ damping | nvalchemiops for speed below 75,816 atoms; LASP-D3 for memory; GPUMD's `dftd3` inside GPUMD runs | 0.0049 s, 0.010 s and 0.0067 s per call at 6,656 atoms; nvalchemiops holds 28 GiB at 75,816 atoms and runs out at 104,000; LASP-D3 holds 0.55 GiB at 104,000 |
| D3 energy must equal VASP's to 0.1 meV per cell | any code at VASP's cutoffs except nvalchemiops and FourierD3 | BJ damping: nine codes within 0.064 to 0.071 meV per cell; FourierD3 1.03, nvalchemiops 7.03 |
| Gas-phase reference molecules at 12 $\mathrm{\AA}$ | not LASP-D3 | it puts isolated molecules 9.8 to 115.4 meV above torch-dftd (ethanol worst) |
| Stress or NPT dynamics | VASP's cutoffs, or a code without a pair cutoff | at 12 $\mathrm{\AA}$ every real-space code's stress is 24.6 to 25.3 MPa off the derivative of its own energy |

- $N$: number of atoms

## Check the settings, whatever the code

| Trap | What happens | What to do |
|---|---|---|
| A 12 $\mathrm{\AA}$ pair cutoff | 84 meV per cell missed on the 104-atom ALF cell (0.81 meV per atom), and stress off by about 25 MPa | use 95 Bohr for energies and stress, or a cutoff-free method |
| The PyPI wheel of simple-dftd3 (`dftd3`) | built without OpenMP: one core whatever `OMP_NUM_THREADS` says | build it with OpenMP: `ROOT/external/build_simple_dftd3_openmp.sh` |
| simple-dftd3's shipped pair cutoff of 60 Bohr | 3.0 meV per cell from VASP on average | set the cutoffs explicitly |
| nvalchemiops | its coordination-number cutoff is the pair cutoff | do not compare it with VASP at VASP's cutoffs |
| GPUMD's `dftd3` | at most 10,000 neighbours per atom; VASP's cutoff needs about 37,000 on ALF and ends in an illegal memory access | 12 $\mathrm{\AA}$ only |
| torch-dftd (also behind MACE's and Symmetrix's `dispersion=True`) | dense pair tensors: 8.4 GiB at 104 atoms at VASP's cutoffs | use a short cutoff or another code for large cells |
| VASP's printed `VDW_RADIUS = 50.2022` | 0.07 $\mathrm{\AA}$ shorter than 95 Bohr | worth about 0.005 meV per cell on ALF; ignore it |

## Run it on the user's structures

Read `ROOT/docs/benchmark.md` first: Method and Running it.

1. `pip install -e ROOT[torch-dftd,simple-dftd3,lasp-d3]`, then build the compiled codes the user needs with `ROOT/external/build_*.sh`. Each script names the version that was benchmarked.
2. Write the config (`$D3BENCH_CONFIG`, `./d3bench.json` or `~/.config/d3bench/config.json`) from `ROOT/d3bench.example.json`. `d3bench list` shows what each entry reads.
3. `d3bench run accuracy|vasp|derivatives|scaling|threads --out DIR --repeats 10`. Choose the codes with `--implementations` and the presets with `--presets`. A run resumes: finished cases are kept.
4. `d3bench report DIR` writes the CSVs, then `d3bench figures DIR` writes the one-dot SVGs, `methods_<preset>.csv` and `summary.json`.

Rules for a fair run:
- Give the GPU to one case at a time with nothing else on the card. A shared card inflates times and device memory.
- Run every CPU code on a whole node. Run each case from its own scratch directory, which d3bench does: the ASE wrapper of Grimme's program writes fixed file names in the working directory.
- Report the time per call with its minimum and maximum, and the first-call time separately.

## Add a code

1. Write `src/d3bench/implementations/<module>.py`. It needs `INFO` (name, url, license, language, device `"gpu"` or `"cpu"`, dampings, three_body, shipped_pair_cutoff and shipped_cn_cutoff in $\mathrm{\AA}$ or `"required"`, c6_references), `version()`, and `calculator(settings, options)`. `calculator` returns an ASE calculator and a list of the ways the run departs from `settings`. Import the code inside `calculator`, not at the top of the module.
2. Add the entry to `REGISTRY` in `implementations/__init__.py`, and its options block to `d3bench.example.json`.
3. A setting the code cannot honour is refused by `refusal()`, with the reason, never run with a silent change. A smaller change it must make (a cutoff it cannot set) goes in the departures list.
4. Check it against `dftd3-original` with `d3bench run accuracy`, against VASP with `d3bench run vasp`, and against its own energy with `d3bench run derivatives`, before timing it.
