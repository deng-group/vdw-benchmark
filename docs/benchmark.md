# vdw-benchmark: method and full results

**Once their cutoffs match VASP's, the nine codes with zero damping all give VASP's own D3 energy to within 0.048 to 0.055 meV per cell, so accuracy does not separate them. What does is the size of system each can compute: at VASP's cutoffs only four reach 104,000 atoms (LASP-D3 in both builds, LAMMPS on 64 MPI ranks, and simple-dftd3 built with OpenMP).**

This repository benchmarks 14 builds of D3 dispersion-correction code (11 codes, some in more than one build) and holds the `d3bench` package that runs it. Every code is given the same physics (damping, functional parameters, cutoffs, no three-body term), on the same structures and the same machine. For each one d3bench records:

- the energy, force and stress differences from Grimme's reference program and from VASP's own D3 energy;
- the time per call, its spread and the first-call time;
- the peak GPU memory, the peak host memory and the CPU cores kept busy;
- the largest system computed, and what stopped it.

Each case runs in a process of its own, so its memory is its own.

At VASP's cutoffs (zero damping, 95 Bohr pair cutoff) the fastest code at 6,656 atoms is SevenNet, 0.042 s per call. Its time grows as $N^{1.85}$, though, and it fails at 35,672 atoms, so it is not the code for large cells. LASP-D3 takes 0.21 s at 6,656 atoms, reaches 104,000 atoms and holds 0.55 GiB of GPU memory there. torch-dftd runs out of the card's 32 GB at 832 atoms.

- $N$: number of atoms

## What is new here

Each D3 code's own paper compares it with one or two others, under that paper's own settings. No paper or repository was found that runs them all side by side. The survey behind this covered 14 OpenAlex queries, the works citing the LASP-D3, FourierD3, simple-dftd3 and NEP-D3 papers, and a GitHub search (2026-12-01). Finding nothing in a survey is weak evidence, not proof.

| What this benchmark shows | Closest published work | New? |
|---|---|---|
| 14 builds of D3 code run with the same settings, structures and hardware | LASP-D3 [4] compares itself with the existing implementations; FourierD3 [6] with torch-dftd; ABC-flash [11] (three-body term only) with one GPU code; NVIDIA's ALCHEMI documentation compares its own back ends | yes |
| Every code checked against a DFT code's own D3 energy (VASP `Edisp`), with zero and BJ damping | none found | yes |
| Problems specific to one code (Future work, under Results) | none found | yes |
| A hard 12 $\mathrm{\AA}$ cutoff puts the stress about 25 MPa off the derivative of the code's own energy | none found for D3 codes; that the energy error falls as $r_\mathrm{c}^{-3}$ is textbook | partly |
| LASP-D3 scales linearly and needs little memory | LASP-D3's own paper [4] | confirms it |
| Whether D3 itself is accurate in solids | DFT-D3 for solid-state materials [12] | not asked here |
| One method compared across codes, as a paper in itself | revPBE-D3 water across six DFT codes [13] | the same kind of study |

- $r_\mathrm{c}$: pair cutoff ($\mathrm{\AA}$)

## Implementations

| entry | code | version (commit) | device | language | damping | cutoffs it lets one set | C6 reference tables | licence |
|---|---|---|---|---|---|---|---|---|
| `dftd3-original` | Grimme's dftd3 program v3.1 (loriab mirror), through ASE | 8e5463e | CPU, serial | Fortran program, file I/O | zero, BJ | pair, CN | 5 per element | GPL-1.0 |
| `simple-dftd3` | simple-dftd3 (Grimme group), PyPI wheel `dftd3` | 1.7.0 | CPU, serial (the wheel has no OpenMP) | Fortran library, Python API | zero, BJ | pair, CN | up to 7 | LGPL-3.0 |
| `simple-dftd3-openmp` | the same source built with OpenMP (`external/build_simple_dftd3_openmp.sh`) | v1.7.0 (84cb7cd) | CPU, OpenMP | as above | zero, BJ | pair, CN | up to 7 | LGPL-3.0 |
| `simple-dftd3-ewald` | the wheel, two-body term summed over the reciprocal lattice (no pair cutoff) | 1.7.0 | CPU, serial | as above | zero, BJ | CN | up to 7 | LGPL-3.0 |
| `torch-dftd` | torch-dftd (Preferred Networks), float64 | 0.5.3 | GPU | PyTorch | zero, BJ | pair, CN | 5 | MIT |
| `torch-dftd-float32` | the same in float32 | 0.5.3 | GPU | PyTorch | zero, BJ | pair, CN | 5 | MIT |
| `sevenn` | SevenNet CUDA D3 (port of the Fortran code) | 0.13.0 | GPU | CUDA, ctypes | zero, BJ | pair, CN | 5 | GPL-3.0 |
| `lasp-d3` | LASP-D3 (Luo, Shang, Liu 2026), original tables | 3.0.1 (ef0fa8f) | GPU | CUDA, C API (cffi) | zero, BJ | pair, CN (required) | 5 | none stated |
| `lasp-d3-extended` | LASP-D3 built with `-DUSE_EXTENDED_PARAMETERS=ON` | 3.0.1 (ef0fa8f) | GPU | as above | zero, BJ | pair, CN (required) | 7 | none stated |
| `lammps` | LAMMPS `pair_style dispersion/d3` (EXTRA-PAIR), through ASE LAMMPSlib | stable_30Sep2026_update1 (098ffde) | CPU, serial | C++ library | zero, BJ | pair, CN (required) | 5 | GPL-2.0 |
| `lammps-mpi` | the same source built with MPI (`external/build_lammps_mpi.sh`), run as `lmp_mpi` on 64 ranks | stable_30Sep2026_update1 (098ffde) | CPU, MPI | C++ program, file I/O | zero, BJ | pair, CN (required) | 5 | GPL-2.0 |
| `gpumd` | GPUMD `dftd3` keyword (on top of NEP89; D3 = with minus without, timed by GPUMD's own run timer) | 91287ce | GPU | CUDA program, file I/O | BJ only | pair, CN (required) | 5 | GPL-3.0 |
| `nvalchemiops` | NVIDIA ALCHEMI Toolkit-Ops (tables from torch-dftd), warp-lang 1.19.0 | 0.5.0 | GPU | Warp kernels, PyTorch API | BJ only | pair (CN uses the pair list) | supplied by caller | Apache-2.0 |
| `fourierd3` | FourierD3-torch (Valeeva et al. 2026), particle mesh, torch-pme 0.5.0 | 0.1.0 (b463d97) | GPU | PyTorch, torch-pme | BJ only | CN (no pair cutoff) | low-rank fit | MIT |

Listed but not run:

| code | why not |
|---|---|
| tad-dftd3 0.7.0 (Grimme group, PyTorch) | molecules only: no periodic cell, and no zero damping |
| VASP `IVDW = 11/12` | inside a DFT code; it is the reference the matched presets copy, not a library one can call |
| MACE `mace_mp(dispersion=True)`, Symmetrix `dispersion=True` | wrappers of torch-dftd |
| FourierD3-acc (NVIDIA-BioNeMo), nvalchemiops JAX, dftd3-jax | JAX back ends; not yet wired in |
| ABC-flash | three-body term only |

## Method

### Settings

| preset | damping | pair cutoff | coordination-number cutoff | meaning |
|---|---|---|---|---|
| `zero-vasp` | zero (original) | 50.2718 $\mathrm{\AA}$ (95 Bohr) | 21.1671 $\mathrm{\AA}$ (40 Bohr) | VASP's cutoffs for `IVDW = 11` (see below) |
| `bj-vasp` | Becke-Johnson | 50.2718 $\mathrm{\AA}$ | 21.1671 $\mathrm{\AA}$ | the same for `IVDW = 12` |
| `zero-short`, `bj-short` | as above | 12 $\mathrm{\AA}$ | 6 $\mathrm{\AA}$ | GPUMD's documented NEP-D3 cutoffs; the truncation MLIP users choose for speed |
| `zero-shipped`, `bj-shipped` | as above | each code's default | each code's default | what a user gets without touching the cutoffs |

PBE parameters throughout, no three-body term.

VASP prints `VDW_RADIUS = 50.2022` $\mathrm{\AA}$ and `VDW_CNRADIUS = 21.1671` $\mathrm{\AA}$. The coordination-number cutoff is exactly 40 Bohr. The pair cutoff d3bench uses is 95 Bohr, 0.07 $\mathrm{\AA}$ longer than VASP's. On the empty cell the truncation error falls by about 0.08 meV per cell per $\mathrm{\AA}$ near 50 $\mathrm{\AA}$ (`convergence.csv`), so the difference is worth about 0.005 meV per cell, a tenth of VASP's print precision.

- An implementation that cannot honour a preset is recorded as refused, with the reason.
- Where it runs with a departure from the preset, the case records that too, for example nvalchemiops computing coordination numbers within the pair cutoff.

### Structures

Aluminium formate, ALF: Al(HCOO)3, cubic Im-3, a = 11.4477 $\mathrm{\AA}$.

| set | what | used for |
|---|---|---|
| accuracy | the empty 104-atom cell and the cell with six CO2 (one per small cavity, 122 atoms); each as given and with every atom displaced at random by up to 0.1 $\mathrm{\AA}$; the empty cell also under a small general strain | agreement between codes (energy, forces, stress) |
| VASP | 50 VASP 6.3.0 PBE-D3 (`IVDW = 11`, PREC Accurate, ENCUT 520) single points: the empty cell; CO2, H2O, CO, N2, CH4, ethanol and formic acid placed rigidly in its large and small cavity in three orientations; each guest alone in a 20 $\mathrm{\AA}$ box. Reference: VASP's own D3 energy (`Edisp`); for BJ damping the same 50 structures with VASP 6.5.1 and `IVDW = 12` (`alf-guests-ivdw12.extxyz`). VASP prints no separate D3 forces or stress, so this reference is the energy only. | agreement with a DFT code |
| derivatives | the rattled and the strained empty cell | are forces and stress the derivatives of the code's own energy? |
| scaling | the empty cell repeated n x n x n, 104 to 104,000 atoms | time, GPU memory, host memory, CPU cores used |
| threads | the 4 x 4 x 4 cell (6,656 atoms), OpenMP threads from 1 to 128 | parallel efficiency of simple-dftd3-openmp |

### Protocol

For each case one worker process, in a scratch directory of its own:

1. builds the calculator (set-up time);
2. evaluates energy, forces and stress once (first-call time, which includes compilation and table loading);
3. stores those values;
4. times further calls (`--repeats`, 10 in the published results) on copies displaced at random by up to 0.01 $\mathrm{\AA}$, so no code can return a cached result. The median of these is the time per call (energy, forces and stress together, as an MD step needs them); the minimum and maximum are kept too.

A monitor samples the worker's process tree every 20 ms:

- resident host memory;
- CPU time;
- the GPU memory NVML attributes to those processes;
- the device's used memory above its idle level;
- GPU utilisation.

Peak GPU memory includes the CUDA context (about 0.3 to 0.5 GiB per process).

- A scaling run stops at an implementation's first failure: out of memory, an error, or a call over the 900 s case limit.
- The derivative check takes central differences of the energy along 12 random atomic coordinates ($h$ = 0.001 $\mathrm{\AA}$) and the six strain components ($\varepsilon$ = 0.0001), and compares them with the code's own forces and stress.
- The convergence check compares simple-dftd3's energy at pair cutoffs from 10 to 80 $\mathrm{\AA}$ with its reciprocal-lattice (Ewald) sum, which has no pair cutoff.
- GPUMD's D3 is timed alone: GPUMD's own run timer over 10 steps, with the same run without `dftd3` subtracted. Its time with two program start-ups per call is 1.5 s even at 104 atoms.

Hardware (`results/<run>/hardware.json`):

- GPU codes on one NVIDIA RTX 5090 (32 GB, driver 590.48, host Intel Core Ultra 9 285K), with nothing else on the card;
- CPU scaling on whole AMD EPYC 9354 nodes (64 cores);
- CPU checks and the thread study on AMD EPYC 7742 nodes (128 cores).

## Results (ALF, 2026-11-29)

Every number below is in `results/2026-11-29-remeasure/`. Every scaling case there was timed with 10 calls.

### Every code gives VASP's D3 energy

Largest $|E - E_\mathrm{VASP}|$ over the 50 structures of the VASP set, at VASP's cutoffs (`vasp.csv`, `vasp_bj.csv`):

- $E$: the code's D3 energy of the cell (meV)
- $E_\mathrm{VASP}$: VASP's `Edisp` for the same cell (meV); VASP 6.3.0 with `IVDW = 11` for zero damping, VASP 6.5.1 with `IVDW = 12` for BJ damping

| code | zero damping (meV per cell) | BJ damping (meV per cell) |
|---|---|---|
| LAMMPS (serial and MPI) | 0.048 | 0.064 |
| torch-dftd float32 | 0.049 | 0.066 |
| LASP-D3, 5 / 7 references | 0.049 / 0.053 | 0.067 / 0.067 |
| original dftd3 | 0.052 | 0.069 |
| torch-dftd | 0.052 | 0.069 |
| SevenNet | 0.052 | 0.069 |
| simple-dftd3 (wheel and OpenMP build) | 0.055 | 0.071 |
| FourierD3 | BJ only | 1.03 |
| nvalchemiops | BJ only | 7.03 |
| GPUMD | BJ only | cannot hold VASP's cutoff; at 12 $\mathrm{\AA}$ it equals torch-dftd to 0.005 |

VASP prints `Edisp` with five decimals, so 0.05 meV per cell is at its print precision. On three controls, VASP 6.5.1 with `IVDW = 11` equals the stored VASP 6.3.0 values to every printed digit (`vasp_control.csv`).

- **nvalchemiops** computes coordination numbers over the pair neighbour list, so its coordination-number cutoff cannot be set apart from the pair cutoff.
- **FourierD3** sums the pair term without a cutoff and uses a modified coordination-number function, by design.

Against Grimme's original program at VASP's zero-damping cutoffs, on the five accuracy structures (`accuracy.csv`), every code that honours them agrees to 0.005 meV per cell in energy, 0.002 meV/$\mathrm{\AA}$ in forces and 0.011 MPa in stress. The float32 codes are as close as the double-precision ones.

### One dot per method

Speed against force difference at VASP's cutoffs (`d3bench figures` writes this and the reach and memory figures, with `figures/methods_<preset>.csv`):

<p>
<img src="../results/2026-11-29-remeasure/figures/speed_zero-vasp.png" width="100%" alt="Force difference against time per call, zero damping, VASP's cutoffs">
</p>

| code (`zero-vasp`) | device | s per call at 6,656 atoms (min to max) | first call (s) | exponent $\alpha$ | largest $N$ computed | stopped by |
|---|---|---|---|---|---|---|
| SevenNet | GPU | 0.042 (0.041 to 0.069) | 0.13 | 1.85 | 22,464 | CUDA error at 35,672 |
| LASP-D3 | GPU | 0.21 (0.21 to 0.21) | 0.32 | 1.42 | 104,000 | none |
| LASP-D3, 7 references | GPU | 0.21 (0.21 to 0.21) | 0.33 | 1.42 | 104,000 | none |
| LAMMPS, 64 MPI ranks | CPU | 1.04 (1.00 to 1.07) | 3.7 | 0.88 | 104,000 | none |
| simple-dftd3, OpenMP, 64 cores | CPU | 1.52 (1.48 to 1.58) | 1.5 | 1.63 | 104,000 | none |
| LAMMPS, serial | CPU | 36.3 | 36.4 | 1.01 | 35,672 | 900 s limit at 53,248 |
| simple-dftd3, PyPI wheel | CPU | 39.6 | 39.6 | 1.17 | 22,464 | 900 s limit at 35,672 |
| original dftd3 | CPU | 85.0 | 85.1 | 1.64 | 6,656 | its fixed-width output overflows at 13,000 |
| simple-dftd3, Ewald sum | CPU | none | none | none | 832 | 900 s limit at 2,808 |
| torch-dftd, float64 / float32 | GPU | none | none | none | 104 | out of memory at 832 (8.4 / 4.6 GiB at 104 atoms) |

At 12 $\mathrm{\AA}$ (`bj-short`), memory grows far more slowly and seven builds reach 104,000 atoms: GPUMD, LASP-D3 (both builds), LAMMPS (serial and MPI), FourierD3 and simple-dftd3 with OpenMP. nvalchemiops is fastest at 6,656 atoms (0.0049 s), GPUMD's D3 has the highest throughput (1.2e7 atoms per second at 104,000 atoms), and LASP-D3 takes 0.010 s at 6,656 atoms.

<p>
<img src="../results/2026-11-29-remeasure/figures/speed_bj-short.png" width="100%" alt="Force difference against time per call, BJ damping, 12 angstrom">
</p>

The exponent is the slope of $\log t$ against $\log N$ over 2,808 atoms and up:

$$t \propto N^{\alpha}$$

- $t$: time for one call of energy, forces and stress (s)
- $N$: number of atoms
- $\alpha$: scaling exponent (dimensionless)

### A short cutoff costs energy and breaks the stress

The pair-sum truncation error on the empty 104-atom cell, against the Ewald sum (`convergence.csv`, zero damping; BJ is within 0.4 meV of it):

| pair cutoff ($\mathrm{\AA}$) | 10 | 12 | 15 | 20 | 30 | 50.27 (95 Bohr) | 80 |
|---|---|---|---|---|---|---|---|
| error (meV per cell) | 139 | 84 | 41 | 17.5 | 5.2 | 1.1 | 0.27 |
| error (meV per atom) | 1.34 | 0.81 | 0.40 | 0.17 | 0.05 | 0.011 | 0.003 |

$$\Delta E(r_\mathrm{c}) = E(r_\mathrm{c}) - E_\mathrm{Ewald} \propto r_\mathrm{c}^{-3}$$

- $\Delta E(r_\mathrm{c})$: truncation error of the D3 energy (meV per cell)
- $E(r_\mathrm{c})$: D3 energy summed over pairs within the cutoff (meV per cell)
- $E_\mathrm{Ewald}$: D3 energy summed over the reciprocal lattice, with no pair cutoff (meV per cell)
- $r_\mathrm{c}$: pair cutoff ($\mathrm{\AA}$)

With a hard 12 $\mathrm{\AA}$ cutoff every real-space code's stress differs from the derivative of its own energy by 24.6 to 25.3 MPa (`derivatives.csv`), because strain moves pairs across the cutoff and the energy jumps. At VASP's zero-damping cutoffs the same check gives at most 0.33 meV/$\mathrm{\AA}$ and 0.30 MPa. The codes without a pair cutoff have no jump: 0.50 MPa for the Ewald sum and 0.59 MPa for FourierD3.

### Threads

simple-dftd3 with OpenMP on 6,656 atoms, zero damping at VASP's cutoffs (`threads.csv`): 73.6 s on 1 thread, 1.71 s on 64 (45 cores busy), 1.26 s on 128 (68 cores busy). At 12 $\mathrm{\AA}$ the gain stops at 64 threads (0.73 s), because the work per thread is then too small. The PyPI wheel is built without OpenMP and uses one core whatever `OMP_NUM_THREADS` says.

### Future work

- Find why LASP-D3 at a 12 $\mathrm{\AA}$ cutoff puts isolated molecules (each alone in a 20 $\mathrm{\AA}$ box) 9.8 to 115.4 meV above torch-dftd, worst for ethanol, while it agrees to 0.003 meV on every framework structure; at VASP's cutoffs it agrees.
- Test GPUMD at VASP's cutoff once it holds more than 10,000 neighbours per atom (ALF needs about 37,000; the run now ends in an illegal memory access).
- Compare nvalchemiops with VASP once its coordination-number cutoff can be set apart from the pair cutoff (now 7.03 meV per cell from VASP with BJ damping).
- Measure torch-dftd beyond 832 atoms at VASP's cutoffs; its dense pair tensors take 8.4 GiB at 104 atoms.
- Find what fails in SevenNet's D3 above 22,464 atoms (a CUDA error at 35,672 atoms with either damping).
- The original dftd3 program's fixed-width output overflows at 13,000 atoms.
- A second material (a dense, metal-rich solid and a molecular crystal), other GPU models, the three-body term, modified damping (zerom, bjm), and the JAX back ends (FourierD3-acc, nvalchemiops JAX, dftd3-jax).

Solved during the benchmark: the PyPI wheel of simple-dftd3 is serial (`external/build_simple_dftd3_openmp.sh` builds it with OpenMP), and simple-dftd3's shipped 60 Bohr cutoff is 3.0 meV per cell from VASP on average (set the cutoffs, as `zero-vasp` does).

## Limits

- One material, aluminium formate. Dense, metal-rich solids and molecular crystals are not covered.
- One GPU model (RTX 5090) and two CPU models.
- No three-body term, and no modified damping (zerom, bjm).

## Running it

```bash
pip install -e .[torch-dftd,simple-dftd3,lasp-d3,test]
external/build_all.sh SOURCES PREFIX 120          # dftd3, LASP-D3, GPUMD, LAMMPS, LAMMPS-MPI, simple-dftd3-openmp; 120 = compute capability of the card
cp d3bench.example.json ~/.config/d3bench/config.json   # then point each block at its build
d3bench list
d3bench run accuracy --out results/run1
d3bench run scaling --out results/run1 --repeats 10
d3bench report results/run1
d3bench figures results/run1
```

The config is read from `$D3BENCH_CONFIG`, then `./d3bench.json`, then `~/.config/d3bench/config.json`. A code that needs a different environment (SevenNet requires e3nn >= 0.5) gets its own `PYTHONPATH` in its `environment` block, applied only to its worker.

## For coding agents

The skill `vdw-benchmark` (`../skills/vdw-benchmark/SKILL.md`) teaches an agent to choose a D3 code from these results, run the benchmark on its own structures, add a code, and avoid the problems above. In Claude Code:

```text
/plugin marketplace add deng-group/vdw-benchmark
/plugin install vdw-benchmark@deng-group-vdw
```

Other agents: `scripts/install_skill.sh [SKILLS_DIR]` links the skill into `~/.claude/skills` and `~/.codex/skills`, or into the folder given.

## Raw records

The CSVs are built from one JSON record and one values file per case. Those records (11,500 files) are kept as one archive, described with its sha256 in `results/2026-11-29-remeasure/raw.json`, and are available from the authors.

## References

1. S. Grimme, J. Antony, S. Ehrlich, H. Krieg, J. Chem. Phys. 132, 154104 (2010), doi:10.1063/1.3382344 (D3, zero damping).
2. S. Grimme, S. Ehrlich, L. Goerigk, J. Comput. Chem. 32, 1456 (2011), doi:10.1002/jcc.21759 (BJ damping).
3. S. Ehlert, Simple DFT-D3: library first implementation of the D3 dispersion correction, J. Open Source Softw. (2024), doi:10.21105/joss.07169.
4. H.-Z. Luo, C. Shang, Z.-P. Liu, Linear-scaling and memory-efficient implementation of van-der-Waals interaction (DFT-D3) for large systems, J. Chem. Theory Comput. (2026), doi:10.1021/acs.jctc.6c00223 (LASP-D3).
5. P. Ying, Z. Fan, J. Phys.: Condens. Matter 36, 125901 (2024), doi:10.1088/1361-648X/ad1278 (NEP-D3 in GPUMD).
6. V. Valeeva et al., A fast summation method for the DFT-D3 dispersion correction, arXiv:2607.15103 (2026) (FourierD3).
7. S. Takamoto et al., Nat. Commun. 13, 2991 (2022), doi:10.1038/s41467-022-30687-9 (PFP; torch-dftd is its D3).
8. Y. Park et al., J. Chem. Theory Comput. 20, 4857 (2024), doi:10.1021/acs.jctc.4c00190 (SevenNet).
9. A. P. Thompson et al., Comput. Phys. Commun. 271, 108171 (2022), doi:10.1016/j.cpc.2021.108171 (LAMMPS).
10. ALF: Al(HCOO)3 for CO2 capture, Sci. Adv. (2022), doi:10.1126/sciadv.ade1473.
11. ABC-flash: fast and scalable D3 three-body dispersion for large molecular and periodic systems, ChemRxiv (2026), doi:10.26434/chemrxiv.15012394/v1.
12. DFT-D3 for solid-state materials: a data-driven perspective on accuracy, Adv. Theory Simul. (2025), doi:10.1002/adts.202501072.
13. How reproducible are first-principles simulations of liquid water?, arXiv:2605.28798 (2026).

## Citation

`CITATION.cff` gives the citation of this repository.

## Licence

MIT, see `LICENSE`.
