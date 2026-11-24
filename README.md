# d3bench

An independent benchmark of DFT-D3 dispersion-correction implementations. Every code is asked for the same physics (damping, functional parameters, cutoffs, no three-body term) on the same structures, on the same machine. For each one d3bench records:

- the energy, force and stress differences from Grimme's reference program;
- the time per call;
- the peak GPU memory;
- the peak host memory;
- the CPU cores kept busy.

Each case runs in its own process, so its memory is its own.

The existing comparisons are written by the authors of a new implementation and compare it with one or two others. LASP-D3 (JCTC 2026) compares itself with simple-dftd3 and tad-dftd3; FourierD3 (arXiv 2026) with torch-dftd; NVIDIA's ALCHEMI documentation compares its own back ends. d3bench compares every implementation we could build under one setting, side by side with each code's shipped defaults.

## Implementations

| entry | code | device | language | damping | cutoffs it lets one set | C6 reference tables | licence |
|---|---|---|---|---|---|---|---|
| `dftd3-original` | Grimme's dftd3 program v3.1 (loriab mirror), through ASE | CPU, serial | Fortran program, file I/O | zero, BJ | pair, CN | 5 per element | GPL-1.0 |
| `simple-dftd3` | simple-dftd3 1.7.0 (Grimme group), PyPI wheel | CPU, serial (the wheel has no OpenMP) | Fortran library, Python API | zero, BJ | pair, CN | up to 7 per element | LGPL-3.0 |
| `simple-dftd3-openmp` | the same source built with OpenMP (`external/build_simple_dftd3_openmp.sh`) | CPU, OpenMP | as above | zero, BJ | pair, CN | up to 7 | LGPL-3.0 |
| `simple-dftd3-ewald` | the wheel, two-body term summed over the reciprocal lattice (no pair cutoff) | CPU, serial | as above | zero, BJ | CN | up to 7 | LGPL-3.0 |
| `torch-dftd` | torch-dftd 0.5.3 (Preferred Networks), float64 | GPU | PyTorch | zero, BJ | pair, CN | 5 | MIT |
| `torch-dftd-float32` | the same in float32 | GPU | PyTorch | zero, BJ | pair, CN | 5 | MIT |
| `sevenn` | SevenNet 0.13.0 CUDA D3 (port of the Fortran code) | GPU | CUDA, ctypes | zero, BJ | pair, CN | 5 | GPL-3.0 |
| `lasp-d3` | LASP-D3 (Luo, Shang, Liu 2026), original tables | GPU | CUDA, C API (cffi) | zero, BJ | pair, CN (required) | 5 | none stated |
| `lasp-d3-extended` | LASP-D3 built with `-DUSE_EXTENDED_PARAMETERS=ON` | GPU | as above | zero, BJ | pair, CN (required) | 7 | none stated |
| `lammps` | LAMMPS `pair_style dispersion/d3` (EXTRA-PAIR, stable 30 Sep 2026), through ASE LAMMPSlib | CPU, serial | C++ library | zero, BJ | pair, CN (required) | 5 | GPL-2.0 |
| `gpumd` | GPUMD `dftd3` keyword (on top of NEP89; D3 = with minus without) | GPU | CUDA program, file I/O | BJ only | pair, CN (required) | 5 | GPL-3.0 |
| `nvalchemiops` | NVIDIA ALCHEMI Toolkit-Ops 0.5.0 (tables from torch-dftd) | GPU | Warp kernels, PyTorch API | BJ only | pair (CN uses the pair list) | supplied by caller | Apache-2.0 |
| `fourierd3` | FourierD3-torch (Valeeva et al. 2026), particle mesh | GPU | PyTorch, torch-pme | BJ only | CN (no pair cutoff) | low-rank fit | MIT |

Listed but not run:

| code | why not |
|---|---|
| tad-dftd3 0.7.0 (Grimme group, PyTorch) | molecules only: no periodic cell, and no zero damping |
| VASP `IVDW = 11/12` | inside a DFT code; it is the setting the matched presets copy, not a library one can call |
| MACE `mace_mp(dispersion=True)`, Symmetrix `dispersion=True` | wrappers of torch-dftd |
| FourierD3-acc (NVIDIA-BioNeMo), nvalchemiops JAX, dftd3-jax | JAX back ends; not yet wired in |

## Settings

| preset | damping | pair cutoff | coordination-number cutoff | meaning |
|---|---|---|---|---|
| `zero-vasp` | zero (original) | 50.2022 A (95 Bohr) | 21.1671 A (40 Bohr) | the cutoffs VASP 6.3.0 prints for `IVDW = 11` |
| `bj-vasp` | Becke-Johnson | 50.2022 A | 21.1671 A | the same for `IVDW = 12` |
| `zero-short`, `bj-short` | as above | 12 A | 6 A | GPUMD's documented NEP-D3 cutoffs; the truncation MLIP users choose for speed |
| `zero-shipped`, `bj-shipped` | as above | each code's default | each code's default | what a user gets without touching the cutoffs |

PBE parameters throughout, no three-body term.

- An implementation that cannot honour a preset is recorded as refused, with the reason.
- Where it runs with a departure from the preset, the case records that too, for example nvalchemiops computing coordination numbers within the pair cutoff.

## Structures

Aluminium formate, ALF: Al(HCOO)3, cubic Im-3, a = 11.4477 A.

| set | what | used for |
|---|---|---|
| accuracy | the empty 104-atom cell and the cell with six CO2 (one per small cavity, 122 atoms); each as given and with every atom displaced at random by up to 0.1 A; the empty cell also under a small general strain | agreement between codes (energy, forces, stress) |
| VASP | 50 VASP 6.3.0 PBE-D3 (`IVDW = 11`, PREC Accurate, ENCUT 520) single points: the empty cell; CO2, H2O, CO, N2, CH4, ethanol and formic acid placed rigidly in its large and small cavity in three orientations; each guest alone in a 20 A box. Reference: VASP's own D3 energy (`Edisp`). VASP prints no separate D3 forces or stress, so this reference is the energy only. | agreement with a DFT code |
| derivatives | the rattled and the strained empty cell | are forces and stress the derivatives of the code's own energy? |
| scaling | the empty cell repeated n x n x n, 104 to 104,000 atoms | time, GPU memory, host memory, CPU cores used |
| threads | the 4 x 4 x 4 cell (6,656 atoms), OpenMP threads from 1 to 128 | parallel efficiency of simple-dftd3-openmp |

## Protocol

For each case one worker process, in a scratch directory of its own:

1. builds the calculator (set-up time);
2. evaluates energy, forces and stress once (first-call time, which includes compilation and table loading);
3. stores those values;
4. times three further calls on copies displaced at random by up to 0.01 A, so no code can return a cached result. The median of these is the time per call (energy, forces and stress together, as an MD step needs them).

A monitor samples the worker's process tree every 20 ms:

- resident host memory;
- CPU time;
- the GPU memory NVML attributes to those processes;
- the device's used memory above its idle level;
- GPU utilisation.

Peak GPU memory includes the CUDA context (about 0.3–0.5 GiB per process).

- A scaling run stops at an implementation's first failure, out-of-memory or call over the 900 s case limit.
- The derivative check takes central differences of the energy along 12 random atomic coordinates (h = 0.001 A) and the six strain components (e = 0.0001), and compares them with the code's own forces and stress.
- The convergence check compares simple-dftd3's energy at pair cutoffs from 10 to 80 A with its reciprocal-lattice (Ewald) sum, which has no pair cutoff.

Hardware:

- GPU codes on one NVIDIA RTX 5090 (32 GB, driver 590.48, host Intel Core Ultra 9 285K), with nothing else on the card;
- CPU scaling on whole AMD EPYC 9354 nodes (64 cores);
- CPU checks and the thread study on AMD EPYC 7742 nodes (128 cores).

`results/<run>/hardware.json` records each.

## Results (ALF, 2026-11-24)

### Every code computes the same D3 energy, and it is VASP's

At the VASP cutoffs, every code that honours them reproduces Grimme's original program. The tolerances are 0.01 meV per cell in energy, 0.002 meV/A in forces and 0.01 MPa in stress, over the five accuracy structures (`accuracy.csv`). The float32 codes are as close as the double-precision ones.

| code | largest energy difference from the original dftd3, `zero-vasp` (meV per cell) | mean energy minus VASP's `Edisp`, 50 structures (meV per cell) |
|---|---|---|
| torch-dftd | 0.0002 | 0.038 |
| torch-dftd float32 | 0.005 | 0.036 |
| simple-dftd3 (wheel and OpenMP build) | 0.005 | 0.041 |
| SevenNet | 0.0008 | 0.038 |
| LASP-D3 (5 and 7 references) | 0.003 / 0.001 | 0.036 / 0.038 |
| LAMMPS | 0.005 | 0.035 |
| original dftd3 | 0 | 0.038 |

VASP prints `Edisp` with five decimals, so 0.04 meV per cell is at its print precision.

Three codes depart, each for a stated reason:

- **simple-dftd3 at its shipped defaults** (60 Bohr pair cutoff instead of 95) is 3.0 meV per cell from VASP on average and 4.6 meV from the reference. Its matched setting agrees.
- **nvalchemiops** (BJ only) is 6–10 meV per cell off at the VASP cutoffs and 1.8 meV at 12 A. It computes coordination numbers over the pair neighbour list, so its coordination-number cutoff cannot be set apart from the pair cutoff.
- **FourierD3** is 1.7 meV off at the VASP cutoffs and 117 meV at 12 A. That 117 meV is the truncation error the others carry, since FourierD3 sums the pair term without a cutoff. Its modified coordination-number function also differs slightly from standard D3 by design.

### A short cutoff costs energy and breaks the stress

The pair-sum truncation error on the empty 104-atom cell, against the Ewald sum (`convergence.csv`):

| pair cutoff (A) | 10 | 12 | 15 | 20 | 30 | 50.2 (VASP) | 80 |
|---|---|---|---|---|---|---|---|
| error (meV per cell) | 139 | 84 | 41 | 17.5 | 5.2 | 1.1 | 0.27 |
| error (meV per atom) | 1.34 | 0.81 | 0.40 | 0.17 | 0.05 | 0.011 | 0.003 |

The error falls as the cube of the cutoff:

$$\Delta E(r_\mathrm{c}) = E(r_\mathrm{c}) - E_\mathrm{Ewald} \propto r_\mathrm{c}^{-3}$$

- $\Delta E(r_\mathrm{c})$: truncation error of the D3 energy (meV per cell)
- $E(r_\mathrm{c})$: D3 energy summed over pairs within the cutoff (eV)
- $E_\mathrm{Ewald}$: D3 energy summed over the reciprocal lattice, with no pair cutoff (eV)
- $r_\mathrm{c}$: pair cutoff (A)

With a hard 12 A cutoff, every real-space code's stress differs from the derivative of its own energy by about 25 MPa, and its forces by about 1 meV/A (`derivatives.csv`). Strain moves pairs across the cutoff, so the energy jumps. At the VASP cutoffs the same check gives at most 0.33 meV/A and 0.3 MPa for the float32 GPU codes, and 0.01 meV/A for the double-precision ones. The cutoff-free codes (simple-dftd3 Ewald, FourierD3) have no jump: 0.5–0.6 MPa even at a 6 A coordination-number cutoff.

### Speed and memory

Time per call (energy, forces and stress) and how far each code got, at the VASP cutoffs (`zero-vasp`; BJ where a code has only BJ):

| code | device | 832 atoms (s) | 6,656 atoms (s) | 22,464 atoms (s) | GPU memory at 6,656 (GiB) | largest N reached | stopped by |
|---|---|---|---|---|---|---|---|
| LASP-D3 | GPU | 0.020 | 0.20 | 0.92 | 0.55 | 104,000 | none |
| SevenNet | GPU | 0.004 | 0.044 | 0.64 | 0.49 | 22,464 | CUDA error `cudaErrorInvalidAddressSpace` at 35,672 |
| torch-dftd, float64 / float32 | GPU | none | none | none | 8.4 / 4.6 at 104 atoms | 104 | out of memory (32 GB) at 832 |
| FourierD3 (BJ) | GPU | 0.35 | 2.8 | 10.4 | 6.3 | 35,672 | out of memory |
| nvalchemiops (BJ) | GPU | 0.049 | none | none | about 23 at 832 | 832 | out of memory |
| GPUMD (BJ) | GPU | none | none | none | none | 0 | holds at most 10,000 neighbours per atom; 50 A needs about 37,000 (illegal memory access) |
| simple-dftd3, OpenMP build, 64 cores | CPU | 0.13 | 1.46 | 8.5 | none | 104,000 | none |
| simple-dftd3, PyPI wheel | CPU, 1 core | 3.5 | 40 | 157 | none | 22,464 | 900 s limit |
| LAMMPS `dispersion/d3` | CPU, 1 core | 4.3 | 35 | 123 | none | 35,672 | 900 s limit |
| original dftd3 program | CPU, 1 core | 4.2 | 83 | none | none | 6,656 | its fixed-width output overflows (`***********`) at 13,000 atoms |
| simple-dftd3, Ewald sum (zero damping) | CPU, 1 core | none | none | none | none | 104 | 900 s limit |

At 12 A (`bj-short`) the picture changes, because memory then grows far more slowly. Times at 6,656 / 22,464 atoms, and the largest N reached:

| code | 6,656 atoms (s) | 22,464 atoms (s) | largest N reached |
|---|---|---|---|
| nvalchemiops | 0.005 | 0.014 | 75,816 |
| LASP-D3 | 0.010 | 0.026 | 104,000 |
| SevenNet | 0.039 | 0.64 | 22,464 |
| FourierD3 (6 A coordination-number cutoff, no pair cutoff) | 0.11 | 0.25 | 104,000 |
| torch-dftd float64 (12.8 GiB at 6,656) | 0.63 | 2.1 | 22,464 |
| torch-dftd float32 | 0.59 | 2.0 | 53,248 |
| LAMMPS | 0.55 | 1.9 | 104,000 |
| simple-dftd3 OpenMP | 0.64 | 6.3 | 104,000 |
| GPUMD (two program start-ups per call) | 1.5 | 1.8 | 104,000 |

- **simple-dftd3 threads.** The PyPI wheel of simple-dftd3 1.7.0 is built without OpenMP and uses one core whatever `OMP_NUM_THREADS` says. Built with OpenMP, it speeds up 34x on 64 cores of an EPYC 7742 at `bj-vasp` (43.1 s to 1.25 s for 6,656 atoms) and 43x on 128 (1.0 s); at `zero-vasp` 43x on 64 and 58x on 128 (73.6 s to 1.26 s). At 12 A the gain stops at 64 threads (0.73 s), because the per-thread work is then too small (`threads.csv`).
- **torch-dftd memory.** torch-dftd builds dense pair tensors, so its GPU memory grows with the square of the pair count. At VASP's 95 Bohr cutoff the 104-atom cell alone takes 8.4 GiB, and 832 atoms do not fit on a 32 GB card.

Figures: `results/2026-11-24-alf-rtx5090-epyc9354/scaling_<preset>.png`. They show time, GPU memory and host memory against N; solid lines are GPU codes, dashed are CPU codes.

## Running it

```bash
pip install -e .[torch-dftd,simple-dftd3,lasp-d3,test]
external/build_all.sh SOURCES PREFIX 120          # dftd3, LASP-D3, GPUMD, LAMMPS; 120 = compute capability of the card
cp d3bench.example.json ~/.config/d3bench/config.json   # then point each block at its build
d3bench list
d3bench run accuracy --out results/run1
d3bench run scaling --out results/run1
d3bench report results/run1
```

The config is read from `$D3BENCH_CONFIG`, then `./d3bench.json`, then `~/.config/d3bench/config.json`. A code that needs a different environment (SevenNet requires e3nn >= 0.5) gets its own `PYTHONPATH` in its `environment` block, applied only to its worker.

## References

- S. Grimme, J. Antony, S. Ehrlich, H. Krieg, J. Chem. Phys. 132, 154104 (2010), doi:10.1063/1.3382344 (D3, zero damping).
- S. Grimme, S. Ehrlich, L. Goerigk, J. Comput. Chem. 32, 1456 (2011), doi:10.1002/jcc.21759 (BJ damping).
- S. Ehlert, Simple DFT-D3: library first implementation of the D3 dispersion correction, JOSS (2024), doi:10.21105/joss.07169.
- H.-Z. Luo, C. Shang, Z.-P. Liu, J. Chem. Theory Comput. (2026), doi:10.1021/acs.jctc.6c00223 (LASP-D3).
- P. Ying, Z. Fan, J. Phys.: Condens. Matter 36, 125901 (2024), doi:10.1088/1361-648X/ad1278 (NEP-D3 in GPUMD).
- V. Valeeva et al., A fast summation method for the DFT-D3 dispersion correction, arXiv:2607.15103 (2026) (FourierD3).
- S. Takamoto et al., Nat. Commun. 13, 2991 (2022), doi:10.1038/s41467-022-30687-9 (PFP; torch-dftd is its D3).
- Y. Park et al., J. Chem. Theory Comput. 20, 4857 (2024), doi:10.1021/acs.jctc.4c00190 (SevenNet).
- A. P. Thompson et al., Comput. Phys. Commun. 271, 108171 (2022), doi:10.1016/j.cpc.2021.108171 (LAMMPS).
- ALF: Al(HCOO)3 for CO2 capture, Sci. Adv. (2022), doi:10.1126/sciadv.ade1473.

## Licence

MIT, see `LICENSE`.
