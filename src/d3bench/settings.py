"""A D3 setting is the physics every implementation is asked to reproduce: damping function, functional parameters, the pair cutoff, the coordination-number cutoff and whether the three-body (Axilrod-Teller-Muto) term is on. Cutoffs are in Angstrom; None means "the implementation's shipped default", which is how most users meet each code.

The matched presets use VASP's cutoffs for IVDW 11 (zero damping) and IVDW 12 (BJ damping), without the three-body term: 95 Bohr (50.2718 A) for pairs and 40 Bohr (21.1671 A) for coordination numbers. VASP prints VDW_RADIUS = 50.2022 A, 0.07 A shorter than 95 Bohr; on ALF that difference is worth about 0.005 meV per cell. The short presets use 12 A and 6 A, the cutoffs GPUMD documents for NEP-D3 and the kind of truncation MLIP users choose for speed; they measure how much a short cutoff costs in accuracy and buys in time.
"""
from dataclasses import asdict, dataclass

BOHR = 0.52917721067
VASP_PAIR_CUTOFF = 95.0 * BOHR
VASP_CN_CUTOFF = 40.0 * BOHR
SHORT_PAIR_CUTOFF = 12.0
SHORT_CN_CUTOFF = 6.0


@dataclass(frozen=True)
class Settings:
    name: str
    damping: str
    functional: str
    pair_cutoff: float | None
    cn_cutoff: float | None
    three_body: bool = False

    def as_dict(self):
        return asdict(self)

    @classmethod
    def from_dict(cls, data):
        return cls(**data)


PRESETS = {
    "zero-vasp": Settings("zero-vasp", "zero", "pbe", VASP_PAIR_CUTOFF, VASP_CN_CUTOFF),
    "zero-shipped": Settings("zero-shipped", "zero", "pbe", None, None),
    "bj-vasp": Settings("bj-vasp", "bj", "pbe", VASP_PAIR_CUTOFF, VASP_CN_CUTOFF),
    "bj-shipped": Settings("bj-shipped", "bj", "pbe", None, None),
    "zero-short": Settings("zero-short", "zero", "pbe", SHORT_PAIR_CUTOFF, SHORT_CN_CUTOFF),
    "bj-short": Settings("bj-short", "bj", "pbe", SHORT_PAIR_CUTOFF, SHORT_CN_CUTOFF),
}

# Becke-Johnson parameters for PBE as tabulated by Grimme: a1 dimensionless, a2 in Bohr.
BJ_PBE = {
    "s6": 1.0,
    "s8": 0.7875,
    "a1": 0.4289,
    "a2": 4.4407,
}
