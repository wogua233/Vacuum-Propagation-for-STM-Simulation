"""Vacuum propagation (VP) and near-molecular Q screening for STM simulations."""
from .q import (
    HARMONIC_ORDER,
    Q_THRESHOLD,
    ansatz_jet,
    classify_q,
    evaluate_plane_derivatives,
    score as q_score,
)
from .cube import (
    DEFAULT_GTH_EXCLUSION_RADII_A,
    assemble_total_potential_eV,
    build_source_mask,
    read_cube,
)

__version__ = "0.2.0"

__all__ = [
    "__version__",
    "Q_THRESHOLD",
    "HARMONIC_ORDER",
    "DEFAULT_GTH_EXCLUSION_RADII_A",
    "q_score",
    "classify_q",
    "ansatz_jet",
    "evaluate_plane_derivatives",
    "read_cube",
    "assemble_total_potential_eV",
    "build_source_mask",
    "propagate",
    "propagate_region",
    "height_slices",
    "intensity_slices",
]


def __getattr__(name):
    if name in ("propagate", "propagate_region", "height_slices", "intensity_slices"):
        from . import propagation

        return getattr(propagation, name)
    raise AttributeError(f"module 'vpstm' has no attribute {name!r}")
