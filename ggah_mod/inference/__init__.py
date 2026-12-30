r"""The model side of a likelihood: compression, blinding and sampling.

This subpackage takes a model of a data vector written in JAX, with its
covariance (:mod:`ggah_mod.covariance`), and gives the three pieces an
analysis wraps around it:

:mod:`~ggah_mod.inference.compression`
    Score compression to one number per parameter (Alsing & Wandelt 2018), its
    Fisher matrix and the compressed likelihood.
:mod:`~ggah_mod.inference.blinding`
    Blinding of the data by a model shift at a hidden parameter point (Muir et
    al. 2020).
:mod:`~ggah_mod.inference.sampling`
    NUTS on a box of named parameters, through NumPyro or BlackJAX, with the
    boxes and priors of the parameter declarations.

It reads layers 1 to 6 through the model the caller writes, and nothing in
them reads it.
NumPyro and BlackJAX are imported only when :func:`~ggah_mod.inference.sampling.nuts`
runs.
"""

from .._wip import warn_work_in_progress
from .blinding import MODES, Blinding
from .compression import ScoreCompressor, fisher_matrix
from .sampling import BACKENDS, ParameterSpace, nuts

warn_work_in_progress(__name__)

__all__ = ["Blinding", "MODES", "ScoreCompressor", "fisher_matrix", "ParameterSpace",
           "nuts", "BACKENDS"]
