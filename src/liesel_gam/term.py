from __future__ import annotations

from collections.abc import Mapping, Sequence
from itertools import combinations
from math import prod
from typing import TYPE_CHECKING, Any, Literal, Self

import jax
import jax.numpy as jnp
import liesel.model as lsl
import numpy as np
import tensorflow_probability.substrates.jax.distributions as tfd
from formulaic import ModelSpec

from liesel_gam.category_mapping import CategoryMapping

from .basis import Basis, is_diagonal
from .dist import MultivariateNormalSingular, MultivariateNormalStructured
from .mv_utils import as_penalty_value, as_reparam_value, reconstruct_dimension
from .var import ScaleIG, UserVar, VarIGPrior, _append_name

InferenceTypes = Any
Array = jax.Array
ArrayLike = jax.typing.ArrayLike


def _factorized_tensor_dot(
    coef: Array,
    bases: Sequence[Array],
    marginal_sizes: Sequence[int],
    indexed: Sequence[bool],
    trailing_shape: tuple[int, ...] = (),
) -> Array:
    """Apply a row-wise tensor-product basis without materializing it."""
    order = tuple(
        sorted(range(len(marginal_sizes)), key=marginal_sizes.__getitem__, reverse=True)
    )
    tensor = jnp.reshape(coef, (*marginal_sizes, *trailing_shape))
    trailing_axes = tuple(range(len(marginal_sizes), tensor.ndim))
    tensor = jnp.transpose(tensor, (*order, *trailing_axes))

    has_observation_axis = False
    for marginal_index in order:
        basis = jnp.asarray(bases[marginal_index])
        if indexed[marginal_index]:
            indices = basis.astype(jnp.int32)
            if has_observation_axis:
                tensor = tensor[jnp.arange(tensor.shape[0]), indices]
            else:
                tensor = jnp.take(tensor, indices, axis=0)
        elif has_observation_axis:
            tensor = jnp.einsum("ni,ni...->n...", basis, tensor)
        else:
            tensor = jnp.einsum("ni,i...->n...", basis, tensor)
        has_observation_axis = True

    return tensor


def mvn_diag_prior(scale: lsl.Var) -> lsl.Dist:
    """
    Create an independent normal prior for coefficient vectors.

    Parameters
    ----------
    scale
        Scale variable passed to :class:`tensorflow_probability`'s normal
        distribution.

    Examples
    --------
    >>> scale = lsl.Var.new_value(1.0)
    >>> mvn_diag_prior(scale).distribution
    <class 'tensorflow_probability.substrates.jax.distributions.normal.Normal'>
    """
    return lsl.Dist(tfd.Normal, loc=0.0, scale=scale)


def mvn_structured_prior(
    scale: lsl.Var,
    penalty: lsl.Var | lsl.Value,
    penalty_rank: ArrayLike | None = None,
) -> lsl.Dist:
    """
    Create a structured Gaussian prior from a fixed penalty matrix.

    The penalty must be strong/fixed; varying penalties are not supported here.

    Parameters
    ----------
    scale
        Scale variable of the prior.
    penalty
        Penalty matrix of the prior.
    penalty_rank
        Rank of ``penalty``. Pass it when you know it, for example from the setup
        of a spline or Markov random field. If ``None`` (default), the rank is
        computed with :func:`jax.numpy.linalg.matrix_rank`. Its tolerance grows
        with the size of the penalty, so it can miss penalized directions of
        large or poorly conditioned penalties.

    Examples
    --------
    >>> scale = lsl.Var.new_value(1.0)
    >>> penalty = lsl.Value(jnp.eye(2))
    >>> prior = mvn_structured_prior(scale, penalty)
    >>> prior.distribution is MultivariateNormalSingular
    True

    A first-difference penalty has rank 1:

    >>> penalty = lsl.Value(jnp.array([[1.0, -1.0], [-1.0, 1.0]]))
    >>> prior = mvn_structured_prior(scale, penalty, penalty_rank=1)
    >>> int(prior["penalty_rank"].value)
    1
    """
    if isinstance(penalty, lsl.Var) and not penalty.strong:
        raise NotImplementedError(
            "Varying penalties are currently not supported by this function."
        )
    if penalty_rank is None:
        penalty_rank = jnp.linalg.matrix_rank(penalty.value)
    else:
        penalty_rank = jnp.asarray(penalty_rank)
        dim = jnp.shape(penalty.value)[-1]
        if jnp.any(penalty_rank < 0) or jnp.any(penalty_rank > dim):
            raise ValueError(
                f"penalty_rank must be between 0 and {dim}, got {penalty_rank}."
            )
    prior = lsl.Dist(
        MultivariateNormalSingular,
        loc=0.0,
        scale=scale,
        penalty=penalty,
        penalty_rank=penalty_rank,
    )
    return prior


_RESOLVED_EIGENVALUE_EPS_FACTOR = 10.0
"""A stored eigenvalue counts if it exceeds this many ``eps`` of the largest."""


def _resolved_penalty_rank(penalty: ArrayLike, rank: int) -> int:
    """
    Cap ``rank`` at the penalized directions the stored penalty resolves.

    The coefficient prior samples with ``jnp.linalg.eigh`` of the penalty in its
    stored precision. Below about ``eps`` times the largest eigenvalue, that
    decomposition returns rounding noise, which can be zero or negative even when
    the penalty is stored exactly. So a known rank is capped at the eigenvalues of
    the stored copy, computed in float64, above ``10 * eps`` times the largest. A
    diagonal penalty keeps its eigenvalues as entries, so every positive entry
    counts. Float64 storage and batched penalties keep ``rank``.
    """
    array = np.asarray(penalty)
    if array.ndim != 2 or not np.issubdtype(array.dtype, np.floating):
        return rank
    eps = float(np.finfo(array.dtype).eps)
    if eps <= float(np.finfo(np.float64).eps):
        return rank
    matrix = array.astype(np.float64)
    if not np.any(matrix - np.diag(np.diag(matrix))):
        return min(rank, int(np.sum(np.diag(matrix) > 0.0)))
    eigenvalues = np.linalg.eigvalsh((matrix + matrix.T) / 2.0)
    largest = float(np.max(eigenvalues, initial=0.0))
    if largest <= 0.0:
        return 0
    cutoff = _RESOLVED_EIGENVALUE_EPS_FACTOR * eps * largest
    return min(rank, int(np.sum(eigenvalues > cutoff)))


def term_prior(
    scale: lsl.Var | None,
    penalty: lsl.Var | lsl.Value | None,
    penalty_rank: ArrayLike | None = None,
) -> lsl.Dist | None:
    """
    Select the coefficient prior for a term.

    Returns ``None`` when ``scale`` is ``None``, an independent normal prior when no
    penalty is supplied, and a structured multivariate normal prior otherwise.
    ``penalty_rank`` is passed to :func:`mvn_structured_prior` and is ignored for
    the other priors.

    Examples
    --------
    >>> term_prior(None, None) is None
    True
    >>> term_prior(lsl.Var.new_value(1.0), None).distribution
    <class 'tensorflow_probability.substrates.jax.distributions.normal.Normal'>
    """
    if scale is None:
        if penalty is not None:
            raise ValueError(f"If {scale=}, then penalty must also be None.")
        return None

    if penalty is None:
        return mvn_diag_prior(scale)

    return mvn_structured_prior(scale, penalty, penalty_rank)


def _init_scale_ig(
    x: ScaleIG | VarIGPrior | lsl.Var | ArrayLike | None,
    validate_scalar: bool = False,
) -> ScaleIG | lsl.Var | None:
    if isinstance(x, VarIGPrior):
        concentration = jnp.asarray(x.concentration)
        scale_ = jnp.asarray(x.scale)

        if validate_scalar:
            if not concentration.size == 1:
                raise ValueError(
                    "Expected scalar hyperparameter 'concentration', "
                    f"got size {concentration.size}"
                )

            if not scale_.size == 1:
                raise ValueError(
                    f"Expected scalar hyperparameter 'scale', got size {scale_.size}"
                )

        scale_var: ScaleIG | lsl.Var | None = ScaleIG(
            value=jnp.sqrt(jnp.array(x.value)),
            concentration=concentration,
            scale=scale_,
        )
    elif isinstance(x, ScaleIG | lsl.Var):
        if isinstance(x, ScaleIG):
            if x._variance_param.strong:
                x._variance_param.value = jnp.asarray(x._variance_param.value)
                x.update()
        elif x.strong:
            try:
                x.value = jnp.asarray(x.value)
            except Exception as e:
                raise TypeError(
                    f"Unexpected type for scale value: {type(x.value)}"
                ) from e

        scale_var = x
        if validate_scalar:
            size = jnp.asarray(scale_var.value).size
            if not size == 1:
                raise ValueError(f"Expected scalar scale, got size {size}")
    elif x is None:
        scale_var = x
    else:
        try:
            scale_var = lsl.Var.new_value(jnp.asarray(x))
        except Exception as e:
            raise TypeError(f"Unexpected type for scale: {type(x)}") from e
        if validate_scalar:
            size = scale_var.value.size
            if not size == 1:
                raise ValueError(f"Expected scalar scale, got size {size}")

    return scale_var


def _validate_scalar_or_p_scale(scale_value: Array, p):
    is_scalar = scale_value.size == 1
    is_p = scale_value.size == p
    if not (is_scalar or is_p):
        raise ValueError(
            f"Expected scale to have size 1 or {p}, got size {scale_value.size}"
        )


class StrctTerm(UserVar):
    r"""
    General structured additive term.

    You probably want to initialize a term using :meth:`StrctTerm.f
    <liesel_gam.StrctTerm.f>`, which will
    automatically take the penalty matrix from the supplied basis and has automatic
    naming that is convenient in most situations.

    A structured additive term represents a smooth or structured effect in a generalized
    additive model. The term wraps a design/basis matrix together with a prior/penalty
    and a set of coefficients. The object exposes the coefficient variable and evaluates
    the term as the matrix-vector product of the basis and the coefficients. The term
    evaluates to ``basis @ coef``.

    Parameters
    ----------
    basis
        A :class:`Basis <liesel_gam.Basis>` instance that produces the design matrix for
        the term. The
        basis must evaluate to a 2-D array with shape ``(n_obs, n_bases)``.
    penalty
        Penalty matrix or a variable/value wrapping the penalty used to construct the
        multivariate normal prior for the coefficients.
    scale
        Scale parameter passed to the coefficient prior.
    name
        Term name.
    inference
        Inference specification for this term's coefficient.
    coef_name
        Name for the coefficient variable. If ``None``, a default name based on ``name``
        will be used.
    _update_on_init
        If ``True`` (default) the internal calculation/graph nodes are evaluated during
        initialization. Set to ``False`` to delay initial evaluation.
    validate_scalar_scale
        If ``True`` (default), the term will error if the ``scale`` variable does not
        hold a scalar scale. This is appropriate for most cases. If ``False``, the term
        will also allow an array-valued ``scale`` variable of shape ``(nbases,)``. This
        only really makes sense when also reparameterizing the term using
        :meth:`factor_scale <liesel_gam.StrctTerm.factor_scale>`. Only use this if you
        know exactly what you are doing and
        you are certain that this is what you want.

    See Also
    ---------

    liesel_gam.TermBuilder : Initializes structured additive terms.
    liesel_gam.BasisBuilder : Initializes structured additive term basis matrices.
    liesel_gam.Basis : Basis matrix object.
    liesel_gam.StrctTerm.f : Alternative, more convenient constructor.
    liesel_gam.StrctTensorProdTerm : Anisotropic tensor product terms.

    Notes
    -----

    The terms created by this builder generally have the form

    .. math::
        s(\mathbf{x}_i) = \sum_{j=1}^J B_j(\mathbf{x}_i) \beta_j
        = \mathbf{b}(\mathbf{x}_i)^\top \boldsymbol{\beta}

    where

    - :math:`i=1, \dots, N` is the observation index,
    - :math:`\mathbf{x}_i^\top = [x_{i,1}, \dots, x_{i,M}]` are covariate
      observations, where :math:`M` denotes the number of covariates,
    - :math:`\mathbf{b}(\mathbf{x}_i)^\top = [B_1(\mathbf{x}_i),
      \dots, B_J(\mathbf{x}_i)]`
      are a set of basis function evaluations, and
    - :math:`\boldsymbol{\beta}^\top = [\beta_1, \dots, \beta_J]`
      are the corresponding coefficients.

    In many cases, :math:`\mathbf{x}_i` will consist
    of only one covariate.

    The basis matrix for such a term is

    .. math::

        \mathbf{B} = \begin{bmatrix}
        \mathbf{b}(\mathbf{x}_1)^\top \\
        \vdots \\
        \mathbf{b}(\mathbf{x}_N)^\top
        \end{bmatrix}.

    The coefficient receives a potentially rank-deficient multivariate normal prior

    .. math::

        p(\boldsymbol{\beta}) \propto \left(\frac{1}{\tau^2}\right)^{
        \operatorname{rk}(\mathbf{K})/2}
        \exp \left(
        - \frac{1}{\tau^2} \boldsymbol{\beta}^\top \mathbf{K} \boldsymbol{\beta}
        \right)

    with the potentially rank-deficient penalty matrix :math:`\mathbf{K}` of rank
    :math:`\operatorname{rk}(\mathbf{K})`. The variance
    parameter :math:`\tau^2` acts as an inverse smoothing parameter.

    The choice of basis functions :math:`B_j` and penalty matrix :math:`\mathbf{K}`
    determines the nature of the term.

    Examples
    --------
    >>> x = jnp.linspace(0.0, 1.0, 4)
    >>> basis = Basis(
    ...     jnp.column_stack([jnp.ones_like(x), x]),
    ...     xname="x",
    ...     penalty=jnp.eye(2),
    ... )
    >>> term = StrctTerm.f(basis, scale=1.0)
    >>> term.name, term.nbases, term.value.shape
    ('f(x)', 2, (4,))
    """

    def __init__(
        self,
        basis: Basis,
        penalty: lsl.Var | lsl.Value | ArrayLike | None,
        scale: ScaleIG | VarIGPrior | lsl.Var | ArrayLike | None,
        name: str = "",
        inference: InferenceTypes = None,
        coef_name: str | None = None,
        _update_on_init: bool = True,
        validate_scalar_scale: bool = True,
    ):
        scale = _init_scale_ig(scale, validate_scalar=validate_scalar_scale)
        coef_name = _append_name(name, "_coef") if coef_name is None else coef_name

        self._basis = basis

        if isinstance(penalty, lsl.Var | lsl.Value):
            nparam = jnp.shape(penalty.value)[-1]
            self._penalty: lsl.Var | lsl.Value | None = penalty
        elif penalty is not None:
            nparam = jnp.shape(penalty)[-1]
            self._penalty = lsl.Value(jnp.asarray(penalty))
        else:
            nparam = self.nbases
            self._penalty = None

        prior = term_prior(scale, self._penalty, self._known_prior_rank())

        if scale is not None:
            _validate_scalar_or_p_scale(scale.value, nparam)
        self._coef = lsl.Var.new_param(
            jnp.zeros(nparam), prior, inference=inference, name=coef_name
        )
        calc = lsl.Calc(
            lambda basis, coef: jnp.dot(basis, coef),
            basis=basis,
            coef=self.coef,
            _update_on_init=_update_on_init,
        )
        self._scale: lsl.Var | None = scale

        super().__init__(calc, name=name)
        if _update_on_init:
            self.coef.update()

        self._scale_is_factored = False
        self._disallow_scale_factorization = False

        if hasattr(self.scale, "setup_gibbs_inference"):
            try:
                self.scale.setup_gibbs_inference(self.coef)
            except Exception as e:
                raise RuntimeError(f"Failed to setup Gibbs kernel for {self}") from e

    def _known_penalty_rank(self) -> int | None:
        """The basis's known penalty rank, if this term uses the basis's penalty."""
        if self._penalty is None or self._penalty is not self.basis.penalty:
            return None
        return getattr(self.basis, "_penalty_rank", None)

    def _known_prior_rank(self) -> int | None:
        """The basis's known rank, capped at what the stored penalty resolves."""
        known_rank = self._known_penalty_rank()
        if known_rank is None or self._penalty is None:
            return known_rank
        return _resolved_penalty_rank(self._penalty.value, known_rank)

    def _prior_penalty_rank(self) -> Array:
        """The penalty rank that the coefficient prior uses."""
        assert self._penalty is not None
        known_rank = self._known_prior_rank()
        if known_rank is None:
            return jnp.linalg.matrix_rank(self._penalty.value)
        return jnp.asarray(known_rank)

    def _update_prior_penalty_rank(self) -> None:
        """Set the prior's penalty rank after the penalty was transformed."""
        dist = self.coef.dist_node
        if self._penalty is None or dist is None:
            return
        rank_node = dist.kwinputs.get("penalty_rank")
        if isinstance(rank_node, lsl.Value | lsl.Var):
            rank_node.value = self._prior_penalty_rank()

    @property
    def scale_is_factored(self) -> bool:
        """
        Whether the term has been reparameterized using :meth:`factor_scale
        <liesel_gam.StrctTerm.factor_scale>`.

        Examples
        --------
        >>> x = jnp.linspace(0.0, 1.0, 4)
        >>> basis = Basis(jnp.column_stack([jnp.ones_like(x), x]), xname="x")
        >>> term = StrctTerm(basis, penalty=None, scale=1.0)
        >>> term.scale_is_factored
        False
        """
        return self._scale_is_factored

    @property
    def coef(self) -> lsl.Var:
        """
        The coefficient variable of this term.

        Examples
        --------
        >>> x = jnp.linspace(0.0, 1.0, 4)
        >>> basis = Basis(jnp.column_stack([jnp.ones_like(x), x]), xname="x")
        >>> term = StrctTerm(basis, penalty=None, scale=1.0)
        >>> term.coef.value.shape
        (2,)
        """
        return self._coef

    @property
    def basis(self) -> Basis:
        """
        The basis matrix object of this term.

        Examples
        --------
        >>> x = jnp.linspace(0.0, 1.0, 4)
        >>> basis = Basis(jnp.column_stack([jnp.ones_like(x), x]), xname="x")
        >>> term = StrctTerm(basis, penalty=None, scale=1.0)
        >>> term.basis.name
        'B(x)'
        """
        return self._basis

    @property
    def nbases(self) -> int:
        """
        Number of basis functions, equal to the number of basis-matrix columns.

        Examples
        --------
        >>> x = jnp.linspace(0.0, 1.0, 4)
        >>> basis = Basis(jnp.column_stack([jnp.ones_like(x), x]), xname="x")
        >>> StrctTerm(basis, penalty=None, scale=1.0).nbases
        2
        """
        return jnp.shape(self.basis.value)[-1]

    @property
    def scale(self) -> Any:
        """
        The scale variable used by the coefficient prior.

        Returns a variable, or ``None`` when no scale is present. The public
        return type is :obj:`~typing.Any` to support subclass-specific methods
        and access to the scale's internal graph without casts. Static checking
        of those operations is left to the caller. The concrete type depends on
        construction and can change through :meth:`replace_scale
        <liesel_gam.StrctTerm.replace_scale>`.

        Examples
        --------
        >>> x = jnp.linspace(0.0, 1.0, 4)
        >>> basis = Basis(jnp.column_stack([jnp.ones_like(x), x]), xname="x")
        >>> term = StrctTerm(basis, penalty=None, scale=1.0)
        >>> float(term.scale.value)
        1.0
        """
        return self._scale

    def replace_scale(self, new: lsl.Var, disallow_factorization: bool = True) -> None:
        """
        Replace the scale variable and update the coefficient prior.

        Parameters
        ----------
        new
            Replacement scale variable.
        disallow_factorization
            Whether subsequent scale factorization should be disabled.

        Examples
        --------
        >>> x = jnp.linspace(0.0, 1.0, 4)
        >>> basis = Basis(jnp.column_stack([jnp.ones_like(x), x]), xname="x")
        >>> term = StrctTerm(basis, penalty=None, scale=1.0)
        >>> term.replace_scale(lsl.Var.new_value(2.0))
        >>> float(term.scale.value)
        2.0
        """
        if self.scale_is_factored:
            raise ValueError(
                f"Scale of {self} cannot be replace, because it has been factored "
                " using .factor_scale()."
            )

        self._scale = new
        assert self.coef.dist_node is not None
        self.coef.dist_node["scale"] = new
        self._disallow_scale_factorization = disallow_factorization

    def _validate_scale_for_factoring(self):
        if self.scale is None:
            raise ValueError(
                f"Scale factorization of {self} fails, because {self.scale=}."
            )
        if self.scale.value.size > 1:
            raise ValueError(
                f"Scale factorization of {self} fails, "
                f"because scale must be scalar, but got {self.scale.value.size=}."
            )

    def _validate_penalty_for_factoring(self, atol: float = 1e-5) -> Array:
        if self._penalty is None:
            return jnp.array(self.coef.value.shape[-1])

        pen_rank = self._prior_penalty_rank()

        if pen_rank == self._penalty.value.shape[-1]:
            # full-rank penalty always works
            return pen_rank

        if not is_diagonal(self._penalty.value, atol):
            # rank-deficient penalty must be diagonal
            raise ValueError(
                "With rank deficient penalties, factoring out the scale is "
                "only supported when using diagonalized penalties. "
                "This is "
                "because the scale is only applied to the penalized part, "
                "and we cannot reliably distinguish the penalized and "
                "unpenalized parts without diagonalization."
            )

        unpenalized_parts = self._penalty.value[pen_rank:, pen_rank:]
        zeros = jnp.zeros_like(unpenalized_parts)
        if not jnp.allclose(unpenalized_parts, zeros, atol=atol):
            # rank-deficient part must be the last rows/columns of the penalty
            raise ValueError(
                "With rank deficient penalties, factoring out the scale is "
                "only supported when using diagonalized penalties. "
                "The null space of the penalty must be organized in the "
                "last R rows/columns, i.e. these must be all zero. "
                "R refers to the rank of the penalty, in your "
                f"case: {pen_rank}. "
                "Your penalty seems to be diagonal, but not have these "
                "zero-row/columns."
                "This is important"
                "because the scale is only applied to the penalized part, "
                "and we cannot reliably distinguish the penalized and "
                "unpenalized parts without this structure."
            )

        return pen_rank

    def factor_scale(self, atol: float = 1e-5) -> Self:
        """
        Turn this term into a partially standardized form.

        This means the prior for the coefficient will be turned from ``coef ~ N(0,
        scale^2 * inv(penalty))`` into ``latent_coef ~ N(0, inv(penalty)); coef = scale
        * latent_coef``.

        Examples
        --------
        >>> x = jnp.linspace(0.0, 1.0, 4)
        >>> basis = Basis(
        ...     jnp.column_stack([jnp.ones_like(x), x]),
        ...     xname="x",
        ...     penalty=jnp.eye(2),
        ... )
        >>> term = StrctTerm.f(basis, scale=1.0)
        >>> term.factor_scale().scale_is_factored
        True
        """

        self._validate_scale_for_factoring()
        pen_rank = self._validate_penalty_for_factoring(atol)

        if self._scale_is_factored:
            return self

        assert self.coef.dist_node is not None

        self.coef.dist_node["scale"] = lsl.Value(jnp.array(1.0))

        assert self.scale is not None  # checked in validation method above
        if self.scale.name and self.coef.name:
            scaled_name = self.scale.name + "*" + self.coef.name
        else:
            scaled_name = _append_name(self.coef.name, "_scaled")

        def scale_coef(scale, coef):
            coef = coef.at[:pen_rank].set(coef[:pen_rank] * scale)
            return coef

        scaled_coef = lsl.Var.new_calc(
            scale_coef,
            self.scale,
            self.coef,
            name=scaled_name,
        )

        self.value_node["coef"] = scaled_coef
        self.coef.update()
        self.update()
        self._scale_is_factored = True

        if hasattr(self.scale, "setup_gibbs_inference_factored"):
            try:
                pen = self._penalty.value if self._penalty is not None else None
                self.scale.update()
                self.scale.setup_gibbs_inference_factored(
                    scaled_coef, self.coef, penalty=pen, penalty_rank=pen_rank
                )
            except Exception as e:
                raise RuntimeError(f"Failed to setup Gibbs kernel for {self}") from e

        return self

    @classmethod
    def f(
        cls,
        basis: Basis,
        fname: str = "f",
        scale: ScaleIG | lsl.Var | ArrayLike | VarIGPrior | None = None,
        inference: InferenceTypes = None,
        coef_name: str | None = None,
        factor_scale: bool = False,
    ) -> Self:
        """
        Construct a smooth term from a :class:`Basis <liesel_gam.Basis>`.

        This convenience constructor builds a named ``term`` using the
        provided basis. The penalty matrix is taken from ``basis.penalty`` and
        a coefficient variable with an appropriate multivariate-normal prior
        is created. The returned term evaluates to ``basis @ coef``.

        Parameters
        ----------
        basis
            Basis object that provides the design matrix and penalty for the \
            smooth term. The basis must have an associated input variable with \
            a meaningful name (used to compose the term name).
        fname
            Function-name prefix used when constructing the term name. Default \
            is ``'f'`` which results in names like ``f(x)`` when the basis \
            input is named ``x``.
        scale
            Scale parameter passed to the coefficient prior.
        inference
            Inference specification forwarded to the coefficient variable \
            creation, a :class:`liesel.goose.MCMCSpec`.
        factor_scale
            If ``True``, the term is reparameterized by factoring out the scale \
            form via :meth:`factor_scale <liesel_gam.StrctTerm.factor_scale>` before
            being returned.
        coef_name
            Coefficient name. The default coefficient name is a LaTeX-like string \
            ``"$\\beta_{f(x)}$"`` to improve readability in printed summaries.

        Returns
        -------
        A term instance configured with the given basis and prior settings.

        Examples
        --------
        >>> x = jnp.linspace(0.0, 1.0, 4)
        >>> basis = Basis(jnp.column_stack([jnp.ones_like(x), x]), xname="x")
        >>> term = StrctTerm.f(basis, scale=1.0)
        >>> term.name, term.coef.value.shape
        ('f(x)', (2,))
        """
        if not basis.input_name:
            raise ValueError("basis.x must be named.")

        if not basis.name:
            raise ValueError("basis must be named.")

        if not isinstance(fname, str):
            raise TypeError(f"Expected type str, got {type(fname)}.")

        name = f"{fname}({basis.input_name})"
        coef_name = coef_name or "$\\beta_{" + f"{name}" + "}$"

        term = cls(
            basis=basis,
            penalty=basis.penalty if scale is not None else None,
            scale=scale,
            inference=inference,
            coef_name=coef_name,
            name=name,
            validate_scalar_scale=not factor_scale,
        )

        if factor_scale:
            term.factor_scale()

        return term

    def _assert_penalty_is_basis_penalty(self):
        if self._penalty is None:
            raise ValueError(
                f"Penalty of {self} is None."
                " This functionality is only available if the term is initialized with "
                "the same penalty object as its basis."
            )
        if self._penalty is not self.basis.penalty:
            raise ValueError(
                f"Different penalty objects found on {self} and its basis {self.basis}."
                " This functionality is only available if the term is initialized with "
                "the same penalty object as its basis."
            )

    def diagonalize_penalty(self, atol: float = 1e-6) -> Self:
        """
        Diagonalize the penalty via an eigenvalue decomposition.

        This method computes a transformation that diagonalizes the penalty matrix and
        updates the internal basis function such that subsequent evaluations use the
        accordingly transformed basis. The penalty is updated to the diagonalized
        version.

        Returns
        -------
        The modified term instance (self).

        See Also
        --------
        liesel_gam.Basis.diagonalize_penalty : The term calls this method internally.
          More details
            are documented there.

        Examples
        --------
        >>> x = jnp.linspace(0.0, 1.0, 4)
        >>> basis = Basis(
        ...     jnp.column_stack([jnp.ones_like(x), x]),
        ...     xname="x",
        ...     penalty=jnp.eye(2),
        ... )
        >>> term = StrctTerm.f(basis, scale=1.0).diagonalize_penalty()
        >>> bool(is_diagonal(term.basis.penalty.value))
        True
        """
        self._assert_penalty_is_basis_penalty()
        self.basis.diagonalize_penalty(atol)
        self._update_prior_penalty_rank()
        return self

    def scale_penalty(self) -> Self:
        """
        Scale the penalty relative to the size of the basis matrix.

        This delegates to the design-aware scaling convention implemented by
        :meth:`Basis.scale_penalty <liesel_gam.Basis.scale_penalty>`.

        Returns
        -------
        The modified term instance (self).

        See Also
        --------
        liesel_gam.Basis.scale_penalty : The term calls this method internally. More
          details
            are documented there.

        Examples
        --------
        >>> x = jnp.linspace(0.0, 1.0, 4)
        >>> basis = Basis(
        ...     jnp.column_stack([jnp.ones_like(x), x]),
        ...     xname="x",
        ...     penalty=2.0 * jnp.eye(2),
        ... )
        >>> term = StrctTerm.f(basis, scale=1.0).scale_penalty()
        >>> float(jnp.linalg.norm(term.basis.penalty.value, ord=1))
        4.0
        """
        self._assert_penalty_is_basis_penalty()
        self.basis.scale_penalty()
        self._update_prior_penalty_rank()
        return self

    def constrain(
        self,
        constraint: ArrayLike
        | Literal["sumzero_term", "sumzero_coef", "constant_and_linear"],
    ) -> Self:
        """
        Apply a linear constraint to the term's basis and corresponding penalty.

        Parameters
        ----------
        constraint
            Type of constraint or custom linear constraint matrix to apply.  If an
            array is supplied, the constraint will be ``A @ coef == 0``, where ``A``
            is the supplied constraint matrix.

        Returns
        -------
        The modified term instance (self).

        See Also
        --------
        liesel_gam.Basis.constrain : The term calls this method internally. More details
            are documented there.

        Examples
        --------
        >>> x = jnp.linspace(0.0, 1.0, 4)
        >>> basis = Basis(
        ...     jnp.column_stack([jnp.ones_like(x), x]),
        ...     xname="x",
        ...     penalty=jnp.eye(2),
        ... )
        >>> term = StrctTerm.f(basis, scale=1.0).constrain(jnp.ones((1, 2)))
        >>> term.nbases
        1
        """
        self._assert_penalty_is_basis_penalty()
        self.basis.constrain(constraint)
        self._update_prior_penalty_rank()
        self.coef.value = jnp.zeros(self.nbases)
        return self


SmoothTerm = StrctTerm


class MRFTerm(StrctTerm):
    """
    Term object for Markov random fields.

    Derived from :class:`StrctTerm <liesel_gam.StrctTerm>`, with a few additional
    attributes that give
    access to information about the Markov random field setup.

    Examples
    --------
    :class:`MRFTerm <liesel_gam.MRFTerm>` objects are usually created by
    :class:`TermBuilder <liesel_gam.TermBuilder>`, which also
    attaches label and neighborhood metadata.

    >>> import pandas as pd
    >>> import liesel_gam as gam
    >>> df = pd.DataFrame({"region": ["a", "b", "a"]})
    >>> term = gam.TermBuilder.from_df(df).mrf(
    ...     "region",
    ...     nb={"a": ["b"], "b": ["a"]},
    ...     absorb_cons=False,
    ...     diagonal_penalty=False,
    ...     scale_penalty=False,
    ...     scale=1.0,
    ... )
    >>> term.neighbors
    {'a': ['b'], 'b': ['a']}
    >>> term.labels
    ['a', 'b']
    """

    _neighbors = None
    _polygons = None
    _ordered_labels = None
    _labels = None
    _mapping = None

    @property
    def neighbors(self) -> dict[Any, list[Any]] | None:
        """
        Dictionary of neighborhood structure (if available).

        The keys are region labels. The values are lists of the labels of neighboring
        regions.

        Examples
        --------
        >>> import pandas as pd
        >>> import liesel_gam as gam
        >>> df = pd.DataFrame({"region": ["a", "b", "a"]})
        >>> term = gam.TermBuilder.from_df(df).mrf(
        ...     "region",
        ...     nb={"a": ["b"], "b": ["a"]},
        ...     absorb_cons=False,
        ...     diagonal_penalty=False,
        ...     scale_penalty=False,
        ...     scale=1.0,
        ... )
        >>> term.neighbors["a"]
        ['b']
        """
        return self._neighbors

    @neighbors.setter
    def neighbors(self, value: dict[Any, list[Any]] | None) -> None:
        """
        Set the neighborhood dictionary for the term.

        This setter is primarily used by :meth:`TermBuilder.mrf
        <liesel_gam.TermBuilder.mrf>` after constructing
        the Markov random field basis.
        """
        self._neighbors = value

    @property
    def polygons(self) -> Mapping[Any, ArrayLike] | None:
        """
        Mapping of arrays. The keys are the region labels. The
        corresponding values define each region through a 2-D array of polygon
        information.

        Examples
        --------
        >>> import pandas as pd
        >>> import liesel_gam as gam
        >>> df = pd.DataFrame({"region": ["a", "b", "a"]})
        >>> polys = {
        ...     "a": jnp.array([[0.0, 0.0], [1.0, 0.0]]),
        ...     "b": jnp.array([[1.0, 0.0], [2.0, 0.0]]),
        ... }
        >>> term = gam.TermBuilder.from_df(df).mrf(
        ...     "region",
        ...     polys=polys,
        ...     absorb_cons=False,
        ...     diagonal_penalty=False,
        ...     scale_penalty=False,
        ...     scale=1.0,
        ... )
        >>> sorted(term.polygons)
        ['a', 'b']
        """
        return self._polygons

    @polygons.setter
    def polygons(self, value: Mapping[Any, ArrayLike] | None) -> None:
        """
        Set polygon coordinates keyed by region label.

        This setter is primarily used by :meth:`TermBuilder.mrf
        <liesel_gam.TermBuilder.mrf>`.
        """
        self._polygons = value

    @property
    def labels(self) -> list[Any] | None:
        """
        Region labels.

        Examples
        --------
        >>> import pandas as pd
        >>> import liesel_gam as gam
        >>> df = pd.DataFrame({"region": ["b", "a", "b"]})
        >>> term = gam.TermBuilder.from_df(df).mrf(
        ...     "region",
        ...     nb={"a": ["b"], "b": ["a"]},
        ...     absorb_cons=False,
        ...     diagonal_penalty=False,
        ...     scale_penalty=False,
        ...     scale=1.0,
        ... )
        >>> term.labels
        ['a', 'b']
        """
        return self._labels

    @labels.setter
    def labels(self, value: list[Any]) -> None:
        """
        Set the region labels.

        This setter is primarily used by :meth:`TermBuilder.mrf
        <liesel_gam.TermBuilder.mrf>`.
        """
        self._labels = value

    @property
    def mapping(self) -> CategoryMapping:
        """
        A label-integer mapping for the regions in this term.

        Examples
        --------
        >>> import pandas as pd
        >>> import liesel_gam as gam
        >>> df = pd.DataFrame({"region": ["a", "b", "a"]})
        >>> term = gam.TermBuilder.from_df(df).mrf(
        ...     "region",
        ...     nb={"a": ["b"], "b": ["a"]},
        ...     absorb_cons=False,
        ...     diagonal_penalty=False,
        ...     scale_penalty=False,
        ...     scale=1.0,
        ... )
        >>> term.mapping.labels_to_integers(["b"]).tolist()
        [1]
        """
        if self._mapping is None:
            raise ValueError("No mapping defined.")
        return self._mapping

    @mapping.setter
    def mapping(self, value: CategoryMapping) -> None:
        """
        Set the label-integer mapping for the regions.

        This setter is primarily used by :meth:`TermBuilder.mrf
        <liesel_gam.TermBuilder.mrf>`.
        """
        self._mapping = value

    @property
    def ordered_labels(self) -> list[Any] | None:
        """
        Ordered labels, if they are available.

        Ordering is such that the order corresponds to the columns of the basis
        and penalty matrices. Only available for unconstrained MRF.

        Examples
        --------
        >>> import pandas as pd
        >>> import liesel_gam as gam
        >>> df = pd.DataFrame({"region": ["b", "a", "b"]})
        >>> term = gam.TermBuilder.from_df(df).mrf(
        ...     "region",
        ...     nb={"a": ["b"], "b": ["a"]},
        ...     absorb_cons=False,
        ...     diagonal_penalty=False,
        ...     scale_penalty=False,
        ...     scale=1.0,
        ... )
        >>> term.ordered_labels
        ['a', 'b']
        """
        return self._ordered_labels

    @ordered_labels.setter
    def ordered_labels(self, value: list[Any]) -> None:
        """
        Set labels ordered like the basis and penalty columns.

        This setter is primarily used by :meth:`TermBuilder.mrf
        <liesel_gam.TermBuilder.mrf>` when the basis
        still has a clear parameter-to-label correspondence.
        """
        self._ordered_labels = value


class IndexingTerm(StrctTerm):
    """
    Term object for memory-efficient representation of sparse bases.

    Derived from :class:`StrctTerm <liesel_gam.StrctTerm>`.
    If the basis matrix of a term is a dummy matrix, where each column consists only of
    binary (0/1) entries, and each row has only one non-zero entry, then it is not
    necessary to store the full matrix in memory and evaluate the term as a dot product
    ``basis @ coef``.

    Instead, we can simply store a 1-D array of indices, identifying the nonzero column
    for each row of the basis matrix, and use this index to access the corresponding
    coefficient. This scenario is common for independent random intercepts.

    This class implements such a sparse representation.

    In case you do need to materialize the full, sparse basis of such a term, you can
    use :meth:`IndexingTerm.init_full_basis <liesel_gam.IndexingTerm.init_full_basis>`.

    Examples
    --------
    >>> basis = Basis(jnp.array([0, 1, 0, 1]), xname="group", penalty=None)
    >>> term = IndexingTerm(basis, penalty=jnp.eye(2), scale=1.0)
    >>> term.value.shape, term.nclusters
    ((4,), 2)
    """

    def __init__(
        self,
        basis: Basis,
        penalty: lsl.Var | lsl.Value | Array | None,
        scale: ScaleIG | VarIGPrior | lsl.Var | ArrayLike | None,
        name: str = "",
        inference: InferenceTypes = None,
        coef_name: str | None = None,
        _update_on_init: bool = True,
        validate_scalar_scale: bool = True,
    ):
        if not basis.value.ndim == 1:
            raise ValueError(f"IndexingTerm requires 1d basis, got {basis.value.ndim=}")

        if not jnp.issubdtype(jnp.asarray(basis.value).dtype, jnp.integer):
            raise TypeError(
                "IndexingTerm requires integer basis, "
                f"got {jnp.asarray(basis.value).dtype=}."
            )

        super().__init__(
            basis=basis,
            penalty=penalty,
            scale=scale,
            name=name,
            inference=inference,
            coef_name=coef_name,
            _update_on_init=False,
            validate_scalar_scale=validate_scalar_scale,
        )

        # Narrow the node type before replacing its calculation function.
        assert isinstance(self.value_node, lsl.Calc)
        self.value_node.function = lambda basis, coef: jnp.take(coef, basis)
        if _update_on_init:
            self.coef.update()
            self.update()

    @property
    def nbases(self) -> int:
        """
        Number of coefficients represented by the indexed basis.

        Examples
        --------
        >>> basis = Basis(jnp.array([0, 1, 0, 1]), xname="group", penalty=None)
        >>> IndexingTerm(basis, penalty=jnp.eye(2), scale=1.0).nbases
        2
        """
        return self.nclusters

    @property
    def nclusters(self) -> int:
        """
        Number of unique clusters in this term (equals the number of coefficients).

        Examples
        --------
        >>> basis = Basis(jnp.array([0, 1, 0, 1]), xname="group", penalty=None)
        >>> IndexingTerm(basis, penalty=jnp.eye(2), scale=1.0).nclusters
        2
        """
        nclusters = jnp.unique(self.basis.value).size
        return int(nclusters)

    def init_full_basis(self) -> Basis:
        """
        Materializes a :class:`Basis <liesel_gam.Basis>` object that holds the full
        basis matrix
        corresponding to this term.

        Examples
        --------
        >>> basis = Basis(jnp.array([0, 1, 0, 1]), xname="group", penalty=None)
        >>> term = IndexingTerm(basis, penalty=jnp.eye(2), scale=1.0)
        >>> term.init_full_basis().value.shape
        (4, 2)
        """
        full_basis = Basis(
            self.basis.x, basis_fn=jax.nn.one_hot, num_classes=self.nclusters, name=""
        )
        return full_basis


class RITerm(IndexingTerm):
    """
    Term object for memory-efficient representation of independent random intercepts.

    Specialized subclass of :class:`IndexingTerm <liesel_gam.IndexingTerm>`, which
    itself is derived from
    :class:`StrctTerm <liesel_gam.StrctTerm>`.

    Examples
    --------
    >>> import pandas as pd
    >>> import liesel_gam as gam
    >>> df = pd.DataFrame({"group": ["a", "b", "a"]})
    >>> term = gam.TermBuilder.from_df(df).ri("group", scale=1.0)
    >>> term.nclusters
    2
    >>> term.labels
    ['a', 'b']
    """

    _labels = None
    _mapping = None

    @property
    def nclusters(self) -> int:
        """
        Number of clusters represented by this random-intercept term.

        Examples
        --------
        >>> import pandas as pd
        >>> import liesel_gam as gam
        >>> df = pd.DataFrame({"group": ["a", "b", "a"]})
        >>> term = gam.TermBuilder.from_df(df).ri("group", scale=1.0)
        >>> term.nclusters
        2
        """
        try:
            nclusters = len(self.mapping.labels_to_integers_map)
        except ValueError:
            nclusters = jnp.unique(self.basis.value).size

        return int(nclusters)

    @property
    def labels(self) -> list[str]:
        """
        List of labels for all clusters represented by this term.

        Examples
        --------
        >>> import pandas as pd
        >>> import liesel_gam as gam
        >>> df = pd.DataFrame({"group": ["b", "a", "b"]})
        >>> term = gam.TermBuilder.from_df(df).ri("group", scale=1.0)
        >>> term.labels
        ['a', 'b']
        """
        if self._labels is None:
            raise ValueError("No labels defined.")
        return self._labels

    @labels.setter
    def labels(self, value: list[str]) -> None:
        """
        Set the labels for all clusters.

        This setter is primarily used by :meth:`TermBuilder.ri
        <liesel_gam.TermBuilder.ri>`.
        """
        if not len(value) == self.nclusters:
            raise ValueError(f"Expected {self.nclusters} labels, got {len(value)}.")
        self._labels = value

    @property
    def mapping(self) -> CategoryMapping:
        """
        A label-integer mapping for the clusters in this term.

        Examples
        --------
        >>> import pandas as pd
        >>> import liesel_gam as gam
        >>> df = pd.DataFrame({"group": ["a", "b", "a"]})
        >>> term = gam.TermBuilder.from_df(df).ri("group", scale=1.0)
        >>> term.mapping.labels_to_integers(["a"]).tolist()
        [0]
        """
        if self._mapping is None:
            raise ValueError("No mapping defined.")
        return self._mapping

    @mapping.setter
    def mapping(self, value: CategoryMapping) -> None:
        """
        Set the label-integer mapping for the clusters.

        This setter is primarily used by :meth:`TermBuilder.ri
        <liesel_gam.TermBuilder.ri>`.
        """
        self._mapping = value


class BasisDot(UserVar):
    """
    Basic term variable for a dot-product ``basis @ coef``.

    In comparison to :class:`StrctTerm <liesel_gam.StrctTerm>`, this class makes fewer
    assumptions, since it
    does not assume any prior distribution, or structure of the prior distribution, for
    the coefficients. Instead, a prior for the coefficients of this term (if desired) is
    defined manually as a :class:`liesel.model.Dist` in the ``prior`` argument.

    Examples
    --------
    >>> x = jnp.linspace(0.0, 1.0, 4)
    >>> basis = Basis(jnp.column_stack([jnp.ones_like(x), x]), xname="x")
    >>> term = BasisDot(basis)
    >>> term.coef.value.shape, term.value.shape
    ((2,), (4,))
    """

    if TYPE_CHECKING:
        basis: Basis
        """Basis variable used to evaluate the term."""

        coef: lsl.Var
        """Coefficient variable for this term."""

        nbases: int
        """Number of basis coefficients."""

    def __init__(
        self,
        basis: Basis,
        prior: lsl.Dist | None = None,
        name: str = "",
        inference: InferenceTypes = None,
        coef_name: str | None = None,
        _update_on_init: bool = True,
    ):
        self.basis = basis
        self.nbases = self.basis.nbases
        coef_name = _append_name(name, "_coef") if coef_name is None else coef_name

        self.coef = lsl.Var.new_param(
            jnp.zeros(self.basis.nbases), prior, inference=inference, name=coef_name
        )
        calc = lsl.Calc(
            lambda basis, coef: jnp.dot(basis, coef),
            basis=self.basis,
            coef=self.coef,
            _update_on_init=_update_on_init,
        )

        super().__init__(calc, name=name)


class LinMixin:
    """
    Mixin that adds formula metadata to linear-term classes.

    Examples
    --------
    >>> import pandas as pd
    >>> import liesel_gam as gam
    >>> df = pd.DataFrame({"x": [0.0, 1.0], "z": [1.0, 2.0]})
    >>> term = gam.TermBuilder.from_df(df).lin("x + z")
    >>> term.column_names
    ['x', 'z']
    """

    _model_spec: ModelSpec | None = None
    _mappings: dict[str, CategoryMapping] | None = None
    _column_names: list[str] | None = None

    @property
    def model_spec(self) -> ModelSpec:
        """
        The model spec used internally by ``formulaic`` to set up the basis matrix.

        Examples
        --------
        >>> import pandas as pd
        >>> import liesel_gam as gam
        >>> df = pd.DataFrame({"x": [0.0, 1.0], "z": [1.0, 2.0]})
        >>> term = gam.TermBuilder.from_df(df).lin("x + z")
        >>> str(term.model_spec.formula)
        '1 + x + z'
        """
        if self._model_spec is None:
            raise ValueError("No model spec defined.")
        return self._model_spec

    @model_spec.setter
    def model_spec(self, value: ModelSpec):
        """
        Set the :class:`formulaic.ModelSpec` used by this linear term.

        This setter is primarily used by :meth:`TermBuilder.lin
        <liesel_gam.TermBuilder.lin>` and
        :meth:`TermBuilder.slin <liesel_gam.TermBuilder.slin>`.
        """
        if not isinstance(value, ModelSpec):
            raise TypeError(
                f"Replacement must be of type {ModelSpec}, got {type(value)}."
            )
        self._model_spec = value

    @property
    def mappings(self) -> dict[str, CategoryMapping]:
        """
        A dictionary of label-integer mappings for all categorical variables in this
        term.

        Examples
        --------
        >>> import pandas as pd
        >>> import liesel_gam as gam
        >>> df = pd.DataFrame({"cat": ["a", "b", "a"]})
        >>> term = gam.TermBuilder.from_df(df).lin("cat")
        >>> term.mappings["cat"].labels_to_integers(["b"]).tolist()
        [1]
        """
        if self._mappings is None:
            raise ValueError("No mappings defined.")
        return self._mappings

    @mappings.setter
    def mappings(self, value: dict[str, CategoryMapping]):
        """
        Set categorical label mappings for this linear term.

        This setter is primarily used by :meth:`TermBuilder.lin
        <liesel_gam.TermBuilder.lin>` and
        :meth:`TermBuilder.slin <liesel_gam.TermBuilder.slin>`.
        """
        if not isinstance(value, dict):
            raise TypeError(f"Replacement must be of type dict, got {type(value)}.")

        for val in value.values():
            if not isinstance(val, CategoryMapping):
                raise TypeError(
                    f"The values in the replacement must be of type {CategoryMapping}, "
                    f"got {type(val)}."
                )
        self._mappings = value

    @property
    def column_names(self) -> list[str]:
        """
        List of column names for this term.

        Examples
        --------
        >>> import pandas as pd
        >>> import liesel_gam as gam
        >>> df = pd.DataFrame({"x": [0.0, 1.0], "cat": ["a", "b"]})
        >>> term = gam.TermBuilder.from_df(df).lin("x + cat")
        >>> term.column_names
        ['x', 'cat[T.b]']
        """
        if self._column_names is None:
            raise ValueError("No column names defined.")
        return self._column_names

    @column_names.setter
    def column_names(self, value: Sequence[str]):
        """
        Set column names for this term.

        This setter is primarily used by :meth:`TermBuilder.lin
        <liesel_gam.TermBuilder.lin>` and
        :meth:`TermBuilder.slin <liesel_gam.TermBuilder.slin>`.
        """
        if not isinstance(value, Sequence):
            raise TypeError(f"Replacement must be a sequence, got {type(value)}.")

        if isinstance(value, str):
            raise TypeError("Replacement type cannot be string.")

        for val in value:
            if not isinstance(val, str):
                raise TypeError(
                    f"The values in the replacement must be of type str, "
                    f"got {type(val)}."
                )
        self._column_names = list(value)


class LinTerm(BasisDot, LinMixin):
    """
    Specialized :class:`BasisDot <liesel_gam.BasisDot>` for general linear effects.

    Examples
    --------
    >>> x = jnp.linspace(0.0, 1.0, 4)
    >>> basis = Basis(jnp.column_stack([jnp.ones_like(x), x]), xname="x")
    >>> term = LinTerm(basis)
    >>> term.value.shape
    (4,)
    """


class StrctLinTerm(StrctTerm, LinMixin):
    """
    Specialized :class:`StrctTerm <liesel_gam.StrctTerm>` for linear effects.

    This term can be used, for example, to set up linear effects with a ridge prior.

    Examples
    --------
    >>> x = jnp.linspace(0.0, 1.0, 4)
    >>> basis = Basis(
    ...     jnp.column_stack([jnp.ones_like(x), x]),
    ...     xname="x",
    ...     penalty=jnp.eye(2),
    ... )
    >>> term = StrctLinTerm(basis, penalty=basis.penalty, scale=1.0)
    >>> term.coef.value.shape
    (2,)
    """


class StrctInteractionTerm(UserVar):
    r"""
    Anisotropic structured additive interaction term.

    Parameters
    ----------
    *marginals
        Marginal terms. A :class:`LinTerm <liesel_gam.LinTerm>` contributes a zero
        penalty, without
        modifying its basis or coefficient prior.
    common_scale
        A single, common scale to cover all marginal dimensions, resulting in an
        isotropic tensor product. This means setting
        :math:`\tau^2_1 = \dots = \tau^2_M = \tau^2` for all marginal smooths
        in the notation used below.
    name
        Name of the term
    inference
        Inference specification for the coefficient variable.
    coef_name
        Name of the coefficient variable. If ``None``, created automatically based on
        ``name``.
    include_main_effects
        If ``True``, the marginal terms will be added to this term's value.
    _update_on_init
        Whether to update the term upon initialization.

    See Also
    --------
    liesel_gam.StrctTerm : Basic (isotropic) structured additive term.
    liesel_gam.StrctTensorProdTerm : Full anisotropic tensor product term.
    liesel_gam.TermBuilder : Initializes structured additive terms.
    liesel_gam.BasisBuilder : Initializes structured additive term basis matrices.
    liesel_gam.Basis : Basis matrix object.
    liesel_gam.StrctTerm.f : Alternative, more convenient constructor.

    Notes
    -----

    .. note::
        The classes :class:`StrctInteractionTerm <liesel_gam.StrctInteractionTerm>` and
        :class:`StrctTensorProdTerm <liesel_gam.StrctTensorProdTerm>`
        are closely related. The former loosely corresponds to ``mgcv::ti``, and the
        latter loosely corresponds to ``mgcv::te``, meaning that, when you supply
        centered marginals, :class:`StrctInteractionTerm
        <liesel_gam.StrctInteractionTerm>` will *only* include the
        highest-order interaction of the supplied marginals, while
        :class:`StrctTensorProdTerm <liesel_gam.StrctTensorProdTerm>` will include the
        highest-order interaction *and*
        all lower-order interactions, including the main effects.

    Assumes that the term is a tensor product of :math:`M` marginal bases that can be
    written as

    .. math::

        s(\mathbf{x}_i) = \sum_{j=1}^J B_j(\mathbf{x}_i)\beta_j =
        \mathbf{b}^\top \boldsymbol{\beta},

    where

    - :math:`i=1, \dots, N` is the observation index,
    - :math:`\mathbf{x}_i^\top = [x_{i,1}, \dots, x_{i,M}]` are covariate
      observations, where :math:`M` denotes the number of covariates included in this
      term,
    - :math:`\mathbf{b}(\mathbf{x}_i)^\top = [B_1(\mathbf{x}_i),
      \dots, B_J(\mathbf{x}_i)]`
      are a set of basis function evaluations, and
    - :math:`\boldsymbol{\beta}^\top = [\beta_1, \dots, \beta_J]`
      are the corresponding coefficients.

    The vector of basis function evaluations is the Kronecker product of the marginal
    bases:

    .. math::

        \mathbf{b}(\mathbf{x}_i)^\top = \mathbf{b}_1(x_{i,1})^\top
        \otimes \mathbf{b}_2(x_{i,2})^\top
        \otimes \cdots \otimes
        \mathbf{b}_M(x_{i,M})^\top,

    In this notation, we assume that the marginal bases are often functions of just
    one covariate each, which is the common case.
    The individual terms have (potentially different) basis dimensions
    :math:`J_1, \dots, J_M`, such that the tensor product basis dimension is
    :math:`J = \prod_{m=1}^M J_m`.

    The tensor-product basis is never materialized. Instead, the coefficient tensor is
    contracted with the marginal bases one dimension at a time. Consequently, this
    class exposes :attr:`marginal_bases
    <liesel_gam.StrctInteractionTerm.marginal_bases>`, but intentionally has no
    ``basis`` attribute.

    The coefficient vector is equipped with a potentially rank-deficient multivariate
    Gaussian prior, which, in the notation of Bach & Klein (2025), can be written as

    .. math::

        p(\boldsymbol{\beta} | \boldsymbol{\tau}^2)
        \propto
        \operatorname{Det}(\mathbf{K}(\boldsymbol{\tau}^2))^{1/2}
        \exp \left(
        - \frac{1}{2}
        \boldsymbol{\beta}^\top
        \mathbf{K}(\boldsymbol{\tau}^2)
        \boldsymbol{\beta}
        \right),

    with the precision matrix constructed from marginal penalties
    :math:`\tilde{\mathbf{K}}_1, \dots, \tilde{\mathbf{K}}_M`
    and variance parameters :math:`\tau^2_1,\dots, \tau^2_M` as

    .. math::

        \mathbf{K}(\boldsymbol{\tau}^2)
        = \frac{\mathbf{K}_1}{\tau^2_1}
        +
        \cdots
        +
        \frac{\mathbf{K}_M}{\tau^2_M},

    where

    .. math::

        \mathbf{K}_m = \mathbf{I}_{J_1}
        \otimes \cdots \otimes
        \mathbf{I}_{J_{m-1}}
        \otimes
          \tilde{\mathbf{K}}_m
        \otimes
        \mathbf{I}_{J_{m+1}}
        \otimes
        \cdots
        \mathbf{I}_{J_{M}},

    and :math:`\mathbf{I}_{J_m}` denotes the identity matrix of dimension
    :math:`J_m \times J_m`.

    Since :math:`\mathbf{K}(\boldsymbol{\tau}^2)` may be rank-deficient,
    :math:`\operatorname{Det}(\mathbf{K}(\boldsymbol{\tau}^2))` is the
    pseudo-determinant, or generalized determinant.

    This term exploits the clearly defined structure of the precision matrix
    to obtain a computationally and memory-efficient evaluation of the prior,
    implemented in the :class:`MultivariateNormalStructured
    <liesel_gam.MultivariateNormalStructured>` distribution class.
    We also implement the results obtained by Bach & Klein (2025) for efficiently
    computing the pseudo-determinant; a key prerequisite for making higher-dimensional
    tensor products feasible.


    References
    ----------
    - Kneib, T., Klein, N., Lang, S., & Umlauf, N. (2019). Modular regression—A Lego
      system for building structured additive distributional regression models with
      tensor product interactions. TEST, 28(1), 1–39.
      https://doi.org/10.1007/s11749-019-00631-z
    - Bach, P., & Klein, N. (2025). Anisotropic multidimensional smoothing using
      Bayesian tensor product P-splines. Statistics and Computing, 35(2), 43.
      https://doi.org/10.1007/s11222-025-10569-y

    Examples
    --------
    >>> x = jnp.linspace(0.0, 1.0, 4)
    >>> y = jnp.linspace(1.0, 2.0, 4)
    >>> bx = Basis(
    ...     jnp.column_stack([jnp.ones_like(x), x]), xname="x", penalty=jnp.eye(2)
    ... )
    >>> by = Basis(
    ...     jnp.column_stack([jnp.ones_like(y), y]), xname="y", penalty=jnp.eye(2)
    ... )
    >>> sx = StrctTerm.f(bx, scale=1.0)
    >>> sy = StrctTerm.f(by, scale=2.0)
    >>> term = StrctInteractionTerm(sx, sy)
    >>> term.coef.value.shape
    (4,)
    >>> [basis.value.shape for basis in term.marginal_bases]
    [(4, 2), (4, 2)]
    """

    if TYPE_CHECKING:
        xnames: str
        """Comma-separated names of the observed inputs."""

        marginals: Sequence[StrctTerm | LinTerm]
        """Marginal terms defining the tensor product."""

        marginal_bases: Sequence[Basis]
        """Marginal basis variables, without materializing a tensor-product matrix."""

        bases: Sequence[Basis]
        """Basis variables of the marginal terms."""

        marginal_sizes: tuple[int, ...]
        """Number of coefficients for each covariate margin."""

        penalties: Sequence[Array]
        """Penalty matrices of the marginal terms."""

        scales: Sequence[lsl.Var | lsl.Node]
        """Scale variables of the marginal terms."""

        nbases: int
        """Number of basis coefficients."""

        coef: lsl.Var
        """Coefficient variable for this term."""

        scale: lsl.Var | lsl.Node
        """Scale variable or node used by the coefficient prior."""

        include_main_effects: bool
        """Whether the term includes the marginal main effects."""

    def __init__(
        self,
        *marginals: StrctTerm | IndexingTerm | RITerm | MRFTerm | LinTerm,
        common_scale: ScaleIG | lsl.Var | ArrayLike | VarIGPrior | None = None,
        name: str = "",
        inference: InferenceTypes = None,
        coef_name: str | None = None,
        include_main_effects: bool = False,
        _update_on_init: bool = True,
    ):
        if len(marginals) < 2:
            raise ValueError("StrctInteractionTerm requires at least two marginals.")

        for term__ in marginals:
            if not isinstance(term__, LinTerm) and term__.scale is None:
                raise ValueError(
                    f"Scale of {term__} is None, which is not allowed "
                    f"in {type(self).__name__}."
                )

        if include_main_effects and len(marginals) > 2:
            raise ValueError(
                "For more than two marginals, include_main_effects=True is probably "
                "not the right tool, since it will not include lower-order "
                "interactions. Please consider using liesel_gam.StrctTensorProdTerm "
                "instead."
            )

        self._validate_marginals(marginals)
        coef_name = _append_name(name, "_coef") if coef_name is None else coef_name
        bases = self._get_bases(marginals)
        penalties = self._get_penalties(marginals)
        marginal_sizes = tuple(int(term.nbases) for term in marginals)
        indexed = tuple(isinstance(term, IndexingTerm) for term in marginals)

        if common_scale is None:
            scales: list[lsl.Var | lsl.Node] = []
            for marginal in marginals:
                if isinstance(marginal, LinTerm):
                    scales.append(lsl.Var.new_value(1.0))
                else:
                    assert marginal.scale is not None
                    scales.append(marginal.scale)
        else:
            scale_ = _init_scale_ig(common_scale)

            if isinstance(scale_, ScaleIG):
                var_ = scale_.value_node[0]

                if isinstance(var_, lsl.Var):
                    if var_.inference is None or not hasattr(var_.inference, "kernel"):
                        pass
                    else:
                        if hasattr(var_.inference.kernel, "__name__"):
                            scale_kernel_name = var_.inference.kernel.__name__
                        else:
                            scale_kernel_name = ""

                        if scale_kernel_name == "StarVarianceGibbs":
                            raise ValueError(
                                f"{scale_kernel_name} kernel is invalid for a tensor "
                                "product. "
                                "Please manually set a valid .inference specification "
                                "for your "
                                "common scale."
                            )
            assert scale_ is not None
            scales = [scale_] * len(bases)

        self.xnames = ",".join(list(self._input_obs(bases)))
        nbases = prod(marginal_sizes)

        mvnds = MultivariateNormalStructured.get_locscale_constructor(
            penalties=penalties
        )

        scales_var = lsl.Calc(lambda *x: jnp.stack(x, axis=-1), *scales)

        prior = lsl.Dist(distribution=mvnds, loc=jnp.zeros(nbases), scales=scales_var)

        coef = lsl.Var.new_param(
            jnp.zeros(nbases),
            distribution=prior,
            inference=inference,
            name=coef_name,
        )

        self.marginals = marginals
        self.marginal_bases = bases
        self.bases = bases
        self.marginal_sizes = marginal_sizes
        self.penalties = penalties
        self.scales = scales

        self.nbases = nbases
        self.coef = coef
        self.scale = scales_var
        self.include_main_effects = include_main_effects

        def tensor_dot(*basis_values, coef):
            return _factorized_tensor_dot(
                coef,
                basis_values,
                marginal_sizes=marginal_sizes,
                indexed=indexed,
            )

        if include_main_effects:
            nmarginals = len(marginals)

            def tensor_dot_with_main_effects(*values, coef):
                marginal_values = values[:nmarginals]
                basis_values = values[nmarginals:]
                interaction = _factorized_tensor_dot(
                    coef,
                    basis_values,
                    marginal_sizes=marginal_sizes,
                    indexed=indexed,
                )
                return sum(marginal_values) + interaction

            calc = lsl.Calc(
                tensor_dot_with_main_effects,
                *marginals,
                *bases,
                coef=self.coef,
                _update_on_init=_update_on_init,
            )
        else:
            calc = lsl.Calc(
                tensor_dot,
                *bases,
                coef=self.coef,
                _update_on_init=_update_on_init,
            )

        super().__init__(calc, name=name)
        if _update_on_init:
            self.coef.update()

    @staticmethod
    def _get_bases(
        marginals: Sequence[StrctTerm | RITerm | MRFTerm | IndexingTerm | LinTerm],
    ) -> list[Basis]:
        return [term.basis for term in marginals]

    @staticmethod
    def _get_penalties(
        marginals: Sequence[StrctTerm | RITerm | MRFTerm | IndexingTerm | LinTerm],
    ) -> list[Array]:
        penalties = []
        for term in marginals:
            if isinstance(term, LinTerm):
                penalties.append(jnp.zeros((term.nbases, term.nbases)))
                continue
            if isinstance(term, IndexingTerm):
                penalty = term._penalty
                if penalty is None:
                    penalty = term.basis.penalty
                if penalty is None:
                    penalties.append(jnp.eye(term.nbases))
                    continue
            else:
                penalty = term.basis.penalty
            if penalty is None:
                raise TypeError(
                    "All marginal terms must have a penalty matrix, "
                    f"got 'None' for {term}."
                )
            penalties.append(jnp.asarray(penalty.value))
        return penalties

    @staticmethod
    def _validate_marginals(marginals: Sequence[StrctTerm | LinTerm]):
        for t in marginals:
            if not isinstance(t, LinTerm) and t.scale is None:
                raise ValueError(f"Invalid scale for {t}: {t.scale}")

    @property
    def input_obs(self) -> dict[str, lsl.Var]:
        """
        A dictionary of strong input variables.

        Examples
        --------
        >>> x = jnp.linspace(0.0, 1.0, 4)
        >>> y = jnp.linspace(1.0, 2.0, 4)
        >>> bx = Basis(
        ...     jnp.column_stack([jnp.ones_like(x), x]), xname="x", penalty=jnp.eye(2)
        ... )
        >>> by = Basis(
        ...     jnp.column_stack([jnp.ones_like(y), y]), xname="y", penalty=jnp.eye(2)
        ... )
        >>> term = StrctInteractionTerm(
        ...     StrctTerm.f(bx, scale=1.0),
        ...     StrctTerm.f(by, scale=2.0),
        ... )
        >>> sorted(term.input_obs)
        ['x', 'y']
        """
        return self._input_obs(self.bases)

    @staticmethod
    def _input_obs(bases: Sequence[Basis]) -> dict[str, lsl.Var]:
        # this method includes assumptions about how the individual bases are
        # structured: Basis.x can be a strong observed variable directly, or a
        # calculator variable that depends on strong observed variables.
        # If these assumptions are violated, this method may produce unexpected results.
        # The bases created by BasisBuilder fit theses assumptions.
        _input_x = {}
        for b in bases:
            if isinstance(b.x, lsl.Var):
                if b.x.strong and b.x.observed:
                    # case: ordinary univariate marginal basis, like ps
                    if not b.x.name:
                        raise ValueError(f"{b}.x is unnamed.")
                    _input_x[b.x.name] = b.x
                elif b.x.weak:
                    # currently, I don't expect this case to be present
                    # but it would make sense
                    for xi in b.x.all_input_vars():
                        if xi.observed:
                            if not xi.name:
                                raise ValueError(f"Observed name not found for {b}")
                            _input_x[xi.name] = xi

            else:
                # case: potentially multivariate marginal, possibly thin plate,
                # where basis.x is a calculator that collects the strong inputs.
                for xj in b.x.all_input_nodes():
                    if xj.var is not None and xj.var.observed and not xj.var.name:
                        raise ValueError(f"Observed name not found for {b}")
                    if xj.var is not None and xj.var.observed:
                        _input_x[xj.var.name] = xj.var

        return _input_x

    @classmethod
    def f(
        cls,
        *marginals: StrctTerm | LinTerm,
        common_scale: ScaleIG | lsl.Var | ArrayLike | VarIGPrior | None = None,
        fname: str = "ta",
        inference: InferenceTypes = None,
        include_main_effects: bool = False,
        _update_on_init: bool = True,
    ) -> Self:
        """
        Alternative constructor with more opinionated automatic naming.

        Parameters
        ----------
        *marginals
            Marginal terms. A :class:`LinTerm <liesel_gam.LinTerm>` contributes a zero
            penalty, without
            modifying its basis or coefficient prior.
        common_scale
            A single, common scale to cover both marginal dimensions, resulting in an
            isotropic tensor product.
        fname
            Function-name prefix used when constructing the term name.
        inference
            Inference specification for the coefficient variable.
        include_main_effects
            If ``True``, the marginal terms will be added to this term's value.
        _update_on_init
            Whether to update the term upon initialization.

        Examples
        --------
        >>> x = jnp.linspace(0.0, 1.0, 4)
        >>> y = jnp.linspace(1.0, 2.0, 4)
        >>> bx = Basis(
        ...     jnp.column_stack([jnp.ones_like(x), x]), xname="x", penalty=jnp.eye(2)
        ... )
        >>> by = Basis(
        ...     jnp.column_stack([jnp.ones_like(y), y]), xname="y", penalty=jnp.eye(2)
        ... )
        >>> term = StrctInteractionTerm.f(
        ...     StrctTerm.f(bx, scale=1.0),
        ...     StrctTerm.f(by, scale=2.0),
        ... )
        >>> term.name, term.coef.value.shape
        ('ta(x,y)', (4,))
        """
        xnames = list(cls._input_obs(cls._get_bases(marginals)))
        name = fname + "(" + ",".join(xnames) + ")"

        coef_name = "$\\beta_{" + name + "}$"

        term = cls(
            *marginals,
            common_scale=common_scale,
            inference=inference,
            coef_name=coef_name,
            name=name,
            include_main_effects=include_main_effects,
            _update_on_init=_update_on_init,
        )

        return term


class StrctTensorProdTerm(UserVar):
    r"""
    Anisotropic structured additive tensor product term.

    Parameters
    ----------
    *marginals
        Marginal terms. A :class:`LinTerm <liesel_gam.LinTerm>` contributes a zero
        penalty, without
        modifying its basis or coefficient prior.
    common_scale
        A single, common scale to cover all marginal dimensions, resulting in an
        isotropic tensor product. This means setting
        :math:`\tau^2_1 = \dots = \tau^2_M = \tau^2` for all marginal smooths
        in the notation used below.
    order
        Sequence of integers identifying the orders of interactions to be included
        in this term. For example, if you want to include only the bi- and
        trivariate interactions when supplying three marginals, pass
        ``order=(2,3)``. The default ``order=None`` means that *all* orders will be
        included; also the main effects.
    names_prefix
        Prefix to be added to the names of all variables created by this term.
        The names of the main effects (marginals) will not be changed.
    tx_name
        Function component for the names of the interaction terms internally created by
        this term. The naming pattern is ``"{tx_name}(x1, x2, ...)"``.
    tf_name
        Function component for this term's name.
        The naming pattern is ``"{tf_name}(x1, x2, ...)"``.
    coef_name
        Symbol component of the coefficient names created by this term.
        The naming pattern is ``"${coef_name}_{term_name}$"``, where ``term_name`` is
        the name of a lower-order interaction in this term.
        Does not affect the names of the marginal terms' coefficients.
    inference
        Inference specification for the interaction coefficient variables.
    group_terms_by_order
        If ``True``, an intermediate variable object will be created for each order
        of interactions in this term. This can help to better organize the
        plotted graph of a term, but otherwise has no effect except using slightly
        more memory.
    _update_on_init
        Whether to update the term upon initialization.

    See Also
    --------
    liesel_gam.StrctTerm : Basic (isotropic) structured additive term.
    liesel_gam.StrctTensorProdTerm : Full anisotropic tensor product term.
    liesel_gam.TermBuilder : Initializes structured additive terms.
    liesel_gam.BasisBuilder : Initializes structured additive term basis matrices.
    liesel_gam.Basis : Basis matrix object.
    liesel_gam.StrctTerm.f : Alternative, more convenient constructor.

    Notes
    -----

    .. note::
        The classes :class:`StrctInteractionTerm <liesel_gam.StrctInteractionTerm>` and
        :class:`StrctTensorProdTerm <liesel_gam.StrctTensorProdTerm>`
        are closely related. The former loosely corresponds to ``mgcv::ti``, and the
        latter loosely corresponds to ``mgcv::te``, meaning that, when you supply
        centered marginals, :class:`StrctInteractionTerm
        <liesel_gam.StrctInteractionTerm>` will *only* include the
        highest-order interaction of the supplied marginals, while
        :class:`StrctTensorProdTerm <liesel_gam.StrctTensorProdTerm>` will include the
        highest-order interaction *and*
        all lower-order interactions, including the main effects.

    Assumes that the term is a tensor product of :math:`M` marginal bases that can be
    written as

    .. math::

        s(\mathbf{x}_i) = \sum_{j=1}^J B_j(\mathbf{x}_i)\beta_j =
        \mathbf{b}^\top \boldsymbol{\beta},

    where

    - :math:`i=1, \dots, N` is the observation index,
    - :math:`\mathbf{x}_i^\top = [x_{i,1}, \dots, x_{i,M}]` are covariate
      observations, where :math:`M` denotes the number of covariates included in this
      term,
    - :math:`\mathbf{b}(\mathbf{x}_i)^\top = [B_1(\mathbf{x}_i),
      \dots, B_J(\mathbf{x}_i)]`
      are a set of basis function evaluations, and
    - :math:`\boldsymbol{\beta}^\top = [\beta_1, \dots, \beta_J]`
      are the corresponding coefficients.

    The vector of basis function evaluations is the Kronecker product of the marginal
    bases:

    .. math::

        \mathbf{b}(\mathbf{x}_i)^\top = \mathbf{b}_1(x_{i,1})^\top
        \otimes \mathbf{b}_2(x_{i,2})^\top
        \otimes \cdots \otimes
        \mathbf{b}_M(x_{i,M})^\top,

    In this notation, we assume that the marginal bases are functions of just
    one covariate each, which is the common case.
    The individual terms have (potentially different) basis dimensions
    :math:`J_1, \dots, J_M`, such that the tensor product basis dimension is
    :math:`J = \prod_{m=1}^M J_m`.

    Each higher-order interaction is evaluated directly from its marginal bases, so no
    full tensor-product basis is stored on the interaction term.

    The coefficient vector is equipped with a potentially rank-deficient multivariate
    Gaussian prior, which, in the notation of Bach & Klein (2025), can be written as

    .. math::

        p(\boldsymbol{\beta} | \boldsymbol{\tau}^2)
        \propto
        \operatorname{Det}(\mathbf{K}(\boldsymbol{\tau}^2))^{1/2}
        \exp \left(
        - \frac{1}{2}
        \boldsymbol{\beta}^\top
        \mathbf{K}(\boldsymbol{\tau}^2)
        \boldsymbol{\beta}
        \right),

    with the precision matrix constructed from marginal penalties
    :math:`\tilde{\mathbf{K}}_1, \dots, \tilde{\mathbf{K}}_M`
    and variance parameters :math:`\tau^2_1,\dots, \tau^2_M` as

    .. math::

        \mathbf{K}(\boldsymbol{\tau}^2)
        = \frac{\mathbf{K}_1}{\tau^2_1}
        +
        \cdots
        +
        \frac{\mathbf{K}_M}{\tau^2_M},

    where

    .. math::

        \mathbf{K}_m = \mathbf{I}_{J_1}
        \otimes \cdots \otimes
        \mathbf{I}_{J_{m-1}}
        \otimes
          \tilde{\mathbf{K}}_m
        \otimes
        \mathbf{I}_{J_{m+1}}
        \otimes
        \cdots
        \mathbf{I}_{J_{M}},

    and :math:`\mathbf{I}_{J_m}` denotes the identity matrix of dimension
    :math:`J_m \times J_m`.

    Since :math:`\mathbf{K}(\boldsymbol{\tau}^2)` may be rank-deficient,
    :math:`\operatorname{Det}(\mathbf{K}(\boldsymbol{\tau}^2))` is the
    pseudo-determinant, or generalized determinant.

    This term exploits the clearly defined structure of the precision matrix
    to obtain a computationally and memory-efficient evaluation of the prior,
    implemented in the :class:`MultivariateNormalStructured
    <liesel_gam.MultivariateNormalStructured>` distribution class.
    We also implement the results obtained by Bach & Klein (2025) for efficiently
    computing the pseudo-determinant; a key prerequisite for making higher-dimensional
    tensor products feasible.


    References
    ----------
    - Kneib, T., Klein, N., Lang, S., & Umlauf, N. (2019). Modular regression—A Lego
      system for building structured additive distributional regression models with
      tensor product interactions. TEST, 28(1), 1–39.
      https://doi.org/10.1007/s11749-019-00631-z
    - Bach, P., & Klein, N. (2025). Anisotropic multidimensional smoothing using
      Bayesian tensor product P-splines. Statistics and Computing, 35(2), 43.
      https://doi.org/10.1007/s11222-025-10569-y

    Examples
    --------
    >>> x = jnp.linspace(0.0, 1.0, 4)
    >>> y = jnp.linspace(1.0, 2.0, 4)
    >>> bx = Basis(
    ...     jnp.column_stack([jnp.ones_like(x), x]), xname="x", penalty=jnp.eye(2)
    ... )
    >>> by = Basis(
    ...     jnp.column_stack([jnp.ones_like(y), y]), xname="y", penalty=jnp.eye(2)
    ... )
    >>> sx = StrctTerm.f(bx, scale=1.0)
    >>> sy = StrctTerm.f(by, scale=2.0)
    >>> term = StrctTensorProdTerm(sx, sy)
    >>> len(term.terms), term.value.shape
    (3, (4,))
    """

    if TYPE_CHECKING:
        order: Sequence[int]
        """Interaction orders included in the tensor product."""

        terms_by_order: dict[int, list[StrctTerm | StrctInteractionTerm | LinTerm]]
        """Included component terms grouped by interaction order."""

        marginals: Sequence[StrctTerm | LinTerm]
        """Marginal terms defining the tensor product."""

        bases: Sequence[Basis]
        """Basis variables of the marginal terms."""

        penalties: Sequence[Array]
        """Penalty matrices of the marginal terms."""

        xnames: str
        """Comma-separated names of the observed inputs."""

        term_groups: dict[int, lsl.Var]
        """Optional sum variables grouped by interaction order."""

    def __init__(
        self,
        *marginals: StrctTerm | IndexingTerm | RITerm | MRFTerm | LinTerm,
        common_scale: ScaleIG | lsl.Var | ArrayLike | VarIGPrior | None = None,
        order: Sequence[int] | None = None,
        inference: InferenceTypes = None,
        names_prefix: str = "",
        tx_name: str = "tx",
        tf_name: str = "tf",
        coef_name: str = r"\beta",
        group_terms_by_order: bool = False,
        _update_on_init: bool = True,
    ):
        for term__ in marginals:
            if not isinstance(term__, LinTerm) and term__.scale is None:
                raise ValueError(
                    f"Scale of {term__} is None, which is not allowed "
                    f"in {type(self).__name__}."
                )
        nmargins = len(marginals)
        terms_combinations = []
        for i in range(2, (nmargins + 1)):
            terms_combinations += list(combinations(marginals, i))

        self.order = order if order is not None else tuple(range(1, len(marginals) + 1))

        self.terms_by_order: dict[
            int, list[StrctTerm | StrctInteractionTerm | LinTerm]
        ] = {}

        if 1 in self.order:
            self.terms_by_order[1] = list(marginals)

        scale_ = _init_scale_ig(common_scale) if common_scale is not None else None

        interactions = []
        for term_marginals in terms_combinations:
            order_term = len(term_marginals)
            if order_term not in self.order:
                continue

            term = StrctInteractionTerm(
                *term_marginals,
                common_scale=scale_,
                inference=inference,
                _update_on_init=_update_on_init,
                include_main_effects=False,
            )

            term.name = names_prefix + f"{tx_name}({term.xnames})"
            term.coef.name = names_prefix + "$" + coef_name + r"_{" + term.name + r"}$"

            interactions.append(term)

            if not self.terms_by_order.get(order_term, None):
                self.terms_by_order[order_term] = [term]
            else:
                self.terms_by_order[order_term].append(term)

        for o in self.order:
            if o not in self.terms_by_order:
                raise ValueError(
                    f"Order {order} was supplied, but no interactions "
                    f"of order {o} found."
                )

        if common_scale is not None:
            assert scale_ is not None
            for term_ in marginals:
                if not isinstance(term_, LinTerm):
                    term_.replace_scale(scale_)

        self.marginals = marginals
        self._terms_list = list(marginals) + interactions
        self.bases = StrctInteractionTerm._get_bases(marginals)
        self.penalties = StrctInteractionTerm._get_penalties(marginals)

        self.xnames = ",".join(list(self.input_obs))

        if group_terms_by_order:
            self.term_groups = {}
            for o, o_terms in self.terms_by_order.items():
                self.term_groups[o] = lsl.Var.new_calc(
                    lambda *args: sum(args),
                    *o_terms,
                    _update_on_init=_update_on_init,
                    name=names_prefix + f"${tf_name}^{{({o})}}({self.xnames})$",
                )

            calc = lsl.Calc(
                lambda *args: sum(args),
                *list(self.term_groups.values()),
                _update_on_init=_update_on_init,
            )
        else:
            calc = lsl.Calc(
                lambda *args: sum(args),
                *self._terms_list,
                _update_on_init=_update_on_init,
            )

        super().__init__(calc, name=names_prefix + f"{tf_name}({self.xnames})")

    @property
    def terms(
        self,
    ) -> dict[
        str,
        StrctTerm | StrctInteractionTerm | IndexingTerm | RITerm | MRFTerm | LinTerm,
    ]:
        """
        Dictionary of terms contained in this tensor product.

        Examples
        --------
        >>> x = jnp.linspace(0.0, 1.0, 4)
        >>> y = jnp.linspace(1.0, 2.0, 4)
        >>> bx = Basis(
        ...     jnp.column_stack([jnp.ones_like(x), x]), xname="x", penalty=jnp.eye(2)
        ... )
        >>> by = Basis(
        ...     jnp.column_stack([jnp.ones_like(y), y]), xname="y", penalty=jnp.eye(2)
        ... )
        >>> term = StrctTensorProdTerm(
        ...     StrctTerm.f(bx, scale=1.0),
        ...     StrctTerm.f(by, scale=2.0),
        ... )
        >>> sorted(term.terms)
        ['f(x)', 'f(y)', 'tx(x,y)']
        """
        return {term.name: term for term in self._terms_list}

    @property
    def scales(self) -> list[lsl.Var | lsl.Node]:
        """
        Unique scale variables used by the marginal and interaction terms.

        Examples
        --------
        >>> x = jnp.linspace(0.0, 1.0, 4)
        >>> y = jnp.linspace(1.0, 2.0, 4)
        >>> bx = Basis(
        ...     jnp.column_stack([jnp.ones_like(x), x]), xname="x", penalty=jnp.eye(2)
        ... )
        >>> by = Basis(
        ...     jnp.column_stack([jnp.ones_like(y), y]), xname="y", penalty=jnp.eye(2)
        ... )
        >>> term = StrctTensorProdTerm(
        ...     StrctTerm.f(bx, scale=1.0),
        ...     StrctTerm.f(by, scale=2.0),
        ... )
        >>> [float(scale.value) for scale in term.scales]
        [1.0, 2.0]
        """
        scales = []
        for i in self.order:
            if i == 1:
                for term in self.terms_by_order[i]:
                    if isinstance(term, LinTerm):
                        continue
                    if term.scale not in scales and term.scale is not None:
                        scales.append(term.scale)
            else:
                for term in self.terms_by_order[i]:
                    assert isinstance(term, StrctInteractionTerm)
                    for scale in term.scales:
                        if scale not in scales:
                            scales.append(scale)
        return scales

    @property
    def input_obs(self) -> dict[str, lsl.Var]:
        """
        A dictionary of strong input variables.

        Examples
        --------
        >>> x = jnp.linspace(0.0, 1.0, 4)
        >>> y = jnp.linspace(1.0, 2.0, 4)
        >>> bx = Basis(
        ...     jnp.column_stack([jnp.ones_like(x), x]), xname="x", penalty=jnp.eye(2)
        ... )
        >>> by = Basis(
        ...     jnp.column_stack([jnp.ones_like(y), y]), xname="y", penalty=jnp.eye(2)
        ... )
        >>> term = StrctTensorProdTerm(
        ...     StrctTerm.f(bx, scale=1.0),
        ...     StrctTerm.f(by, scale=2.0),
        ... )
        >>> sorted(term.input_obs)
        ['x', 'y']
        """
        return StrctInteractionTerm._input_obs(self.bases)


class MultivariateStrctTerm(UserVar):
    """A structured term with shared cross-dimensional smoothing.

    This class wraps one ordinary marginal term. Use
    :class:`MultivariateStrctInteractionTerm
    <liesel_gam.MultivariateStrctInteractionTerm>` for two or more marginals.

    Parameters
    ----------
    *marginals
        Exactly one ordinary structured marginal term.
    dimension_penalties
        Cross-dimensional penalty matrices.
    dimension_scales
        Scalar scales corresponding to ``dimension_penalties``.
    dimension_reparam
        Optional matrix mapping latent cross-dimensional coordinates to output
        dimensions. The identity matrix is used by default.
    name
        Term variable name.
    inference
        Inference specification for the coefficient variable.
    coef_name
        Coefficient variable name. By default it is derived from ``name``.
    basis_name
        Name for the variable exposing the ordinary marginal basis.
    _update_on_init
        Whether to evaluate the term during initialization.
    _factorized
        Internal flag used by :class:`MultivariateStrctInteractionTerm
        <liesel_gam.MultivariateStrctInteractionTerm>`.

    Examples
    --------
    >>> basis = Basis(
    ...     jnp.column_stack((jnp.ones(4), jnp.arange(4.0))),
    ...     xname="x",
    ...     penalty=jnp.eye(2),
    ... )
    >>> marginal = StrctTerm.f(basis, scale=1.0)
    >>> term = MultivariateStrctTerm(
    ...     marginal,
    ...     dimension_penalties=[jnp.eye(2)],
    ...     dimension_scales=[1.0],
    ... )
    >>> term.value.shape
    (4, 2)
    """

    if TYPE_CHECKING:
        xnames: str
        """Comma-separated names of the observed inputs."""

        marginal_terms: Sequence[StrctTerm]
        """Marginal terms defining the covariate contribution."""

        marginal_bases: Sequence[Basis]
        """Marginal basis variables, without materializing a tensor-product matrix."""

        marginal_sizes: tuple[int, ...]
        """Number of coefficients for each covariate margin."""

        marginal_penalties: Sequence[Array]
        """Covariate-side penalty matrices."""

        dimension_penalties: Sequence[ArrayLike | lsl.Value]
        """Cross-dimensional penalty matrices."""

        dimension_penalty_values: list[lsl.Value]
        """Cross-dimensional penalties stored as value nodes."""

        dimension_penalty: lsl.Value | None
        """Single cross-dimensional penalty node, or ``None`` for multiple penalties."""

        marginal_scales: Sequence[lsl.Var | lsl.Node]
        """Covariate-side scale variables."""

        dimension_scales: Sequence[lsl.Var]
        """Scale variables for the cross-dimensional penalties."""

        dimension_scale: lsl.Var | None
        """Single cross-dimensional scale variable, or ``None`` for multiple scales."""

        scale: lsl.Var | lsl.Node
        """Scale variable or node used by the coefficient prior."""

        nbases: int
        """Number of basis coefficients."""

        latent_ndim: int
        """Number of latent cross-dimensional coordinates."""

        ndim: int
        """Number of reconstructed output dimensions."""

        dimension_reparam: lsl.Value
        """Matrix node mapping latent coordinates to output dimensions."""

        coef: lsl.Var
        """Coefficient variable for this term."""

        latent: lsl.Var
        """Contribution in latent cross-dimensional coordinates."""

        basis: Basis | lsl.Var
        """Basis variable used to evaluate the term."""

    def __init__(
        self,
        *marginals: StrctTerm | IndexingTerm | RITerm | MRFTerm,
        dimension_penalties: Sequence[Array | lsl.Value],
        dimension_scales: Sequence[ScaleIG | lsl.Var | ArrayLike | VarIGPrior],
        dimension_reparam: ArrayLike | lsl.Value | None = None,
        name: str = "",
        inference: InferenceTypes = None,
        coef_name: str | None = None,
        basis_name: str | None = None,
        _update_on_init: bool = True,
        _factorized: bool = False,
    ) -> None:
        if not marginals:
            raise ValueError("At least one marginal term is required.")
        if _factorized and len(marginals) < 2:
            raise ValueError(
                "A multivariate interaction requires at least two marginals."
            )
        if not _factorized and len(marginals) != 1:
            raise ValueError(
                "MultivariateStrctTerm wraps exactly one marginal; use "
                "MultivariateStrctInteractionTerm for tensor interactions."
            )
        StrctInteractionTerm._validate_marginals(marginals)

        if not dimension_penalties:
            raise ValueError("dimension_penalties must contain at least one matrix.")

        dimension_penalty_values = [
            as_penalty_value(penalty) for penalty in dimension_penalties
        ]
        dimension_penalty_arrays = [
            jnp.asarray(penalty.value) for penalty in dimension_penalty_values
        ]

        dimension_scale_vars: list[lsl.Var] = []
        for s in dimension_scales:
            if s is None:
                raise TypeError("No entries of dimension_scales may be None.")
            scale_var = _init_scale_ig(s, validate_scalar=True)
            assert scale_var is not None
            dimension_scale_vars.append(scale_var)

        if not len(dimension_penalty_arrays) == len(dimension_scale_vars):
            raise ValueError(
                "dimension_penalties and dimension_scales must have the same length."
            )

        coef_name = _append_name(name, "_coef") if coef_name is None else coef_name
        bases_marginals = StrctInteractionTerm._get_bases(marginals)

        penalties_marginals = StrctInteractionTerm._get_penalties(marginals)

        scales_marginals = [t.scale for t in marginals]
        marginal_sizes = tuple(int(term.nbases) for term in marginals)
        indexed = tuple(isinstance(term, IndexingTerm) for term in marginals)

        self.xnames = ",".join(list(StrctInteractionTerm._input_obs(bases_marginals)))
        nbases = prod(marginal_sizes)

        indexed_marginal = not _factorized and indexed[0]
        basis: Basis | lsl.Var
        if indexed_marginal:
            basis = bases_marginals[0]
        elif not _factorized:
            if basis_name is None:
                basis_name = "B(" + self.xnames + ")"
            basis = lsl.Var.new_calc(
                lambda basis_value: basis_value,
                bases_marginals[0],
                name=basis_name,
            )

        latent_ndim = prod([p.shape[-1] for p in dimension_penalty_arrays])
        dimension_reparam_value = as_reparam_value(
            dimension_reparam,
            latent_ndim=latent_ndim,
            name=_append_name(name, "_dimension_reparam"),
        )

        penalties = list(penalties_marginals) + dimension_penalty_arrays
        scales = list(scales_marginals) + list(dimension_scale_vars)

        mvnds = MultivariateNormalStructured.get_locscale_constructor(
            penalties=penalties
        )

        scales_var = lsl.Calc(lambda *x: jnp.stack(x, axis=-1), *scales)

        prior = lsl.Dist(
            distribution=mvnds,
            loc=jnp.zeros(nbases * latent_ndim),
            scales=scales_var,
        )

        coef = lsl.Var.new_param(
            jnp.zeros(nbases * latent_ndim),
            distribution=prior,
            inference=inference,
            name=coef_name,
        )

        if not _factorized:
            self.basis = basis

        self.marginal_terms = marginals
        self.marginal_bases = bases_marginals
        self.marginal_sizes = marginal_sizes

        self.marginal_penalties = penalties_marginals
        self.dimension_penalties = dimension_penalty_arrays
        self.dimension_penalty_values = dimension_penalty_values
        self.dimension_penalty = (
            dimension_penalty_values[0] if len(dimension_penalty_values) == 1 else None
        )

        self.marginal_scales = scales_marginals
        self.dimension_scales = dimension_scale_vars
        self.dimension_scale = (
            dimension_scale_vars[0] if len(dimension_scale_vars) == 1 else None
        )

        self.scale = scales_var

        self.nbases = nbases
        self.latent_ndim = latent_ndim
        self.ndim = int(dimension_reparam_value.value.shape[0])
        self.dimension_reparam = dimension_reparam_value

        self.coef = coef

        if _factorized or indexed_marginal:

            def tensor_dot(*basis_values, coef):
                return _factorized_tensor_dot(
                    coef,
                    basis_values,
                    marginal_sizes=marginal_sizes,
                    indexed=indexed,
                    trailing_shape=(latent_ndim,),
                )

            latent = lsl.Var.new_calc(
                tensor_dot,
                *bases_marginals,
                coef=self.coef,
                name=_append_name(name, "_latent"),
                _update_on_init=_update_on_init,
            )
        else:
            latent = lsl.Var.new_calc(
                lambda basis, coef: jnp.dot(
                    basis, jnp.reshape(coef, (nbases, latent_ndim))
                ),
                basis=basis,
                coef=self.coef,
                name=_append_name(name, "_latent"),
                _update_on_init=_update_on_init,
            )
        self.latent = latent

        calc = lsl.Calc(
            reconstruct_dimension,
            latent=latent,
            reparam=dimension_reparam_value,
            _update_on_init=_update_on_init,
        )

        super().__init__(calc, name=name)
        if _update_on_init:
            self.coef.update()

    @property
    def input_obs(self) -> dict[str, lsl.Var]:
        """Strong observed variables used by the marginal bases.

        Examples
        --------
        >>> x = lsl.Var.new_obs(jnp.arange(4.0), name="x")
        >>> basis = Basis(
        ...     x,
        ...     basis_fn=lambda value: jnp.column_stack((jnp.ones(4), value)),
        ...     penalty=jnp.eye(2),
        ...     use_callback=False,
        ... )
        >>> marginal = StrctTerm.f(basis, scale=1.0)
        >>> term = MultivariateStrctTerm(
        ...     marginal,
        ...     dimension_penalties=[jnp.eye(2)],
        ...     dimension_scales=[1.0],
        ... )
        >>> list(term.input_obs)
        ['x']
        """
        return StrctInteractionTerm._input_obs(self.marginal_bases)

    @classmethod
    def f(
        cls,
        *marginals: StrctTerm | IndexingTerm | RITerm | MRFTerm,
        dimension_penalties: Sequence[Array | lsl.Value],
        dimension_scales: Sequence[ScaleIG | lsl.Var | ArrayLike | VarIGPrior],
        dimension_reparam: ArrayLike | lsl.Value | None = None,
        fname: str = "F",
        inference: InferenceTypes = None,
        basis_name: str | None = None,
        _update_on_init: bool = True,
    ) -> Self:
        """Construct a multivariate structured term with automatic names.

        Parameters
        ----------
        *marginals
            Ordinary structured marginal terms.
        dimension_penalties
            Cross-dimensional penalty matrices.
        dimension_scales
            Scalar scales corresponding to ``dimension_penalties``.
        dimension_reparam
            Optional mapping from latent coordinates to output dimensions.
        fname
            Function-name component used in the term name.
        inference
            Inference specification for the coefficient variable.
        basis_name
            Optional name for the variable exposing a single marginal basis.
        _update_on_init
            Whether to evaluate the term during initialization.

        Examples
        --------
        >>> basis = Basis(
        ...     jnp.column_stack((jnp.ones(4), jnp.arange(4.0))),
        ...     xname="x",
        ...     penalty=jnp.eye(2),
        ... )
        >>> marginal = StrctTerm.f(basis, scale=1.0)
        >>> term = MultivariateStrctTerm.f(
        ...     marginal,
        ...     dimension_penalties=[jnp.eye(2)],
        ...     dimension_scales=[1.0],
        ... )
        >>> term.name, term.value.shape
        ('F(x)', (4, 2))
        """
        xnames = list(
            StrctInteractionTerm._input_obs(StrctInteractionTerm._get_bases(marginals))
        )
        name = fname + "(" + ",".join(xnames) + ")"

        coef_name = "$\\gamma_{" + name + "}$"

        basis_kwargs: dict[str, Any] = (
            {} if basis_name is None else {"basis_name": basis_name}
        )
        term = cls(
            *marginals,
            dimension_penalties=dimension_penalties,
            dimension_scales=dimension_scales,
            dimension_reparam=dimension_reparam,
            inference=inference,
            coef_name=coef_name,
            name=name,
            _update_on_init=_update_on_init,
            **basis_kwargs,
        )

        return term


class MultivariateStrctInteractionTerm(MultivariateStrctTerm):
    """Multivariate tensor interaction evaluated from its marginal bases.

    The coefficient vector is reshaped to a tensor with one axis per marginal and a
    trailing latent-dimension axis. Factorized contractions evaluate the effect without
    constructing an observation-by-product-dimension basis matrix. The term exposes
    :attr:`marginal_bases <liesel_gam.MultivariateStrctTerm.marginal_bases>`, but
    intentionally has no ``basis`` attribute.

    Parameters
    ----------
    *marginals
        Two or more ordinary structured marginal terms.
    dimension_penalties
        Cross-dimensional penalty matrices.
    dimension_scales
        Scalar scales corresponding to ``dimension_penalties``.
    dimension_reparam
        Optional matrix mapping latent coordinates to output dimensions.
    name
        Interaction variable name.
    inference
        Inference specification for the coefficient variable.
    coef_name
        Coefficient variable name. By default it is derived from ``name``.
    _update_on_init
        Whether to evaluate the term during initialization.

    Examples
    --------
    >>> x = jnp.linspace(0.0, 1.0, 4)
    >>> first = StrctTerm.f(
    ...     Basis(jnp.column_stack((jnp.ones(4), x)), xname="x", penalty=jnp.eye(2)),
    ...     scale=1.0,
    ... )
    >>> second = StrctTerm.f(
    ...     Basis(jnp.column_stack((jnp.ones(4), x**2)), xname="z", penalty=jnp.eye(2)),
    ...     scale=1.0,
    ... )
    >>> interaction = MultivariateStrctInteractionTerm(
    ...     first,
    ...     second,
    ...     dimension_penalties=[jnp.eye(2)],
    ...     dimension_scales=[1.0],
    ... )
    >>> interaction.value.shape
    (4, 2)
    """

    def __init__(
        self,
        *marginals: StrctTerm | IndexingTerm | RITerm | MRFTerm,
        dimension_penalties: Sequence[Array | lsl.Value],
        dimension_scales: Sequence[ScaleIG | lsl.Var | ArrayLike | VarIGPrior],
        dimension_reparam: ArrayLike | lsl.Value | None = None,
        name: str = "",
        inference: InferenceTypes = None,
        coef_name: str | None = None,
        _update_on_init: bool = True,
    ) -> None:
        super().__init__(
            *marginals,
            dimension_penalties=dimension_penalties,
            dimension_scales=dimension_scales,
            dimension_reparam=dimension_reparam,
            name=name,
            inference=inference,
            coef_name=coef_name,
            _update_on_init=_update_on_init,
            _factorized=True,
        )

    @classmethod
    def f(  # type: ignore[override]  # ty: ignore[incompatible-method-override]
        cls,
        *marginals: StrctTerm | IndexingTerm | RITerm | MRFTerm,
        dimension_penalties: Sequence[Array | lsl.Value],
        dimension_scales: Sequence[ScaleIG | lsl.Var | ArrayLike | VarIGPrior],
        dimension_reparam: ArrayLike | lsl.Value | None = None,
        fname: str = "F",
        inference: InferenceTypes = None,
        _update_on_init: bool = True,
    ) -> Self:
        """Construct a multivariate interaction with automatic names.

        Unlike :meth:`MultivariateStrctTerm.f <liesel_gam.MultivariateStrctTerm.f>`,
        this factory intentionally has no
        ``basis_name`` argument because an interaction retains only its marginal
        bases and never materializes a tensor-product basis.

        Parameters
        ----------
        *marginals
            Two or more ordinary structured marginal terms.
        dimension_penalties
            Cross-dimensional penalty matrices.
        dimension_scales
            Scalar scales corresponding to ``dimension_penalties``.
        dimension_reparam
            Optional mapping from latent coordinates to output dimensions.
        fname
            Function-name component used in the interaction name.
        inference
            Inference specification for the coefficient variable.
        _update_on_init
            Whether to evaluate the interaction during initialization.

        Examples
        --------
        >>> x = jnp.linspace(0.0, 1.0, 4)
        >>> first = StrctTerm.f(
        ...     Basis(
        ...         jnp.column_stack((jnp.ones(4), x)), xname="x", penalty=jnp.eye(2)
        ...     ),
        ...     scale=1.0,
        ... )
        >>> second = StrctTerm.f(
        ...     Basis(
        ...         jnp.column_stack((jnp.ones(4), x**2)), xname="z", penalty=jnp.eye(2)
        ...     ),
        ...     scale=1.0,
        ... )
        >>> interaction = MultivariateStrctInteractionTerm.f(
        ...     first,
        ...     second,
        ...     dimension_penalties=[jnp.eye(2)],
        ...     dimension_scales=[1.0],
        ... )
        >>> interaction.name, interaction.value.shape, hasattr(interaction, "basis")
        ('F(x,z)', (4, 2), False)
        """
        xnames = list(
            StrctInteractionTerm._input_obs(StrctInteractionTerm._get_bases(marginals))
        )
        name = fname + "(" + ",".join(xnames) + ")"
        coef_name = "$\\gamma_{" + name + "}$"

        return cls(
            *marginals,
            dimension_penalties=dimension_penalties,
            dimension_scales=dimension_scales,
            dimension_reparam=dimension_reparam,
            inference=inference,
            coef_name=coef_name,
            name=name,
            _update_on_init=_update_on_init,
        )


class MultivariateStrctLinTerm(MultivariateStrctTerm, LinMixin):
    """Multivariate structured linear term retaining formula metadata.

    It is normally created by :meth:`MVTermBuilder.lin <liesel_gam.MVTermBuilder.lin>`
    or
    :meth:`MVTermBuilder.slin <liesel_gam.MVTermBuilder.slin>`.

    Parameters
    ----------
    *marginals
        Exactly one ordinary structured linear marginal term.
    dimension_penalties
        Cross-dimensional penalty matrices.
    dimension_scales
        Scalar scales corresponding to ``dimension_penalties``.
    dimension_reparam
        Optional matrix mapping latent cross-dimensional coordinates to output
        dimensions. The identity matrix is used by default.
    name
        Term variable name.
    inference
        Inference specification for the coefficient variable.
    coef_name
        Coefficient variable name. By default it is derived from ``name``.
    basis_name
        Name for the variable exposing the ordinary marginal basis.
    _update_on_init
        Whether to evaluate the term during initialization.
    _factorized
        Internal flag inherited from :class:`MultivariateStrctTerm
        <liesel_gam.MultivariateStrctTerm>`.

    Examples
    --------
    >>> import liesel_gam as gam
    >>> builder = gam.MVTermBuilder.from_dict({"x": [0.0, 1.0, 2.0]}, jnp.eye(2))
    >>> linear = builder.lin("x", dimension_scale=1.0)
    >>> linear.column_names
    ['x']
    """

    pass


class MultivariateTPTerm(UserVar):
    """A full multivariate tensor product containing selected interaction orders.

    Higher-order interactions are evaluated from their marginal bases without
    materializing tensor-product design matrices.

    Parameters
    ----------
    *marginals
        Ordinary structured marginal terms.
    common_scale
        Optional shared covariate-side scale for all marginals.
    dimension_penalties
        Cross-dimensional penalty matrices.
    dimension_scales
        Scalar scales corresponding to ``dimension_penalties``.
    dimension_reparam
        Optional matrix mapping latent coordinates to output dimensions.
    order
        Interaction orders to include. By default all orders are included.
    inference
        Inference specification for coefficient variables.
    names_prefix
        Prefix applied to names created inside the tensor product.
    tx_name
        Function-name component for interaction terms.
    tf_name
        Function-name component for the full tensor-product term.
    coef_name
        Symbol component for coefficient names.
    group_terms_by_order
        Whether to expose an intermediate sum for each interaction order.
    _update_on_init
        Whether to evaluate terms during initialization.

    Examples
    --------
    >>> x = jnp.linspace(0.0, 1.0, 4)
    >>> first = StrctTerm.f(
    ...     Basis(jnp.column_stack((jnp.ones(4), x)), xname="x", penalty=jnp.eye(2)),
    ...     scale=1.0,
    ... )
    >>> second = StrctTerm.f(
    ...     Basis(jnp.column_stack((jnp.ones(4), x**2)), xname="z", penalty=jnp.eye(2)),
    ...     scale=1.0,
    ... )
    >>> tensor = MultivariateTPTerm(
    ...     first,
    ...     second,
    ...     dimension_penalties=[jnp.eye(2)],
    ...     dimension_scales=[1.0],
    ... )
    >>> tensor.value.shape
    (4, 2)
    """

    if TYPE_CHECKING:
        order: Sequence[int]
        """Interaction orders included in the tensor product."""

        terms_by_order: dict[int, list[MultivariateStrctTerm]]
        """Included component terms grouped by interaction order."""

        marginals: Sequence[StrctTerm]
        """Marginal terms defining the tensor product."""

        marginal_terms: Sequence[StrctTerm]
        """Marginal terms defining the covariate contribution."""

        marginal_bases: Sequence[Basis]
        """Marginal basis variables, without materializing a tensor-product matrix."""

        marginal_penalties: Sequence[Array]
        """Covariate-side penalty matrices."""

        dimension_penalties: Sequence[ArrayLike | lsl.Value]
        """Cross-dimensional penalty matrices."""

        dimension_scales: Sequence[lsl.Var]
        """Scale variables for the cross-dimensional penalties."""

        dimension_scale: lsl.Var | None
        """Single cross-dimensional scale variable, or ``None`` for multiple scales."""

        dimension_reparam: lsl.Value
        """Matrix node mapping latent coordinates to output dimensions."""

        dimension_penalty: lsl.Value | None
        """Single cross-dimensional penalty node, or ``None`` for multiple penalties."""

        latent_ndim: int
        """Number of latent cross-dimensional coordinates."""

        ndim: int
        """Number of reconstructed output dimensions."""

        xnames: str
        """Comma-separated names of the observed inputs."""

        latent: lsl.Var
        """Contribution in latent cross-dimensional coordinates."""

        term_groups: dict[int, lsl.Var]
        """Optional sum variables grouped by interaction order."""

    def __init__(
        self,
        *marginals: StrctTerm | IndexingTerm | RITerm | MRFTerm,
        common_scale: ScaleIG | lsl.Var | ArrayLike | VarIGPrior | None = None,
        dimension_penalties: Sequence[Array | lsl.Value],
        dimension_scales: Sequence[ScaleIG | lsl.Var | ArrayLike | VarIGPrior],
        dimension_reparam: ArrayLike | lsl.Value | None = None,
        order: Sequence[int] | None = None,
        inference: InferenceTypes = None,
        names_prefix: str = "",
        tx_name: str = "mx",
        tf_name: str = "mf",
        coef_name: str = r"\gamma",
        group_terms_by_order: bool = False,
        _update_on_init: bool = True,
    ) -> None:
        if not marginals:
            raise ValueError("At least one marginal term is required.")
        for term__ in marginals:
            if term__.scale is None:
                raise ValueError(
                    f"Scale of {term__} is None, which is not allowed "
                    f"in {type(self).__name__}."
                )
        nmargins = len(marginals)
        terms_combinations = []
        for i in range(1, (nmargins + 1)):
            terms_combinations += list(combinations(marginals, i))

        self.order = (
            tuple(order) if order is not None else tuple(range(1, len(marginals) + 1))
        )
        if not self.order:
            raise ValueError("order must contain at least one interaction order.")
        if len(set(self.order)) != len(self.order) or any(
            not isinstance(o, int) or not 1 <= o <= nmargins for o in self.order
        ):
            raise ValueError(
                f"order must contain unique integers between 1 and {nmargins}."
            )

        self.terms_by_order: dict[int, list[MultivariateStrctTerm]] = {}

        scale_ = _init_scale_ig(common_scale) if common_scale is not None else None
        if common_scale is not None:
            assert isinstance(scale_, lsl.Var)
            for term_ in marginals:
                term_.replace_scale(scale_)

        dimension_scale_vars: list[lsl.Var] = []
        for scale in dimension_scales:
            if scale is None:
                raise TypeError("No entries of dimension_scales may be None.")
            scale_var = _init_scale_ig(scale, validate_scalar=True)
            assert scale_var is not None
            dimension_scale_vars.append(scale_var)

        if len(dimension_penalties) != len(dimension_scale_vars):
            raise ValueError(
                "dimension_penalties and dimension_scales must have the same length."
            )

        interactions = []
        for term_marginals in terms_combinations:
            order_term = len(term_marginals)
            if order_term not in self.order:
                continue

            term_class = (
                MultivariateStrctTerm
                if order_term == 1
                else MultivariateStrctInteractionTerm
            )
            term = term_class(
                *term_marginals,
                dimension_penalties=dimension_penalties,
                dimension_scales=dimension_scale_vars,
                dimension_reparam=dimension_reparam,
                inference=inference,
                _update_on_init=_update_on_init,
            )

            term.name = names_prefix + f"{tx_name}({term.xnames})"
            term.coef.name = names_prefix + "$" + coef_name + r"_{" + term.name + r"}$"
            if order_term == 1:
                term.basis.name = names_prefix + "B(" + term.xnames + ")"
                term.basis.value_node.name = term.basis.name + "_value_node"
                term.basis.var_value_node.name = term.basis.name + "_var_value_node"
            term.latent.name = _append_name(term.name, "_latent")
            term.latent.value_node.name = term.latent.name + "_value_node"
            term.latent.var_value_node.name = term.latent.name + "_var_value_node"

            interactions.append(term)

            if not self.terms_by_order.get(order_term, None):
                self.terms_by_order[order_term] = [term]
            else:
                self.terms_by_order[order_term].append(term)

        for o in self.order:
            if o not in self.terms_by_order:
                raise ValueError(
                    f"Order {order} was supplied, but no interactions "
                    f"of order {o} found."
                )

        self.marginals = marginals
        self._terms_list = interactions
        self.marginal_terms = marginals
        self.marginal_bases = StrctInteractionTerm._get_bases(marginals)

        self.marginal_penalties = StrctInteractionTerm._get_penalties(marginals)
        self.dimension_penalties = dimension_penalties
        self.dimension_scales = dimension_scale_vars
        self.dimension_scale = (
            dimension_scale_vars[0] if len(dimension_scale_vars) == 1 else None
        )
        self.dimension_reparam = interactions[0].dimension_reparam
        self.dimension_penalty = interactions[0].dimension_penalty
        self.latent_ndim = interactions[0].latent_ndim
        self.ndim = interactions[0].ndim

        self.xnames = ",".join(list(self.input_obs))

        if group_terms_by_order:
            self.term_groups = {}
            for o, o_terms in self.terms_by_order.items():
                self.term_groups[o] = lsl.Var.new_calc(
                    lambda *args: sum(args),
                    *o_terms,
                    _update_on_init=_update_on_init,
                    name=names_prefix + f"${tf_name}^{{({o})}}({self.xnames})$",
                )

        latent = lsl.Var.new_calc(
            lambda *args: sum(args),
            *[term.latent for term in self._terms_list],
            name=names_prefix + f"{tf_name}({self.xnames})_latent",
            _update_on_init=_update_on_init,
        )
        self.latent = latent

        if group_terms_by_order:
            calc = lsl.Calc(
                lambda *args: sum(args),
                *list(self.term_groups.values()),
                _update_on_init=_update_on_init,
            )
        else:
            calc = lsl.Calc(
                reconstruct_dimension,
                latent=latent,
                reparam=self.dimension_reparam,
                _update_on_init=_update_on_init,
            )

        super().__init__(calc, name=names_prefix + f"{tf_name}({self.xnames})")

    @property
    def input_obs(self) -> dict[str, lsl.Var]:
        """Strong observed variables used by the marginal bases.

        Examples
        --------
        >>> x = lsl.Var.new_obs(jnp.arange(4.0), name="x")
        >>> basis = Basis(
        ...     x,
        ...     basis_fn=lambda value: jnp.column_stack((jnp.ones(4), value)),
        ...     penalty=jnp.eye(2),
        ...     use_callback=False,
        ... )
        >>> marginal = StrctTerm.f(basis, scale=1.0)
        >>> tensor = MultivariateTPTerm(
        ...     marginal,
        ...     dimension_penalties=[jnp.eye(2)],
        ...     dimension_scales=[1.0],
        ... )
        >>> list(tensor.input_obs)
        ['x']
        """
        return StrctInteractionTerm._input_obs(self.marginal_bases)
