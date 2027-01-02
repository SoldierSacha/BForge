"""Constrained optimization of an assembly of models."""

from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import dataclass
from typing import Literal

import jax
import jax.numpy as jnp
import numpy as np
from jax import Array
from numpy.typing import ArrayLike, NDArray
from scipy.optimize import NonlinearConstraint, OptimizeResult
from scipy.optimize import minimize as scipy_minimize

from bforge._active_set import (
    ACTIVE_TOLERANCE,
    MESSAGE_INFEASIBLE,
    Refinement,
    ScaledProblem,
    feasible_point,
    refine,
)
from bforge.assembly import Assembly

# The optimizer works on scaled quantities of order one. It stops a run when the
# scaled objective changes by less than this.
_OBJECTIVE_TOLERANCE = 1.0e-12
_DEFAULT_ITERATION_LIMIT = 500
# Up to this many variables the derivatives of the constraints are taken in forward
# mode, one pass for each variable. Beyond it their first derivatives are taken in
# reverse mode, one pass for each constraint, and every second derivative forward over
# reverse.
_FORWARD_VARIABLE_LIMIT = 32
# Beyond that many variables every second derivative is taken this many directions at a
# time: those of the minimized quantity, and those of the constraints one constraint at
# a time.
_DIRECTION_BATCH = 8
# Where the refinement cannot bring its point to the constraints, a feasible point is
# looked for from the start given, from the middle of the limits and from this many
# points of the Halton sequence.
_HALTON_START_COUNT = 8
_MESSAGE_NO_ITERATION = "no iteration was allowed"
_RELATIONS = ("at_least", "at_most", "equal_to")


@dataclass(frozen=True)
class Constraint:
    """A relation that an optimum must satisfy.

    Create one with `at_least`, `at_most` or `equal_to`.

    Attributes
    ----------
    quantity : str
        Name of the constrained quantity.
    relation : {"at_least", "at_most", "equal_to"}
        How the quantity relates to the bound.
    bound : float or str
        The bound: a number in the units of the quantity, or the name of another
        quantity.
    """

    quantity: str
    relation: Literal["at_least", "at_most", "equal_to"]
    bound: float | str


def at_least(quantity: str, bound: float | str) -> Constraint:
    """Require a quantity to be at least a bound.

    Parameters
    ----------
    quantity : str
        Name of the constrained quantity.
    bound : float or str
        The lower bound: a number in the units of the quantity, or the name of another
        quantity.

    Returns
    -------
    Constraint
        The constraint ``quantity >= bound``.
    """
    return Constraint(quantity, "at_least", bound)


def at_most(quantity: str, bound: float | str) -> Constraint:
    """Require a quantity to be at most a bound.

    Parameters
    ----------
    quantity : str
        Name of the constrained quantity.
    bound : float or str
        The upper bound: a number in the units of the quantity, or the name of another
        quantity.

    Returns
    -------
    Constraint
        The constraint ``quantity <= bound``.
    """
    return Constraint(quantity, "at_most", bound)


def equal_to(quantity: str, bound: float | str) -> Constraint:
    """Require a quantity to equal a bound.

    Parameters
    ----------
    quantity : str
        Name of the constrained quantity.
    bound : float or str
        The required value: a number in the units of the quantity, or the name of
        another quantity.

    Returns
    -------
    Constraint
        The constraint ``quantity == bound``.
    """
    return Constraint(quantity, "equal_to", bound)


@dataclass(frozen=True)
class OptimizationResult:
    """The outcome of `optimize`.

    Attributes
    ----------
    values : dict[str, Array]
        Every quantity of the assembly at the final point, by name, each in the units
        of its model.
    converged : bool
        Whether the final point passed the test of `optimize`: every constraint holds
        to within 1e-7 of its scale, and no move is left of those that the test tries.
        The test looks for the first- and second-order conditions of a constrained
        local minimum and cannot prove them: see the notes of `optimize`. It does not
        say how near a lower point can be. If false, ``values`` is the last point
        tried and has not passed the test. `optimize` can be called again from such a
        result, with the values that it has for the variables as the start.
    multipliers : tuple of float
        For each constraint, in the order given, the derivative of the minimized
        quantity at the optimum with respect to that constraint's bound, in the units
        of the minimized quantity per unit of the bound. It is zero for a constraint
        that does not limit the optimum. Where the bound is another quantity, it is
        the derivative with respect to a number added to that quantity. Where the
        limits and constraints that hold with equality at the optimum are not
        independent, as when a constraint coincides with a limit of a variable or
        with another constraint, the derivative differs on the two sides of the bound
        and the value given is from one of the sets of multipliers that balance the
        gradient: it need not be either of the two. Where the gradient of such a
        constraint vanishes at the optimum, as for a constraint that a single point
        satisfies, the derivative does not exist and the value given means nothing.
        ``multiplier_ranges`` tells which of these a constraint is in. All are zero
        unless ``converged`` is true.
    multiplier_ranges : tuple of tuple of float
        For each constraint, in the order given, the smallest and the largest value of
        its multiplier among the sets of multipliers that balance the gradient of the
        minimized quantity at the optimum, in the units of ``multipliers``. A set
        balances it if every limit that holds a variable pulls the right way and no
        inequality has a multiplier of the wrong sign. Where the two ends are the same
        number, the multiplier is the only one and is the derivative that
        ``multipliers`` describes. Where they differ, the value in ``multipliers`` is
        one choice between them, and the multiplier of that constraint cannot be read
        on its own. An end is infinite where nothing bounds the multiplier on that
        side. It is ``nan`` where the search for it does not resolve it: nothing is
        then known of the multiplier on that side. The search takes each effect of the
        constraints and of the limits on the multipliers as known within 64 roundings
        of itself, or of the terms that it is the sum of, and gives an end as a number
        where it finds that what this leaves open is no more than the larger of a part
        in a million of the distance from the multiplier to the end and the tolerance
        within which the multiplier is known. The ends are measured from the multipliers
        that the refinement ended with, and such an end can be off by some parts in a
        million where the units of the variables are more than 1e10 apart. The search
        gives ``nan`` where effects that
        nearly depend on one another, that are too far apart in size, or that are the
        difference of far larger terms leave more than that open, where it cannot
        tell whether anything bounds the multiplier, and where the constraints and the
        limits that hold at the optimum are too many to try in sets (more than 100,000
        sets, or 1,000 ways to solve one of them exactly). Effects that depend on one
        another within those 64 roundings are taken to depend on one another exactly,
        as those of a constraint given twice do. Gradients count as depending on one
        another as the refinement counts them, within its tolerance on a step, unless
        one that it counts so is independent of the others with every variable in its
        own unit, as a gradient is that differs from them only along variables that it
        hardly depends on. The multipliers were then found without that gradient, and
        the search starts from them only if they balance the gradient of the minimized
        quantity to rounding. It does not start from them either where it cannot be
        told whether such a gradient depends on the others, or where the multipliers
        that the refinement ended with leave more of the gradient than a part in a
        million of its terms plus what the tolerance on the optimum allows, as they
        can where the variables are in units very far apart. And it is given up where
        one of the effects that it takes together is not finite in the units in which
        it takes them, as it can be where they are very far apart in size. The ends are
        then found in exact arithmetic, with no search: each is the smallest or the
        largest value of the multiplier among the sets of multipliers of the right
        signs that balance the gradient at some point within 1e-7 of the optimum in
        each variable
        over its range, the gradient there taken to first order from the derivatives
        at the optimum, and each of its components known within 64 roundings of its
        terms. ``multipliers`` are then those of such a set, one for which the largest
        difference from the multipliers that the refinement ended with is least, each
        multiplier taken as the optimizer has it, with the minimized quantity and the
        constraint over their scales. The ends are found so as well where gradients
        that the refinement counts as independent depend on one another to the letter.
        Exact arithmetic is asked only where the constraints that hold at the optimum
        and the variables that are off their limits are no more than 16 together and
        give no more than 64 conditions, and where other multipliers of those
        constraints would give no other curvature along the directions that they leave
        open. Where it is not asked, the ends that it would give are ``nan``, for
        every constraint that holds at the optimum. Gradients that the refinement
        counts as independent are then not asked whether they depend on one another
        to the letter, and each range is the multiplier itself. Where it is asked,
        the ends are still not found from it where a constraint that holds at the
        optimum has a second derivative along a variable that is off its limits: what
        the multipliers leave of the gradient beside the optimum would then depend, to
        first order, on the multipliers that the second derivatives are taken with.
        The ends that it would give are then ``nan`` as well, also for gradients that
        depend on one another to the letter, and so are they where no such set of
        multipliers exists. An optimum of which exact arithmetic is asked
        is asked one thing more: whether such a set
        exists, with the second derivatives of the constraints taken with the
        multipliers that the refinement ended with, if a component of the gradient may
        also be off by what the minimized quantity cannot show, 64 roundings of its
        value and of its terms. Where none does, the move that would balance the
        gradient, if there is one, was tried, after a move in its direction as far as
        the limits of the variables allow, and the minimized quantity was lower along
        neither: the result stays as it is, ``converged`` is true, both ends of every
        constraint that holds at the optimum are ``nan``, and ``multipliers`` are no
        derivatives of the minimum. Section 13.6 of ``docs/validation.md`` has how the
        ranges were tried and what the search does not see, and
        :ref:`the validation record <validation-one-definition-of-balanced>` how the
        ends in exact arithmetic were. Both ends are zero unless ``converged`` is
        true.
    iteration_count : int
        Number of iterations of the optimizer plus the number of steps of the
        refinement that follows it, for the two runs together where a second one was
        made from a feasible point.
    message : str
        Why the optimization stopped. Where ``converged`` is true it says that the
        test of the second-order conditions for a local minimum passed: that is the
        verdict of the test, with the limits of the test. Where it says that the
        constraints cannot all be met near the final point, that is no proof that
        the problem has no feasible point: the searches for one are local. See the
        notes of `optimize`.
    """

    values: dict[str, Array]
    converged: bool
    multipliers: tuple[float, ...]
    multiplier_ranges: tuple[tuple[float, float], ...]
    iteration_count: int
    message: str


@dataclass(frozen=True)
class _Layout:
    """Where the entries of the variables are in the vector that is optimized."""

    shapes: Mapping[str, tuple[int, ...]]
    """The shape of each variable, by its name."""
    held: Mapping[str, NDArray[np.float64]]
    """Every entry of each variable at its lower limit, in the units of the input, flat."""
    varied: Mapping[str, NDArray[np.intp]]
    """The places, in each flat variable, of the entries whose limits differ."""
    lower: NDArray[np.float64]
    """The lower limit of every varied entry, variable after variable."""
    span: NDArray[np.float64]
    """The distance between the limits of every varied entry."""
    start: NDArray[np.float64]
    """Where every varied entry starts, in the units of the input."""


def optimize(
    assembly: Assembly,
    minimize: str,
    variables: Mapping[str, tuple[ArrayLike, ArrayLike]],
    *,
    fixed: Mapping[str, ArrayLike] | None = None,
    constraints: Sequence[Constraint] = (),
    start: Mapping[str, ArrayLike] | None = None,
    iteration_limit: int = _DEFAULT_ITERATION_LIMIT,
) -> OptimizationResult:
    """Minimize one quantity of an assembly, subject to constraints.

    Parameters
    ----------
    assembly : Assembly
        The models to optimize.
    minimize : str
        Name of the quantity to minimize, which must be a scalar. To maximize a
        quantity, add a model that returns its negative and minimize that.
    variables : Mapping[str, tuple[ArrayLike, ArrayLike]]
        The inputs to vary, each with its lower and upper limit in the units of the
        input. A limit is a number or an array, and the variable has the shape to
        which its two limits broadcast. Both limits are required and must be finite:
        they also set the scale of each entry. An entry whose two limits are equal is
        held at that value and is not varied. At least one entry of one variable must
        vary.
    fixed : Mapping[str, ArrayLike], optional
        The value of every other input, in the units of the input.
    constraints : Sequence[Constraint], optional
        Relations the optimum must satisfy, made with `at_least`, `at_most` and
        `equal_to`. The quantities they relate must be scalars.
    start : Mapping[str, ArrayLike], optional
        Where to start each variable, in the units of the input: a number, or an
        array that broadcasts to the shape of the variable. The default is the middle
        of the limits of each entry. The method finds a local optimum, so the start
        matters when there are several.
    iteration_limit : int, optional
        Largest number of iterations of the optimizer and steps of the refinement
        that follows it, together. The optimizer may use half of them, rounded down
        but at least one, and the refinement the rest. A value below 1 returns the
        starting point as not converged. Where a second run is made from a feasible
        point (see the notes), the limit is for the two runs together. Whatever the
        value, the refinement leaves a point that passed its test for a lower one
        beside it 30 times at the most (see the notes): where it would do so once
        more, the result is not converged and says that the iteration limit was
        reached.

    Returns
    -------
    OptimizationResult
        Every quantity at the final point, whether the optimization converged, and the
        sensitivity of the optimum to each constraint.

    Raises
    ------
    ValueError
        If a name is not a quantity of the assembly, the variables and fixed inputs
        are not exactly its inputs, no entry of a variable varies, the limits of a
        variable are not two finite numbers, or arrays of them that broadcast, with
        the lower nowhere above the upper, a start is not finite, does not broadcast
        to the shape of its variable or is not within its limits, a constraint has an
        unknown relation or a bound that is neither a finite number nor a name, or
        the minimized quantity or a constrained one is not a scalar. An optimization
        that fails to converge raises nothing: see ``converged``.

    Notes
    -----
    The entries of the variables whose limits differ are optimized together, as one
    vector, and "a variable" below is one such entry. An entry that equal limits hold
    is none: it has no scale and is on no limit. Each variable is scaled to run from 0
    to 1 between its limits, the minimized quantity by the size of its gradient in
    those variables, and each constraint by the size of its bound, so that quantities
    of very different sizes can be optimized together. A bound that is zero or another
    quantity has no size of its own: the constraint is then scaled by the size, around
    the start, of the difference between the constrained quantity and its bound, which
    is the larger of its value there and of its largest change across the limits of
    one variable, to first order. The scaled problem is first solved by SLSQP, the
    sequential least-squares programming of SciPy, which implements the sequential
    quadratic programming of [1]_, with the gradients of the minimized quantity and of
    the constraints computed exactly by JAX.

    That method can stop early, at a point that is not an optimum, when the minimized
    quantity varies much more steeply in some directions than in others. Its result
    is therefore tested against the second-order conditions for a constrained local
    minimum [2]_ with the exact second derivatives, which JAX provides, and moved by
    an active-set Newton method [3]_ until it passes. At each point the limits the
    variables are on and the constraints that hold with equality form the working
    set, and the quadratic model of the Lagrangian is minimized on it: a Newton step
    along the directions of positive curvature, and a move to the limits along a
    direction of negative curvature, which leaves a maximum or a saddle, or along
    one of no curvature and a slope. The limits and inequalities whose multipliers
    are not clearly positive are then released, in every combination, to see whether
    the model falls on their feasible side. A move is taken only as far as the
    minimized quantity itself is lower once the constraints are restored, so that
    the point stays feasible and the quantity does not rise, each to within its
    rounding error. A point that violates a constraint is first brought back to the
    constraints, by the trust-region reflective method for bounded least squares
    [4]_ and then by Newton steps. Where no move is left, the directions along which
    the Lagrangian falls beyond its rounding errors are searched once more for a
    lower point, as the first item below says. The result is ``converged`` only if
    no move is left, no lower point is found and every constraint holds, whatever
    SLSQP itself reports.

    SLSQP is given half of the iterations. Where the constraints, taken to first
    order at a point that violates them, are met only outside the limits, it can
    make no progress, and it then uses every iteration it is given: the refinement
    needs the others to bring the point to the constraints (section 13.2 of
    ``docs/validation.md``).

    Where the quantity of a constraint is not finite, or the quantity that it is
    compared with, SLSQP is told that the constraint is violated without bound,
    whatever its relation. It then shortens a step that ends at such a point, to
    1e-10 of the step at the least. A violation that is a large number would not do:
    SLSQP weighs it by the multipliers that the constraint has had so far, and with
    none it counts for nothing. A search can still end where a constraint has no
    value: where it comes within that fraction of a step of the edge, as it does
    where the minimized quantity falls all the way to the edge. And a start at such
    a point is returned as it is, with no iteration. Neither result is converged.

    The search that brings a point back to the constraints is local. Where the
    refinement ends because that search reaches no feasible point, the same search
    is made from further points, in this order: the start, the middle of the limits,
    and the first eight points of the Halton sequence [5]_ between the limits. From
    the first feasible point that one of them reaches, SLSQP and the refinement are
    run again, with the iterations that the first run left and SLSQP with half of
    those, and the result is that of the second run. The searches themselves count as
    no iteration. With many variables the eight points do not fill the limits: the
    ``j``-th variable has the ``j``-th prime ``p`` for its base, and where ``p`` is
    above eight the ``k``-th point is ``k / p`` of the way from its lower limit, less
    than 0.12 from the twentieth variable on. A result that says that the constraints
    cannot all be met near the final point is therefore no proof that no point meets
    them: none of these searches reached one, or no iteration was left to look for
    one, or the second run ended so as well
    (:ref:`the validation record <validation-further-starts-and-undefined-constraints>`).

    With more than 32 variables the first derivatives of the constraints are taken in
    reverse mode, one pass for each constraint, and every second derivative forward
    over reverse, along 8 variables at a time: those of the minimized quantity, and
    those of the constraints one constraint at a time. The time then grows with the
    number of variables and of constraints, and the number of directions taken at once
    does not. Up to 32 variables the first and the second derivatives of the
    constraints are taken in forward mode. The two give the same derivatives to
    rounding. The second derivatives are a matrix for the minimized quantity and one
    for each constraint, each with as many rows and columns as there are variables, and
    the refinement takes them again at every step (sections 13.6 and 19.2 of
    ``docs/validation.md`` have the time and the memory for sets of coils).

    Where the minimized quantity and the constraints are the same along some direction
    of the variables, as for a curve whose coefficients change with the origin of its
    parameter while the curve does not, the direction has no curvature but what
    rounding and the sums of the models leave. The test below cannot verify a minimum
    there, and the result is not converged. Hold one entry that the direction changes,
    with equal limits, to take it away.

    What ``converged`` says is that the result passed this test: every constraint
    holds to within 1e-7 of its scale, and no move is left of those that the test
    tries. The test looks for the first- and second-order conditions of a local
    minimum, and it cannot prove them.
    ``message`` then gives the verdict of the same test, with the same limits. Nor
    does ``converged`` say how near a lower point can be: past a limit or a constraint
    that holds the point, or along a constraint that curves, a point that meets every
    limit and constraint may be lower close by. Section 13.7 of
    ``docs/validation.md`` has three results with such a point within 2e-7, and
    :ref:`the validation record <validation-saddles-verified-as-minima>` counts the
    results that have one within 1e-4.

    The test relies on second derivatives, on tolerances and on double precision, so
    that:

    - the moves of the quadratic model can miss a way down, and the test then
      passes at a saddle: where a coupling far smaller than the other second
      derivatives hides a curvature or a slope, where moving the point by 1e-7 of
      the distance between the limits could cancel either through a multiplier or a
      coupling, and where a limit or a constraint holds the point clearly only
      beside another. A point that passes is therefore held to the proof that the
      item on small multipliers, below, describes, with the limits and constraints
      by which it passed. Where that proof does not hold, the Lagrangian is followed
      from the point along every principal direction of its curvature in which it
      falls beyond its rounding errors, by its curvature or by its slope, to the
      lowest point that meets the constraints and is lower by more than 64 rounding
      errors of the minimized quantity. A slope along a direction that curves
      upward is followed only where the step to where the model is least along such
      directions is more than 1e-7 of the distance between the limits of a variable:
      a shorter one is within what ``converged`` allows. The point is left for the
      lowest point that is found, and that is done 30 times at the most: such steps
      can each gain next to nothing, and a result that would be left once more is
      not converged. Where no lower point is found the result is converged as
      before, and may still be a saddle: one
      whose fall is smaller than those rounding errors, lies between the directions
      that are followed, or begins past a rise along them. A point that is left may
      also be one that a limit or a constraint holds with a very small multiplier,
      and the result then ends lower without being converged where rounding stops
      the moves from there. A point that does not pass, and for which the proof
      of the item on small multipliers, below, does not hold either, is searched in
      the same way, for each set of limits and constraints by which that proof was
      tried, and is left for the first lower point that is found: a move of the
      model that the minimized quantity refused can be all that keeps a point from
      passing. Those steps count among the 30, and where nothing lower is found the
      result is not converged, as before.
      :ref:`The validation record <validation-saddles-verified-as-minima>` has the
      rule and what it leaves, and
      :ref:`that record <validation-what-ends-a-run-of-the-refinement>` the search
      beside a point that does not pass;
    - along a direction with neither slope nor curvature the minimized quantity is
      level to second order, and the point passes although it may be a point of
      inflection or a maximum of higher order, such as the origin for ``x**3`` or for
      ``-x**4``. A level stretch is followed only to the nearest point where a limit
      or an inequality stops holding the point. Along a curved constraint, a
      negative curvature counts as none if moving the point by 1e-7 of the distance
      between the limits would cancel it by changing the multipliers. An inequality
      that holds the point from within 1e-7 of its bound can turn a fall of higher
      order into one of first order, at a rate as small as its margin, which then
      passes too;
    - a variable closer to a limit than 1e-9 of the distance between its limits is
      put on the limit,
      which changes the minimized quantity and the constraints by up to 1e-9 of
      what they change across the limits. Where a constraint that holds with
      equality needs a variable to be that close to a limit without being on it,
      the variable is put on the limit all the same. If the constraint is still
      met there within its tolerance, the result may be that point, converged,
      with the multipliers found there, which are not those of the point just
      off the limit. Otherwise the refinement cannot follow the constraint past
      that place, and the result is not converged;
    - a limit or an inequality whose multiplier is positive, but so small that moving
      the point by that 1e-7 could cancel it, is not taken to hold the point: the ways
      that open without it are tried as well. Where one was tried and does not lead
      lower, the result is converged only if, for a set of limits and constraints that
      balances the gradient, a point within that 1e-7 is stationary on the set and meets
      every constraint of it that has a multiplier, and the Lagrangian, with the
      multipliers at that point as they are, cannot fall along any of the directions that
      open. Where rounding errors leave that undecided, the result is not converged;
    - a limit or a constraint counts as holding the point from within that 1e-7,
      but several of them only if they are all met within it of the point: beside
      the place where two constraints touch, the point is not taken for a corner of
      the feasible set. The distance is that of the move that reaches the
      constraint soonest: along the way down that it stops, it may be several times
      further, and the result as far from the minimum it holds;
    - a point may violate a constraint by up to 1e-7 of its scale. Apart from
      putting such a variable on its limit, the refinement does not add to a
      violation, beyond the rounding error of the constraint, to lower the minimized
      quantity, but the point SLSQP hands it may already do so;
    - a slope or a curvature smaller than the rounding error of the terms it is
      computed from counts as zero. Where a direction is coupled, through a cross
      derivative or a constraint, to one that is much steeper, the position along it
      is known only to about 1e-15 times the ratio of the two curvatures, as a
      fraction of the distance between the limits, and beyond a ratio of about 1e14
      only its slope is tested;
    - a change of the minimized quantity smaller than its rounding error cannot be
      seen, and a step that is predicted to lower it by less is taken on trust if the
      quantity does not rise. Where the quantity is a small variation on top of a
      constant many orders of magnitude larger, most steps are of that kind:
      subtract the constant in a model;
    - with more than ten limits and inequalities that may be released, only each of
      them alone and all of them together are released, and the result is not
      converged unless that is conclusive;
    - where curved constraints that hold with equality have gradients that vanish,
      or that depend on one another or on the limits, at the point or within 1e-7 of
      it, the test may be inconclusive, and the result is then not converged;
    - where the gradient of an equality vanishes wherever the equality holds, as for
      ``(x - 1)**2 = 0``, a point violates it only by the square of its distance
      from where it holds, which the rounding error of the constraint hides up to
      about 1e-7 of the distance between the limits. The refinement can move
      within that band, for hundreds of steps, and the result is not converged:
      write such a constraint as ``x = 1``;
    - a point where a quantity or one of its derivatives is not finite is never
      converged.

    The models run under JAX, but the optimizer does not: this function cannot itself
    be differentiated or compiled.

    References
    ----------
    .. [1] D. Kraft, "A software package for sequential quadratic programming",
       DFVLR-FB 88-28, Deutsche Forschungs- und Versuchsanstalt für Luft- und
       Raumfahrt, Institut für Dynamik der Flugsysteme, Oberpfaffenhofen (1988).
    .. [2] J. Nocedal and S. J. Wright, "Numerical Optimization", 2nd ed., Springer
       (2006), Theorems 12.5 and 12.6. DOI 10.1007/978-0-387-40065-5
    .. [3] Ibid., Section 16.2 (null-space method) and Algorithm 16.3 (active-set
       method).
    .. [4] M. A. Branch, T. F. Coleman and Y. Li, "A subspace, interior, and conjugate
       gradient method for large-scale bound-constrained minimization problems",
       SIAM Journal on Scientific Computing 21, 1 (1999). DOI 10.1137/S1064827595289108
    .. [5] J. H. Halton, "On the efficiency of certain quasi-random sequences of
       points in evaluating multi-dimensional integrals", Numerische Mathematik 2,
       84 (1960), equation (11). DOI 10.1007/BF01386213

    Examples
    --------
    The point of the half-plane x + y >= 1 closest to the origin:

    >>> import bforge
    >>> plane = bforge.assemble({
    ...     "squared_distance": lambda x, y: x**2 + y**2,
    ...     "total": lambda x, y: x + y,
    ... })
    >>> result = bforge.optimize(
    ...     plane,
    ...     "squared_distance",
    ...     {"x": (-5.0, 5.0), "y": (-5.0, 5.0)},
    ...     constraints=[bforge.at_least("total", 1.0)],
    ... )
    >>> result.converged
    True
    >>> round(float(result.values["x"]), 6)
    0.5
    """
    fixed_values = dict(fixed or {})
    start_values = dict(start or {})
    _check_problem(assembly, minimize, variables, fixed_values, constraints, start_values)

    layout = _layout(variables, start_values)
    lower, span = layout.lower, layout.span
    point = (layout.start - lower) / span

    def _quantities(scaled_variables: Array) -> dict[str, Array]:
        """Evaluate the assembly at a point given in scaled variables."""
        physical = jnp.asarray(lower) + scaled_variables * jnp.asarray(span)
        inputs: dict[str, ArrayLike] = dict(fixed_values)
        first = 0
        for name, shape in layout.shapes.items():
            places = layout.varied[name]
            if shape == () and places.size == 1:
                inputs[name] = physical[first]
            else:
                entries = physical[first : first + places.size]
                inputs[name] = jnp.asarray(layout.held[name]).at[places].set(entries).reshape(shape)
            first += places.size
        return assembly.evaluate(inputs)

    start_quantities = _quantities(jnp.asarray(point))
    _check_scalars(minimize, constraints, start_quantities)

    def _margins(scaled_variables: Array) -> Array:
        """Return the margin of every constraint, in the units of its quantity."""
        values = _quantities(scaled_variables)
        margins = [_margin(constraint, values) for constraint in constraints]
        return jnp.stack(margins) if margins else jnp.zeros((0,))

    constraint_scales = np.array(
        [
            _constraint_scale(constraint, start_quantities, float(size))
            for constraint, size in zip(
                constraints, _margin_sizes(_margins, jnp.asarray(point)), strict=True
            )
        ],
        dtype=np.float64,
    )

    def _objective(scaled_variables: Array) -> Array:
        """Return the minimized quantity, in its own units."""
        return _quantities(scaled_variables)[minimize]

    def _scaled_margins(scaled_variables: Array) -> Array:
        """Return the margin of every constraint over its scale."""
        return _margins(scaled_variables) / jnp.asarray(constraint_scales)

    def _scaled_margin(index: int) -> Callable[[Array], Array]:
        """Return the function that gives the margin of one constraint over its scale."""

        def _margin_over_scale(scaled_variables: Array) -> Array:
            """Return the margin of that constraint over its scale."""
            margin = _margin(constraints[index], _quantities(scaled_variables))
            return margin / float(constraint_scales[index])

        return _margin_over_scale

    is_forward = point.size <= _FORWARD_VARIABLE_LIMIT
    problem = ScaledProblem(
        objective_and_gradient=jax.jit(jax.value_and_grad(_objective)),
        objective_hessian=jax.jit(
            jax.hessian(_objective)
            if is_forward
            else _second_derivatives(_objective, _DIRECTION_BATCH)
        ),
        margins=jax.jit(_scaled_margins),
        margins_jacobian=jax.jit(_first_derivatives(_scaled_margins, point.size)),
        # Without a constraint there is nothing to stack, and a stack needs an entry.
        margins_hessian=jax.jit(
            jax.jacfwd(jax.jacfwd(_scaled_margins))
            if is_forward or not constraints
            else _second_derivatives_of_each(
                [_scaled_margin(index) for index in range(len(constraints))]
            )
        ),
        is_equality=np.array(
            [constraint.relation == "equal_to" for constraint in constraints], dtype=bool
        ),
        offsets=lower / span,
    )

    if iteration_limit < 1:
        return OptimizationResult(
            values=start_quantities,
            converged=False,
            multipliers=(0.0,) * len(constraints),
            multiplier_ranges=((0.0, 0.0),) * len(constraints),
            iteration_count=0,
            message=_MESSAGE_NO_ITERATION,
        )

    objective_scale, iteration_count, refinement = _two_runs(problem, point, iteration_limit)

    bound_signs = np.array(
        [-1.0 if constraint.relation == "at_most" else 1.0 for constraint in constraints]
    )
    # Adding zero turns the negative zero of an inactive upper bound into zero.
    multipliers = bound_signs * refinement.multipliers * objective_scale / constraint_scales + 0.0
    ends = (
        bound_signs[:, None]
        * refinement.multiplier_ranges
        * objective_scale
        / constraint_scales[:, None]
        + 0.0
    )
    # The sign of an upper bound exchanges the two ends of the range of its multiplier.
    ends = np.where(bound_signs[:, None] < 0.0, ends[:, ::-1], ends)

    return OptimizationResult(
        values=_quantities(jnp.asarray(refinement.point)),
        converged=refinement.converged,
        multipliers=tuple(float(multiplier) for multiplier in multipliers),
        multiplier_ranges=tuple((float(lowest), float(highest)) for lowest, highest in ends),
        iteration_count=iteration_count,
        message=refinement.message,
    )


def _two_runs(
    problem: ScaledProblem, start: NDArray[np.float64], iteration_limit: int
) -> tuple[float, int, Refinement]:
    """Run both stages from the start, and again where the first run reaches no feasible point.

    Parameters
    ----------
    problem : ScaledProblem
        The problem.
    start : NDArray[np.float64]
        The scaled variables at the start that was given, dimensionless.
    iteration_limit : int
        Largest number of iterations of SLSQP and steps of the refinement, in both
        runs together, at least 1.

    Returns
    -------
    objective_scale : float
        The scale of the minimized quantity for the last run, in its units.
    iteration_count : int
        The number of iterations of SLSQP plus the number of steps of the refinement,
        in both runs together.
    refinement : Refinement
        What the refinement of the last run found.

    Notes
    -----
    The second run is made where the refinement of the first ends with
    `MESSAGE_INFEASIBLE`, it left at least one iteration, and `_feasible_start` finds
    a feasible point: it starts from that point with the iterations that are left.
    """
    objective_scale, iteration_count, refinement = _two_stages(problem, start, iteration_limit)
    if refinement.message != MESSAGE_INFEASIBLE or iteration_count >= iteration_limit:
        return objective_scale, iteration_count, refinement
    feasible = _feasible_start(problem, start)
    if feasible is None:
        return objective_scale, iteration_count, refinement
    objective_scale, further_count, refinement = _two_stages(
        problem, feasible, iteration_limit - iteration_count
    )
    return objective_scale, iteration_count + further_count, refinement


def _two_stages(
    problem: ScaledProblem, point: NDArray[np.float64], iteration_limit: int
) -> tuple[float, int, Refinement]:
    """Run SLSQP from a point, and the refinement from where it ends.

    Parameters
    ----------
    problem : ScaledProblem
        The problem.
    point : NDArray[np.float64]
        The scaled variables to start from, dimensionless.
    iteration_limit : int
        Largest number of iterations of SLSQP and steps of the refinement, together,
        at least 1. SLSQP may use half of them, rounded down but at least one, and the
        refinement the rest.

    Returns
    -------
    objective_scale : float
        The scale of the minimized quantity for this run, in its units: that of
        `_free_gradient_scale` at the start. The multipliers of the refinement are
        for the minimized quantity over this scale.
    iteration_count : int
        The number of iterations of SLSQP plus the number of steps of the refinement.
    refinement : Refinement
        What the refinement found.

    Notes
    -----
    Where the margin of a constraint is not finite at the point, SLSQP is not run: it
    has nothing to go by there, and given minus infinity for the margin of an equality
    whose derivative is finite, it was seen to use every iteration that it had. The
    refinement is then asked to test the point, with no step, and returns it as it
    is, with `MESSAGE_NOT_FINITE`.
    """
    objective_scale = _free_gradient_scale(problem, point)
    margins = np.asarray(problem.margins(jnp.asarray(point)), dtype=np.float64)
    if not bool(np.all(np.isfinite(margins))):
        return objective_scale, 0, refine(problem, point, objective_scale, 0)
    solution = _run(problem, point, objective_scale, max(1, iteration_limit // 2))
    solver_iterations = int(solution.nit)
    refinement = refine(
        problem,
        np.clip(np.asarray(solution.x, dtype=np.float64), 0.0, 1.0),
        objective_scale,
        iteration_limit - max(solver_iterations, 1),
    )
    return objective_scale, solver_iterations + refinement.step_count, refinement


def _feasible_start(
    problem: ScaledProblem, start: NDArray[np.float64]
) -> NDArray[np.float64] | None:
    """Look for a feasible point from the start that was given and from further points.

    Parameters
    ----------
    problem : ScaledProblem
        The problem.
    start : NDArray[np.float64]
        The scaled variables at the start that was given, dimensionless.

    Returns
    -------
    NDArray[np.float64] or None
        The first feasible point that `feasible_point` reaches from the points of
        `_further_starts`, in their order, in scaled variables. None if it reaches
        none from any of them.
    """
    for further_start in _further_starts(start):
        feasible = feasible_point(problem, further_start)
        if feasible is not None:
            return feasible
    return None


def _further_starts(start: NDArray[np.float64]) -> list[NDArray[np.float64]]:
    """List the points from which a feasible point is looked for.

    Parameters
    ----------
    start : NDArray[np.float64]
        The scaled variables at the start that was given, dimensionless.

    Returns
    -------
    list of NDArray[np.float64]
        The start that was given, the middle of the limits and the first
        `_HALTON_START_COUNT` points of the Halton sequence, in that order and in
        scaled variables. A point that is the same as an earlier one in every bit is
        left out, as the middle is where the start is exactly that. A start that was
        not given is the middle but for the rounding of the limits, and where that
        rounding shows, both are listed.
    """
    candidates = [
        np.asarray(start, dtype=np.float64),
        np.full(start.size, 0.5),
        *_halton_points(_HALTON_START_COUNT, start.size),
    ]
    return [
        candidate
        for index, candidate in enumerate(candidates)
        if not any(np.array_equal(candidate, earlier) for earlier in candidates[:index])
    ]


def _halton_points(point_count: int, dimension_count: int) -> NDArray[np.float64]:
    """Compute the first points of the Halton sequence, without the origin.

    Parameters
    ----------
    point_count : int
        The number of points.
    dimension_count : int
        The number of coordinates of each point.

    Returns
    -------
    NDArray[np.float64]
        The points, one per row, dimensionless. Coordinate ``j`` of point ``k``,
        counted from 1, is the radical inverse of ``k`` in the base of the ``j``-th
        prime [1]_: the digits of ``k`` in that base, in reverse order behind the
        point, so that 6, which is 20 in base 3, gives 0.02 in base 3, or 2/9. Every
        coordinate is above 0 and below 1.

    Notes
    -----
    The points fill the unit cube evenly as their number grows. The first few do so
    only in the coordinates whose base is no more than their number: in a coordinate
    of a larger base ``p`` point ``k`` is at ``k / p``.

    References
    ----------
    .. [1] J. H. Halton, "On the efficiency of certain quasi-random sequences of
       points in evaluating multi-dimensional integrals", Numerische Mathematik 2,
       84 (1960), equation (9) for the radical inverse and equation (11) for the
       sequence. DOI 10.1007/BF01386213
    """
    points = np.zeros((point_count, dimension_count))
    for column, base in enumerate(_first_primes(dimension_count)):
        indices = np.arange(1, point_count + 1)
        weight = 1.0 / base
        while np.any(indices):
            indices, digits = np.divmod(indices, base)
            points[:, column] += digits * weight
            weight /= base
    return points


def _first_primes(count: int) -> list[int]:
    """List the first primes.

    Parameters
    ----------
    count : int
        How many primes to list.

    Returns
    -------
    list of int
        The primes from 2 on, in order, found by dividing each whole number by the
        primes before it.
    """
    primes: list[int] = []
    candidate = 2
    while len(primes) < count:
        if all(candidate % prime for prime in primes):
            primes.append(candidate)
        candidate += 1
    return primes


def _free_gradient_scale(problem: ScaledProblem, point: NDArray[np.float64]) -> float:
    """Choose the scale of the minimized quantity at a point.

    Parameters
    ----------
    problem : ScaledProblem
        The problem.
    point : NDArray[np.float64]
        The scaled variables, dimensionless.

    Returns
    -------
    float
        The largest component of the gradient with respect to the scaled variables
        that are free to follow it, in the units of the minimized quantity: how much
        the quantity changes across the limits of one variable. A variable on a limit
        that the gradient pushes it against does not count. Where no such component
        is finite and positive, the largest component of the whole gradient, then the
        size of the quantity itself, then 1.
    """
    value, gradient = problem.objective_and_gradient(jnp.asarray(point))
    slopes = np.abs(np.asarray(gradient, dtype=np.float64))
    is_held = _is_held_by_limit(point, np.asarray(gradient, dtype=np.float64))
    for candidates in (slopes[~is_held], slopes):
        steepest = float(np.max(candidates, initial=0.0))
        if np.isfinite(steepest) and steepest > 0.0:
            return steepest
    return _scale_of(value)


def _is_held_by_limit(
    point: NDArray[np.float64], gradient: NDArray[np.float64]
) -> NDArray[np.bool_]:
    """Find the variables that a limit keeps from following a gradient downhill.

    Parameters
    ----------
    point : NDArray[np.float64]
        The scaled variables, dimensionless.
    gradient : NDArray[np.float64]
        The gradient to descend, with respect to the scaled variables, in any units.

    Returns
    -------
    NDArray[np.bool_]
        For each variable, whether it is on its lower limit with a positive gradient
        or on its upper limit with a negative one. A variable on a limit with no
        gradient is not held: the curvature decides whether it should leave.
    """
    at_lower = point <= ACTIVE_TOLERANCE
    at_upper = point >= 1.0 - ACTIVE_TOLERANCE
    return (at_lower & (gradient > 0.0)) | (at_upper & (gradient < 0.0))


def _run(
    problem: ScaledProblem,
    point: NDArray[np.float64],
    objective_scale: float,
    iteration_limit: int,
) -> OptimizeResult:
    """Run SLSQP once from a point.

    Parameters
    ----------
    problem : ScaledProblem
        The problem.
    point : NDArray[np.float64]
        The scaled variables to start from, dimensionless.
    objective_scale : float
        The scale of the minimized quantity for this run, in its units.
    iteration_limit : int
        Largest number of iterations for this run.

    Returns
    -------
    OptimizeResult
        SciPy's result, for the minimized quantity measured from its value at the
        start of the run and divided by its scale.
    """
    reference_value = float(problem.objective_and_gradient(jnp.asarray(point))[0])

    def _objective_for_solver(
        scaled_variables: NDArray[np.float64],
    ) -> tuple[float, NDArray[np.float64]]:
        """Return the scaled objective and its gradient as NumPy values."""
        value, gradient = problem.objective_and_gradient(jnp.asarray(scaled_variables))
        return (
            (float(value) - reference_value) / objective_scale,
            np.asarray(gradient, dtype=np.float64) / objective_scale,
        )

    # SLSQP asks for each constraint in turn at the same point.
    margins = _violated_where_undefined(_remember_last(problem.margins))
    margins_jacobian = _remember_last(problem.margins_jacobian)
    solver_constraints = [
        NonlinearConstraint(
            _component(margins, index),
            0.0,
            0.0 if is_equality else np.inf,
            jac=_component(margins_jacobian, index),
        )
        for index, is_equality in enumerate(problem.is_equality)
    ]
    return scipy_minimize(
        _objective_for_solver,
        point,
        method="SLSQP",
        jac=True,
        bounds=[(0.0, 1.0)] * point.size,
        constraints=solver_constraints,
        options={"maxiter": iteration_limit, "ftol": _OBJECTIVE_TOLERANCE},
    )


def _check_problem(
    assembly: Assembly,
    minimize: str,
    variables: Mapping[str, tuple[ArrayLike, ArrayLike]],
    fixed: Mapping[str, ArrayLike],
    constraints: Sequence[Constraint],
    start: Mapping[str, ArrayLike],
) -> None:
    """Refuse an optimization problem that does not fit its assembly.

    Parameters
    ----------
    assembly : Assembly
        The models to optimize.
    minimize : str
        Name of the quantity to minimize.
    variables : Mapping[str, tuple[ArrayLike, ArrayLike]]
        The inputs to vary, each with its lower and upper limit, in the units of the
        input.
    fixed : Mapping[str, ArrayLike]
        The values of the other inputs, in the units of each input.
    constraints : Sequence[Constraint]
        The constraints.
    start : Mapping[str, ArrayLike]
        Where to start each variable, in the units of the input.

    Raises
    ------
    ValueError
        If the problem names something that is not a quantity of the assembly, does
        not give every input exactly once, has no entry of a variable that varies, has
        limits that are not two finite numbers, or arrays of them that broadcast, with
        the lower nowhere above the upper, has a start that is not finite, does not
        broadcast to the shape of its limits or is not within them, or has a
        constraint with an unknown relation or a bound that is neither a finite number
        nor a name.
    """
    known = {*assembly.inputs, *assembly.outputs}
    named = [minimize, *(constraint.quantity for constraint in constraints)]
    named += [constraint.bound for constraint in constraints if isinstance(constraint.bound, str)]
    unknown = [name for name in named if name not in known]
    if unknown:
        raise ValueError(f"not quantities of this assembly: {', '.join(unknown)}")

    both = [name for name in variables if name in fixed]
    if both:
        raise ValueError(f"both a variable and fixed: {', '.join(both)}")
    given = {*variables, *fixed}
    missing = [name for name in assembly.inputs if name not in given]
    if missing:
        raise ValueError(f"inputs that are neither a variable nor fixed: {', '.join(missing)}")
    extra = [name for name in given if name not in assembly.inputs]
    if extra:
        raise ValueError(f"not inputs of this assembly: {', '.join(extra)}")

    _check_limits(variables, start)

    relations = [str(c.relation) for c in constraints if c.relation not in _RELATIONS]
    if relations:
        raise ValueError(f"unknown relations in constraints: {', '.join(relations)}")
    bounds = [
        c.quantity
        for c in constraints
        if not (isinstance(c.bound, str) or _is_finite_number(c.bound))
    ]
    if bounds:
        raise ValueError(f"bound is neither a finite number nor a name, for: {', '.join(bounds)}")


def _check_limits(
    variables: Mapping[str, tuple[ArrayLike, ArrayLike]], start: Mapping[str, ArrayLike]
) -> None:
    """Refuse limits and starts that cannot be those of variables.

    Parameters
    ----------
    variables : Mapping[str, tuple[ArrayLike, ArrayLike]]
        The inputs to vary, each with its lower and upper limit, in the units of the
        input.
    start : Mapping[str, ArrayLike]
        Where to start each variable, in the units of the input.

    Raises
    ------
    ValueError
        If there is no variable, the limits of one are not two finite numbers, or
        arrays of them that broadcast, with the lower nowhere above the upper, a
        start is not that of a variable, is not finite, does not broadcast to the
        shape of its limits or is not within them, or every entry of every variable
        is held by equal limits.
    """
    if not variables:
        raise ValueError("there is no variable to optimize")
    limits = {name: _limits_of(pair) for name, pair in variables.items()}
    unordered = [name for name, pair in limits.items() if pair is None]
    if unordered:
        raise ValueError(
            "limits not two finite numbers, or arrays of them that broadcast, with the lower "
            f"not above the upper: {', '.join(unordered)}"
        )
    outside = [
        name
        for name, value in start.items()
        if name not in variables or _start_of(limits[name], value) is None
    ]
    if outside:
        raise ValueError(f"start is not a variable within its limits: {', '.join(outside)}")
    if not any(pair is not None and bool(np.any(pair[0] < pair[1])) for pair in limits.values()):
        raise ValueError("there is no variable to optimize: every entry is held by equal limits")


def _layout(
    variables: Mapping[str, tuple[ArrayLike, ArrayLike]], start: Mapping[str, ArrayLike]
) -> _Layout:
    """Lay the varied entries of the variables out in one vector.

    Parameters
    ----------
    variables : Mapping[str, tuple[ArrayLike, ArrayLike]]
        The inputs to vary, each with its lower and upper limit, in the units of the
        input. `_check_problem` has accepted them.
    start : Mapping[str, ArrayLike]
        Where to start each variable, in the units of the input, which
        `_check_problem` has accepted.

    Returns
    -------
    _Layout
        The shape of each variable, its entries at their lower limits, the places of
        those whose limits differ, and the lower limit, the distance between the
        limits and the start of every such entry, variable after variable. An entry
        without a start is started in the middle of its limits.
    """
    shapes: dict[str, tuple[int, ...]] = {}
    held: dict[str, NDArray[np.float64]] = {}
    varied: dict[str, NDArray[np.intp]] = {}
    lowers, spans, starts = [], [], []
    for name, pair in variables.items():
        lower, upper = np.broadcast_arrays(*(np.asarray(limit, dtype=np.float64) for limit in pair))
        shapes[name] = lower.shape
        lower, upper = np.array(lower).ravel(), np.array(upper).ravel()
        beginning = (
            np.ravel(np.broadcast_to(np.asarray(start[name], dtype=np.float64), shapes[name]))
            if name in start
            else 0.5 * (lower + upper)
        )
        places = np.flatnonzero(lower < upper)
        held[name], varied[name] = lower, places
        lowers.append(lower[places])
        spans.append(upper[places] - lower[places])
        starts.append(beginning[places])
    return _Layout(
        shapes=shapes,
        held=held,
        varied=varied,
        lower=np.concatenate(lowers),
        span=np.concatenate(spans),
        start=np.concatenate(starts),
    )


def _limits_of(limits: object) -> tuple[NDArray[np.float64], NDArray[np.float64]] | None:
    """Read the two limits of a variable, or tell that a value cannot serve as them.

    Parameters
    ----------
    limits : object
        The value given as the limits of a variable.

    Returns
    -------
    tuple[NDArray[np.float64], NDArray[np.float64]] or None
        The lower and the upper limit, broadcast to one shape, in the units of the
        variable. None unless the value holds two items, each a finite real number or
        an array of them and not a boolean, that broadcast together, with the first
        nowhere above the second.
    """
    if isinstance(limits, str) or not isinstance(limits, Iterable):
        return None
    try:
        items = tuple(limits)
    except TypeError:
        # An array without dimensions has the method of an iterable and no items.
        return None
    if len(items) != 2:
        return None
    lower, upper = _finite_array(items[0]), _finite_array(items[1])
    if lower is None or upper is None:
        return None
    try:
        lower, upper = np.broadcast_arrays(lower, upper)
    except ValueError:
        return None
    return (lower, upper) if bool(np.all(lower <= upper)) else None


def _start_of(
    limits: tuple[NDArray[np.float64], NDArray[np.float64]] | None, start: object
) -> NDArray[np.float64] | None:
    """Read the start of a variable, or tell that a value cannot serve as it.

    Parameters
    ----------
    limits : tuple[NDArray[np.float64], NDArray[np.float64]] or None
        The lower and the upper limit of the variable, of one shape, in its units, or
        None if its limits were refused.
    start : object
        The value given as its start.

    Returns
    -------
    NDArray[np.float64] or None
        The start of every entry, in the units of the variable. None unless the limits
        are given and the value is a finite real number, or an array of them that
        broadcasts to the shape of the limits, and not a boolean, with every entry
        within its limits.
    """
    beginning = _finite_array(start)
    if limits is None or beginning is None:
        return None
    lower, upper = limits
    try:
        beginning = np.broadcast_to(beginning, lower.shape)
    except ValueError:
        return None
    return beginning if bool(np.all((lower <= beginning) & (beginning <= upper))) else None


def _finite_array(values: object) -> NDArray[np.float64] | None:
    """Convert a value to an array of finite real numbers, or tell that it is not one.

    Parameters
    ----------
    values : object
        A value given as a limit or as a start.

    Returns
    -------
    NDArray[np.float64] or None
        The value as a ``float64`` array, in the units it was given in. None unless it
        is a real number or an array of them, all finite and none a boolean.
    """
    as_array = np.asarray(values)
    if not _is_real(as_array) or not bool(np.all(np.isfinite(as_array))):
        return None
    return np.asarray(as_array, dtype=np.float64)


def _is_finite_number(value: object) -> bool:
    """Tell whether a value is a finite real number.

    Parameters
    ----------
    value : object
        The value given as a bound or a start.

    Returns
    -------
    bool
        Whether it is a real scalar that is finite and not a boolean, such as a
        Python number or a NumPy or JAX scalar.
    """
    as_array = np.asarray(value)
    return bool(as_array.ndim == 0 and _is_real(as_array) and np.isfinite(as_array))


def _is_real(values: NDArray[np.generic]) -> bool:
    """Tell whether an array holds real numbers.

    Parameters
    ----------
    values : NDArray[np.generic]
        An array of any type.

    Returns
    -------
    bool
        Whether its elements are floating-point numbers or integers.
    """
    return bool(np.issubdtype(values.dtype, np.floating) or np.issubdtype(values.dtype, np.integer))


def _check_scalars(
    minimize: str, constraints: Sequence[Constraint], quantities: Mapping[str, Array]
) -> None:
    """Refuse a problem whose minimized or constrained quantities are not scalars.

    Parameters
    ----------
    minimize : str
        Name of the quantity to minimize.
    constraints : Sequence[Constraint]
        The constraints.
    quantities : Mapping[str, Array]
        Every quantity of the assembly at the starting point, in the units of its
        model.

    Raises
    ------
    ValueError
        If the minimized quantity, a constrained quantity or a bound quantity is an
        array with more than one dimension or element.
    """
    named = [minimize, *(constraint.quantity for constraint in constraints)]
    named += [constraint.bound for constraint in constraints if isinstance(constraint.bound, str)]
    arrays = [name for name in dict.fromkeys(named) if quantities[name].ndim != 0]
    if arrays:
        raise ValueError(f"not scalars: {', '.join(arrays)}")


def _scale_of(value: Array | float) -> float:
    """Return the size of a number for use as a scale, or 1 if it has none.

    Parameters
    ----------
    value : Array or float
        A scalar, in any units.

    Returns
    -------
    float
        Its absolute value, in the same units, or 1 if that is zero or not finite.
    """
    size = abs(float(value))
    return size if np.isfinite(size) and size > 0.0 else 1.0


def _margin_sizes(
    margins: Callable[[Array], Array], scaled_variables: Array
) -> NDArray[np.float64]:
    """Measure how large the margin of each constraint is around a point.

    Parameters
    ----------
    margins : Callable[[Array], Array]
        Takes the scaled variables and returns the margin of every constraint, each
        in the units of its constrained quantity.
    scaled_variables : Array
        The point, in variables that run from 0 to 1 between their limits.

    Returns
    -------
    NDArray[np.float64]
        For each constraint, the larger of the size of the margin at the point and
        of its largest change across the limits of one variable, to first order, in
        the units of the constrained quantity. Not finite where one of them is not.

    Notes
    -----
    Neither will do alone. The margin vanishes, up to a rounding error, where the
    point meets the constraint, and its first derivatives do where the point is a
    stationary point of the constrained quantity, such as the centre of a circle.
    """
    values = np.abs(np.asarray(margins(scaled_variables), dtype=np.float64))
    jacobian = _first_derivatives(margins, int(scaled_variables.size))(scaled_variables)
    rates = np.abs(np.asarray(jacobian, dtype=np.float64))
    return np.asarray(np.maximum(values, np.max(rates, axis=1, initial=0.0)), dtype=np.float64)


def _constraint_scale(
    constraint: Constraint, quantities: Mapping[str, Array], margin_size: float
) -> float:
    """Choose the scale of a constraint.

    Parameters
    ----------
    constraint : Constraint
        The constraint.
    quantities : Mapping[str, Array]
        Every quantity of the assembly at the starting point, in the units of its
        model.
    margin_size : float
        The size of the margin of the constraint around the starting point (see
        `_margin_sizes`), in the units of the constrained quantity.

    Returns
    -------
    float
        The size of the bound, in the units of the constrained quantity, if the bound
        is a number other than zero. Otherwise the size of the margin around the
        start, which does not vanish where the start happens to meet the constraint.
        If that is zero or not finite, the size of the constrained quantity at the
        start, or 1.
    """
    if not isinstance(constraint.bound, str) and float(constraint.bound) != 0.0:
        return _scale_of(constraint.bound)
    if np.isfinite(margin_size) and margin_size > 0.0:
        return margin_size
    return _scale_of(quantities[constraint.quantity])


def _margin(constraint: Constraint, quantities: Mapping[str, Array]) -> Array:
    """Compute how far a constraint is from being violated.

    Parameters
    ----------
    constraint : Constraint
        The constraint.
    quantities : Mapping[str, Array]
        Every quantity of the assembly, in the units of its model.

    Returns
    -------
    Array
        The margin, in the units of the constrained quantity: zero or positive where an
        inequality holds, and zero where an equality holds.
    """
    difference = quantities[constraint.quantity] - _bound_value(constraint, quantities)
    return -difference if constraint.relation == "at_most" else difference


def _bound_value(constraint: Constraint, quantities: Mapping[str, Array]) -> Array | float:
    """Return the value of a constraint's bound.

    Parameters
    ----------
    constraint : Constraint
        The constraint.
    quantities : Mapping[str, Array]
        Every quantity of the assembly, in the units of its model.

    Returns
    -------
    Array or float
        The bound, in the units of the constrained quantity: the named quantity where
        the bound is a name, and the number itself otherwise.
    """
    if isinstance(constraint.bound, str):
        return quantities[constraint.bound]
    return constraint.bound


def _first_derivatives(
    vector_function: Callable[[Array], Array], variable_count: int
) -> Callable[[Array], Array]:
    """Differentiate a function of the scaled variables once, in the mode that suits its size.

    Parameters
    ----------
    vector_function : Callable[[Array], Array]
        A function of the scaled variables with one entry per constraint.
    variable_count : int
        The number of scaled variables.

    Returns
    -------
    Callable[[Array], Array]
        A function of the scaled variables that returns the derivatives, one row per
        constraint: in forward mode, one pass for each variable, up to
        `_FORWARD_VARIABLE_LIMIT` variables, and in reverse mode, one pass for each
        constraint, beyond it. The two modes give the same derivatives to rounding.
    """
    if variable_count <= _FORWARD_VARIABLE_LIMIT:
        return jax.jacfwd(vector_function)
    return jax.jacrev(vector_function)


def _second_derivatives(
    function: Callable[[Array], Array], batch_size: int
) -> Callable[[Array], Array]:
    """Differentiate a function of many scaled variables twice, forward over reverse.

    Parameters
    ----------
    function : Callable[[Array], Array]
        A scalar function of the scaled variables.
    batch_size : int
        The number of variables along which the first derivatives are differentiated
        at once.

    Returns
    -------
    Callable[[Array], Array]
        A function of the scaled variables that returns the second derivatives, a
        matrix with as many rows and columns as there are variables. The first
        derivatives are taken in reverse mode and differentiated along ``batch_size``
        variables at a time, so that the memory needed does not grow with the number
        of variables.
    """
    first_derivatives = jax.jacrev(function)

    def _differentiate_twice(scaled_variables: Array) -> Array:
        """Differentiate the first derivatives along every variable, a batch at a time."""
        along_each_variable = jax.lax.map(
            lambda direction: jax.jvp(first_derivatives, (scaled_variables,), (direction,))[1],
            jnp.eye(scaled_variables.size),
            batch_size=batch_size,
        )
        return jnp.moveaxis(along_each_variable, 0, -1)

    return _differentiate_twice


def _second_derivatives_of_each(
    functions: Sequence[Callable[[Array], Array]],
) -> Callable[[Array], Array]:
    """Differentiate each of several functions of many scaled variables twice, in turn.

    Parameters
    ----------
    functions : Sequence[Callable[[Array], Array]]
        Scalar functions of the scaled variables, at least one.

    Returns
    -------
    Callable[[Array], Array]
        A function of the scaled variables that returns the second derivatives of
        every function, one matrix for each in the order given. Each is taken by
        `_second_derivatives`, `_DIRECTION_BATCH` variables at a time and one
        function after the other, and not all at once. Section 13.6 of
        ``docs/validation.md`` has what that saves for a set of coils.
    """
    each = [_second_derivatives(function, _DIRECTION_BATCH) for function in functions]

    def _differentiate_each_twice(scaled_variables: Array) -> Array:
        """Stack the second derivatives of every function."""
        return jnp.stack([second_derivatives(scaled_variables) for second_derivatives in each])

    return _differentiate_each_twice


def _remember_last(
    vector_function: Callable[[Array], Array],
) -> Callable[[NDArray[np.float64]], NDArray[np.float64]]:
    """Wrap a JAX function so that asking again at the same point costs nothing.

    Parameters
    ----------
    vector_function : Callable[[Array], Array]
        A function of the scaled variables, dimensionless.

    Returns
    -------
    Callable[[NDArray[np.float64]], NDArray[np.float64]]
        A function of the scaled variables that returns the same values as a NumPy
        array. It evaluates ``vector_function`` only where the point differs from that
        of the call before, and otherwise returns what that call found.
    """
    last: dict[bytes, NDArray[np.float64]] = {}

    def _remembered(scaled_variables: NDArray[np.float64]) -> NDArray[np.float64]:
        """Return the values at a point, from the call before if it was at that point."""
        key = np.asarray(scaled_variables, dtype=np.float64).tobytes()
        if key not in last:
            last.clear()
            last[key] = np.asarray(vector_function(jnp.asarray(scaled_variables)), dtype=np.float64)
        return last[key]

    return _remembered


def _violated_where_undefined(
    margins: Callable[[NDArray[np.float64]], NDArray[np.float64]],
) -> Callable[[NDArray[np.float64]], NDArray[np.float64]]:
    """Wrap the margins so that one that is not finite counts as violated without bound.

    Parameters
    ----------
    margins : Callable[[NDArray[np.float64]], NDArray[np.float64]]
        A function of the scaled variables that returns the margin of every
        constraint, dimensionless.

    Returns
    -------
    Callable[[NDArray[np.float64]], NDArray[np.float64]]
        A function of the scaled variables that returns the same margins, with minus
        infinity for each that is not finite.
    """

    def _margins_for_solver(scaled_variables: NDArray[np.float64]) -> NDArray[np.float64]:
        """Return the margins at a point, with minus infinity for each that is not finite."""
        values = margins(scaled_variables)
        return np.asarray(np.where(np.isfinite(values), values, -np.inf), dtype=np.float64)

    return _margins_for_solver


def _component(
    vector_function: Callable[[NDArray[np.float64]], NDArray[np.float64]], index: int
) -> Callable[[NDArray[np.float64]], NDArray[np.float64]]:
    """Take one component of a function for the optimizer, which asks for each in turn.

    Parameters
    ----------
    vector_function : Callable[[NDArray[np.float64]], NDArray[np.float64]]
        A function of the scaled variables whose result has one entry per constraint
        along its first axis, dimensionless.
    index : int
        Which entry to return.

    Returns
    -------
    Callable[[NDArray[np.float64]], NDArray[np.float64]]
        A function of the scaled variables that returns a copy of that entry.
    """

    def _component_for_solver(scaled_variables: NDArray[np.float64]) -> NDArray[np.float64]:
        """Evaluate the wrapped function and return one of its entries."""
        return np.array(vector_function(scaled_variables)[index], dtype=np.float64)

    return _component_for_solver
