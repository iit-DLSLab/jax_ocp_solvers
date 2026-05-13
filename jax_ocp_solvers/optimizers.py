from jax import debug, grad, jit, lax, scipy, vmap
import jax
import jax.numpy as np

from functools import partial

from trajax.optimizers import evaluate, linearize, quadratize,vectorize

from .kkt_helpers import compute_search_direction_kkt, tvlqr_kkt

from .dual_tvlqr import dual_lqr, dual_lqr_backward, dual_lqr_gpu,dual_lqr_backward_constrained

from .linalg_helpers import (
    invert_symmetric_positive_definite_matrix,
    project_psd_cone,
)

from .primal_tvlqr import (
    tvlqr,
    tvlqr_gpu,
    rollout,
    rollout_gpu,
    non_linear_rollout,
    rollout_controls,
    direct_optimal_control_rollout_with_defects,
    tvlqr_gpu_constrained,
    rollout_gpu_constrained,
    tvlqr_constrained,
)
import time

@jit
def regularize(Q, R, M, make_psd, psd_delta):
    """Regularizes the Q and R matrices.

    Args:
      Q:             [T+1, n, n]      numpy array.
      R:             [T, m, m]        numpy array.
      M:             [T+1, n, m]      numpy array.
      make_psd:      whether to zero negative eigenvalues after quadratization.
      psd_delta:     the minimum eigenvalue post PSD cone projection.

    Returns:
      Q:             [T+1, n, n]      numpy array.
      R:             [T, m, m]        numpy array.
    """
    T, n, m = M.shape
    psd = vmap(partial(project_psd_cone, delta=psd_delta))

    # This is done to ensure that the R are positive definite.
    R = lax.cond(make_psd, psd, lambda x: x, R)

    # This is done to ensure that the Q - M R^(-1) M^T are positive semi-definite.
    Rinv = vmap(lambda t: invert_symmetric_positive_definite_matrix(R[t]))(np.arange(T))
    MRinvMT = vmap(lambda t: M[t] @ Rinv[t] @ M[t].T)(np.arange(T))
    QMRinvMT = vmap(lambda t: Q[t] - MRinvMT[t])(np.arange(T))
    QMRinvMT = lax.cond(make_psd, psd, lambda x: x, QMRinvMT)
    Q_T = Q[T].reshape([1, n, n])
    Q_T = lax.cond(make_psd, psd, lambda x: x, Q_T)
    Q = np.concatenate([QMRinvMT + MRinvMT, Q_T])

    return Q, R

def linearize_scan(fun, argnums=3):
    """Gradient or Jacobian operator using scan.

    Args:
        fun: numpy scalar or vector function with signature fun(x, u, t, *args).
        argnums: number of leading arguments of fun to process.

    Returns:
        A function that evaluates Gradients or Jacobians with respect to states and
        controls along a trajectory.

        Example:
            dynamics_jacobians = linearize(dynamics)
            cost_gradients = linearize(cost)
            A, B = dynamics_jacobians(X, pad(U), timesteps)
            q, r = cost_gradients(X, pad(U), timesteps)

            where,
              X is [T+1, n] state trajectory,
              U is [T, m] control sequence (pad(U) pads a 0 row for convenience),
              timesteps is typically np.arange(T+1)

              and A, B are Dynamics Jacobians wrt state (x) and control (u) of
              shape [T+1, n, n] and [T+1, n, m] respectively;

              and q, r are Cost Gradients wrt state (x) and control (u) of
              shape [T+1, n] and [T+1, m] respectively.

              Note: due to padding of U, last row of A, B, and r may be discarded.
    """
    jacobian_x = jax.jacobian(fun)
    jacobian_u = jax.jacobian(fun, argnums=1)

    def scan_fun(carry, inputs):
        args = (*carry, *inputs)
        A = jacobian_x(*args)
        B = jacobian_u(*args)
        return carry, (A, B)

    def linearizer(x, u, t, *args):
        inputs = (x, u, t)
        _, (A, B) = lax.scan(scan_fun, args, inputs)
        return A, B

    return linearizer
def linearize_obj_scan(fun, argnums=5):
    """Gradient or Jacobian operator using scan.

    Args:
        fun: numpy scalar or vector function with signature fun(x, u, t, *args).
        argnums: number of leading arguments of fun to process.

    Returns:
        A function that evaluates Gradients or Jacobians with respect to states and
        controls along a trajectory.

        Example:
            dynamics_jacobians = linearize(dynamics)
            cost_gradients = linearize(cost)
            A, B = dynamics_jacobians(X, pad(U), timesteps)
            q, r = cost_gradients(X, pad(U), timesteps)

            where,
              X is [T+1, n] state trajectory,
              U is [T, m] control sequence (pad(U) pads a 0 row for convenience),
              timesteps is typically np.arange(T+1)

              and A, B are Dynamics Jacobians wrt state (x) and control (u) of
              shape [T+1, n, n] and [T+1, n, m] respectively;

              and q, r are Cost Gradients wrt state (x) and control (u) of
              shape [T+1, n] and [T+1, m] respectively.

              Note: due to padding of U, last row of A, B, and r may be discarded.
    """
    jacobian_x = jax.jacobian(fun)
    jacobian_u = jax.jacobian(fun, argnums=1)

    def scan_fun(carry, inputs):
        args = (*carry, *inputs)
        A = jacobian_x(*args)
        B = jacobian_u(*args)
        return carry, (A, B)

    def linearizer(x, u,  v, v1, t, *args):
        inputs = (x, u, v, v1,t)
        _, (A, B) = lax.scan(scan_fun, args, inputs)
        return A, B

    return linearizer
def lagrangian(cost, dynamics, x0):
    """Returns a function to evaluate the associated Lagrangian."""

    def fun(x, u, t, v, v_prev):
        c1 = cost(x, u, t)
        c2 = np.dot(v, dynamics(x, u, t))
        c3 = np.dot(v_prev, lax.select(t == 0, x0 - x, -x))
        return c1 + c2 + c3

    return fun


def bind_dynamics_parameter(dynamics, parameter):
    if hasattr(dynamics, "with_parameter"):
        return dynamics.with_parameter(parameter)
    return partial(dynamics, parameter=parameter)


def bind_cost_reference(cost, W, reference):
    if hasattr(cost, "with_reference"):
        return cost.with_reference(W, reference)
    return partial(cost, W, reference)


def has_backend_linearizer(dynamics):
    return hasattr(dynamics, "linearize_trajectory")


def dynamics_jacobians(dynamics, X, U, timesteps):
    if has_backend_linearizer(dynamics):
        return dynamics.linearize_trajectory(X, U, timesteps)
    return linearize(dynamics)(X, U, timesteps)


def cost_derivatives(cost, X, U, timesteps):
    if hasattr(cost, "derivatives_trajectory"):
        return cost.derivatives_trajectory(X, U, timesteps)
    q, r = linearize(cost)(X, U, timesteps)
    Q, R, M = quadratize(cost)(X, U, timesteps)
    return q, r, Q, R, M


def lagrangian_gradients_and_dynamics_jacobians(cost, dynamics, x0, X, U, timesteps, V_next, V):
    if not has_backend_linearizer(dynamics):
        linearizer = linearize(lagrangian(cost, dynamics, x0), argnums=5)
        dynamics_linearizer = linearize(dynamics)
        q, r_pad = linearizer(X, U, timesteps, V_next, V)
        A_pad, B_pad = dynamics_linearizer(X, U, timesteps)
        return q, r_pad, A_pad, B_pad

    cost_linearizer = linearize(cost)
    q_cost, r_pad_cost = cost_linearizer(X, U, timesteps)
    A_pad, B_pad = dynamics.linearize_trajectory(X, U, timesteps)
    q = q_cost + np.einsum("tji,tj->ti", A_pad, V_next) - V
    r_pad = r_pad_cost + np.einsum("tji,tj->ti", B_pad, V_next)
    return q, r_pad, A_pad, B_pad

@partial(jit, static_argnums=(0, 1, 2, 3))
def compute_search_direction(
    cost,
    dynamics,
    hessian_approx,
    limited_memory,
    x0,
    X,
    U,
    V,
    c,
    regularization = 1e-3
):
    """Computes the SQP search direction.

    Args:
      cost:          cost function with signature cost(x, u, t).
      dynamics:      dynamics function with signature dynamics(x, u, t).
      x0:            [n]           numpy array.
      X:             [T+1, n]      numpy array.
      U:             [T, m]        numpy array.
      V:             [T+1, n]      numpy array.
      c:             [T+1, n]      numpy array.
      make_psd:      whether to zero negative eigenvalues after quadratization.
      psd_delta:     the minimum eigenvalue post PSD cone projection.

    Returns:
      dX: [T+1, n] numpy array.
      dU: [T, m]   numpy array.
      q: [T+1, n]  numpy array.
      r: [T, m]    numpy array.
    """
    T = U.shape[0]
    n = X.shape[1]
    m = U.shape[1]

    pad = lambda A: np.pad(A, [[0, 1], [0, 0]])

    U_pad = pad(U)
    timesteps = np.arange(T + 1)

    if hessian_approx is None:
        q_cost, r_pad_cost, Q, R_pad, M_pad = cost_derivatives(
            cost, X, U_pad, timesteps
        )
    else:
        Q, R_pad, M_pad = jax.vmap(hessian_approx)(X, pad(U), np.arange(T + 1))
        q_cost, r_pad_cost = linearize(cost)(X, U_pad, timesteps)

    M = M_pad[:-1]

    # Q, R = regularize(Q, R, M, make_psd=True, psd_delta=1e-2)
    Q = Q + regularization * np.eye(n)[None, :, :]
    R = R_pad[:-1] + regularization * np.eye(m)[None, :, :]

    A_pad, B_pad = dynamics_jacobians(dynamics, X, U_pad, timesteps)
    q = q_cost + np.einsum("tji,tj->ti", A_pad, pad(V[1:])) - V
    r_pad = r_pad_cost + np.einsum("tji,tj->ti", B_pad, pad(V[1:]))
    r = r_pad[:-1]

    A = A_pad[:-1]
    B = B_pad[:-1]

    if limited_memory:
        K, k, P, p = tvlqr(Q, q, R, r, M, A, B, c[1:])
        dX, dU = rollout(K, k, c[0], A, B, c[1:])
    else:
        K, k, P, p = tvlqr_gpu(Q, q, R, r, M, A, B, c[1:])
        dX, dU = rollout_gpu(K, k, c[0], A, B, c[1:])
    
    dV = dual_lqr(dX, P, p)

    return dX, dU, dV, q, r
@jit
def merit_rho(c, dV):
    """Determines the merit function penalty parameter to be used.

    Args:
      c:             [T+1, n]  numpy array.
      dV:            [T+1, n]  numpy array.

    Returns:
        rho: the penalty parameter.
    """
    c2 = np.sum(c * c)
    dV2 = np.sum(dV * dV)
    return lax.select(c2 > 1e-12, 2.0 * np.sqrt(dV2 / c2), 1e-2)


@jit
def slope(dX, dU, dV, c, q, r, rho):
    """Determines the directional derivative of the merit function.

    Args:
      dX: [T+1, n] numpy array.
      dU: [T, m]   numpy array.
      dV: [T+1, n] numpy array.
      c:  [T+1, n] numpy array.
      q:  [T+1, n] numpy array.
      r:  [T, m] numpy array.
      rho: the penalty parameter of the merit function.

    Returns:
        dir_derivative: the directional derivative.
    """
    return np.sum(q * dX) + np.sum(r * dU) + 2*np.sum(dV * c) - rho * np.sum(c * c)

@partial(jit, static_argnums=(0, 1))
def line_search(
    merit_function,
    model_evaluator,
    X_in,
    U_in,
    V_in,
    dX,
    dU,
    dV,
    current_merit,
    current_g,
    current_c,
    merit_slope,
    armijo_factor,
    alpha_0,
    alpha_mult,
    alpha_min,
):
    """Performs a primal-dual line search on an augmented Lagrangian merit function.

    Args:
      merit_function:  merit function mapping V, g, c to the merit scalar.
      X_in:            [T+1, n]      numpy array.
      U_in:            [T, m]        numpy array.
      V_in:            [T+1, n]      numpy array.
      dX:              [T+1, n]      numpy array.
      dU:              [T, m]        numpy array.
      dV:              [T+1, n]      numpy array.
      current_merit:   the merit function value at X, U, V.
      current_g:       the cost value at X, U, V.
      current_c:       the constraint values at X, U, V.
      merit_slope:     the directional derivative of the merit function.
      armijo_factor:   the Armijo parameter to be used in the line search.
      alpha_0:         initial line search value.
      alpha_mult:      a constant in (0, 1) that gets multiplied to alpha to update it.
      alpha_min:       minimum line search value.

    Returns:
      X: [T+1, n]     numpy array, representing the optimal state trajectory.
      U: [T, m]       numpy array, representing the optimal control trajectory.
      V: [T+1, n]     numpy array, representing the optimal multiplier trajectory.
      new_g:          the cost value at the new X, U, V.
      new_c:          the constraint values at the new X, U, V.
      no_errors:       whether no error occurred during the line search.
    """

    def continuation_criterion(inputs):
        _, _, _, _, _, new_merit, alpha = inputs
        # debug.print(f"{new_merit=}, {current_merit=}, {alpha=}, {merit_slope=}")\
        return np.logical_and(
            new_merit > current_merit + alpha * armijo_factor * merit_slope,
            alpha > alpha_min,
        )

    def body(inputs):
        _, _, _, _, _, _, alpha = inputs
        alpha *= alpha_mult
        X_new = X_in + alpha * dX
        U_new = U_in + alpha * dU
        V_new = V_in + alpha * dV
        new_g, new_c = model_evaluator(X_new, U_new)
        new_merit = merit_function(V_new, new_g, new_c)
        new_merit = np.where(np.isnan(new_merit), current_merit, new_merit)
        return X_new, U_new, V_new, new_g, new_c, new_merit, alpha

    X, U, V, new_g, new_c, new_merit, alpha = lax.while_loop(
        continuation_criterion,
        body,
        (X_in, U_in, V_in, current_g, current_c, np.inf, alpha_0 / alpha_mult),
    )
    no_errors = alpha > alpha_min


    return X, U, V, new_g, new_c, no_errors

@partial(jit, static_argnums=(0, 1))
def parallel_line_search(
    merit_function,
    model_evaluator,
    X_in,
    U_in,
    V_in,
    dX,
    dU,
    dV,
    current_merit,
    current_g,
    current_c,
    merit_slope,
    armijo_factor,

):
    """Performs a primal-dual line search on an augmented Lagrangian merit function in parralel fixing the number of steps.

    Args:
      merit_function:  merit function mapping V, g, c to the merit scalar.
      X_in:            [T+1, n]      numpy array.
      U_in:            [T, m]        numpy array.
      V_in:            [T+1, n]      numpy array.
      dX:              [T+1, n]      numpy array.
      dU:              [T, m]        numpy array.
      dV:              [T+1, n]      numpy array.
      current_merit:   the merit function value at X, U, V.
      current_g:       the cost value at X, U, V.
      current_c:       the constraint values at X, U, V.
      merit_slope:     the directional derivative of the merit function.
      armijo_factor:   the Armijo parameter to be used in the line search.
      alpha_0:         initial line search value.
      alpha_mult:      a constant in (0, 1) that gets multiplied to alpha to update it.
      alpha_min:       minimum line search value.

    Returns:
      X: [T+1, n]     numpy array, representing the optimal state trajectory.
      U: [T, m]       numpy array, representing the optimal control trajectory.
      V: [T+1, n]     numpy array, representing the optimal multiplier trajectory.
      new_g:          the cost value at the new X, U, V.
      new_c:          the constraint values at the new X, U, V.
      no_errors:       whether no error occurred during the line search.
    """
    def step_acceptance(merit,alpha):
        return merit > current_merit + alpha * armijo_factor * merit_slope
    alpha_values = np.exp2(-np.arange(11))
    def body(alpha):
        X_new = X_in + alpha * dX
        U_new = U_in + alpha * dU
        V_new = V_in + alpha * dV
        new_g, new_c = model_evaluator(X_new, U_new) #this cam br probly avoided
        new_merit = merit_function(V_new, new_g, new_c)
        new_merit = np.where(np.isnan(new_merit), current_merit, new_merit)
        return X_new, U_new, V_new, new_g, new_c, new_merit

    X, U, V, new_g, new_c, new_merit = vmap(body)(alpha_values)
    acceptance = vmap(step_acceptance)(new_merit,alpha_values)
    any_accepted = np.any(acceptance)
    best_index = np.where(any_accepted,np.argmin(acceptance),0)
    X_best = np.where(any_accepted, X[best_index], X_in)
    U_best = np.where(any_accepted, U[best_index], U_in)
    V_best = np.where(any_accepted, V[best_index], V_in)
    g_best = np.where(any_accepted, new_g[best_index], current_g)
    c_best = np.where(any_accepted, new_c[best_index], current_c)
    return X_best, U_best, V_best, g_best, c_best

@partial(jit, static_argnums=(0))
def filter_line_search(
    model_evaluator,
    X_in,
    U_in,
    V_in,
    dX,
    dU,
    dV,
    current_cost,
    current_c,
    q,
    r,
    # Hyperparameters
    alpha_min=1e-4,
    theta_max=1e-2,
    theta_min=1e-6,
    eta=1e-4,
    gamma_phi=1e-6,
    gamma_theta=1e-6,
    gamma_alpha=0.5,
):
    """Performs a backtracking line search.

    Args:
      X_in: [T+1, n] numpy array of current states.
      U_in: [T, m] numpy array of current controls.
      V_in: [T+1, n] numpy array of current multipliers.
      dX: [T+1, n] numpy array of state search direction.
      dU: [T, m] numpy array of control search direction.
      dV: [T+1, n] numpy array of multiplier search direction.
      current_cost: Current cost value (phi_k).
      current_c: Current constraint residuals used to evaluate theta_k.
      q: Objective gradient with respect to the states.
      r: Objective gradient with respect to the controls.
      alpha_min: Minimum step size.
      theta_max: Maximum acceptable constraint violation.
      theta_min: Minimum constraint violation worth considering.
      eta: Armijo parameter for sufficient decrease.
      gamma_phi: Cost reduction parameter.
      gamma_theta: Constraint violation reduction parameter.
      gamma_alpha: Step size reduction factor.

    Returns:
      X: [T+1, n] numpy array of updated states.
      U: [T, m] numpy array of updated controls.
      V: [T+1, n] numpy array of updated multipliers.
      new_cost: Updated cost value.
      new_c: Updated constraint values.
      accepted: Whether a step was accepted.
    """
    # Initial values
    alpha = 1.0
    theta_k =  np.sqrt(np.sum(current_c * current_c))
    phi_k = current_cost
    slope = np.sum(q * dX) + np.sum(r * dU)

    def continuation_criterion(inputs):
        _, _, _, alpha, accepted = inputs
        return np.logical_and(np.logical_not(accepted), alpha >= alpha_min)

    def body(inputs):
        _, _, _, alpha, _ = inputs

        # Compute trial point
        X_new = X_in + alpha * dX
        U_new = U_in + alpha * dU
        V_new = V_in + alpha * dV

        # Evaluate at new point
        new_cost, new_c = model_evaluator(X_new, U_new)
        theta_new =  np.sqrt(np.sum(new_c * new_c))
        phi_new = new_cost
        finite = np.logical_and(np.all(np.isfinite(X_new)), np.all(np.isfinite(U_new)))
        finite = np.logical_and(finite, np.all(np.isfinite(V_new)))
        finite = np.logical_and(finite, np.isfinite(phi_new))
        finite = np.logical_and(finite, np.all(np.isfinite(new_c)))

        # Case 1: Large constraint violation but improving
        condition1 = theta_new > theta_max
        case1 = np.logical_and(
            condition1,
            theta_new < (1 - gamma_theta) * theta_k
        )

        # Case 2: Small constraint violations and cost is decreasing
        condition2 =  np.logical_and(
                np.maximum(theta_new, theta_k) < theta_min,
                slope < 0
            )
        case2 = np.logical_and(
           condition2,
            phi_new < phi_k + eta * alpha * slope
        )

        # Case 3: Either cost or constraint violation is significantly reduced
        condition3 = np.logical_not(np.logical_or(condition1, condition2))
        case3 = np.logical_and(condition3, np.logical_or(
            phi_new < phi_k - gamma_phi * theta_k,
            theta_new < (1 - gamma_theta) * theta_k
        ))

        # Accept if any case is satisfied
        new_accepted = np.logical_and(
            finite, np.logical_or(np.logical_or(case1, case2), case3)
        )

        # If not accepted, reduce alpha
        alpha = np.where(new_accepted, alpha, gamma_alpha * alpha)

        return X_new, U_new, V_new, alpha, new_accepted

    # Run the backtracking loop
    X, U, V, alpha, accepted = lax.while_loop(
        continuation_criterion,
        body,
        (X_in, U_in, V_in, alpha, False)
    )

    X = np.where(accepted, X, X_in)
    U = np.where(accepted, U, U_in)
    V = np.where(accepted, V, V_in)

    return X, U, V
@partial(jit, static_argnums=(0,11))
def parallel_filter_line_search(
    model_evaluator,
    X_in,
    U_in,
    V_in,
    dX,
    dU,
    dV,
    current_cost,
    current_c,
    q,
    r,
    # Hyperparameters
    num_alpha=11,
    theta_max=1e-2,
    theta_min=1e-6,
    eta=1e-4,
    gamma_phi=1e-6,
    gamma_theta=1e-6,
    gamma_alpha=0.5,
):
    """Performs a backtracking line search.

    Args:
      X_in: [T+1, n] numpy array of current states.
      U_in: [T, m] numpy array of current controls.
      V_in: [T+1, n] numpy array of current multipliers.
      dX: [T+1, n] numpy array of state search direction.
      dU: [T, m] numpy array of control search direction.
      dV: [T+1, n] numpy array of multiplier search direction.
      current_cost: Current cost value (phi_k).
      current_c: Current constraint violation (theta_k).
      alpha_min: Minimum step size.
      theta_max: Maximum acceptable constraint violation.
      theta_min: Minimum constraint violation worth considering.
      eta: Armijo parameter for sufficient decrease.
      gamma_phi: Cost reduction parameter.
      gamma_theta: Constraint violation reduction parameter.
      gamma_alpha: Step size reduction factor.

    Returns:
      X: [T+1, n] numpy array of updated states.
      U: [T, m] numpy array of updated controls.
      V: [T+1, n] numpy array of updated multipliers.
      new_cost: Updated cost value.
      new_c: Updated constraint values.
      accepted: Whether a step was accepted.
    """
    # Initial values
    alpha_values = np.exp2(-np.arange(num_alpha, dtype=X_in.dtype))
    theta_k =  np.sqrt(np.sum(current_c * current_c))
    phi_k = current_cost
    slope = np.sum(q * dX) + np.sum(r * dU)

    def body(alpha):
        # _, _, _, alpha, _ = inputs

        # Compute trial point
        X_new = X_in + alpha * dX
        U_new = U_in + alpha * dU
        V_new = V_in + alpha * dV

        # Evaluate at new point
        new_cost, new_c = model_evaluator(X_new, U_new)
        theta_new =  np.sqrt(np.sum(new_c * new_c))
        phi_new = new_cost
        finite = np.logical_and(np.all(np.isfinite(X_new)), np.all(np.isfinite(U_new)))
        finite = np.logical_and(finite, np.all(np.isfinite(V_new)))
        finite = np.logical_and(finite, np.isfinite(phi_new))
        finite = np.logical_and(finite, np.all(np.isfinite(new_c)))

        # Case 1: Large constraint violation but improving
        condition1 = theta_new > theta_max
        case1 = np.logical_and(
            condition1,
            theta_new < (1 - gamma_theta) * theta_k
        )

        # Case 2: Small constraint violations and cost is decreasing
        condition2 =  np.logical_and(
                np.maximum(theta_new, theta_k) < theta_min,
                slope < 0
            )
        case2 = np.logical_and(
           condition2,
            phi_new < phi_k + eta * alpha * slope
        )

        # Case 3: Either cost or constraint violation is significantly reduced
        condition3 = np.logical_not(np.logical_or(condition1, condition2))
        case3 = np.logical_and(condition3,np.logical_or(
            phi_new < phi_k - gamma_phi * phi_k,
            theta_new < (1 - gamma_theta) * theta_k
        ))

        # Accept if any case is satisfied
        new_accepted = np.logical_and(
            finite, np.logical_or(np.logical_or(case1, case2), case3)
        )

        return X_new, U_new, V_new, new_accepted

    # Run the backtracking loop
    X, U, V,accepted = vmap(body)(alpha_values)
    best_index = np.where(np.any(accepted), np.argmax(accepted), -1)

    X_new = X[best_index]
    U_new = U[best_index]
    V_new = V[best_index]
    
    return X_new, U_new, V_new


@partial(jit, static_argnums=(0, 1))
def model_evaluator_helper(cost, dynamics,x0, X, U):
    """Evaluates the costs and constraints based on the provided primal variables.

    Args:
      cost:            cost function with signature cost(x, u, t).
      dynamics:        dynamics function with signature dynamics(x, u, t).
      x0:              [n]           numpy array.
      X:               [T+1, n]      numpy array.
      U:               [T, m]        numpy array.

    Returns:
      g: the cost value (a scalar).
      c: the constraint values (a [T+1, n] numpy array).
    """
    T = U.shape[0]
    costs = vmap(cost)(X, np.pad(U, [[0, 1], [0, 0]]), np.arange(T + 1))
    g = np.sum(costs)

    residual_fn = lambda t: dynamics(X[t], U[t], t) - X[t + 1]
    c = np.vstack([x0 - X[0], vmap(residual_fn)(np.arange(T))])

    return g, c


@partial(jit, static_argnums=(0,))
def direct_cost_evaluator_helper(cost, X, U):
    """Evaluates the trajectory cost for a dynamically feasible rollout."""

    T = U.shape[0]
    costs = vmap(cost)(X, np.pad(U, [[0, 1], [0, 0]]), np.arange(T + 1))
    return np.sum(costs)


@partial(jit, static_argnums=(0,))
def direct_dynamics_defect_helper(dynamics, x0, X, U):
    """Evaluates the multiple-shooting defects of a nominal trajectory."""

    T = U.shape[0]
    residual_fn = lambda t: dynamics(X[t], U[t], t) - X[t + 1]
    return np.vstack([x0 - X[0], vmap(residual_fn)(np.arange(T))])

@jit
def direct_model_improvement(Q, q, R, r, M, dX, dU):
    """Predicted decrease of the quadratic model for a unit step."""

    state_linear = np.sum(q * dX)
    control_linear = np.sum(r * dU)
    state_quad = 0.5 * np.sum(
        vmap(lambda x, q_mat: x.T @ q_mat @ x)(dX, Q)
    )
    control_quad = 0.5 * np.sum(
        vmap(lambda u, r_mat: u.T @ r_mat @ u)(dU, R)
    )
    cross_quad = np.sum(
        vmap(lambda x, m_mat, u: x.T @ m_mat @ u)(dX[:-1], M, dU)
    )
    model_value = state_linear + control_linear + state_quad + control_quad + cross_quad
    return np.maximum(-model_value, 0.0)


@jit
def direct_model_delta_terms(Q, q, R, r, M, dX, dU):
    """Return the quadratic-model coefficients used in the Goldstein test.

    The FDDP paper writes the expected cost variation of a trial step alpha as

      ΔJ(alpha) = Δ1 * alpha + 0.5 * Δ2 * alpha^2

    where Δ1 is the first-order term and Δ2 collects the second-order terms.
    """

    delta1 = np.sum(q * dX) + np.sum(r * dU)
    delta2_state = np.sum(vmap(lambda x, q_mat: x.T @ q_mat @ x)(dX, Q))
    delta2_control = np.sum(vmap(lambda u, r_mat: u.T @ r_mat @ u)(dU, R))
    delta2_cross = 2.0 * np.sum(
        vmap(lambda x, m_mat, u: x.T @ m_mat @ u)(dX[:-1], M, dU)
    )
    delta2 = delta2_state + delta2_control + delta2_cross
    return delta1, delta2


@partial(jit, static_argnums=(0, 1, 2, 3))
def compute_fddp_search_direction(
    cost,
    dynamics,
    hessian_approx,
    limited_memory,
    x0,
    X,
    U,
    defects,
    regularization = 1e-3
):
    """Computes the direct optimal control iLQR search direction."""

    T = U.shape[0]
    n = X.shape[1]
    m = U.shape[1]

    pad = lambda A: np.pad(A, [[0, 1], [0, 0]])

    U_pad = pad(U)
    timesteps = np.arange(T + 1)

    if hessian_approx is None:
        q, r_pad, Q, R_pad, M_pad = cost_derivatives(cost, X, U_pad, timesteps)
    else:
        Q, R_pad, M_pad = jax.vmap(hessian_approx)(X, U_pad, timesteps)
        q, r_pad = linearize(cost)(X, U_pad, timesteps)
    r = r_pad[:-1]

    A_pad, B_pad = dynamics_jacobians(dynamics, X, U_pad, timesteps)
    A = A_pad[:-1]
    B = B_pad[:-1]

    q_terminal = q[-1]
    q = q.at[-1].set(q_terminal)
    Q = Q + regularization * np.eye(n)[None, :, :]
    R = R_pad[:-1] + regularization * np.eye(m)[None, :, :]
    M = M_pad[:-1]
    c = defects[1:]
    dx0 = defects[0]

    if limited_memory:
        K, k, _, _ = tvlqr(Q, q, R, r, M, A, B, c)
        dX, dU = rollout(K, k, dx0, A, B, c)
    else:
        K, k, _, _ = tvlqr_gpu(Q, q, R, r, M, A, B, c)
        dX, dU = rollout_gpu(K, k, dx0, A, B, c)

    delta1, delta2 = direct_model_delta_terms(Q, q, R, r, M, dX, dU)
    return K, k, dX, dU, q, r, delta1, delta2


@partial(jit, static_argnums=(0, 1, 3))
def parallel_goldstein_line_search(
    cost,
    dynamics,
    x0,
    num_alpha,
    X_in,
    U_in,
    K,
    k,
    current_cost,
    current_defects,
    delta1,
    delta2,
    b1=0.1,
    b2=2.0,
):
    """Evaluate a fixed alpha grid with the Goldstein test from FDDP.

    The paper accepts a trial step when the actual cost variation is bounded by
    a scaled version of the expected variation ΔJ(alpha). Since our alpha grid is
    ordered from 1 down to 2^(-num_alpha+1), taking the first accepted element
    reproduces a backtracking-style Goldstein search without a while loop.
    """

    alpha_values = np.exp2(-np.arange(num_alpha, dtype=X_in.dtype))

    def evaluate_alpha(alpha):
        X_new, U_new = direct_optimal_control_rollout_with_defects(
            dynamics, x0, X_in, U_in, K, k, current_defects, alpha
        )
        new_cost = direct_cost_evaluator_helper(cost, X_new, U_new)
        new_defects = direct_dynamics_defect_helper(dynamics, x0, X_new, U_new)
        theta_new = np.sum(new_defects * new_defects)

        expected_delta = delta1 * alpha + 0.5 * delta2 * alpha * alpha
        actual_delta = new_cost - current_cost
        goldstein_bound = np.where(
            expected_delta <= 0.0,
            b1 * expected_delta,
            b2 * expected_delta,
        )

        finite = np.logical_and(np.all(np.isfinite(X_new)), np.all(np.isfinite(U_new)))
        finite = np.logical_and(finite, np.all(np.isfinite(new_defects)))
        accepted = np.logical_and(finite, actual_delta <= goldstein_bound)
        safe_cost = np.where(finite, new_cost, np.inf)
        safe_theta = np.where(finite, theta_new, np.inf)
        return X_new, U_new, new_defects, safe_cost, safe_theta, accepted

    (
        X_candidates,
        U_candidates,
        defect_candidates,
        candidate_costs,
        candidate_thetas,
        accepted,
    ) = vmap(evaluate_alpha)(alpha_values)

    any_accepted = np.any(accepted)
    best_index = np.where(any_accepted, np.argmax(accepted), 0)

    X_best = X_candidates[best_index]
    U_best = U_candidates[best_index]
    defects_best = defect_candidates[best_index]
    cost_best = candidate_costs[best_index]
    theta_best = candidate_thetas[best_index]
    alpha_best = alpha_values[best_index]

    return X_best, U_best, defects_best, cost_best, theta_best, alpha_best, any_accepted


@partial(jit, static_argnums=(0, 1, 2, 3, 10, 11, 12))
def fddp_mpc(
    cost,
    dynamics,
    hessian_approx,
    limited_mempory,
    reference,
    parameter,
    W,
    x0,
    X_in,
    U_in,
    num_alpha=11,
    goldstein_b1=0.1,
    goldstein_b2=2.0,
):
    """Single direct optimal control iLQR step with FDDP defect closing."""

    _cost = bind_cost_reference(cost, W, reference)
    _hessian_approx = (
        partial(hessian_approx, W, reference) if hessian_approx is not None else None
    )
    _dynamics = bind_dynamics_parameter(dynamics, parameter)

    X0 = X_in
    defects0 = direct_dynamics_defect_helper(_dynamics, x0, X0, U_in)
    cost0 = direct_cost_evaluator_helper(_cost, X0, U_in)

    K, k, _, _, _, _, delta1, delta2 = compute_fddp_search_direction(
        _cost,
        _dynamics,
        _hessian_approx,
        limited_mempory,
        x0,
        X0,
        U_in,
        defects0,
    )

    X_new, U_new, defects_new, _, _, _, accepted = parallel_goldstein_line_search(
        _cost,
        _dynamics,
        x0,
        num_alpha,
        X0,
        U_in,
        K,
        k,
        cost0,
        defects0,
        delta1,
        delta2,
        b1=goldstein_b1,
        b2=goldstein_b2,
    )

    X = np.where(accepted, X_new, X0)
    U = np.where(accepted, U_new, U_in)

    return X, U, defects_new

@partial(jit, static_argnums=(0,1,2,3,11))
def mpc(
    cost,
    dynamics,
    hessian_approx,
    limited_mempory,
    reference,
    parameter,
    W,
    x0,
    X_in,
    U_in,
    V_in,
    num_alpha=11
    ):

    _cost = bind_cost_reference(cost,W,reference)
    if hessian_approx is not None:
        _hessian_approx = partial(hessian_approx,W,reference)
    else:
        _hessian_approx = None
    _dynamics = bind_dynamics_parameter(dynamics, parameter)
    model_evaluator = partial(model_evaluator_helper, _cost, _dynamics,x0)
    g, c = model_evaluator(X_in, U_in)
    dX,dU, dV, q, r = compute_search_direction(
            _cost,
            _dynamics,
            _hessian_approx,
            limited_mempory,
            x0,
            X_in,
            U_in,
            V_in,
            c,
        )
    # @jit
    # def merit_function(V, g, c, rho):
    #     return g + np.sum((V + 0.5 * rho * c) * c)

    # dV2 = np.sum(dV * dV)
    # c2 = np.sum(c * c)
    # rho  = 2.0 * np.sqrt(dV2 / c2)
    # merit = merit_function(V_in, g, c, rho)

    # merit_slope = slope(
    #     dX,
    #     dU,
    #     dV,
    #     c,
    #     q,
    #     r,
    #     rho,
    # )
    # X_new, U_new, V_new, g_new, c_new = parallel_line_search(
    #         partial(merit_function, rho=rho),
    #         model_evaluator,
    #         X_in,
    #         U_in,
    #         V_in,
    #         dX,
    #         dU,
    #         dV,
    #         merit,
    #         g,
    #         c,
    #         merit_slope,
    #         armijo_factor=1e-4,
    #     )
    X_new, U_new, V_new = parallel_filter_line_search(
    model_evaluator,
    X_in,
    U_in,
    V_in,
    dX,
    dU,
    dV,
    g,
    c,
    q,
    r,
    num_alpha=num_alpha,)

    return X_new, U_new, V_new
