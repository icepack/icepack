# Copyright (C) 2019-2026 by Daniel Shapero <shapero@uw.edu>
#
# This file is part of icepack.
#
# icepack is free software: you can redistribute it and/or modify
# it under the terms of the GNU General Public License as published by
# the Free Software Foundation, either version 3 of the License, or
# (at your option) any later version.
#
# The full text of the license can be found in the file LICENSE in the
# icepack source directory or at <http://www.gnu.org/licenses/>.

import pytest
import firedrake
from firedrake import inner, grad, Constant, as_vector
import icepack
from icepack.constants import (
    ice_density as ρ_I,
    gravity as g,
    glen_flow_law as n,
)
import numpy as np


def exact_ssa_solution(
    x,
    Lx,
    *,
    velocity_in,
    thickness_in,
    thickness_change,
    height_above_flotation,
    drag_ratio,
    ice_density,
    water_density,
    gravity,
    fluidity,
    flow_law_exponent,
):
    r"""Return the velocity, thickness, and surface elevation of an ice stream
    with linear thickness and surface profiles and a given ratio of basal drag
    to membrane stress divergence"""
    u_in, h_0, δh = velocity_in, thickness_in, thickness_change
    ρ_I, ρ_W, g = ice_density, water_density, gravity
    A, n = fluidity, flow_law_exponent

    # The thickness and the elevation of the ice base at the terminus
    h_L = h_0 - δh
    b_L = height_above_flotation - ρ_I / ρ_W * h_L

    ρ = ρ_I - ρ_W * b_L**2 / h_L**2
    δs = (1 + drag_ratio) * ρ / ρ_I * δh

    h = h_0 - δh * x / Lx
    s = b_L + h_L + δs * (1 - x / Lx)

    Z = A * (ρ * g * h_0 / 4) ** n
    q = 1 - (1 - (δh / h_0) * (x / Lx)) ** (n + 1)
    u = u_in + Z * q * Lx * (h_0 / δh) / (n + 1)

    return u, h, s


def exact_slab_solution(
    ζ,
    *,
    thickness,
    slope,
    ice_density,
    gravity,
    fluidity,
    flow_law_exponent,
):
    h, ds_dx = thickness, slope
    ρ_I, g = ice_density, gravity
    A, n = fluidity, flow_law_exponent

    # NOTE: See documentation for how to get this
    f = (1 + 4 * ds_dx**2) ** ((n + 1) / 2)

    τ = ρ_I * g * h * ds_dx     # driving stress
    φ = 1 - (1 - ζ) ** (n + 1)  # vertical shape function
    return 2 * h * A / (n + 1) * τ**n * φ / f


constants = {
    "ice_density": icepack.constants.ice_density,
    "water_density": icepack.constants.water_density,
    "flow_law_exponent": icepack.constants.glen_flow_law,
    "gravity": icepack.constants.gravity,
    "fluidity": icepack.rate_factor(T=254.15),
}


parameters = {
    "velocity_in": 100.0,
    "thickness_in": 500.0,
    "thickness_change": 100.0,
    "height_above_flotation": 10.0,
    "drag_ratio": 0.5,
}


def slab_solution_case(Nx):
    lx = 1e3
    mesh_x = firedrake.IntervalMesh(Nx, lx)
    mesh = firedrake.ExtrudedMesh(mesh_x, layers=1)
    x, ζ = firedrake.SpatialCoordinate(mesh)

    vdegree = 4
    V = firedrake.FunctionSpace(mesh, "CG", 2, vfamily="DG", vdegree=vdegree)

    H = Constant(1e2)
    s_0 = Constant(2e3)
    ds_dx = Constant(0.2)
    Lx = Constant(lx)
    s_expr = s_0 - ds_dx * x

    Q = firedrake.FunctionSpace(mesh, "CG", 1, vfamily="R", vdegree=0)
    s = firedrake.Function(Q).interpolate(s_expr)
    h = firedrake.Function(Q).interpolate(H)

    ρ_I = Constant(icepack.constants.ice_density)
    g = Constant(icepack.constants.gravity)
    n = Constant(icepack.constants.glen_flow_law)
    m = Constant(icepack.constants.weertman_sliding_law)
    A = Constant(icepack.rate_factor(272.15))

    parameters = {"thickness": H, "slope": ds_dx}
    constants = {
        "ice_density": ρ_I, "gravity": g, "flow_law_exponent": n, "fluidity": A
    }
    expr = exact_slab_solution(ζ, **parameters, **constants)
    u_b = Constant(50.0)
    u_exact = u_b + expr

    C = Constant(ρ_I * g * H * ds_dx / u_b ** (1 / m))

    dU = Constant(0.25)
    u_perturbed = 1 + dU * x / Lx * (1 - x / Lx)
    u_initial_expr = u_exact * u_perturbed
    u_initial = firedrake.Function(V).interpolate(u_initial_expr)
    U = firedrake.Function(V).interpolate(u_exact)

    opts = {"dirichlet_ids": [1, 2], "tolerance": 1e-14}
    model = icepack.models.HybridModel()
    solver = icepack.solvers.FlowSolver(model, **opts)
    u = solver.diagnostic_solve(
        velocity=u_initial,
        thickness=h,
        surface=s,
        fluidity=A,
        friction=C,
        strain_rate_min=Constant(0.0),
    )

    initial_error = firedrake.norm(u_initial - U) / firedrake.norm(U)
    relative_error = firedrake.norm(u - U) / firedrake.norm(U)
    return initial_error, relative_error


def test_slab_solution():
    nxs = [16, 24, 32, 48, 64, 72, 96, 128]
    errors = [slab_solution_case(nx) for nx in nxs]
    initial_errors, final_errors = map(np.array, zip(*errors))
    assert not np.allclose(initial_errors, 0.0, atol=1e-8)
    assert np.allclose(final_errors, 0.0, atol=1e-8)


@pytest.mark.parametrize("dim", ["xz", "xyz"])
def test_order_0(dim):
    A = Constant(constants["fluidity"])
    C = Constant(0.001)

    Nx, Ny = 64, 64
    Lx, Ly = 20e3, 20e3
    if dim == "xz":
        opts = {"dirichlet_ids": [1], "tolerance": 1e-14}
        mesh_x = firedrake.IntervalMesh(Nx, Lx)
        x = firedrake.SpatialCoordinate(mesh_x)[0]
    elif dim == "xyz":
        opts = {"dirichlet_ids": [1], "side_wall_ids": [3, 4], "tolerance": 1e-14}
        mesh_x = firedrake.RectangleMesh(Nx, Ny, Lx, Ly)
        x, y = firedrake.SpatialCoordinate(mesh_x)

    u_expr, h_expr, s_expr = exact_ssa_solution(x, Lx, **constants, **parameters)
    Q_x = firedrake.FunctionSpace(mesh_x, "CG", 2)
    h = firedrake.Function(Q_x).interpolate(h_expr)
    s = firedrake.Function(Q_x).interpolate(s_expr)
    if dim == "xz":
        u0 = firedrake.Function(Q_x).interpolate(u_expr)
    elif dim == "xyz":
        V_x = firedrake.VectorFunctionSpace(mesh_x, "CG", 2)
        u0 = firedrake.Function(V_x).interpolate(as_vector((u_expr, 0)))

    model_x = icepack.models.IceStream()
    solver_x = icepack.solvers.FlowSolver(model_x, **opts)
    u_x = solver_x.diagnostic_solve(
        velocity=u0,
        thickness=h,
        surface=s,
        fluidity=A,
        friction=C,
        strain_rate_min=Constant(0.0),
    )

    mesh = firedrake.ExtrudedMesh(mesh_x, layers=1)
    x = firedrake.SpatialCoordinate(mesh)[0]
    u_expr, h_expr, s_expr = exact_ssa_solution(x, Lx, **constants, **parameters)
    if dim == "xz":
        V_xz = firedrake.FunctionSpace(mesh, "CG", 2, vfamily="GL", vdegree=0)
        u0 = firedrake.Function(V_xz).interpolate(u_expr)
    elif dim == "xyz":
        V_xz = firedrake.VectorFunctionSpace(
            mesh, "CG", 2, vfamily="GL", vdegree=0, dim=2
        )
        u0 = firedrake.Function(V_xz).interpolate(as_vector((u_expr, 0)))
    Q_xz = firedrake.FunctionSpace(mesh, "CG", 2, vfamily="DG", vdegree=0)
    h = firedrake.Function(Q_xz).interpolate(h_expr)
    s = firedrake.Function(Q_xz).interpolate(s_expr)

    model_xz = icepack.models.HybridModel()
    solver_xz = icepack.solvers.FlowSolver(model_xz, **opts)
    u_xz = solver_xz.diagnostic_solve(
        velocity=u0,
        thickness=h,
        surface=s,
        fluidity=A,
        friction=C,
        strain_rate_min=Constant(0.0),
    )

    U_x, U_xz = u_x.dat.data_ro, u_xz.dat.data_ro
    assert np.linalg.norm(U_xz - U_x) / np.linalg.norm(U_x) < 1e-2


def test_sia_limit():
    Nx = 32
    Lx = 20e3
    h0, dh = 500.0, 100.0
    mesh_x = firedrake.IntervalMesh(Nx, Lx)
    x, = firedrake.SpatialCoordinate(mesh_x)

    Q_x = firedrake.FunctionSpace(mesh_x, "CG", 2)
    h = firedrake.Function(Q_x).interpolate(h0 - dh * x / Lx)
    s0 = Constant(h0 / 2)
    δs = Constant((h0 - dh) / 2)
    s = firedrake.Function(Q_x).interpolate(s0 - δs * x / Lx)

    # Compute the SIA solution
    V_x = firedrake.FunctionSpace(mesh_x, "CG", 2)
    p = ρ_I * g * h
    A = Constant(icepack.rate_factor(273.0))
    u_expr = 2 * A / (n + 2) * p**n * h * (δs / Lx)**n
    u0 = firedrake.Function(V_x).interpolate(u_expr)

    def penalty(**kwargs):
        u = kwargs["velocity"]
        h = kwargs["thickness"]
        λ = Constant(0.0)
        return 0.5 * λ*2 * inner(grad(u), grad(u))

    sia_model = icepack.models.ShallowIce(penalty=penalty)
    sia_opts = {
        "dirichlet_ids": [1],
        "diagnostic_solver_parameters": {"snes_rtol": 1e-6},
    }
    sia_solver = icepack.solvers.FlowSolver(sia_model, **sia_opts)
    u_sia = sia_solver.diagnostic_solve(
        velocity=u0, thickness=h, surface=s, fluidity=A
    )

    mesh = firedrake.ExtrudedMesh(mesh_x, layers=1)
    x, ζ = firedrake.SpatialCoordinate(mesh)
    Q_xz = firedrake.FunctionSpace(mesh, "CG", 2, vfamily="R", vdegree=0)
    h = firedrake.Function(Q_xz).interpolate(h0 - dh * x / Lx)
    s = firedrake.Function(Q_xz).interpolate(s0 - δs * x / Lx)

    V_xz = firedrake.FunctionSpace(mesh, "CG", 2, vfamily="GL", vdegree=4)
    p = ρ_I * g * h
    u_expr = 2 * A / (n + 2) * p**n * h * (δs / Lx)**n
    u0 = firedrake.Function(V_xz).interpolate(u_expr)

    # Make the friction coefficient very large and compute the hybrid model
    # solution
    f = Constant(100.0)
    expr = f * (h * A) ** (-1 / n)
    C = firedrake.Function(Q_xz).interpolate(expr)
    model = icepack.models.HybridModel()
    opts = {"dirichlet_ids": [1, 2]}
    solver = icepack.solvers.FlowSolver(model, **opts)
    u = solver.diagnostic_solve(
        velocity=u0,
        thickness=h,
        surface=s,
        fluidity=A,
        friction=C,
        strain_rate_min=Constant(0.0),
    )
    u_avg = icepack.depth_average(u)

    # Check that the relative error isn't too large
    assert firedrake.norm(u_sia - u_avg) / firedrake.norm(u_sia) < 0.1


@pytest.mark.parametrize("dim", ["xz", "xyz"])
def test_diagnostic_solver(dim):
    Nx, Ny, Nz = 32, 32, 32
    Lx, Ly = 20e3, 20e3
    if dim == "xz":
        opts = {"dirichlet_ids": [1], "tol": 1e-12}
        mesh_x = firedrake.IntervalMesh(Nx, Lx)
        mesh = firedrake.ExtrudedMesh(mesh_x, layers=1)
        x, ζ = firedrake.SpatialCoordinate(mesh)
        xs = np.array([(Lx / 2, k / Nz) for k in range(Nz + 1)])
    elif dim == "xyz":
        opts = {"dirichlet_ids": [1, 3, 4], "tol": 1e-12}
        mesh_x = firedrake.RectangleMesh(Nx, Ny, Lx, Ly)
        mesh = firedrake.ExtrudedMesh(mesh_x, layers=1)
        x, y, ζ = firedrake.SpatialCoordinate(mesh)
        xs = np.array([(Lx / 2, Ly / 2, k / Nz) for k in range(Nz + 1)])

    u_exact, h_expr, s_expr = exact_ssa_solution(x, Lx, **constants, **parameters)
    u_expr = (0.95 + 0.05 * ζ) * u_exact
    if dim == "xyz":
        u_expr = as_vector((u_expr, 0))

    Q = firedrake.FunctionSpace(mesh, "CG", 2, vfamily="DG", vdegree=0)

    h = firedrake.Function(Q).interpolate(h_expr)
    s = firedrake.Function(Q).interpolate(s_expr)

    A = Constant(constants["fluidity"])
    C = Constant(0.001)

    model = icepack.models.HybridModel()

    max_degree = 5
    us = np.zeros((max_degree + 1, Nz + 1))
    for vdegree in range(max_degree, 0, -1):
        solver = icepack.solvers.FlowSolver(model, **opts)
        if dim == "xz":
            V = firedrake.FunctionSpace(mesh, "CG", 2, vfamily="DG", vdegree=vdegree)
            V0 = firedrake.FunctionSpace(mesh, "CG", 2, vfamily="DG", vdegree=0)
        elif dim == "xyz":
            V = firedrake.VectorFunctionSpace(
                mesh, "CG", 2, vfamily="DG", vdegree=vdegree, dim=2
            )
            V0 = firedrake.VectorFunctionSpace(
                mesh, "CG", 2, vfamily="DG", vdegree=0, dim=2
            )

        u0 = firedrake.Function(V).interpolate(u_expr)
        u = solver.diagnostic_solve(
            velocity=u0, thickness=h, surface=s, fluidity=A, friction=C
        )

        depth_avg_u = firedrake.project(u, V0)
        shear_u = firedrake.project(u - depth_avg_u, V)
        assert icepack.norm(shear_u, norm_type="Linfty") > 1e-2

        us_center = np.array(u.at(xs, tolerance=1e-6))
        if dim == "xz":
            us[vdegree, :] = us_center
        elif dim == "xyz":
            us[vdegree, :] = np.sqrt(np.sum(us_center**2, 1))

        norm = np.linalg.norm(us[max_degree, :])
        error = np.linalg.norm(us[vdegree, :] - us[max_degree, :]) / norm
        print(error, flush=True)
        assert error < 1e-2


def test_diagnostic_solver_side_friction():
    Nx, Nz = 32, 32
    Lx = 20e3
    opts = {"dirichlet_ids": [1], "tol": 1e-12}
    mesh_x = firedrake.IntervalMesh(Nx, Lx)
    mesh = firedrake.ExtrudedMesh(mesh_x, layers=1)
    x, ζ = firedrake.SpatialCoordinate(mesh)
    u_exact, h_expr, s_expr = exact_ssa_solution(x, Lx, **constants, **parameters)
    u_expr = (0.95 + 0.05 * ζ) * u_exact

    Q = firedrake.FunctionSpace(mesh, "CG", 2, vfamily="DG", vdegree=0)

    h = firedrake.Function(Q).interpolate(h_expr)
    s = firedrake.Function(Q).interpolate(s_expr)

    A = Constant(constants["fluidity"])
    C = Constant(0.001)

    model = icepack.models.HybridModel()

    vdegree = 2
    solver = icepack.solvers.FlowSolver(model, **opts)
    solver_cs = icepack.solvers.FlowSolver(model, **opts)
    V = firedrake.FunctionSpace(mesh, "CG", 2, vfamily="DG", vdegree=vdegree)
    V0 = firedrake.FunctionSpace(mesh, "CG", 2, vfamily="DG", vdegree=0)

    u0 = firedrake.Function(V).interpolate(u_expr)

    u = solver.diagnostic_solve(
        velocity=u0, thickness=h, surface=s, fluidity=A, friction=C
    )

    Cs = Constant(1.0e-7)
    u_cs = solver_cs.diagnostic_solve(
        velocity=u0, thickness=h, surface=s, fluidity=A, friction=C, side_friction=Cs
    )

    depth_avg_u = firedrake.project(u, V0)
    depth_avg_u_cs = firedrake.project(u_cs, V0)

    xs = np.array([(Lx / 2, k / Nz) for k in range(Nz + 1)])
    us_center = np.array(u.at(xs, tolerance=1e-6))
    us_cs_center = np.array(u_cs.at(xs, tolerance=1e-6))

    # Faster w/o sidewall drag
    assert icepack.norm(depth_avg_u, norm_type="Linfty") > icepack.norm(
        depth_avg_u_cs, norm_type="Linfty"
    )

    # More internal deformation w/o sidewall drag, not just more sliding
    assert (us_center[-1] - us_center[0]) > (us_cs_center[-1] - us_cs_center[0])
