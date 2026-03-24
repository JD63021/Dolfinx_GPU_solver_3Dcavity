#!/usr/bin/env python3
"""
3D lid-driven cavity in DOLFINx using an assembled IPCS/projection scheme,
with simple rolling checkpoint/restart.

Example run:
mpirun -n 1 python3 cavity3d_ipcs_p2p1_dolfinx_checkpoint.py   --gpu --nx 48 --ny 48 --nz 48 --re 2000 --cfl 0.2 --t-end 200   --write-every 10   --checkpoint-every 50   --checkpoint-dir checkpoints_cavity3d_ipcs   --amg hypre --monitor  -u1_ksp_type cg -u1_pc_type jacobi   -p_ksp_type  cg -p_pc_type  hypre -p_pc_hypre_type  jacobi   -u2_ksp_type cg -u2_pc_type jacobi

- Taylor-Hood: P2 velocity, P1 pressure
- Explicit convection with old velocity u^n
- Implicit diffusion in tentative velocity step
- Incremental pressure correction
- Uniform unit-cube cavity
- Lid is the plane y = 1 moving in +x direction
- VTK output of velocity every N steps (velocity interpolated to CG1 for robust output)
- PETSc KSP/PC prefixes:
    u1_ : tentative velocity solve
    p_  : pressure Poisson solve
    u2_ : velocity correction solve

This follows the same working structure as the user's current working script:
- RHS assembly is performed into explicit CPU PETSc Vecs
- CPU RHS is copied into solve vectors compatible with the (possibly CUDA-converted) operators
- solved vectors are copied back to explicit CPU Vecs before updating DOLFINx Functions

Checkpointing:
- A rolling checkpoint is written to checkpoint_dir every checkpoint_every steps
- Restart reads the latest checkpoint and resumes from that state
- Checkpoints store local rank arrays for u_n and p_n, so restart requires the same MPI size
  and the same mesh/discretization settings.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path


def parse_args(argv: list[str]) -> tuple[argparse.Namespace, list[str]]:
    parser = argparse.ArgumentParser(description="3D cavity IPCS P2-P1 in DOLFINx with checkpointing")
    parser.add_argument("--nx", type=int, default=8, help="elements in x")
    parser.add_argument("--ny", type=int, default=8, help="elements in y")
    parser.add_argument("--nz", type=int, default=8, help="elements in z")
    parser.add_argument("--re", type=float, default=100.0, help="Reynolds number")
    parser.add_argument("--u-lid", type=float, default=1.0, help="lid speed")
    parser.add_argument("--cfl", type=float, default=0.4, help="CFL for dt = CFL*h/U_lid")
    parser.add_argument("--t-end", type=float, default=10.0, help="final time")
    parser.add_argument("--write-every", type=int, default=10, help="write output every N steps")
    parser.add_argument("--outdir", type=str, default="results_cavity3d_ipcs2", help="output directory")
    parser.add_argument(
        "--amg",
        choices=["gamg", "hypre"],
        default="gamg",
        help="default AMG for u1/p/u2 (can still override with PETSc options)",
    )
    parser.add_argument("--gpu", action="store_true", help="convert PETSc matrices/vectors to CUDA types")
    parser.add_argument("--monitor", action="store_true", help="print per-step diagnostics on rank 0")
    parser.add_argument("--checkpoint-every", type=int, default=50, help="write rolling checkpoint every N steps (<=0 disables)")
    parser.add_argument("--checkpoint-dir", type=str, default="checkpoints_cavity3d_ipcs2", help="checkpoint directory")
    parser.add_argument("--restart", action="store_true", help="restart from latest checkpoint in checkpoint-dir")
    args, petsc_args = parser.parse_known_args(argv)
    return args, petsc_args


args, petsc_args = parse_args(sys.argv[1:])

# Let PETSc see only PETSc options.
import petsc4py
petsc4py.init([sys.argv[0]] + petsc_args)
from petsc4py import PETSc

import numpy as np
from mpi4py import MPI
import ufl
import dolfinx
from dolfinx import fem, io, mesh
from dolfinx.fem.petsc import assemble_matrix, assemble_vector, apply_lifting, set_bc


comm = MPI.COMM_WORLD
rank = comm.rank
size = comm.size

dtype = dolfinx.default_scalar_type
real_type = np.real(dtype(0)).dtype


def print0(*msg):
    if rank == 0:
        print(*msg, flush=True)


def gpu_mat_type() -> str:
    return PETSc.Mat.Type.SEQAIJCUSPARSE if size == 1 else PETSc.Mat.Type.MPIAIJCUSPARSE


def maybe_convert_mat(A: PETSc.Mat, use_gpu: bool) -> PETSc.Mat:
    return A.convert(gpu_mat_type()) if use_gpu else A


def create_cpu_vec_for_rows(A: PETSc.Mat) -> PETSc.Vec:
    m, _ = A.getLocalSize()
    M, _ = A.getSize()
    v = PETSc.Vec().create(comm)
    v.setSizes((m, M))
    v.setType(PETSc.Vec.Type.SEQ if size == 1 else PETSc.Vec.Type.MPI)
    v.setUp()
    return v


def build_ksp(A: PETSc.Mat, prefix: str, amg: str) -> PETSc.KSP:
    ksp = PETSc.KSP().create(comm)
    ksp.setOptionsPrefix(prefix)
    ksp.setOperators(A)
    ksp.setType("cg")
    pc = ksp.getPC()
    if amg == "hypre":
        pc.setType("hypre")
        pc.setHYPREType("boomeramg")
    else:
        pc.setType("gamg")
    ksp.setFromOptions()
    return ksp


def update_function_from_cpu_petsc_vec(x_sol_cpu: PETSc.Vec, f: fem.Function) -> None:
    imap = f.function_space.dofmap.index_map
    bs = f.function_space.dofmap.index_map_bs
    n_owned = imap.size_local * bs
    f.x.array[:n_owned] = x_sol_cpu.array_r[:n_owned]
    f.x.scatter_forward()


def assemble_rhs_cpu(L_form, a_form, bcs, b_cpu: PETSc.Vec) -> None:
    with b_cpu.localForm() as loc:
        loc.set(0.0)
    assemble_vector(b_cpu, L_form)
    apply_lifting(b_cpu, [a_form], [bcs])
    b_cpu.ghostUpdate(addv=PETSc.InsertMode.ADD_VALUES, mode=PETSc.ScatterMode.REVERSE)
    set_bc(b_cpu, bcs)


def copy_vec(src: PETSc.Vec, dst: PETSc.Vec) -> None:
    src.copy(result=dst)


nu_val = args.u_lid / args.re
hx = 1.0 / args.nx
hy = 1.0 / args.ny
hz = 1.0 / args.nz
h = min(hx, hy, hz)
dt_base = args.cfl * h / args.u_lid

nsteps = int(np.floor(args.t_end / dt_base + 1e-14))
remaining = args.t_end - nsteps * dt_base
if remaining > 1e-14:
    nsteps += 1

print0("=" * 78)
print0("DOLFINx IPCS cavity: 3D P2-P1, explicit convection, assembled PETSc")
print0("=" * 78)
print0(f"MPI size      : {size}")
print0(f"dolfinx       : {dolfinx.__version__}")
print0(f"petsc4py      : {petsc4py.__version__}")
print0(f"PETSc version : {PETSc.Sys.getVersion()}")
print0(f"nx, ny, nz    : {args.nx}, {args.ny}, {args.nz}")
print0(f"Re            : {args.re}")
print0(f"nu            : {nu_val}")
print0(f"U_lid         : {args.u_lid}")
print0(f"CFL           : {args.cfl}")
print0(f"dt(base)      : {dt_base}")
print0(f"t_end         : {args.t_end}")
print0(f"nsteps        : {nsteps}")
print0(f"write_every   : {args.write_every}")
print0(f"default AMG   : {args.amg}")
print0(f"GPU requested : {args.gpu}")
print0(f"checkpoint_every : {args.checkpoint_every}")
print0(f"checkpoint_dir   : {args.checkpoint_dir}")
print0(f"restart          : {args.restart}")
if args.gpu:
    try:
        dev = PETSc.Device().create()
        print0(f"PETSc device  : type={dev.getDeviceType()} id={dev.getDeviceId()}")
    except Exception as exc:
        print0(f"PETSc device  : unavailable ({exc})")
print0("=" * 78)

msh = mesh.create_unit_cube(
    comm, args.nx, args.ny, args.nz, cell_type=mesh.CellType.tetrahedron, dtype=real_type
)
tdim = msh.topology.dim
fdim = tdim - 1
msh.topology.create_connectivity(fdim, tdim)

V = fem.functionspace(msh, ("Lagrange", 2, (msh.geometry.dim,)))
Q = fem.functionspace(msh, ("Lagrange", 1))
Vout = fem.functionspace(msh, ("Lagrange", 1, (msh.geometry.dim,)))


# Lid = top plane y=1 moving in +x

def on_top(x):
    return np.isclose(x[1], 1.0)


def on_bottom(x):
    return np.isclose(x[1], 0.0)


def on_left(x):
    return np.isclose(x[0], 0.0)


def on_right(x):
    return np.isclose(x[0], 1.0)


def on_front(x):
    return np.isclose(x[2], 0.0)


def on_back(x):
    return np.isclose(x[2], 1.0)


facets_top = mesh.locate_entities_boundary(msh, fdim, on_top)
facets_bot = mesh.locate_entities_boundary(msh, fdim, on_bottom)
facets_lft = mesh.locate_entities_boundary(msh, fdim, on_left)
facets_rgt = mesh.locate_entities_boundary(msh, fdim, on_right)
facets_fnt = mesh.locate_entities_boundary(msh, fdim, on_front)
facets_bck = mesh.locate_entities_boundary(msh, fdim, on_back)

u_zero = fem.Function(V, dtype=dtype)
u_zero.x.array[:] = 0.0

u_lid = fem.Function(V, dtype=dtype)
u_lid.interpolate(
    lambda x: np.vstack(
        (
            args.u_lid * np.ones(x.shape[1]),
            np.zeros(x.shape[1]),
            np.zeros(x.shape[1]),
        )
    )
)

dofs_top = fem.locate_dofs_topological(V, fdim, facets_top)
dofs_walls = np.unique(
    np.hstack(
        [
            fem.locate_dofs_topological(V, fdim, facets_bot),
            fem.locate_dofs_topological(V, fdim, facets_lft),
            fem.locate_dofs_topological(V, fdim, facets_rgt),
            fem.locate_dofs_topological(V, fdim, facets_fnt),
            fem.locate_dofs_topological(V, fdim, facets_bck),
        ]
    )
)

bc_walls = fem.dirichletbc(u_zero, dofs_walls)
bc_lid = fem.dirichletbc(u_lid, dofs_top)
bcs_u = [bc_walls, bc_lid]


def corner000(x):
    return np.isclose(x[0], 0.0) & np.isclose(x[1], 0.0) & np.isclose(x[2], 0.0)


p_zero = fem.Function(Q, dtype=dtype)
p_zero.x.array[:] = 0.0
dofs_p0 = fem.locate_dofs_geometrical(Q, corner000)
bc_p = fem.dirichletbc(p_zero, dofs_p0)
bcs_p = [bc_p]

dt = fem.Constant(msh, dtype(dt_base))
nu = fem.Constant(msh, dtype(nu_val))

u_n = fem.Function(V, dtype=dtype)
u_n.name = "u"
u_star = fem.Function(V, dtype=dtype)
u_star.name = "u_star"
u_np1 = fem.Function(V, dtype=dtype)
u_np1.name = "u"

p_n = fem.Function(Q, dtype=dtype)
p_n.name = "p"
p_np1 = fem.Function(Q, dtype=dtype)
p_np1.name = "p"

u_n.x.array[:] = 0.0
for bc in bcs_u:
    bc.set(u_n.x.array, alpha=1.0)
u_n.x.scatter_forward()

u_star.x.array[:] = u_n.x.array
u_star.x.scatter_forward()

u_np1.x.array[:] = u_n.x.array
u_np1.x.scatter_forward()

p_n.x.array[:] = 0.0
p_n.x.scatter_forward()

p_np1.x.array[:] = 0.0
p_np1.x.scatter_forward()

u_vis = fem.Function(Vout, dtype=dtype)
u_vis.name = "u"
u_vis.interpolate(u_n)

u = ufl.TrialFunction(V)
v = ufl.TestFunction(V)
p = ufl.TrialFunction(Q)
q = ufl.TestFunction(Q)

conv_n = ufl.grad(u_n) * u_n

a1 = ufl.inner(u, v) * ufl.dx + dt * nu * ufl.inner(ufl.grad(u), ufl.grad(v)) * ufl.dx
L1 = (
    ufl.inner(u_n, v) * ufl.dx
    - dt * ufl.inner(conv_n, v) * ufl.dx
    + dt * ufl.inner(p_n, ufl.div(v)) * ufl.dx
)

a2 = ufl.inner(ufl.grad(p), ufl.grad(q)) * ufl.dx
L2 = ufl.inner(ufl.grad(p_n), ufl.grad(q)) * ufl.dx - (1.0 / dt) * ufl.inner(ufl.div(u_star), q) * ufl.dx

a3 = ufl.inner(u, v) * ufl.dx
L3 = ufl.inner(u_star, v) * ufl.dx - dt * ufl.inner(ufl.grad(p_np1 - p_n), v) * ufl.dx

a1_form = fem.form(a1, dtype=dtype)
L1_form = fem.form(L1, dtype=dtype)
a2_form = fem.form(a2, dtype=dtype)
L2_form = fem.form(L2, dtype=dtype)
a3_form = fem.form(a3, dtype=dtype)
L3_form = fem.form(L3, dtype=dtype)


def assemble_A1_cpu() -> PETSc.Mat:
    A = assemble_matrix(a1_form, bcs=bcs_u)
    A.assemble()
    return A


def assemble_A_const_cpu(a_form, bcs) -> PETSc.Mat:
    A = assemble_matrix(a_form, bcs=bcs)
    A.assemble()
    return A


A1_cpu = assemble_A1_cpu()
A2_cpu = assemble_A_const_cpu(a2_form, bcs_p)
A3_cpu = assemble_A_const_cpu(a3_form, bcs_u)

A1 = maybe_convert_mat(A1_cpu, args.gpu)
A2 = maybe_convert_mat(A2_cpu, args.gpu)
A3 = maybe_convert_mat(A3_cpu, args.gpu)

print0(f"A1_cpu/A1 types : {A1_cpu.getType()} / {A1.getType()}")
print0(f"A2_cpu/A2 types : {A2_cpu.getType()} / {A2.getType()}")
print0(f"A3_cpu/A3 types : {A3_cpu.getType()} / {A3.getType()}")

ksp_u1 = build_ksp(A1, "u1_", args.amg)
ksp_p = build_ksp(A2, "p_", args.amg)
ksp_u2 = build_ksp(A3, "u2_", args.amg)

# Explicit CPU assembly vectors
b1_cpu = create_cpu_vec_for_rows(A1_cpu)
b2_cpu = create_cpu_vec_for_rows(A2_cpu)
b3_cpu = create_cpu_vec_for_rows(A3_cpu)

x1_cpu = create_cpu_vec_for_rows(A1_cpu)
x2_cpu = create_cpu_vec_for_rows(A2_cpu)
x3_cpu = create_cpu_vec_for_rows(A3_cpu)

# Solve vectors compatible with possibly converted matrices
b1 = A1.createVecRight()
x1 = A1.createVecRight()
b2 = A2.createVecRight()
x2 = A2.createVecRight()
b3 = A3.createVecRight()
x3 = A3.createVecRight()

print0(f"b1_cpu/b1 types : {b1_cpu.getType()} / {b1.getType()}")
print0(f"x1_cpu/x1 types : {x1_cpu.getType()} / {x1.getType()}")

outdir = Path(args.outdir)
outdir.mkdir(parents=True, exist_ok=True)
vtk = io.VTKFile(comm, str(outdir / "u.pvd"), "w")
vtk.write_mesh(msh)


def write_velocity(t: float) -> None:
    u_vis.interpolate(u_n)
    vtk.write_function(u_vis, t)


ckpt_dir = Path(args.checkpoint_dir)
if rank == 0:
    ckpt_dir.mkdir(parents=True, exist_ok=True)
comm.barrier()
ckpt_meta = ckpt_dir / "latest.json"


def checkpoint_payload(step: int, t: float) -> dict:
    return {
        "version": 1,
        "step": int(step),
        "time": float(t),
        "mpi_size": int(size),
        "nx": int(args.nx),
        "ny": int(args.ny),
        "nz": int(args.nz),
        "re": float(args.re),
        "u_lid": float(args.u_lid),
        "cfl": float(args.cfl),
        "dt_base": float(dt_base),
        "velocity_local_size": int(u_n.x.array.shape[0]),
        "pressure_local_size": int(p_n.x.array.shape[0]),
    }


def save_checkpoint(step: int, t: float) -> None:
    rank_file = ckpt_dir / f"state_rank{rank:04d}.npz"
    np.savez_compressed(
        rank_file,
        step=np.array(step, dtype=np.int64),
        time=np.array(t, dtype=np.float64),
        u_n=u_n.x.array.copy(),
        p_n=p_n.x.array.copy(),
    )
    comm.barrier()
    if rank == 0:
        with ckpt_meta.open("w", encoding="utf-8") as fh:
            json.dump(checkpoint_payload(step, t), fh, indent=2)
    comm.barrier()


def load_checkpoint() -> tuple[int, float]:
    if not ckpt_meta.exists():
        raise FileNotFoundError(f"Checkpoint metadata not found: {ckpt_meta}")
    with ckpt_meta.open("r", encoding="utf-8") as fh:
        meta = json.load(fh)

    expected = {
        "mpi_size": size,
        "nx": args.nx,
        "ny": args.ny,
        "nz": args.nz,
    }
    for key, val in expected.items():
        if int(meta[key]) != int(val):
            raise RuntimeError(f"Checkpoint mismatch for {key}: file has {meta[key]}, run expects {val}")

    rank_file = ckpt_dir / f"state_rank{rank:04d}.npz"
    if not rank_file.exists():
        raise FileNotFoundError(f"Checkpoint file for rank {rank} not found: {rank_file}")

    data = np.load(rank_file)
    u_arr = data["u_n"]
    p_arr = data["p_n"]

    if u_arr.shape != u_n.x.array.shape:
        raise RuntimeError(
            f"Velocity checkpoint shape mismatch on rank {rank}: file {u_arr.shape}, current {u_n.x.array.shape}"
        )
    if p_arr.shape != p_n.x.array.shape:
        raise RuntimeError(
            f"Pressure checkpoint shape mismatch on rank {rank}: file {p_arr.shape}, current {p_n.x.array.shape}"
        )

    u_n.x.array[:] = u_arr
    u_n.x.scatter_forward()
    u_star.x.array[:] = u_arr
    u_star.x.scatter_forward()
    u_np1.x.array[:] = u_arr
    u_np1.x.scatter_forward()

    p_n.x.array[:] = p_arr
    p_n.x.scatter_forward()
    p_np1.x.array[:] = p_arr
    p_np1.x.scatter_forward()

    step = int(meta["step"])
    t = float(meta["time"])
    return step, t


def divergence_l2(u_fun: fem.Function) -> float:
    val_local = fem.assemble_scalar(
        fem.form(ufl.inner(ufl.div(u_fun), ufl.div(u_fun)) * ufl.dx, dtype=dtype)
    )
    return float(np.sqrt(comm.allreduce(val_local, op=MPI.SUM)))


start_step = 0
t = 0.0
if args.restart:
    start_step, t = load_checkpoint()
    print0(f"Restarted from checkpoint: step={start_step}, time={t}")

write_velocity(t)
if not args.restart and args.checkpoint_every > 0:
    save_checkpoint(start_step, t)

for step in range(start_step + 1, nsteps + 1):
    dt_step = min(dt_base, args.t_end - t)
    if dt_step <= 1e-14:
        break

    if abs(float(dt.value) - dt_step) > 1e-14:
        dt.value = dtype(dt_step)

        A1.destroy()
        ksp_u1.destroy()
        b1_cpu.destroy()
        b1.destroy()
        x1.destroy()
        x1_cpu.destroy()
        A1_cpu.destroy()

        A1_cpu = assemble_A1_cpu()
        A1 = maybe_convert_mat(A1_cpu, args.gpu)
        ksp_u1 = build_ksp(A1, "u1_", args.amg)

        b1_cpu = create_cpu_vec_for_rows(A1_cpu)
        x1_cpu = create_cpu_vec_for_rows(A1_cpu)
        b1 = A1.createVecRight()
        x1 = A1.createVecRight()

    t += dt_step

    # Step 1: tentative velocity
    assemble_rhs_cpu(L1_form, a1_form, bcs_u, b1_cpu)
    copy_vec(b1_cpu, b1)
    ksp_u1.solve(b1, x1)
    copy_vec(x1, x1_cpu)
    update_function_from_cpu_petsc_vec(x1_cpu, u_star)
    for bc in bcs_u:
        bc.set(u_star.x.array, alpha=1.0)
    u_star.x.scatter_forward()

    # Step 2: pressure Poisson
    assemble_rhs_cpu(L2_form, a2_form, bcs_p, b2_cpu)
    copy_vec(b2_cpu, b2)
    ksp_p.solve(b2, x2)
    copy_vec(x2, x2_cpu)
    update_function_from_cpu_petsc_vec(x2_cpu, p_np1)
    for bc in bcs_p:
        bc.set(p_np1.x.array, alpha=1.0)
    p_np1.x.scatter_forward()

    # Step 3: velocity correction
    assemble_rhs_cpu(L3_form, a3_form, bcs_u, b3_cpu)
    copy_vec(b3_cpu, b3)
    ksp_u2.solve(b3, x3)
    copy_vec(x3, x3_cpu)
    update_function_from_cpu_petsc_vec(x3_cpu, u_np1)
    for bc in bcs_u:
        bc.set(u_np1.x.array, alpha=1.0)
    u_np1.x.scatter_forward()

    if args.monitor:
        divn = divergence_l2(u_np1)
        umax = comm.allreduce(float(np.max(np.abs(u_np1.x.array))), op=MPI.MAX)
        print0(
            f"step={step:5d} t={t:9.5f} "
            f"its(u1,p,u2)=({ksp_u1.getIterationNumber():3d},"
            f"{ksp_p.getIterationNumber():3d},{ksp_u2.getIterationNumber():3d}) "
            f"||div u||={divn:.3e} max|u|={umax:.3e}"
        )

    u_n.x.array[:] = u_np1.x.array
    u_n.x.scatter_forward()
    p_n.x.array[:] = p_np1.x.array
    p_n.x.scatter_forward()

    if step % args.write_every == 0 or abs(t - args.t_end) < 1e-12:
        write_velocity(t)

    if args.checkpoint_every > 0 and (step % args.checkpoint_every == 0 or abs(t - args.t_end) < 1e-12):
        save_checkpoint(step, t)

vtk.close()

print0("=" * 78)
print0("Done.")
print0(f"Final time        : {t}")
print0(f"Final A1 type     : {A1.getType()}")
print0(f"Final A2 type     : {A2.getType()}")
print0(f"Final A3 type     : {A3.getType()}")
print0(f"KSP types         : u1={ksp_u1.getType()}, p={ksp_p.getType()}, u2={ksp_u2.getType()}")
print0(f"PC types          : u1={ksp_u1.getPC().getType()}, p={ksp_p.getPC().getType()}, u2={ksp_u2.getPC().getType()}")
print0(f"Output            : {outdir / 'u.pvd'}")
print0(f"Checkpoint meta   : {ckpt_meta}")
print0("=" * 78)

A1.destroy()
A2.destroy()
A3.destroy()
A1_cpu.destroy()
A2_cpu.destroy()
A3_cpu.destroy()
ksp_u1.destroy()
ksp_p.destroy()
ksp_u2.destroy()
b1_cpu.destroy()
b2_cpu.destroy()
b3_cpu.destroy()
x1_cpu.destroy()
x2_cpu.destroy()
x3_cpu.destroy()
b1.destroy()
x1.destroy()
b2.destroy()
x2.destroy()
b3.destroy()
x3.destroy()
