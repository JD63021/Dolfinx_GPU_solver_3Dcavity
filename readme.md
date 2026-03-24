3D Lid-Driven Cavity in DOLFINx
P2–P1 IPCS / Projection Scheme
Optional PETSc CUDA Solve Path
Rolling Checkpoint / Restart

Overview

This repository contains a 3D lid-driven cavity solver written in DOLFINx using an assembled IPCS / projection scheme.

The current script is:

cavity3d_ipcs_p2p1_dolfinx_checkpoint.py

The solver uses:

* Taylor–Hood P2–P1 elements
* explicit convection with old velocity
* implicit diffusion in the tentative velocity step
* incremental pressure correction
* PETSc linear solvers with optional CUDA sparse matrix / vector conversion
* rolling checkpoint / restart
* ParaView output through VTK

This is a practical CPU-assembly + GPU-solve workflow.

Main Features

* 3D lid-driven cavity on the unit cube
* Velocity space: continuous Lagrange P2
* Pressure space: continuous Lagrange P1
* Assembled IPCS / projection formulation
* Explicit convection
* Implicit viscous term in the tentative velocity solve
* Pressure Poisson solve
* Velocity correction solve
* Optional PETSc GPU conversion
* Rolling checkpoint / restart
* VTK output for ParaView

Physical Setup

* Domain: unit cube [0,1]^3
* Lid plane: y = 1
* Lid velocity: in +x direction
* Other walls: no-slip
* Pressure: pinned at one corner to remove nullspace
* Time step:
  dt = CFL * h / U_lid

Numerical Discretization

* Velocity: P2
* Pressure: P1
* Time integration: projection / IPCS style
* Convection: explicit using u^n
* Diffusion: implicit in the tentative step

PETSc solver prefixes:

* u1_ : tentative velocity solve
* p_  : pressure Poisson solve
* u2_ : velocity correction solve

Recommended memory-efficient PETSc configuration on a single GPU:

* u1: CG + Jacobi
* p : CG + hypre BoomerAMG
* u2: CG + Jacobi

This avoids building AMG hierarchies for all three systems and helps larger 3D runs fit on a 12 GB GPU.

Requirements

This script was built in a custom source-based DOLFINx + PETSc environment.

Minimum components:

* Python virtual environment
* DOLFINx built from source
* petsc4py
* PETSc built from source with CUDA enabled
* hypre enabled in PETSc
* shared libraries enabled

PETSc Build Requirements

A working PETSc build should include:

* CUDA support
* hypre
* METIS / ParMETIS
* petsc4py support

Typical PETSc configure options looked like:

./configure 
PETSC_ARCH=arch-linux-cuda-opt 
--with-debugging=0 
--with-shared-libraries=1 
--with-cuda=1 
--with-cudac=/usr/local/cuda-12.2/bin/nvcc 
--download-f2cblaslapack=1 
--download-hypre=1 
--download-metis=1 
--download-parmetis=1 
--with-mpi=1

Then petsc4py was installed against that PETSc build.

Python / venv Requirements

A working virtual environment should contain at least:

* numpy
* mpi4py
* petsc4py
* dolfinx
* ufl
* basix
* ffcx

Environment Setup

Before running, activate the virtual environment and export the PETSc / DOLFINx library paths.

Example:

source ~/venvs/dolfinx-cuda/bin/activate

export PREFIX=$HOME/fenicsx-prefix
export PETSC_DIR=~/src/petsc
export PETSC_ARCH=arch-linux-cuda-opt
export PYTHONPATH=$PETSC_DIR/$PETSC_ARCH/lib:${PYTHONPATH:-}
export LD_LIBRARY_PATH=$PREFIX/lib:$PETSC_DIR/$PETSC_ARCH/lib:${LD_LIBRARY_PATH:-}

For a workstation GPU run with non-GPU-aware MPI:

export PETSC_OPTIONS="-use_gpu_aware_mpi 0"

Example Runs

1. Small 3D test

mpirun -n 1 python3 cavity3d_ipcs_p2p1_dolfinx_checkpoint.py 
--gpu --nx 8 --ny 8 --nz 8 
--re 100 --cfl 0.4 --t-end 10 
--write-every 10 
--checkpoint-every 50 
--checkpoint-dir checkpoints_cavity3d_ipcs 
--amg hypre --monitor 
-u1_ksp_type cg -u1_pc_type jacobi 
-p_ksp_type  cg -p_pc_type  hypre -p_pc_hypre_type boomeramg 
-u2_ksp_type cg -u2_pc_type jacobi

2. Larger 3D run

mpirun -n 1 python3 cavity3d_ipcs_p2p1_dolfinx_checkpoint.py 
--gpu --nx 32 --ny 32 --nz 32 
--re 100 --cfl 0.4 --t-end 10 
--write-every 10 
--checkpoint-every 50 
--checkpoint-dir checkpoints_cavity3d_ipcs 
--amg hypre --monitor 
-u1_ksp_type cg -u1_pc_type jacobi 
-p_ksp_type  cg -p_pc_type  hypre -p_pc_hypre_type boomeramg 
-u2_ksp_type cg -u2_pc_type jacobi

Restart from Checkpoint

Restart from the latest rolling checkpoint with:

mpirun -n 1 python3 cavity3d_ipcs_p2p1_dolfinx_checkpoint.py 
--gpu --nx 32 --ny 32 --nz 32 
--re 100 --cfl 0.4 --t-end 10 
--write-every 10 
--checkpoint-every 50 
--checkpoint-dir checkpoints_cavity3d_ipcs 
--restart 
--amg hypre --monitor 
-u1_ksp_type cg -u1_pc_type jacobi 
-p_ksp_type  cg -p_pc_type  hypre -p_pc_hypre_type boomeramg 
-u2_ksp_type cg -u2_pc_type jacobi

Output Files

Visualization output:
results_cavity3d_ipcs2/u.pvd

This file can be opened in ParaView.

Checkpoint files:
checkpoints_cavity3d_ipcs2/latest.json
checkpoints_cavity3d_ipcs2/state_rank0000.npz
checkpoints_cavity3d_ipcs2/state_rank0001.npz
etc. for multi-rank runs

Checkpointing Notes

* Rolling checkpoint only stores the latest saved state
* Restart assumes:

  * same MPI size
  * same mesh resolution
  * same element spaces
  * same script settings relevant to layout

GPU Usage Notes

This is not a fully GPU-resident CFD code.

Current working structure is:

CPU side:

* DOLFINx mesh handling
* finite element assembly
* boundary condition handling
* function updates
* checkpoint I/O
* VTK output

GPU side:

* PETSc matrices converted to CUDA sparse matrices
* PETSc vectors converted to CUDA vectors
* linear solves executed through PETSc on the GPU-compatible objects

So the workflow is best described as:

CPU assembly + GPU linear solves

This means:

* the solve phase benefits from PETSc GPU support
* assembly and surrounding orchestration remain host-side
* memory use in 3D can still grow quickly because the method is assembled

Performance Notes

For a single 12 GB GPU, practical memory savings come from using AMG only where it matters most.

Recommended setup:

* tentative velocity solve: Jacobi
* pressure Poisson solve: hypre BoomerAMG
* velocity correction solve: Jacobi

This usually allows much larger 3D runs than using AMG on all three subproblems.

Limitations

* Assembled method, so memory grows quickly in 3D
* Rolling checkpoint stores only latest state
* Restart expects same MPI size and same discretization layout
* Plain DOLFINx assembly is still CPU-side in this workflow
* Very large 3D cases may still exceed GPU memory

Summary

This script provides a practical and working 3D cavity solver in DOLFINx with:

* P2–P1 Taylor–Hood discretization
* IPCS / projection time stepping
* optional PETSc CUDA solve path
* rolling checkpoint / restart
* ParaView output through VTK

It is a reference for CPU-assembly + GPU-solve workflows in assembled finite element CFD with DOLFINx and PETSc.
