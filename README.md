# MA402 Final Project — PETSc TAO Unconstrained Minimization

## Problem: Rosenbrock Banana Function

This project uses **PETSc TAO** (Toolkit for Advanced Optimization) via `petsc4py`
to solve the classic Rosenbrock minimization benchmark:

$f(x, y) = 100*(y - x²)² + (1 - x)²$

**Global minimum:** `x* = (1, 1)`, `f(x*) = 0`.

The Rosenbrock function is a common test for gradient-based optimizers because its
narrow curved valley makes convergence challenging — gradients near the
valley floor point almost perpendicular to the direction of steepest descent.

**Domain area:** Computer Science & Optimization (TAO unconstrained solvers).

---

## AI Translation Experience

I started from the C tutorial `src/tao/unconstrained/tutorials/rosenbrock1.c` and used
**Claude** to generate an initial Python translation.

### What worked well
- Claude correctly identified that TAO uses a combined `TaoSetObjectiveAndGradient`
  call and generated the Python callback signature accurately.
- The overall solver loop structure translated cleanly.

### What required debugging
1. **Vec initialization:** Claude called `PETSc.Vec().create()` without specifying
   `createSeq` vs `createMPI`, causing size mismatch errors. Fixed by explicitly using
   `PETSc.Vec().createSeq(n)` for serial runs.
2. **Gradient callback return:** The C version separates `TaoSetObjective` and
   `TaoSetGradient`; Claude hallucinated a `setObjectiveAndGradient` method name that
   does not exist — the correct petsc4py name is `setObjectiveGradient`.
3. **Convergence history:** TAO doesn't automatically expose per-iteration history in
   Python; added a custom monitor callback to collect it for plotting.

---

## Repository Structure

```
ma402-tao-project/
├── README.md                    ← this file
├── tutorial_module.py           ← fully working petsc4py solver
├── tutorial_presentation.ipynb  ← Jupyter notebook demo
└── docs/
    └── tao_docstrings.md        ← NumPy-style docs for 3 TAO functions
```

---

## Three Documented TAO Functions

| Function | C Counterpart | Source File |
|---|---|---|
| `tao.setTolerances(gatol, grtol, gttol)` | `TaoSetTolerances` | `src/tao/interface/tao.c` |
| `tao.setObjectiveGradient(fn, g)` | `TaoSetObjectiveAndGradient` | `src/tao/interface/taosolver_fg.c` |
| `tao.setMaximumIterations(max_it)` | `TaoSetMaximumIterations` | `src/tao/interface/tao.c` |

Full NumPy-style docstrings with math, parameter specs, and MWE examples are in
[`docs/tao_docstrings.md`](docs/tao_docstrings.md).

---

## Mathematical Formulation

The generalized n-dimensional Rosenbrock objective is:

$$f(\mathbf{x}) = \sum_{i=0}^{n/2-1} \left[ 100 (x_{2i+1} - x_{2i}^2)^2 + (1 - x_{2i})^2 \right]$$

with $\mathbf{x} \in \mathbb{R}^n$, $n$ even. The unique global minimizer is
$\mathbf{x}^* = \mathbf{1}$ with $f(\mathbf{x}^*) = 0$.

Gradient components:

$$\frac{\partial f}{\partial x_{2i}} = -400 x_{2i}(x_{2i+1} - x_{2i}^2) - 2(1 - x_{2i})$$

$$\frac{\partial f}{\partial x_{2i+1}} = 200(x_{2i+1} - x_{2i}^2)$$

TAO is configured with the **L-BFGS (lmvm)** quasi-Newton method, which approximates
the inverse Hessian using a limited-memory rank-2 update — far superior to CG on this
problem due to the high curvature ratio along the valley.

---

## Resources

https://gitlab.com/petsc/petsc/-/blob/main/src/tao/unconstrained/tutorials/rosenbrock1.h?ref_type=heads

https://en.wikipedia.org/wiki/Rosenbrock_function
