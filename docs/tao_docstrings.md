# MA402 — TAO Function Documentation

**Author:** Greydon Sarvis\
**Course:** MA 402 - Mathematics of Scientific Computing

Three `petsc4py` functions traced from Python → Cython → C for the
TAO unconstrained minimization solver used in `tutorial_module.py`.

---

## 1. `TAO.setTolerances`

### Source Mapping

| Layer | Location |
|---|---|
| Python call | `tao.setTolerances(gatol: float, grtol: float, gttol: float)` |
| Cython wrapper | `petsc/src/binding/petsc4py/src/petsc4py/PETSc/TAO.pyx` → `setTolerances` |
| C function | `TaoSetTolerances` |
| C header | `include/petsctao.h` |
| C implementation | `src/tao/interface/taosolver.c` |
| GitLab lines | https://gitlab.com/petsc/petsc/-/blob/main/src/tao/interface/taosolver.c |

### Cython Bridge Excerpt

```cython
# From petsc/src/binding/petsc4py/src/petsc4py/PETSc/TAO.pyx
def setTolerances(self, gatol: float | None = None, grtol: float | None = None, gttol: float | None = None) -> None:
    cdef PetscReal _gatol=PETSC_CURRENT, _grtol=PETSC_CURRENT, _gttol=PETSC_CURRENT
    if gatol is not None: _gatol = asReal(gatol)
    if grtol is not None: _grtol = asReal(grtol)
    if gttol is not None: _gttol = asReal(gttol)
    CHKERR(TaoSetTolerances(self.tao, _gatol, _grtol, _gttol))
```

Maps directly to the C `TaoSetTolerances` setter function and validates Python parameters before passing to C.

---

### Docstring

```python
def setTolerances(self, gatol: float | None = None, grtol: float | None = None, gttol: float | None = None) -> None:
    """
      Set the convergence tolerances for the TAO solver.

      TAO declares convergence when *any* of the following conditions is met:

      - Absolute gradient norm:   ||∇f(x_k)|| < gatol
      - Relative gradient norm:   ||∇f(x_k)|| < grtol * ||∇f(x_0)||
      - Gradient norm + step:     ||∇f(x_k)|| * step_length < gttol

      where x_0 is the initial guess and x_k is the iterate at step k.
      The norm used is the Euclidean (L2) norm of the gradient vector.

      Parameters
      ----------
      gatol : float, optional
        Absolute tolerance on the gradient norm. TAO stops when
        ||∇f(x_k)|| < gatol.  Defaults to the PETSc internal default
        (PETSC_DEFAULT ≈ 1e-8 for most solvers).
      grtol : float, optional
        Relative tolerance on the gradient norm. TAO stops when
        ||∇f(x_k)|| < grtol * ||∇f(x_0)||. Useful when the initial
        gradient norm varies across problem instances. Defaults to
        PETSC_DEFAULT.
      gttol : float, optional
        Step-times-gradient tolerance. TAO stops when
        ||∇f(x_k)|| * step < gttol. Defaults to PETSC_DEFAULT.
        Pass 0.0 to disable this criterion.

      Returns
      -------
        None
    """
```

---

### Example Usage

```python
# Set the stopping threshold once these conditions are met:
#    1) The norm of the gradient is less than 1e-8
#    2) The norm is less than the relative norm (initial norm * 1e-8)
#
# There is no step-times-gradient tollerance for this tao solver.
tao.setTolerances(gatol=1e-8, grtol=1e-8, gttol=0.0)
```

---

## 2. `TAO.setObjectiveGradient`

### Source Mapping

| Layer | Location |
|---|---|
| Python call | `tao.setObjectiveGradient(objgrad: TAOLSObjectiveGradientFunction, args: tuple[Any, ...], kargs: dict[str, Any])` |
| Cython wrapper | `petsc/src/binding/petsc4py/src/petsc4py/PETSc/TAO.pyx` → `setObjectiveGradient` |
| C function | `TaoSetObjectiveAndGradient` |
| C header | `include/petsctao.h` |
| C implementation | `src/tao/interface/taosolver_fg.c` |
| GitLab lines | https://gitlab.com/petsc/petsc/-/blob/main/src/tao/interface/taosolver_fg.c |

### Cython Bridge Excerpt

```cython
# From petsc/src/binding/petsc4py/src/petsc4py/PETSc/TAO.pyx
def setObjectiveGradient(self, objgrad: TAOObjectiveGradientFunction, Vec g=None, args: tuple[Any, ...] | None = None, kargs: dict[str, Any] | None = None) -> None:
    cdef PetscVec gvec = NULL
    if g is not None: gvec = g.vec
    if args is None: args = ()
    if kargs is None: kargs = {}
    context = (objgrad, args, kargs)
    self.set_attr("__objgrad__", context)
    CHKERR(TaoSetObjectiveAndGradient(self.tao, gvec, TAO_ObjGrad, <void*>context))
```

The TAO C layer stores a function pointer `TAO_ObjGrad` that wraps the
Python callable and invokes it at each iteration.

---

### Docstring

```python
def setObjectiveGradient(self, objgrad: TAOLSObjectiveGradientFunction, args: tuple[Any, ...] | None = None, kargs: dict[str, Any] | None = None) -> None:
    """
      Register a combined objective-and-gradient callback with the TAO solver.

      TAO requires at minimum either:
      (a) separate `setObjective` + `setGradient` callbacks, or
      (b) this combined callback, which is preferred because it avoids
      redundant evaluations during line searches (f and ∇f are computed
      together in one Python call).

      The callback must have the signature::

        def objgrad(tao, x, g) -> float

      where *tao* is the solver context, *x* is the current iterate as a
      `PETSc.Vec`, g is the pre-allocated gradient output vector that
      the callback must populate in-place, and the return value is the
      scalar objective f(x).

      Parameters
      ----------
      objgrad : callable
        A Python function with signature ``(tao, x, g) -> float``.
          - ``tao``  : ``PETSc.TAO`` — the calling solver context.
          - ``x``    : ``PETSc.Vec`` — current iterate (read-only).
          - ``g``    : ``PETSc.Vec`` — gradient vector to fill in-place.
          - return   : ``float``     — scalar f(x).
      g : PETSc.Vec
        A pre-allocated vector of the same size as the solution vector,
        used as the working buffer for the gradient. TAO owns a reference
        to this vector; do not destroy it before ``tao.destroy()``.

      Returns
      -------
        None
    """
```

---

### Example Usage

```python
def __init__(self, n=2, method='lmvm', x0=None):
    ...
    self.g_vec = PETSc.Vec().createSeq(n)
    ...

...

def obj_and_grad(self, tao, x, g):
    xa = x.getArray(readonly=True)
    ga = g.getArray()

    f = 0.0
    # Loop over 2D Rosenbrock blocks
    for i in range(0, self.n, 2):
        t1 = xa[i + 1] - xa[i]**2
        t2 = 1.0 - xa[i]

        # Rosenbrock function contribution
        f += 100.0 * t1**2 + t2**2

        # Gradient components
        ga[i]     = -400.0 * xa[i] * t1 - 2.0 * t2
        ga[i + 1] =  200.0 * t1

    g.setArray(ga)

    # Compute gradient norm for logging
    gn = np.linalg.norm(ga)
    it = tao.getIterationNumber()
    self.history.append((it, f, gn))

    return f

...

# Pass the `obj_and_grad` function as a parameter to calculate
# the objective value and gradient at each point and the gradient
# sequence to keep updated as each value is computed.
tao.setObjectiveGradient(self.obj_and_grad, self.g_vec)
```

---

## 3. `TAO.setMaximumIterations`

### Source Mapping

| Layer | Location |
|---|---|
| Python call | `tao.setMaximumIterations(mit: int)` |
| Cython wrapper | `petsc/src/binding/petsc4py/src/petsc4py/PETSc/TAO.pyx` → `setMaximumIterations` |
| C function | `TaoSetMaximumIterations` |
| C header | `include/petsctao.h` |
| C implementation | `src/tao/interface/taosolver.c` |
| GitLab lines | https://gitlab.com/petsc/petsc/-/blob/main/src/tao/interface/taosolver.c |

### Cython Bridge Excerpt

```cython
# From petsc4py/src/petsc4py/PETSc/TAO.pyx
def setMaximumIterations(self, max_it) -> float:
    cdef PetscInt _mit = asInt(mit)
    CHKERR(TaoSetMaximumIterations(self.tao, _mit))
```

Maps directly to `TaoSetMaximumIterations`, which stores the limit in the
TAO internal struct and is checked at the top of every iteration loop.

---

### Docstring

```python
def setMaximumIterations(self, max_it):
    """
      Set the maximum number of solver iterations allowed.

      TAO will stop and report convergence reason ``DIVERGED_MAXITS`` if
      the iteration counter reaches ``max_it`` before any tolerance
      criterion (from ``setTolerances``) is satisfied.

      Parameters
      ----------
      max_it : int
        Maximum number of outer (Newton/quasi-Newton) iterations.
        Each iteration typically involves one gradient evaluation and one
        line search (which may itself involve several function evaluations).
        Must be a positive integer; ``PetscInt`` range applies (≤ 2^31-1
        on 32-bit builds, ≤ 2^63-1 on 64-bit).

      Returns
      -------
        Noneint(tao.getMaximumIterations())
    2000
    """
```

---

### Example Usage

```python
# Set the maximum number of iterations to prevent an infinite
# loop if a solver method cannot converge on the absolute minimum.
tao.setMaximumIterations(1000)
```
