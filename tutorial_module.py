"""
  Unconstrained Minimization via PETSc TAOT

  This module finds the known global minuimum of the Rosenbrock Function using PETSc 
  TAO unconstrained minimization via petsc4py.

    Author: Greydon Sarvis
    AI Model: Claude
    Course: MA 402 - Mathematics of Scientific Computing

  Resources:
    https://gitlab.com/petsc/petsc/-/tree/main/src/tao?ref_type=heads
    https://en.wikipedia.org/wiki/Rosenbrock_function
"""

import sys
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.colors as mcolors

# Import and initialize the PETSc library
import petsc4py
petsc4py.init(sys.argv)
from petsc4py import PETSc

class RosenbrockSolver:
    """
      Solver for the Rosenbrock optimization problem using PETSc TAO unconstrained optimizations.

      Attributes
      ----------
      n : int
        Problem dimension (must be even).
      method : str
        TAO optimization method (e.g., 'lmvm', 'cg', 'bnls').
      x0 : array-like, optional
        Initial guess. If None, a default starting point is used.
    """

    def __init__(self, n=2, method='lmvm', x0=None):
        """
          Initialize the solver.

          Parameters
          ----------
          n : int
            Problem dimension (must be even).
          method : str
            TAO optimization method (e.g., 'lmvm', 'cg', 'bnls').
          x0 : array-like, optional
            Initial guess. If None, a default starting point is used.
        """
        if n % 2 != 0:
            raise ValueError("Problem dimension n must be even.")
        
        self.n = n
        self.method = method
        self.history = []  # Stores (iteration, objective, gradient norm)

        # PETSc vectors for solution and gradient
        self.x_vec = PETSc.Vec().createSeq(n)
        self.g_vec = PETSc.Vec().createSeq(n)

        # Choose initial guess
        if x0 is not None:
            start = np.array(x0, dtype=float)
        elif n == 2:
            start = np.array([-1.2, 1.0])
        else:
            start = np.full(n, -1.2)

        self.x_vec.setArray(start)

    def solve(self):
        """
          Run the optimization.

          Returns
          -------
          x_star : np.ndarray
            Final solution vector.
          info : dict
            Dictionary with convergence details (iterations, final objective,
            gradient norm, etc.).
        """
        # Create the TAO solvers
        tao = PETSc.TAO().create(PETSc.COMM_SELF)
        tao.setType(self.method)

        # Register objective and gradient callback
        tao.setObjectiveGradient(self.obj_and_grad, self.g_vec)

        # Set monitoring and stopping criteria
        tao.setMonitor(self.monitor)
        tao.setTolerances(gatol=1e-8, grtol=1e-8, gttol=0.0)
        tao.setMaximumIterations(1000)
        tao.setFromOptions()

        # Set the solution and run the TAO solver
        tao.setSolution(self.x_vec)
        tao.solve()

        x_star = self.x_vec.getArray().copy()

        # Collect solver diagnostics
        info = {
            'reason':     tao.getConvergedReason(),
            'iterations': tao.getIterationNumber(),
            'f_min':      tao.getObjectiveValue(),
            'grad_norm':  self.history[-1][2] if self.history else float('nan'),
            'x_star':     x_star,
        }

        tao.destroy()
        return x_star, info

    def obj_and_grad(self, tao, x, g):
        """
          Compute the Rosenbrock objective and its gradient.

          This function is called by TAO during optimization.

          Parameters
          ----------
          tao : PETSc.TAO
            TAO solver instance.
          x : PETSc.Vec
            Current solution vector.
          g : PETSc.Vec
            Gradient vector (to be filled in-place).

          Returns
          -------
          float
            Objective function value at x.
        """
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

    def monitor(self, tao):
        """
          Monitor function called by TAO each iteration.

          Prints progress every 10 iterations.
        """
        it = tao.getIterationNumber()
        f  = float(tao.getObjectiveValue())
        if self.history:
            gn = self.history[-1][2]
        else:
            gn = float('nan')

        if it % 10 == 0:
            print(f"  Iter {it:4d}  |  f = {f:.6e}  |  ||g|| = {gn:.3e}")

    def plot_convergence(self):
        """
          Plot convergence history (objective value and gradient norm).

          See tutorial_presentation.ipynb for outputs.
        """
        if not self.history:
            print("No history available. Run solve() first.")
            return

        # Get the iterations, values, and norms from history
        iters  = [h[0] for h in self.history]
        fvals  = [h[1] for h in self.history]
        gnorms = [h[2] for h in self.history]

        # Create the plots
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4))
        fig.suptitle(f"TAO Convergence — Method: {self.method.upper()}")

        # Plot the objective values
        ax1.semilogy(iters, fvals)
        ax1.set_title("Objective Value")
        ax1.grid(True)

        # Plot the gradient norms
        ax2.semilogy(iters, gnorms)
        ax2.set_title("Gradient Norm")
        ax2.grid(True)

        plt.tight_layout()
        plt.show()

    def plot_landscape(self):
        """
          Plot the 2D Rosenbrock function landscape (only for n=2).

          See tutorial_presentation.ipynb for outputs.
        """
        if self.n != 2:
            print("Landscape plot only for n=2.")
            return

        # Define the plot landscape
        x = np.linspace(-2, 2, 400)
        y = np.linspace(-1, 3, 400)
        X, Y = np.meshgrid(x, y)
        Z = 100 * (Y - X**2)**2 + (1 - X)**2

        # Calculate and define the contour levels
        levels = np.logspace(np.log10(Z.min()), np.log10(Z.max()), 50)

        # Plot the countour landscape
        fig, ax = plt.subplots(figsize=(7, 6))
        cp = ax.contourf(X, Y, Z, levels=levels,
                        norm=mcolors.LogNorm(), cmap='viridis', alpha=0.9)
        
        ax.set(title='Rosenbrock Contour Plot', xlabel='x', ylabel='y')

        plt.tight_layout()
        plt.show()

# Main runner for module
if __name__ == "__main__":
    # Run the solver
    solver = RosenbrockSolver(n=2, method='lmvm')
    x_star, info = solver.solve()

    # Print the solver's results
    print("\nResults:")
    print(f"  Iterations : {info['iterations']}")
    print(f"  f(x*)      : {info['f_min']:.6e}")
    print(f"  ||g||      : {info['grad_norm']:.3e}")
    print(f"  x*         : {x_star}")

    # Display the solver's plots
    solver.plot_convergence()
    solver.plot_landscape()
