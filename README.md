# Static IR-Drop Prediction on Microprocessor Power Grids

Early-stage research prototype exploring a fast neural surrogate for static IR-drop estimation on a 32 x 32 2D resistor-mesh power grid (`G * v = i`), benchmarked against `scipy.sparse.linalg.spsolve`.

## Step 1 Baseline
Run `solver.py` to build the sparse conductance matrix, solve for nodal voltages with `spsolve`, and save `ir_drop_step1.png`.