# Two-Body Physics Engine

A compact Python physics engine that simulates two gravitationally interacting bodies
without using an external physics engine.

## Approach

The simulation treats both objects as point masses and applies Newton's law of universal
gravitation:

```text
F = G * m1 * m2 / r^2
```

At every time step, the force on each body is calculated as an equal-and-opposite pair.
The system is advanced with velocity-Verlet integration, a symplectic method that is well
suited for orbital mechanics because it keeps long-term energy drift small.

## Run

```powershell
python two_body_sim.py
```

If the Windows Python launcher is unavailable, use your installed Python path directly.

## Output

- Console diagnostics for step count, time step, simulated duration, separation range,
  and relative energy drift
- `two_body_trajectory.png`, a plot of both bodies orbiting their shared center of mass

