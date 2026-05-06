from __future__ import annotations

from dataclasses import dataclass
from math import hypot
from typing import Iterable

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt


G = 6.67430e-11  # m^3 kg^-1 s^-2


@dataclass
class Vector2:
    x: float
    y: float

    def __add__(self, other: "Vector2") -> "Vector2":
        return Vector2(self.x + other.x, self.y + other.y)

    def __sub__(self, other: "Vector2") -> "Vector2":
        return Vector2(self.x - other.x, self.y - other.y)

    def __mul__(self, scalar: float) -> "Vector2":
        return Vector2(self.x * scalar, self.y * scalar)

    __rmul__ = __mul__

    def __truediv__(self, scalar: float) -> "Vector2":
        return Vector2(self.x / scalar, self.y / scalar)

    def magnitude(self) -> float:
        return hypot(self.x, self.y)


@dataclass
class Body:
    name: str
    mass: float
    position: Vector2
    velocity: Vector2


@dataclass
class Snapshot:
    time: float
    body_a_position: Vector2
    body_b_position: Vector2
    body_a_velocity: Vector2
    body_b_velocity: Vector2
    total_energy: float
    separation: float


def gravitational_force(body_a: Body, body_b: Body, softening: float = 0.0) -> Vector2:
    """Return force on body_a due to body_b."""
    displacement = body_b.position - body_a.position
    distance_squared = displacement.x**2 + displacement.y**2 + softening**2
    distance = distance_squared**0.5

    if distance == 0:
        raise ValueError("Bodies occupy the same position; gravitational force is undefined.")

    force_magnitude = G * body_a.mass * body_b.mass / distance_squared
    direction = displacement / distance
    return direction * force_magnitude


def accelerations(body_a: Body, body_b: Body, softening: float = 0.0) -> tuple[Vector2, Vector2]:
    force_on_a = gravitational_force(body_a, body_b, softening)
    return force_on_a / body_a.mass, (-1.0 * force_on_a) / body_b.mass


def total_energy(body_a: Body, body_b: Body) -> float:
    kinetic = (
        0.5 * body_a.mass * body_a.velocity.magnitude() ** 2
        + 0.5 * body_b.mass * body_b.velocity.magnitude() ** 2
    )
    separation = (body_b.position - body_a.position).magnitude()
    potential = -G * body_a.mass * body_b.mass / separation
    return kinetic + potential


def velocity_verlet_step(body_a: Body, body_b: Body, dt: float, softening: float = 0.0) -> None:
    first_accel_a, first_accel_b = accelerations(body_a, body_b, softening)

    body_a.position = body_a.position + body_a.velocity * dt + first_accel_a * (0.5 * dt * dt)
    body_b.position = body_b.position + body_b.velocity * dt + first_accel_b * (0.5 * dt * dt)

    second_accel_a, second_accel_b = accelerations(body_a, body_b, softening)

    body_a.velocity = body_a.velocity + (first_accel_a + second_accel_a) * (0.5 * dt)
    body_b.velocity = body_b.velocity + (first_accel_b + second_accel_b) * (0.5 * dt)


def simulate(
    body_a: Body,
    body_b: Body,
    dt: float,
    duration: float,
    softening: float = 0.0,
) -> list[Snapshot]:
    snapshots: list[Snapshot] = []
    steps = int(duration / dt)

    for step in range(steps + 1):
        current_time = step * dt
        separation = (body_b.position - body_a.position).magnitude()
        snapshots.append(
            Snapshot(
                time=current_time,
                body_a_position=body_a.position,
                body_b_position=body_b.position,
                body_a_velocity=body_a.velocity,
                body_b_velocity=body_b.velocity,
                total_energy=total_energy(body_a, body_b),
                separation=separation,
            )
        )

        if step < steps:
            velocity_verlet_step(body_a, body_b, dt, softening)

    return snapshots


def center_of_mass_frame(primary_mass: float, secondary_mass: float, separation: float) -> tuple[Body, Body]:
    total_mass = primary_mass + secondary_mass
    angular_speed = (G * total_mass / separation**3) ** 0.5

    primary_radius = separation * secondary_mass / total_mass
    secondary_radius = separation * primary_mass / total_mass

    primary = Body(
        name="Primary",
        mass=primary_mass,
        position=Vector2(-primary_radius, 0.0),
        velocity=Vector2(0.0, -angular_speed * primary_radius),
    )
    secondary = Body(
        name="Secondary",
        mass=secondary_mass,
        position=Vector2(secondary_radius, 0.0),
        velocity=Vector2(0.0, angular_speed * secondary_radius),
    )

    return primary, secondary


def plot_trajectories(snapshots: Iterable[Snapshot], output_path: str) -> None:
    data = list(snapshots)
    primary_x = [snapshot.body_a_position.x / 1000 for snapshot in data]
    primary_y = [snapshot.body_a_position.y / 1000 for snapshot in data]
    secondary_x = [snapshot.body_b_position.x / 1000 for snapshot in data]
    secondary_y = [snapshot.body_b_position.y / 1000 for snapshot in data]

    plt.figure(figsize=(8, 8))
    plt.plot(primary_x, primary_y, label="Primary")
    plt.plot(secondary_x, secondary_y, label="Secondary")
    plt.scatter([primary_x[0], secondary_x[0]], [primary_y[0], secondary_y[0]], marker="o", label="Start")
    plt.scatter([primary_x[-1], secondary_x[-1]], [primary_y[-1], secondary_y[-1]], marker="x", label="End")
    plt.gca().set_aspect("equal", adjustable="box")
    plt.title("Two-Body Gravitational Interaction")
    plt.xlabel("x position (km)")
    plt.ylabel("y position (km)")
    plt.grid(True, alpha=0.3)
    plt.legend()
    plt.tight_layout()
    plt.savefig(output_path, dpi=160)


def main() -> None:
    earth_mass = 5.9722e24
    satellite_mass = 1.0e22
    separation = 42_164_000.0
    dt = 60.0
    duration = 3 * 24 * 60 * 60.0

    body_a, body_b = center_of_mass_frame(earth_mass, satellite_mass, separation)
    snapshots = simulate(body_a, body_b, dt, duration)

    initial_energy = snapshots[0].total_energy
    final_energy = snapshots[-1].total_energy
    relative_energy_drift = abs((final_energy - initial_energy) / initial_energy)
    min_separation = min(snapshot.separation for snapshot in snapshots)
    max_separation = max(snapshot.separation for snapshot in snapshots)

    print("Two-body gravitational simulation")
    print(f"Steps: {len(snapshots) - 1}")
    print(f"Time step: {dt:.1f} s")
    print(f"Duration: {duration / 3600:.1f} hours")
    print(f"Separation range: {min_separation / 1000:.2f} km to {max_separation / 1000:.2f} km")
    print(f"Relative energy drift: {relative_energy_drift:.3e}")

    plot_trajectories(snapshots, "two_body_trajectory.png")
    print("Saved trajectory plot to two_body_trajectory.png")


if __name__ == "__main__":
    main()
