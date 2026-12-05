#default script from Vedant's drone-mpc-sim repository

"""Coordinate two vehicles from a single observation snapshot per tick."""
from collections.abc import Callable
from math import isclose

from interfaces import Planner, Simulator


def tick(sim: Simulator, planner: Planner, time: float,
         reference: Callable[[int, float], float]) -> tuple[float, float]:
    if not isclose(sim.dt, planner.dt):
        raise ValueError("Simulator and planner must agree on the command period")
    states = sim.observe()
    def plan(vehicle: int) -> float:
        heights = [reference(vehicle, time + k * sim.dt)
                   for k in range(1, planner.horizon + 1)]
        return planner.command(states[vehicle], heights)
    commands = (plan(0), plan(1))
    sim.step(commands)
    return commands
