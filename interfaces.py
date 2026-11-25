"""Altitude in metres (up positive), time in seconds, net acceleration in m/s²."""
from dataclasses import dataclass
from typing import Protocol


@dataclass(frozen=True)
class State:
    height: float
    speed: float


class Planner(Protocol):
    dt: float
    horizon: int

    def command(self, state: State, heights: list[float]) -> float: ...


class Simulator(Protocol):
    dt: float

    def observe(self) -> tuple[State, State]: ...
    def step(self, accelerations: tuple[float, float]) -> None: ...
