"""Two simulated drones in fixed, separate horizontal lanes."""
from interfaces import State


class VerticalPlant:
    def __init__(self, dt=0.1, drag=0.12):
        if dt <= 0 or drag < 0:
            raise ValueError("Invalid plant parameters")
        self.dt, self.drag = dt, drag
        self.states = (State(1., 0.), State(1.4, 0.))

    def observe(self):
        return self.states

    def step(self, accelerations):
        def advance(state, command):
            acceleration = command - self.drag * state.speed
            return State(state.height + state.speed * self.dt + acceleration * self.dt**2 / 2,
                         state.speed + acceleration * self.dt)
        self.states = tuple(advance(state, cmd) for state, cmd in
                            zip(self.states, accelerations, strict=True))
