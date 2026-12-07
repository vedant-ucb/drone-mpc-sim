"""Two-player pursuit-evasion MPC with quadrotor dynamics.

Each sample, every drone plans piecewise-constant commands over a short horizon
with its own linear 8-state model, constraints and cost. The two plans are
coupled through the other drone's predicted positions and are found by damped
best-response iteration (the same game structure as the `adversarial_br` method
of the reference repository, but on tilt-limited quadrotor dynamics).

Per-drone hard limits (all convex):
  * total commanded tilt   sqrt(phi_d^2 + theta_d^2) <= tilt_max
  * thrust deviation       |delta| <= thrust_dev_max
  * total speed            |v_k| <= v_max            at every prediction node
  * flight volume          arena box on x, y, z      at every prediction node
Speed and arena limits carry one shared slack with a large penalty, so a small
model mismatch can never make the planner infeasible.

Information pattern: both drones know the other's full state and parameters,
and plan against the other's *predicted* path (open-loop best response), which
is a modelling choice, not a guarantee of equilibrium play.
"""
from dataclasses import dataclass
import numpy as np
import jax
import jax.numpy as jnp
from scipy.optimize import minimize
from scipy.linalg import solve_discrete_are
from jax.scipy.ndimage import map_coordinates

from quad import DT, G, QuadParams, blocks_expansion, discretize, prediction_matrices

jax.config.update("jax_enable_x64", True)


@dataclass(frozen=True)
class GameConfig:
    dt: float = DT
    blocks: tuple = (1, 1, 2, 4, 6, 6, 10)          # N = 30 samples = 3 s
    arena: tuple = (-6.0, 6.0, -6.0, 6.0, 0.3, 3.0)  # xmin xmax ymin ymax zmin zmax [m]
    capture_radius: float = 0.3
    # pursuer: integrated squared gap + extra weight on the final predicted gap
    # "distance": pseudo-Huber |gap| with a constant pull at short range (a squared
    # gap has almost no pull near zero and lets effort penalties win: stand-off);
    # "squared": the repo-style squared gap, kept for comparison.
    pursuit_cost: str = "distance"
    pursuit_smooth: float = 0.3                        # [m] smoothing radius
    w_pursuit: float = 10.0
    w_terminal: float = 20.0
    # evader: goal tracking (0 => pure flight from the pursuer) and evasion
    # "dominance": goal tracking where the goal is re-chosen every sample as the
    #   safest point the evader reaches first (see dominance.py);
    # "goal": go to a fixed goal, evading only at close range (goal + 1/d^2 term);
    # "flee": 1/d^2 evasion only; "zerosum": maximise the very distance cost the
    # pursuer minimises (textbook zero-sum pursuit-evasion, flees from afar).
    evader_mode: str = "goal"
    w_goal: float = 1.0
    w_goal_dom: float = 3.0                           # dominance mode: pull toward the chosen target
    goal_smooth: float = 1.0                          # [m]
    w_evade: float = 8.0
    evade_eps: float = 0.25                           # [m^2], softens 1/d^2
    # shared
    w_effort: float = 0.1                             # on normalised commands
    w_rate: float = 0.3                               # on change between consecutive commands
    # 5e3 makes SLSQP ill-conditioned (constraint violations in most steps); 1e3 is
    # enough because every task gradient is bounded (linear, not squared, in distance)
    w_slack: float = 1e3
    # scheme "simultaneous": every sample both drones plan at the same time, each
    #   against the other's most recent predicted trajectory (what it would receive
    #   over a link). Symmetric information; no inner iteration needed.
    # scheme "sequential": the pursuer plans first, then the evader responds to the
    #   pursuer's NEW plan, so the evader knows the pursuer's next command. That
    #   gives the evader an unrealistic edge (it side-steps a committed pursuer),
    #   and more sweeps cycle without converging; kept only for comparison
    #   (see ablation.py).
    scheme: str = "simultaneous"
    sweeps: int = 1
    damping: float = 1.0
    max_iter: int = 60
    ftol: float = 1e-5
    max_violation: float = 1e-3    # accepted constraint violation (dimensionless / m)
    # pursuer's model of the evader: "game" = the evader's own planned path (game-theoretic MPC);
    # "constvel" = constant-velocity extrapolation of its measured state (the usual non-game MPC)
    # "model" = the pursuer predicts the evader by solving the evader's problem ITSELF from what it sees, with a
    # model of the evader's goal (no plan sharing); "game" shares the evader's actual plan.
    pursuer_model: str = "game"
    # in pursuer_model == "model": how the pursuer guesses the evader's goal: "dominance" (assume a dominance-region evader) or
    # "heading" (intent read from the evader's own motion: it is flying toward the point 4 m ahead along its velocity)
    model_intent: str = "dominance"      # also "goal": the pursuer knows the evader's fixed target (reach-avoid)
    # terminal value: the game-of-two-cars value function (twocars.py) of the predicted final relative state,
    # added to the pursuer cost (needs value= in PursuitGame). 0 disables.
    w_value: float = 0.0
    value_cap: float = 40.0
    # braking tail (dual-mode MPC): after the horizon a fixed velocity-damping feedback brakes the drone;
    # its states (every second sample, tail_steps of them) obey the same limits, so a plan can always be
    # extended by braking. 0 disables.
    tail_steps: int = 0
    # strict tail: also enforce the braking limits at samples 0 and 1 (the plain tail starts at sample 2, so the first braking
    # commands could exceed the tilt limit) and brake with a gain whose weight on the command is tail_r (larger = gentler)
    tail_strict: bool = False
    tail_r: float = 0.5


def brake_gain(p: QuadParams, dt: float, r: float = 0.5):
    """3x8 feedback [phi_d, theta_d, delta] = K x that damps velocity and attitude (per-axis LQR).

    Position is not fed back: any hover state is an equilibrium, so braking ends at rest wherever it stops."""
    def lqr(A, B, Q, R):
        Ad, Bd = _zoh_small(A, B, dt)
        P = solve_discrete_are(Ad, Bd, Q, R)
        return np.linalg.solve(R + Bd.T @ P @ Bd, Bd.T @ P @ Ad)
    c, cz, tau = p.drag[0], p.drag[2], p.tau_theta
    Kx = lqr(np.array([[-c, G], [0.0, -1.0 / tau]]), np.array([[0.0], [1.0 / tau]]), np.diag([1.0, 0.2]), np.array([[r]]))
    Ky = lqr(np.array([[-c, -G], [0.0, -1.0 / tau]]), np.array([[0.0], [1.0 / tau]]), np.diag([1.0, 0.2]), np.array([[r]]))
    Kz = lqr(np.array([[-cz]]), np.array([[1.0]]), np.array([[1.0]]), np.array([[r]]))
    K = np.zeros((3, 8))
    K[1, 3], K[1, 7] = -Kx[0, 0], -Kx[0, 1]          # theta_d from vx, theta
    K[0, 4], K[0, 6] = -Ky[0, 0], -Ky[0, 1]          # phi_d from vy, phi
    K[2, 5] = -Kz[0, 0]                              # delta from vz
    return K


def _zoh_small(A, B, dt):
    from scipy.linalg import expm
    n, m = A.shape[0], B.shape[1]
    M = np.zeros((n + m, n + m))
    M[:n, :n], M[:n, n:] = A, B
    E = expm(M * dt)
    return E[:n, :n], E[:n, n:]


class _AgentProblem:
    """One drone's planning problem, in normalised decision variables w in [-1,1]."""

    def __init__(self, params: QuadParams, role: str, cfg: GameConfig, value=None):
        self.params, self.role, self.cfg = params, role, cfg
        self.value = value
        self.n, self.b = sum(cfg.blocks), len(cfg.blocks)
        Sx, Su = prediction_matrices(params, cfg.blocks, cfg.dt)
        # command units: w * [tilt, tilt, thrust_dev]  (each block)
        self.scale = np.tile([params.tilt_max, params.tilt_max, params.thrust_dev_max], self.b)
        self.Sx = jnp.asarray(Sx)
        self.Su = jnp.asarray(Su * self.scale[None, :])
        self.lengths = jnp.asarray(cfg.blocks, dtype=float)
        self.nz = 3 * self.b + 1                               # + shared slack
        self._build()

    # --- prediction helpers -------------------------------------------------
    def predict(self, x0, w):
        return (self.Sx @ x0 + self.Su @ w).reshape(self.n, 8)

    def _build(self):
        cfg, p, n, b = self.cfg, self.params, self.n, self.b
        arena = jnp.asarray(cfg.arena)
        sx, su, lengths, role = self.Sx, self.Su, self.lengths, self.role
        tail = None
        if cfg.tail_steps > 0:
            Ad, Bd = discretize(p, cfg.dt)
            K = brake_gain(p, cfg.dt, cfg.tail_r)
            Acl = Ad + Bd @ K
            tail = dict(K=jnp.asarray(K), M=jnp.asarray(np.stack([np.linalg.matrix_power(Acl, 2 * (j + 1)) for j in range(cfg.tail_steps)] if not cfg.tail_strict else
                                              [np.linalg.matrix_power(Acl, q) for q in (0, 1)] + [np.linalg.matrix_power(Acl, 2 * (j + 1)) for j in range(cfg.tail_steps)])))
        dt = cfg.dt

        def unpack(z, x0):
            w = z[:3 * b]
            return w, z[-1], (sx @ x0 + su @ w).reshape(n, 8)

        def cost(z, x0, other, goal, uprev, aux):
            w, s, X = unpack(z, x0)
            W = w.reshape(b, 3)
            effort = dt * jnp.sum(lengths * jnp.sum(W ** 2, axis=1)) / 3.0
            pos = X[:, :3]
            gap = pos - other
            d2 = jnp.sum(gap ** 2, axis=1)
            if role == "P":
                if cfg.pursuit_cost == "distance":
                    dist = jnp.sqrt(d2 + cfg.pursuit_smooth ** 2) - cfg.pursuit_smooth
                    task = cfg.w_pursuit * dt * jnp.sum(dist) + cfg.w_terminal * dist[-1]
                else:
                    task = cfg.w_pursuit * dt * jnp.sum(d2) + cfg.w_terminal * d2[-1]
                if value_fn is not None and cfg.w_value > 0.0:
                    task = task + cfg.w_value * jnp.minimum(value_fn(X[-1, :6], aux), cfg.value_cap)
            elif cfg.evader_mode == "zerosum":
                # exactly the negative of the pursuer's task cost
                dist = jnp.sqrt(d2 + cfg.pursuit_smooth ** 2) - cfg.pursuit_smooth
                task = -(cfg.w_pursuit * dt * jnp.sum(dist) + cfg.w_terminal * dist[-1])
            else:
                task = cfg.w_evade * dt * jnp.sum(1.0 / (d2 + cfg.evade_eps))
                if cfg.evader_mode == "goal":
                    task = task + cfg.w_goal * dt * jnp.sum(jnp.sum((pos - goal) ** 2, axis=1))
                elif cfg.evader_mode == "dominance":
                    # linear in distance: a far goal must not out-pull the speed limit
                    to_goal = jnp.sqrt(jnp.sum((pos - goal) ** 2, axis=1) + cfg.goal_smooth ** 2) - cfg.goal_smooth
                    task = task + cfg.w_goal_dom * dt * jnp.sum(to_goal)
            steps = jnp.diff(jnp.concatenate([uprev[None, :], W], axis=0), axis=0)
            rate = jnp.sum(steps ** 2)
            return task + cfg.w_effort * effort + cfg.w_rate * rate + cfg.w_slack * s

        def constraints(z, x0, other, goal, uprev, aux):
            w, s, X = unpack(z, x0)
            W = w.reshape(b, 3)
            tilt = 1.0 - (W[:, 0] ** 2 + W[:, 1] ** 2)                      # (b,)
            speed = 1.0 - jnp.sum(X[:, 3:6] ** 2, axis=1) / p.v_max ** 2 + s  # (n,)
            pos = X[:, :3]
            box = jnp.concatenate([
                pos[:, 0] - arena[0], arena[1] - pos[:, 0],
                pos[:, 1] - arena[2], arena[3] - pos[:, 1],
                pos[:, 2] - arena[4], arena[5] - pos[:, 2]]) + s
            parts = [tilt, speed, box]
            if tail is not None:
                xt = tail["M"] @ X[-1]                                           # states reached by braking, (J, 8)
                ut = xt @ tail["K"].T                                           # the braking commands
                parts += [1.0 - jnp.sum(xt[:, 3:6] ** 2, axis=1) / p.v_max ** 2 + s,
                          1.0 - (ut[:, 0] ** 2 + ut[:, 1] ** 2) / p.tilt_max ** 2,
                          1.0 - ut[:, 2] ** 2 / p.thrust_dev_max ** 2,
                          jnp.concatenate([xt[:, 0] - arena[0], arena[1] - xt[:, 0], xt[:, 1] - arena[2], arena[3] - xt[:, 1],
                                           xt[:, 2] - arena[4], arena[5] - xt[:, 2]]) + s]
            return jnp.concatenate(parts)

        value_fn = self._make_value_fn()
        self._fg = jax.jit(jax.value_and_grad(cost))
        self._con = jax.jit(constraints)
        self._jac = jax.jit(jax.jacfwd(constraints))
        self.bounds = [(-1.0, 1.0)] * (3 * b) + [(0.0, None)]

    def _make_value_fn(self):
        """Differentiable lookup of the game value at the predicted final relative state, or None."""
        if self.value is None:
            return None
        V = jnp.asarray(self.value["V"], dtype=jnp.float64)
        L, dx = float(self.value["L"]), float(self.value["dx"])
        nx, nth = V.shape[0], V.shape[2]
        Vp = jnp.concatenate([V[..., -1:], V, V[..., :1]], axis=2)
        BIGV = 1000.0
        v_cap, a_cap = self.params.v_max, 0.8 * G * float(np.tan(self.params.tilt_max))

        def value_fn(xp_state, aux):
            pf, vf, pe, ve = xp_state[:3], xp_state[3:6], aux[:3], aux[3:6]
            rel = pe[:2] - pf[:2]
            psi_los = jnp.arctan2(rel[1], rel[0])
            sp, se = jnp.sqrt(vf[0] ** 2 + vf[1] ** 2 + 1e-9), jnp.sqrt(ve[0] ** 2 + ve[1] ** 2 + 1e-9)
            # arctan2(0, 0) has a NaN gradient even in the branch where() does not select, so feed it a safe argument
            moving_p, moving_e = sp > 0.8, se > 0.8
            psi_p = jnp.where(moving_p, jnp.arctan2(jnp.where(moving_p, vf[1], 0.0), jnp.where(moving_p, vf[0], 1.0)), psi_los)
            psi_e = jnp.where(moving_e, jnp.arctan2(jnp.where(moving_e, ve[1], 0.0), jnp.where(moving_e, ve[0], 1.0)), psi_los)
            x = rel[0] * jnp.cos(psi_p) + rel[1] * jnp.sin(psi_p)
            y = -rel[0] * jnp.sin(psi_p) + rel[1] * jnp.cos(psi_p)
            th = jnp.arctan2(jnp.sin(psi_e - psi_p), jnp.cos(psi_e - psi_p))
            ix, iy = (x + L) / dx, (y + L) / dx
            it = jnp.mod((th + jnp.pi) / (2 * jnp.pi / nth), nth) + 1.0
            out = (ix < 0) | (ix > nx - 1) | (iy < 0) | (iy > nx - 1)
            val = map_coordinates(Vp, [jnp.clip(ix, 0, nx - 1)[None], jnp.clip(iy, 0, nx - 1)[None], it[None]], order=1, mode="nearest")[0]
            spin_up = jnp.maximum(0.97 * v_cap - sp, 0.0) / a_cap                  # the table assumes the pursuer is already at speed
            return jnp.where(out, BIGV, val + spin_up)

        return value_fn

    # --- solve ----------------------------------------------------------------
    def solve(self, x0, other, goal, w0, uprev, aux=None):
        z0 = np.concatenate([w0, [0.0]])
        aux = np.zeros(6) if aux is None else aux
        args = (jnp.asarray(x0), jnp.asarray(other), jnp.asarray(goal), jnp.asarray(uprev), jnp.asarray(aux))
        cache = {}

        def fg(z):
            key = z.tobytes()
            if key not in cache:
                v, g = self._fg(jnp.asarray(z), *args)
                cache.clear()
                cache[key] = (float(v), np.asarray(g))
            return cache[key]

        res = minimize(lambda z: fg(z)[0], z0, jac=lambda z: fg(z)[1], method="SLSQP",
                       bounds=self.bounds,
                       constraints=[{"type": "ineq",
                                     "fun": lambda z: np.asarray(self._con(jnp.asarray(z), *args)),
                                     "jac": lambda z: np.asarray(self._jac(jnp.asarray(z), *args))}],
                       options={"maxiter": self.cfg.max_iter, "ftol": self.cfg.ftol})
        z = res.x
        violation = float(max(0.0, -np.min(np.asarray(self._con(jnp.asarray(z), *args)))))
        return z[:-1], float(z[-1]), res, violation

    def positions(self, x0, w):
        return np.asarray(self.predict(jnp.asarray(x0), jnp.asarray(w))[:, :3])

    def command(self, w):
        """First-block command in physical units [phi_d, theta_d, delta].

        The solver meets the tilt-ball constraint only to its tolerance, so the
        applied command is projected onto the feasible set: actuator limits hold
        exactly for what the plant receives."""
        u = np.array(w[:3], dtype=float)
        norm = np.hypot(u[0], u[1])
        if norm > 1.0:
            u[:2] /= norm
        u[2] = np.clip(u[2], -1.0, 1.0)
        return u * self.scale[:3]


class PursuitGame:
    def __init__(self, pursuer: QuadParams, evader: QuadParams, cfg: GameConfig = GameConfig(), value=None, model=None):
        """model=dict(params=QuadParams, cfg=GameConfig): the pursuer's (possibly wrong) model of the evader, used when
        cfg.pursuer_model == "model"; default: the true evader."""
        self.cfg = cfg
        self.P = _AgentProblem(pursuer, "P", cfg, value=value)
        self.E = _AgentProblem(evader, "E", cfg)
        self.Em = _AgentProblem(model["params"], "E", model["cfg"]) if model else self.E
        e = blocks_expansion(cfg.blocks)
        self._expand = e                                   # (N, B)
        self._reduce = np.diag(1.0 / e.sum(axis=0)) @ e.T  # block means, (B, N)
        self.reset()

    def reset(self):
        self.wp = np.zeros(3 * self.P.b)
        self.we = np.zeros(3 * self.E.b)
        self.we_m = np.zeros(3 * self.E.b)     # the pursuer's own model of the evader's plan
        self.ue_m = np.zeros(3)
        self.up = np.zeros(3)      # last applied command, normalised
        self.ue = np.zeros(3)
        self._started = False

    def _shift(self, w):
        """Advance a block plan by one sample: drop the first sample, repeat the last."""
        W = w.reshape(-1, 3)
        samples = self._expand @ W
        shifted = np.vstack([samples[1:], samples[-1:]])
        return (self._reduce @ shifted).ravel()

    def plan(self, xp, xe, goal=None, evader_view=None, pursuer_prediction=None, skip_pursuer=False, model_goal=None):
        """Damped best-response iteration from the current states.

        (xp, xe) is the pursuer's view; `evader_view=(xp_seen, xe_own)` is the evader's, if different.
        skip_pursuer=True leaves the pursuer to an external controller (a baseline); the evader then plans
        against `pursuer_prediction` (an (N, 3) path), e.g. a constant-velocity extrapolation.

        Returns the two first-block commands and diagnostics."""
        goal = np.zeros(3) if goal is None else np.asarray(goal, float)
        a = self.cfg.damping
        xp_e, xe_e = evader_view if evader_view is not None else (xp, xe)
        if self._started:
            self.wp, self.we = self._shift(self.wp), self._shift(self.we)
            self.we_m = self._shift(self.we_m)
        slack, ok, change = 0.0, True, 0.0
        # status 8 is SLSQP's harmless stall at an optimum; what matters is that
        # the iterate is feasible and the solver did not report incompatibility
        usable = (lambda r, v: r.status in (0, 8, 9) and v <= self.cfg.max_violation)
        status_p, viol_p = 0, 0.0
        tgrid = (np.arange(1, self.P.n + 1) * self.cfg.dt)[:, None]
        for _ in range(self.cfg.sweeps):
            sp = 0.0
            if not skip_pursuer:
                if self.cfg.pursuer_model == "constvel":
                    other = xe[:3] + xe[3:6] * tgrid
                    aux = np.concatenate([other[-1], xe[3:6]])
                elif self.cfg.pursuer_model == "model":
                    mg = goal if model_goal is None else np.asarray(model_goal, float)
                    own_prev = self.P.positions(xp, self.wp)                   # what the pursuer expects to do
                    we_m, _, _, _ = self.Em.solve(xe, own_prev, mg, self.we_m, self.ue_m)
                    self.we_m = we_m
                    self.ue_m = we_m[:3].copy()
                    plan_e = np.asarray(self.Em.predict(jnp.asarray(xe), jnp.asarray(self.we_m)))
                    other = plan_e[:, :3]
                    aux = np.concatenate([other[-1], plan_e[-1, 3:6]])
                else:
                    plan_e = np.asarray(self.E.predict(jnp.asarray(xe), jnp.asarray(self.we)))
                    other = plan_e[:, :3]
                    aux = np.concatenate([other[-1], plan_e[-1, 3:6]])
                wp, sp, rp, vp = self.P.solve(xp, other, goal, self.wp, self.up, aux)
                change = np.abs(wp - self.wp).max()
                ok = ok and usable(rp, vp)
                status_p, viol_p = int(rp.status), vp
            else:
                wp = self.wp
            if pursuer_prediction is not None:
                other_e = np.asarray(pursuer_prediction)
            elif self.cfg.scheme == "simultaneous":
                other_e = self.P.positions(xp_e, self.wp)         # the pursuer's PREVIOUS plan
            if not skip_pursuer:
                self.wp = self.wp + a * (wp - self.wp)
            if pursuer_prediction is None and self.cfg.scheme != "simultaneous":
                other_e = self.P.positions(xp_e, self.wp)         # the pursuer's NEW plan
            we, se, re_, ve = self.E.solve(xe_e, other_e, goal, self.we, self.ue)
            change = max(change, np.abs(we - self.we).max())
            self.we = self.we + a * (we - self.we)
            slack = max(slack, sp, se)
            ok = ok and usable(re_, ve)
            self.last = dict(status_p=status_p, status_e=int(re_.status), viol_p=viol_p, viol_e=ve)
        self._started = True
        self.up, self.ue = self.wp[:3].copy(), self.we[:3].copy()
        gap = (float(np.linalg.norm(self.P.positions(xp, self.wp) - self.E.positions(xe, self.we), axis=1).min())
               if not skip_pursuer else float("nan"))
        info = dict(slack=slack, change=change, solver_ok=ok, **self.last, predicted_gap=gap)
        return self.P.command(self.wp), self.E.command(self.we), info
