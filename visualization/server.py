"""Local web dashboard.

A background thread runs the Trainer (live, sped up, or turbo) and the HTTP server
streams snapshots of the race to the browser with Server-Sent Events. Only the Python
standard library is used for serving.

    GET  /                 the dashboard (visualization/web/index.html)
    GET  /api/track        geometry of the track currently on screen
    GET  /api/history      per-generation statistics
    GET  /api/config       current tunables
    GET  /api/stream       SSE stream of race frames (~30 fps)
    POST /api/control      {"cmd": ..., ...} commands from the UI
"""
from __future__ import annotations

import json
import math
import threading
import time
from dataclasses import asdict
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import numpy as np

from config import Config
from evolution.evolution import Race, Trainer
from simulation.environment import RACING, STATUS_NAMES
from simulation.tracks import TRACKS, TRACK_NAMES, Track, load_track

WEB_DIR = Path(__file__).parent / "web"
SAVE_PATH = Path(__file__).resolve().parent.parent / "saved_models" / "latest.npz"
FPS = 30
COMPARE_COLORS = ["#ff5d5d", "#ffb547", "#e8e05a", "#58e0a0", "#4cc9ff", "#b388ff"]


def _clean(x):
    """JSON-safe floats (NaN/inf -> None)."""
    if isinstance(x, float) and not math.isfinite(x):
        return None
    if isinstance(x, dict):
        return {k: _clean(v) for k, v in x.items()}
    if isinstance(x, list):
        return [_clean(v) for v in x]
    return x


class Lab:
    """Owns the trainer and decides what is simulated each tick."""

    def __init__(self, cfg: Config, seed: int | None = None):
        self.lock = threading.RLock()
        self.trainer = Trainer(cfg, seed)
        self.running = True
        self.speed = 2.0            # simulated seconds per real second; 0 = max (turbo)
        self.turbo_until: int | None = None   # run headless-fast until this generation
        self.replay: Race | None = None
        self.replay_labels: list[str] = []
        self.replay_colors: list[str] = []
        self.replay_track: Track | None = None
        self.replay_hold = 0.0
        self.gen_version = 0
        self.message = "Generation 1 — random brains"
        self._acc = 0.0
        threading.Thread(target=self._loop, daemon=True).start()

    # ----------------------------------------------------------------- loop

    def _loop(self) -> None:
        last = time.perf_counter()
        while True:
            now = time.perf_counter()
            elapsed, last = min(now - last, 0.1), now
            with self.lock:
                self._tick(elapsed)
            time.sleep(0.004)

    def _tick(self, elapsed: float) -> None:
        dt = self.trainer.cfg.physics.dt
        if self.replay is not None:
            if self.replay.sim.done:
                self.replay_hold += elapsed
                if self.replay_hold > 2.0:          # loop the replay
                    self.replay = self.trainer.replay_race(self.replay.drivers.genomes, self.replay_track)
                    self.replay_hold = 0.0
                return
            self._acc += elapsed * max(self.speed, 1.0) if self.speed else elapsed * 4
            while self._acc >= dt and not self.replay.sim.done:
                self.replay.step()
                self._acc -= dt
            return

        if not self.running:
            return
        turbo = self.speed == 0 or self.turbo_until is not None
        if turbo:
            deadline = time.perf_counter() + 0.03
            while time.perf_counter() < deadline:
                if self._train_step(5):
                    break
        else:
            self._acc += elapsed * self.speed
            steps = int(self._acc / dt)
            self._acc -= steps * dt
            if steps:
                self._train_step(min(steps, 200))

    def _train_step(self, n: int) -> bool:
        stats = self.trainer.step(n)
        if stats is None:
            return False
        self.gen_version += 1
        lap = f"{stats.best_lap:.2f}s" if math.isfinite(stats.best_lap) else "—"
        self.message = (f"Gen {stats.generation}: best {stats.best_fitness:,.0f} · "
                        f"{stats.completion_rate:.0%} finished · best lap {lap}")
        if self.turbo_until is not None and self.trainer.generation >= self.turbo_until:
            self.turbo_until = None
        return True

    # -------------------------------------------------------------- commands

    def command(self, cmd: dict) -> dict:
        c = cmd.get("cmd")
        t = self.trainer
        with self.lock:
            if c == "toggle_run":
                self.running = not self.running
            elif c == "speed":
                self.speed = float(cmd["value"])
            elif c == "run_gens":
                self._exit_replay()
                self.running = True
                self.turbo_until = t.generation + int(cmd.get("n", 1))
            elif c == "stop_turbo":
                self.turbo_until = None
            elif c == "reset":
                self._exit_replay()
                t.reset()
                self.turbo_until = None
                self.gen_version += 1
                self.message = "Reset — new random population"
            elif c == "track":
                self._exit_replay()
                t.set_track(cmd["name"], int(cmd.get("seed", 0)))
                self.message = f"Track → {cmd['name']} (population kept: testing generalisation)"
            elif c == "replay":
                return self._start_replay(cmd)
            elif c == "compare":
                return self._start_compare(cmd)
            elif c == "exit_replay":
                self._exit_replay()
            elif c == "config":
                self._apply_config(cmd.get("values", {}))
            elif c == "save":
                path = t.save(SAVE_PATH)
                self.message = f"Saved to {path.name}"
            elif c == "load":
                if not SAVE_PATH.exists():
                    return {"ok": False, "error": "no saved run"}
                self._exit_replay()
                self.trainer = Trainer.load(SAVE_PATH)
                self.gen_version += 1
                self.message = f"Loaded run at generation {self.trainer.generation}"
            else:
                return {"ok": False, "error": f"unknown command {c}"}
        return {"ok": True}

    def _replay_track(self, name: str | None) -> Track:
        if not name or name == self.trainer.track.name:
            return self.trainer.track
        return load_track(name)

    def _start_replay(self, cmd: dict) -> dict:
        t = self.trainer
        if not t.best_genomes:
            return {"ok": False, "error": "finish at least one generation first"}
        gen = cmd.get("gen")
        if gen is None:
            genome, gen = t.best_genome_ever, t.best_generation_ever
        else:
            gen = int(np.clip(gen, 1, len(t.best_genomes)))
            genome = t.best_of(gen)
        self.replay_track = self._replay_track(cmd.get("track"))
        self.replay = t.replay_race(genome[None, :], self.replay_track)
        self.replay_labels = [f"Gen {gen} best"]
        self.replay_colors = ["#4cc9ff"]
        self.replay_hold = 0.0
        self.message = f"Replaying the best driver of generation {gen} on {self.replay_track.name}"
        return {"ok": True}

    def _start_compare(self, cmd: dict) -> dict:
        t = self.trainer
        n = len(t.best_genomes)
        if n == 0:
            return {"ok": False, "error": "finish at least one generation first"}
        gens = cmd.get("gens") or sorted({1, max(1, n // 4), max(1, n // 2), max(1, 3 * n // 4), n})
        gens = [int(np.clip(g, 1, n)) for g in gens][: len(COMPARE_COLORS)]
        self.replay_track = self._replay_track(cmd.get("track"))
        self.replay = t.replay_race(np.array([t.best_of(g) for g in gens]), self.replay_track)
        self.replay_labels = [f"Gen {g}" for g in gens]
        self.replay_colors = COMPARE_COLORS[: len(gens)]
        self.replay_hold = 0.0
        self.message = "Comparing best drivers: " + ", ".join(self.replay_labels)
        return {"ok": True}

    def _exit_replay(self) -> None:
        if self.replay is not None:
            self.replay = None
            self.message = f"Back to training — generation {self.trainer.generation}"

    def _apply_config(self, v: dict) -> None:
        cfg = self.trainer.cfg
        ev, race = cfg.evolution, cfg.race
        if "population" in v:
            ev.population = int(np.clip(v["population"], 4, 1000))
        if "elite" in v:
            ev.elite = int(np.clip(v["elite"], 0, ev.population))
        for k in ("mutation_rate", "mutation_strength", "crossover_rate", "survivor_frac"):
            if k in v:
                setattr(ev, k, float(v[k]))
        if "laps" in v:
            race.laps = int(np.clip(v["laps"], 1, 10))
        if "max_time" in v:
            race.max_time = float(np.clip(v["max_time"], 5, 600))
        for k, val in v.get("fitness", {}).items():
            if hasattr(cfg.fitness, k):
                setattr(cfg.fitness, k, float(val))
        self.message = "Settings updated (applied from the next generation)"

    # ------------------------------------------------------------- snapshots

    def frame(self) -> dict:
        with self.lock:
            t = self.trainer
            race = self.replay if self.replay is not None else t.race
            sim = race.sim
            c = sim.cars
            alive = sim.status == RACING
            order = np.lexsort((-sim.progress, ~alive))   # alive first, then furthest
            leader = int(order[0])
            cars = np.column_stack([c.position, c.heading, sim.status]).round(2).ravel().tolist()
            return _clean({
                "mode": "replay" if self.replay is not None else "train",
                "running": self.running,
                "speed": self.speed,
                "turbo": self.turbo_until is not None or self.speed == 0,
                "turboUntil": self.turbo_until,
                "generation": t.generation,
                "genVersion": self.gen_version,
                "track": sim.track.name,
                "time": round(sim.time, 2),
                "n": sim.n,
                "alive": int(alive.sum()),
                "finished": int((sim.status == 4).sum()),
                "cars": cars,
                "leader": leader,
                "leaderRays": sim.rays[leader].round(2).tolist(),
                "leaderActions": race.actions[leader].round(3).tolist(),
                "leaderSpeed": round(float(c.speed[leader]), 2),
                "leaderProgress": round(float(sim.progress[leader] / (sim.cfg.race.laps * sim.track.length)), 4),
                "leaderStatus": STATUS_NAMES[int(sim.status[leader])],
                "labels": self.replay_labels,
                "colors": self.replay_colors,
                "lapTimes": [round(float(x), 2) if math.isfinite(x) else None for x in sim.finish_times()][:8]
                if self.replay is not None else [],
                "message": self.message,
                "bestEver": t.best_fitness_ever if t.best_genomes else None,
                "bestEverGen": t.best_generation_ever,
            })

    def track_json(self, name: str | None) -> dict:
        with self.lock:
            if name and name != self.trainer.track.name:
                tr = load_track(name)
            elif self.replay is not None:
                tr = self.replay.sim.track
            else:
                tr = self.trainer.track
            pos, head = tr.start_pose()
            r = lambda a: a.round(2).tolist()  # noqa: E731
            return {
                "name": tr.name, "description": tr.description, "length": tr.length,
                "halfWidth": tr.half_width, "left": r(tr.left), "right": r(tr.right),
                "center": r(tr.center), "start": r(pos), "startHeading": head,
                "rayAngles": np.deg2rad(self.trainer.cfg.sensors.ray_angles_deg).round(4).tolist(),
                "rayLength": self.trainer.cfg.sensors.ray_length,
                "carLength": 5.0, "carWidth": 2.0,
                "tracks": [{"name": k, "description": v[0]} for k, v in TRACKS.items()],
            }

    def history_json(self) -> dict:
        with self.lock:
            return _clean({"history": [asdict(h) for h in self.trainer.history]})

    def config_json(self) -> dict:
        with self.lock:
            cfg = self.trainer.cfg
            return {"config": cfg.to_dict(), "network": self.trainer.layout.describe(),
                    "tracks": TRACK_NAMES, "savedRun": SAVE_PATH.exists()}


def make_handler(lab: Lab):
    class Handler(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def log_message(self, *args):  # keep the terminal quiet
            pass

        def _send(self, body: bytes, ctype: str, code: int = 200) -> None:
            self.send_response(code)
            self.send_header("Content-Type", ctype)
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(body)

        def _json(self, obj, code: int = 200) -> None:
            self._send(json.dumps(obj).encode(), "application/json", code)

        def do_GET(self):
            path, _, query = self.path.partition("?")
            params = dict(p.split("=", 1) for p in query.split("&") if "=" in p)
            if path in ("/", "/index.html"):
                self._send((WEB_DIR / "index.html").read_bytes(), "text/html; charset=utf-8")
            elif path == "/api/track":
                self._json(lab.track_json(params.get("name")))
            elif path == "/api/history":
                self._json(lab.history_json())
            elif path == "/api/config":
                self._json(lab.config_json())
            elif path == "/api/stream":
                self._stream()
            else:
                self._send(b"not found", "text/plain", 404)

        def do_POST(self):
            if self.path != "/api/control":
                return self._send(b"not found", "text/plain", 404)
            n = int(self.headers.get("Content-Length", 0))
            try:
                cmd = json.loads(self.rfile.read(n) or b"{}")
                self._json(lab.command(cmd))
            except Exception as e:  # surface errors in the UI instead of killing the thread
                self._json({"ok": False, "error": str(e)}, 400)

        def _stream(self):
            self.send_response(200)
            self.send_header("Content-Type", "text/event-stream")
            self.send_header("Cache-Control", "no-store")
            self.send_header("Connection", "keep-alive")
            self.end_headers()
            try:
                while True:
                    data = json.dumps(lab.frame(), separators=(",", ":"))
                    self.wfile.write(f"data: {data}\n\n".encode())
                    self.wfile.flush()
                    time.sleep(1 / FPS)
            except (BrokenPipeError, ConnectionResetError):
                pass

    return Handler


def serve(cfg: Config | None = None, host: str = "127.0.0.1", port: int = 8000, seed: int | None = None) -> None:
    lab = Lab(cfg or Config(), seed)
    server = ThreadingHTTPServer((host, port), make_handler(lab))
    server.daemon_threads = True
    print(f"Evolutionary Racing lab running at http://{host}:{port}  (Ctrl+C to stop)")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
