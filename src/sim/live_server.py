"""Live WebSocket + HTTP server streaming CorridorEnv + DrosophilaAgent to Three.js.

Usage:
  python -m src.sim.live_server
Then open http://localhost:8000 in your browser.
"""

from __future__ import annotations

import argparse
import asyncio
import functools
import http.server
import json
import math
import threading
from pathlib import Path

import numpy as np
import websockets

from src.agent import DrosophilaAgent
from src.sim import CorridorEnv


class QuietHandler(http.server.SimpleHTTPRequestHandler):
    def log_message(self, format: str, *args) -> None:
        pass


def start_http_server(web_dir: Path, port: int) -> None:
    handler = functools.partial(QuietHandler, directory=str(web_dir))
    server = http.server.ThreadingHTTPServer(("0.0.0.0", port), handler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()


class LiveSimulation:
    def __init__(
        self,
        lr: float = 0.01,
        course: str = "open_loop",
        loop_hoops: bool | None = None,
        randomize: bool = False,
        weights: str | None = None,
        seed: int = 0,
    ) -> None:
        self.env = CorridorEnv(seed=seed, course=course, loop_hoops=loop_hoops, randomize=randomize)
        self.agent = DrosophilaAgent(lr=lr)
        if weights:
            self.agent.load_weights(weights)
        self.playing = True
        self.learn = lr > 0
        self.speed = 1.0
        self.episode = 0
        self.total_reward = 0.0
        self.last_reward = 0.0
        self.obs = self.env.reset()
        self.agent.reset()
        self.clients: set = set()

    def init_payload(self) -> dict:
        return {
            "type": "init",
            "walls": [list(w) for w in self.env.walls],
            "hoops": [
                {"cx": h.cx, "cy": h.cy, "nx": h.nx, "ny": h.ny, "width": h.width}
                for h in self.env.hoops
            ],
            "learn": self.learn,
            "playing": self.playing,
            "speed": self.speed,
        }

    def reset_episode(self, increment_ep: bool = False) -> dict:
        if increment_ep:
            self.episode += 1
        self.obs = self.env.reset()
        self.agent.reset()
        self.total_reward = 0.0
        self.last_reward = 0.0
        return {"type": "episode_reset", "episode": self.episode}

    def step_and_serialize(self) -> dict:
        out = self.agent.step(
            self.obs.gray,
            reward=self.last_reward,
            learn=self.learn,
            hoop_mask=self.obs.hoop_mask,
            hoop_dx=self.obs.hoop_dx,
            hoop_size=self.obs.hoop_size,
            hoop_visible=self.obs.hoop_visible,
        )
        res = self.env.step(out.yaw_cmd, out.forward_cmd)
        self.obs = res.obs
        self.last_reward = res.reward
        self.total_reward += res.reward

        # Smooth constant-altitude hover (fixes Z-jump teleport after 3rd hoop)
        z = 0.85 + 0.03 * math.sin(self.env.steps * 0.25)

        gray_u8 = (np.clip(self.obs.gray, 0.0, 1.0) * 255).astype(int).tolist()
        mask_u8 = (self.obs.hoop_mask > 0.5).astype(int).tolist()

        return {
            "type": "step",
            "episode": self.episode,
            "step": self.env.steps,
            "x": round(self.env.x, 4),
            "y": round(self.env.y, 4),
            "z": round(z, 4),
            "theta": round(self.env.theta, 4),
            "yaw_cmd": round(out.yaw_cmd, 3),
            "forward_cmd": round(out.forward_cmd, 3),
            "hoop_idx": self.obs.target_hoop_idx,
            "hoop_cooldowns": [int(c > 0) for c in self.env.hoop_cooldowns],
            "hoops_passed": self.env.hoops_passed,
            "reward": round(res.reward, 3),
            "total_reward": round(self.total_reward, 2),
            "saccade": bool(self.agent._saccade_steps > 0 or out.looming.spikes.sum().item() > 0),
            "blind_latch": bool(self.agent._blind_latch_steps > 0),
            "pfl3_l": round(float(out.cx.pfl3_left_rate.item()), 3),
            "pfl3_r": round(float(out.cx.pfl3_right_rate.item()), 3),
            "dopamine": round(float(out.dopamine), 3),
            "octopamine": round(float(out.octopamine), 3),
            "spike_rate": round(float(out.cx.spikes.mean().item()), 3),
            "gray": gray_u8,
            "hoop_mask": mask_u8,
            "hoop_dx": round(self.obs.hoop_dx, 3),
            "hoop_visible": self.obs.hoop_visible,
            "done": res.done,
            "collided": bool(res.info["collided"]),
            "success": bool(res.info["success"]),
        }


async def broadcast(sim: LiveSimulation, msg: dict) -> None:
    if not sim.clients:
        return
    data = json.dumps(msg)
    await asyncio.gather(*(c.send(data) for c in list(sim.clients)), return_exceptions=True)


async def handle_client(websocket, sim: LiveSimulation) -> None:
    sim.clients.add(websocket)
    try:
        await websocket.send(json.dumps(sim.init_payload()))
        async for raw in websocket:
            msg = json.loads(raw)
            cmd = msg.get("cmd")
            if cmd == "play":
                sim.playing = True
            elif cmd == "pause":
                sim.playing = False
            elif cmd == "reset":
                ev = sim.reset_episode(increment_ep=False)
                await broadcast(sim, ev)
            elif cmd == "set_learn":
                sim.learn = bool(msg.get("value", False))
            elif cmd == "set_speed":
                sim.speed = max(0.25, min(8.0, float(msg.get("value", 1.0))))
    except websockets.exceptions.ConnectionClosed:
        pass
    finally:
        sim.clients.discard(websocket)


async def sim_loop(sim: LiveSimulation) -> None:
    while True:
        if sim.playing and sim.clients:
            payload = sim.step_and_serialize()
            await broadcast(sim, payload)
            if payload["done"]:
                await asyncio.sleep(0.75)
                ev = sim.reset_episode(increment_ep=True)
                await broadcast(sim, ev)
        await asyncio.sleep(0.05 / sim.speed)


async def run_server(
    http_port: int,
    ws_port: int,
    lr: float,
    course: str,
    loop_hoops: bool | None,
    randomize: bool,
    weights: str | None,
    seed: int,
) -> None:
    web_dir = Path(__file__).resolve().parents[2] / "web"
    start_http_server(web_dir, http_port)
    sim = LiveSimulation(lr=lr, course=course, loop_hoops=loop_hoops, randomize=randomize, weights=weights, seed=seed)

    print(f"Live 3D Visualizer ready:")
    print(f"  Open in browser: http://localhost:{http_port}")
    print(f"  WebSocket port : ws://localhost:{ws_port}")

    async with websockets.serve(lambda ws: handle_client(ws, sim), "0.0.0.0", ws_port):
        await sim_loop(sim)


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--http-port", type=int, default=8000)
    p.add_argument("--ws-port", type=int, default=8765)
    p.add_argument("--lr", type=float, default=0.01)
    p.add_argument("--course", choices=("open_loop", "u_turn", "zigzag", "corner"), default="open_loop")
    p.add_argument("--loop-hoops", action="store_true", default=None)
    p.add_argument("--randomize", action="store_true")
    p.add_argument("--weights", type=str, default=None, help="Path to saved CX weights (.pt)")
    p.add_argument("--seed", type=int, default=0)
    args = p.parse_args()
    asyncio.run(
        run_server(
            args.http_port,
            args.ws_port,
            args.lr,
            args.course,
            args.loop_hoops,
            args.randomize,
            args.weights,
            args.seed,
        )
    )


if __name__ == "__main__":
    main()
