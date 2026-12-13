"""The CLI and desktop player share the same simulated controllers and end conditions."""
from contextlib import contextmanager
import json
import numpy as np

from go1_terrain import Go1Walk, Go1Stress, ROOT, transfer_validation
from mini2_go1 import Gains, initialize, simulation
from terrain_suite import plant_parameters
from outdoor_incline import InclineControl
from outdoor_fit import OutdoorEnv
from inspection_env import COMMAND_LIMIT, RESIDUAL_LIMIT
from src.viewer.catalog import FIELD, MANUAL
from src.resources import settings as active


class Motion:
    """3-axis residual actor, exported from PPO. Requires no torch on the viewer host."""
    def __init__(self, sim, config):
        with np.load(ROOT / config["weights"], allow_pickle=False) as data:
            self.layers = [(data[f"w{i}"], data[f"b{i}"]) for i in range(3)]
        self.last = np.zeros(3, np.float32)
        sim.start_limit_audit()
        sim.configure_servo(config["servo"])

    def step(self, sim, target):
        target = np.asarray(target, np.float32)
        x = np.concatenate((sim.observe(target), self.last))
        for w,b in self.layers[:-1]:
            x = np.tanh(w @ x + b)
        w,b = self.layers[-1]
        self.last[:] = np.clip(w @ x + b, -1., 1.)
        gain = 1. if np.any(target) else .6
        cmd = np.clip(target + gain * RESIDUAL_LIMIT * self.last, -COMMAND_LIMIT, COMMAND_LIMIT)
        sim.step(command=cmd)



def gains_for(cfg):
    fit = json.loads((ROOT / cfg["manual_feedback"]).read_text(encoding="utf-8"))
    return Gains(**fit["winner"]["parameters"])


def manual(args, output):
    cfg = active()
    gains = gains_for(cfg)
    sim = simulation(())
    sim.enable_go1_limits()
    motion = Motion(sim, cfg["motion"]) if args.case == "motion" else None
    initialize(sim, args.seed)
    body = sim.model.body("trunk").id
    if output:
        output.open(sim)
    else:
        print("Unitree Go1 | W/S 调速，A/D 转向，空格停车，R 复位" +
              ("，Q/E 侧移，S 可倒退" if motion else ""), flush=True)
    vx, vy, wz = (0.13 if not output else 0.), 0., 0.
    while output or sim.data.time < args.seconds:
        if output:
            vx, vy, wz = output.command
        if motion:
            if not output:
                vx, vy, wz = [(0.24,0,0),(0.,.16,0.),(-.18,0.,0.),(0.,0.,.5),(0.,0.,0.)][
                    min(4,int(sim.data.time / args.seconds * 5))]
            motion.step(sim, (vx, vy, wz))
        else:
            measured = float(sim.data.xmat[body].reshape(3, 3)[:, 0] @ sim.data.qvel[:3])
            cmd, offset = gains.command(vx, wz, measured)
            action = sim.policy.action(sim.observe(cmd))
            action[1::3] += offset
            sim.step(command=cmd, action=np.clip(action, -1.0, 1.0))
        if output:
            output.capture(sim, "manual", (vx, vy, wz))
        if sim.hard_floor or sim.data.xmat[body, 8] < 0.65:
            if not output:
                print("机身触地或失稳，仿真结束。")
            break
    if not output:
        print(json.dumps({"robot":"Go1", "mode":args.case, "x":float(sim.data.qpos[0]),
                          "y":float(sim.data.qpos[1]), "s":sim.data.time,
                          "rate_ticks":getattr(sim,"rate_excess",None),
                          "angle_ticks":getattr(sim,"angle_excess",None)}))
    return "机身触地或失稳"


def imitate(args, output):
    from imitation_follow import Follow, challenge
    from imitation_turn import load_policy
    from gesture_go1 import GestureRobot
    cfg = active()
    dog = GestureRobot(gains_for(cfg), args.seed)
    dog.sim.start_limit_audit()
    if cfg["imitation"].get("servo"):
        dog.sim.configure_servo(cfg["imitation"]["servo"])
    if output:
        output.open(dog.sim)
    else:
        print("Go1 | 合成人体关键点输入，连续蹲起、变频踏步、举手转向")
    path = ROOT / cfg["imitation"]["directory"]
    calibrated = cfg["imitation"]["turn_feedback"]
    elapsed = yaw = 0.
    for part in ("sweep","cadence","reach"):
        mapper = load_policy(path) if calibrated else Follow(path / "squat.npz")
        for t,_,stage,_,ft,points,track,*_ in challenge(part,args.seed,dog.dt):
            if elapsed >= args.seconds:
                return "到达演示时限"
            extra = dict(yaw=yaw) if calibrated else {}
            command = mapper.update(t,ft,points,track,**extra)
            state = dog.step(command)
            yaw = state["yaw"]
            elapsed += dog.dt
            if output:
                output.capture(dog.sim, part)
            if state["fallen"]:
                raise RuntimeError("跟随中失稳，仿真终止")
        if not output:
            print(json.dumps(dict(profile=part,seconds=elapsed,rate_ticks=dog.sim.rate_excess,
                                  angle_ticks=dog.sim.angle_excess,**state)))
    return "跟随演示结束"


@contextmanager
def observe(env, controller, output):
    """Read every 20 ms plant state, including intermediate ticks within a depth cycle."""
    if not output:
        yield
        return
    robot = env.robot
    output.open(robot, env.scene)
    tick = robot.step

    def capture(*args, **kwargs):
        state = tick(*args, **kwargs)
        if not getattr(robot, "warming", False):
            output.capture(robot, getattr(controller, "last_reason", "walk"))
        return state

    robot.step = capture
    try:
        yield
    finally:
        del robot.step


def terrain(args, output):
    if args.transfer:
        suite = "transfer5200" if args.seed in transfer_validation._panel.SEEDS else "transfer4900"
    else:
        suite = "historical18" if args.stress else "regular24"
    config = active()
    profile = config["terrain_profile"]
    model = args.model or ROOT / config["terrain_model"]
    env_type = Go1Walk if suite == "regular24" else Go1Stress
    controller_type = InclineControl
    if args.case in ("hills", "pavement"):
        from descent_exit import ReturnControl
        from field_distance import road
        # Opt-in long-route simulation only. The default edge-stop policy stays unchanged.
        profile = dict(profile, descent_speed=0.44, level_exit=True)
        controller_type = ReturnControl
        env = OutdoorEnv(args.case,args.seed,plant_parameters(profile),scene_factory=road)
    elif args.case in ("ridge_series","uneven_tiles"):
        env = OutdoorEnv(args.case,args.seed,plant_parameters(profile))
    else:
        env = env_type(args.case, args.seed, suite=suite, tuning=plant_parameters(profile))
    controller = controller_type(model, "learned", profile)
    obs = env.reset()
    info = None
    try:
        with observe(env, controller, output):
            while obs["t"] < args.seconds - 1e-8:
                action = controller.act(obs)
                obs, info = env.step(action)
                if info["collision"] or info["fallen"] or (info["reached"] and args.case != "edge"):
                    break
        if info and not output:
            print(json.dumps({"robot": "Go1", "case": args.case, "reason": controller.last_reason,
                              "speed_exceeded_ticks": env.robot.speed_exceeded,
                              **{k: info[k] for k in ("t", "x", "y", "fallen", "collision", "reached")}}))
        if info is None:
            return "到达演示时限"
        if info["fallen"]:
            return "发生失稳"
        if info["collision"]:
            return "发生碰撞"
        if args.case == "edge":
            return "临边观察结束"
        return "到达目标" if info["reached"] else "到达演示时限"
    finally:
        env.close()


def survey(args, output):
    from field_round import full_environment, record, end_check
    from trail_endurance import load_route
    long_route = args.case == "survey100"
    cfg = {"method":args.field_policy}
    if args.field_policy == "candidate":
        path = ROOT / "runs/walk_dec13_pm/field.json"
        cfg = json.loads(path.read_text(encoding="utf8"))["config"]
    if long_route:
        env,agent = load_route(cfg,args.seed,args.stress)
    else:
        env,agent = full_environment(cfg,args.surface,args.seed,args.stress)
    plant = env.robot
    if not output:
        print("Go1 硬质高程场实验 | 独立测试模式，未替换常规导航。",flush=True)
    try:
        with observe(env, agent, output):
            result = record(env, agent, args.field_policy, args.seconds)
            hold = end_check(plant) if result["reached"] and not result["fallen"] else None
        stable = bool(result["strict"] and hold and hold["stable"] and
                      (not long_route or result["advance"] >= 100.))
        if not output:
            print(json.dumps(dict(robot="Go1",stable=stable,stop_reason=plant.stop_reason,hold=hold,**result)))
        if stable:
            return "到达并站稳"
        if result["fallen"] or (hold and hold["fallen"]):
            return "发生失稳"
        if result["collision"]:
            return "发生碰撞"
        if result["exited"]:
            return "超出走廊"
        return "未满足稳定通过条件" if result["reached"] else "到达演示时限"
    finally:
        env.close()


def run(args, output=None):
    if args.case == "passage":
        from passage_view import check_replay
        release = ROOT / active().get("passage_replay", "runs/pass_equal_verified_dec13")
        if output:
            output.replay(release, args.seconds)
        else:
            check_replay(release, seconds=args.seconds)
        return "回放结束"
    if args.case in (*MANUAL, "imitate"):
        # The plant is cached for training. A new interactive run must never
        # inherit the previous scene's servo configuration or limiter state.
        simulation.cache_clear()
        return (imitate if args.case == "imitate" else manual)(args, output)
    return (survey if args.case in FIELD else terrain)(args, output)
