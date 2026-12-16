"""The CLI and desktop player share the same simulated controllers and end conditions."""
from contextlib import contextmanager
import json
import numpy as np

from go1_terrain import Go1Walk, Go1Stress, ROOT, transfer_validation
from mini2_go1 import Gains, initialize, simulation
from terrain_suite import plant_parameters
from daily_control import controller as daily_controller
from outdoor_fit import OutdoorEnv
from velocity_servo import Operator, Trim
from src.viewer.catalog import FIELD, MANUAL, SKILLS
from src.resources import settings as active


def gains_for(cfg):
    fit = json.loads((ROOT / cfg["manual_feedback"]).read_text(encoding="utf-8"))
    return Gains(**fit["winner"]["parameters"])


def manual(args, output):
    cfg = active()
    gains = gains_for(cfg)
    sim = simulation(())
    motion = args.case == "motion"
    cfg_trim = cfg.get("velocity_trim", {}).get(args.case)
    operator = Operator(sim, gains, cfg["motion"], omni=motion,
                        trim=Trim(**cfg_trim) if cfg_trim else None,
                        residual=cfg.get("command_walk",{}).get(args.case))
    initialize(sim, args.seed)
    body = sim.model.body("trunk").id
    interactive=bool(output and not args.headless)
    if output:
        output.open(sim)
    if args.headless:
        print("Unitree Go1 | W/S 调速，A/D 转向，空格停车，R 复位" +
              ("，Q/E 侧移，S 可倒退" if motion else ""), flush=True)
    vx, vy, wz = (0.13 if not interactive else 0.), 0., 0.
    fallen=False
    while interactive or sim.data.time < args.seconds:
        if interactive:
            vx, vy, wz = output.command
        if motion and not interactive:
            vx, vy, wz = [(0.24,0,0),(0.,.16,0.),(-.18,0.,0.),(0.,0.,.5),(0.,0.,0.)][
                min(4,int(sim.data.time / args.seconds * 5))]
        operator.step((vx, vy, wz))
        if output:
            output.capture(sim, "manual", (vx, vy, wz))
        if sim.hard_floor or sim.data.xmat[body, 8] < 0.65:
            fallen=True
            if not interactive:
                print("机身触地或失稳，仿真结束。")
            break
    if not interactive:
        print(json.dumps({"robot":"Go1", "mode":args.case, "x":float(sim.data.qpos[0]),
                          "fallen":fallen,
                          "y":float(sim.data.qpos[1]), "s":sim.data.time,
                          "rate_ticks":getattr(sim,"rate_excess",None),
                          "angle_ticks":getattr(sim,"angle_excess",None)}))
    return "机身触地或失稳" if fallen else "到达指令时限"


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
            output.capture(robot, getattr(robot,"disturbance",None) or getattr(controller, "last_reason", "walk"))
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
    long_route=args.case in ("hills","pavement")
    if args.case in ("hills", "pavement"):
        from field_distance import road
        # Opt-in long-route simulation only. The default edge-stop policy stays unchanged.
        profile = dict(profile, descent_speed=0.44, level_exit=True)
        env = OutdoorEnv(args.case,args.seed,plant_parameters(profile),scene_factory=road)
    elif args.case in ("ridge_series","uneven_tiles"):
        env = OutdoorEnv(args.case,args.seed,plant_parameters(profile))
    else:
        env = env_type(args.case, args.seed, suite=suite, tuning=plant_parameters(profile))
    daily=None
    if config.get("daily_walk") and not args.model and not getattr(args,"baseline",False):
        daily=json.loads((ROOT/config["daily_walk"]).read_bytes())
    controller = daily_controller(model, profile, long_route, daily, plant=env.robot)
    obs = env.reset()
    info = None
    hold=None
    history=[]
    closest=float("inf")
    try:
        with observe(env, controller, output):
            while obs["t"] < args.seconds - 1e-8:
                action = controller.act(obs)
                obs, info = env.step(action)
                if args.case=="edge":
                    closest=min(closest,float(env.scene.edge_x-info["max_front_x"]))
                    history.append([info["x"],info["y"],action[0],action[1]])
                if info["collision"] or info["fallen"] or (info["reached"] and args.case != "edge"):
                    break
            reason=controller.last_reason
            if info and info["reached"] and args.case!="edge" and not (info["fallen"] or info["collision"]):
                from daily_assess import park
                controller.last_reason="settle"
                hold=park(env.robot)
            if info and args.case=="edge" and len(history)>=11:
                recent=np.array(history[-11:])
                drift=float(np.linalg.norm(recent[:,:2]-recent[0,:2],axis=1).max())
                parked=bool(drift<=.075 and np.max(abs(recent[:,2]))<=.035 and np.max(abs(recent[:,3]))<=.15)
                advanced=float(info["x"]-env.origin[0])
                hold=dict(drift=drift,closest_front_clearance_m=closest,advanced=advanced,
                          stable=bool(parked and advanced>=.35 and closest>=0 and
                                      env.scene.edge_x-info["front_x"]<=1.25 and
                                      not (info["fallen"] or info["collision"] or env.robot.speed_exceeded or
                                           env.robot.position_exceeded or env.robot.max_effort>1.00001)))
        if info and args.headless:
            print(json.dumps({"robot": "Go1", "case": args.case, "reason": reason,
                              "controller":"daily" if daily else "legacy",
                              "stable":bool(hold and hold["stable"]),"hold":hold,
                              "angle_exceeded_ticks":env.robot.position_exceeded,
                              "peak_speed_ratio":env.robot.max_speed,"peak_effort_ratio":env.robot.max_effort,
                              "effort_at_limit_ticks":env.robot.effort_at_limit,
                              "speed_exceeded_ticks": env.robot.speed_exceeded,
                              **{k: info[k] for k in ("t", "x", "y", "fallen", "collision", "reached")}}))
        if info is None:
            return "到达演示时限"
        if info["fallen"] or (hold and hold.get("fallen")):
            return "发生失稳"
        if info["collision"] or (hold and hold.get("collision")):
            return "发生碰撞"
        if args.case == "edge":
            return "临边停车稳定" if hold and hold["stable"] else "未满足临边停车条件"
        if hold is not None:
            return "到达并站稳" if hold["stable"] else "未满足停车或关节约束"
        return "到达演示时限"
    finally:
        env.close()


def survey(args, output):
    from field_round import full_environment, record, end_check
    from trail_endurance import load_route
    long_route = args.case == "survey100"
    cfg = {"method":args.field_policy}
    if args.field_policy == "balance":
        cfg=active()["field"]["profiles"][args.case]
        if cfg.get("method")!="balance":
            raise ValueError("自适应行走模型配置有误")
    if long_route:
        env,agent = load_route(cfg,args.seed,args.stress)
    elif args.case=="grove":
        from search_route import assemble
        env,agent=assemble(cfg,args.seed,args.stress)
    elif args.case=="push":
        from push_recovery import assemble
        env,agent=assemble(cfg,args.seed,args.stress)
    else:
        env,agent = full_environment(cfg,args.surface,args.seed,args.stress)
    plant = env.robot
    if args.headless:
        print("Go1 野外行走 | MuJoCo 刚性地形仿真",flush=True)
    try:
        log=None
        if args.capture:
            from ground_log import GroundLog
            log=GroundLog(env,agent,args.capture,"depth" if args.depth_only else "rgb")
        with observe(env, agent, output):
            result = record(env, log or agent, args.field_policy, args.seconds)
            agent.last_reason="settle"
            hold = end_check(plant) if result["reached"] and not result["fallen"] else None
        if args.case=="push":
            result.update(env.pulses.report())
        if args.case=="grove":
            result.update(obstacles_tracked=agent.avoided,contacts=sorted(plant.contact_names))
        stable = bool(result["strict"] and hold and hold["stable"] and
                      result.get("all_recovered",True) and
                      (not long_route or result["advance"] >= 100.))
        if args.headless:
            report=dict(robot="Go1",case=args.case,stable=stable,stop_reason=plant.stop_reason,hold=hold,**result)
            if log:
                notes=log.finish(args.case,args.seed,report)
                report["capture"]={"directory":str(args.capture),"frames":notes["frames"],
                                   "images":notes["images"],"selected":notes["selected"]}
            print(json.dumps(report,allow_nan=False))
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
    if getattr(args,"audit",None) and output is None:
        from motion_quality import MotionProbe
        probe=MotionProbe()
        try:
            outcome=run(args,probe)
            report=probe.finish(args.audit,raw=args.signals,outcome=dict(
                  scene=args.case,seed=args.seed,stress=args.stress,policy=args.field_policy,
                  revision=active()["revision"],result=outcome))
            print(json.dumps(dict(audit=str(args.audit),within_limits=report["within_limits"],
                                  limits=report["limits"],contact=report["contact"],work=report["work"]),
                             allow_nan=False))
            return outcome
        finally:probe.detach()
    if args.case in SKILLS:
        from src.viewer.course_run import run_course
        return run_course(args,output)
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
