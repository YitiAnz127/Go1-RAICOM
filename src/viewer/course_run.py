"""Live, clock-limited specialised locomotion on the same desktop player."""
from pathlib import Path
import json

from src import ROOT
from src.resources import settings


class TimeLimit(Exception):
    pass


class Live:
    def __init__(self,args,output,entry=None):
        self.name=args.case
        self.seconds=args.seconds
        self.output=output
        self.entry=entry
        self.ticks=0

    def open(self,robot):
        if self.output:
            self.output.open(robot,Course(self.name,robot,self.entry))

    def capture(self,robot,phase,command=()):
        if self.ticks*.02>=self.seconds-1.e-8:raise TimeLimit
        self.ticks+=1
        if self.output:self.output.capture(robot,phase,tuple(command))


class Course:
    def __init__(self,case,robot,entry):
        self.case=case
        if case=="steps":
            self.goal=robot.stair_goal
            self.level=robot.stair_level
            self.side=robot.stair_side
            self.geometry=robot.stair_geometry
        else:
            self.geometry=entry.geometry
            self.kind=entry.trial.kind
            self.level=entry.trial.level
            self.goal=(self.geometry.bar_x+.66,0.)

    def install(self,root):
        from course_scene import stair_layout,bar_layout
        world=root.find("worldbody")
        if self.case=="steps":
            stair_layout(world,self.level,self.side,self.geometry)
        else:
            bar_layout(world,self.kind,self.level,self.geometry)


def run_course(args,output):
    if args.case=="circuit":
        from walk_circuit import run_case
        report=run_case(args.seed,stress=args.stress,capture=output,seconds=args.seconds)
    elif args.case=="steps":
        from stair_walk import run_case
        report=run_case(args.seed,stress=args.stress,capture=Live(args,output),seconds=args.seconds)
    else:
        from jump_audit import scenarios,run_case
        path=ROOT/settings()["adaptive_jump"]
        config=json.loads(path.read_text(encoding="utf8"))
        # Exercise the high end of the height range in both distributions.
        case,delay=list(scenarios(args.seed,6,"shift" if args.stress else "regular"))[-1]
        live=Live(args,output,case)
        try:
            report=run_case(case,delay,config,capture=live)
        except TimeLimit:
            report=dict(stable=False,timeout=True,total_s=live.ticks*.02)
    if args.headless:
        print(json.dumps(dict(robot="Go1",task=args.case,**report),allow_nan=False))
    if report["stable"]:return "通过并站稳"
    if report.get("timeout") or report.get("failure")=="time_limit":return "到达仿真时限"
    tail=report.get("continuation") or {}
    if report.get("fallen") or report.get("fall") or tail.get("fall"):return "发生失稳"
    if report.get("touch") or tail.get("touch"):return "碰撞横杆"
    if report.get("wall_hits"):return "碰撞挡板或站台"
    if report.get("bar_hits"):return "碰撞横杆"
    if report.get("limit") or tail.get("limit") or report.get("angle_ticks") or report.get("speed_ticks"):
        return "未满足关节约束"
    return "未满足稳定通过条件"
