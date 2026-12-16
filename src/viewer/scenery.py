"""Render-only scene assembly. No geometry from this module enters the dynamics or camera."""
import xml.etree.ElementTree as ET
import numpy as np
import mujoco

from src import ROOT

ASSETS = ROOT / "vendor/weeble/assets/go1"
WHITE = ".94 .96 .95 1"
TEAL = ".02 .57 .53 1"
AMBER = "1 .58 .13 1"
INK = ".13 .21 .24 1"


def vec(values):
    return " ".join(f"{v:.6g}" for v in values)


def decor(world, pos, size, color, kind="box", **attrs):
    return ET.SubElement(world, "geom", type=kind, pos=vec(pos), size=vec(size),
                         rgba=color, contype="0", conaffinity="0", group="4",
                         mass="0", **attrs)


def lighting(root):
    assets = root.find("asset")
    vis = root.find("visual")
    vis.find("global").attrib.update(offwidth="1600", offheight="1000", fovy="40")
    vis.find("quality").attrib.update(shadowsize="4096", offsamples="4")
    vis.find("headlight").attrib.update(ambient=".50 .52 .56", diffuse=".25 .26 .28",
                                       specular=".20 .21 .23")
    vis.find("map").attrib.update(fogstart="5", fogend="24", znear=".02", zfar="100",
                                  shadowclip="10", shadowscale="1")
    vis.find("rgba").set("fog", ".81 .87 .91 1")
    sky = root.find(".//texture[@type='skybox']")
    sky.attrib.update(rgb1=".33 .61 .81", rgb2=".86 .92 .96", width="384", height="384")
    tex = root.find(".//texture[@name='groundplane']")
    tex.attrib.update(rgb1=".76 .79 .80", rgb2=".735 .765 .775", markrgb=".61 .66 .67",
                      mark="edge", width="256", height="256")
    root.find(".//material[@name='groundplane']").attrib.update(
        texrepeat="1.25 1.25", specular=".04", shininess=".12")
    world = root.find("worldbody")
    sun = world.find("light")
    sun.attrib.clear()
    sun.attrib.update(name="sun", directional="true", pos="1 -2 5", dir="-.42 .5 -.92",
                      diffuse=".52 .49 .44", specular=".27 .25 .23", castshadow="true")
    for name, color, reflection in (("shell", ".77 .80 .82 1", ".32"),
                                    ("motor", ".20 .25 .30 1", ".45"),
                                    ("arm", ".40 .47 .51 1", ".43"),
                                    ("leg", ".115 .16 .19 1", ".28")):
        ET.SubElement(assets, "material", name=name, rgba=color, specular=reflection,
                      shininess=".52")
    for body in world.findall("body"):
        if not body.get("name", "").endswith("trunk"):
            continue
        for mesh in body.iter("geom"):
            if mesh.get("class") == "visual":
                part = mesh.get("mesh", "").split("_")[0]
                mesh.set("material", {"trunk":"shell","hip":"motor","thigh":"arm",
                                      "calf":"leg"}.get(part, "motor"))
        # Thin painted livery, confined to the display model.
        for side in (-1, 1):
            decor(body, (.026, side*.0968, .005), (.068,.0012,.012), INK)
            decor(body, (.08, side*.0981, .005), (.013,.001,.0122), TEAL)
            decor(body, (.252, side*.032, .051), (.011,.011,.007), INK, "ellipsoid")
        decor(body, (.293, 0, .009), (.008, .049, .023), INK, "ellipsoid")
        for y in (-.029, .029):
            decor(body, (.300,y,.011), (.0035,.008,.008), ".03 .11 .13 1", "ellipsoid")
            decor(body, (.303,y,.013), (.001,.003,.003), ".39 .95 .92 1", "ellipsoid")


def park(world, length, level):
    # The props sit outside the instrumented lane. They give the follow camera
    # a stationary horizon and a sense of scale, including on long traversals.
    rng = np.random.default_rng(7055)
    for side in (-1,1):
        for i, x in enumerate(np.arange(-9., length+11., 3.6 if length < 30 else 6.)):
            y = side * rng.uniform(4.0, 6.8)
            x += rng.uniform(-.6, .6)
            scale = rng.uniform(.72, 1.18)
            decor(world, (x,y,level+.68), (.073,.76), ".38 .30 .23 1", "cylinder")
            tone = (".22 .45 .34 1", ".36 .55 .38 1", ".24 .46 .42 1")[i%3]
            decor(world, (x,y,level+1.74*scale), (.7*scale,.67*scale,1.05*scale), tone, "ellipsoid")
            decor(world, (x+.39,y+.1,level+1.48*scale), (.58,.54,.71*scale), tone, "ellipsoid")
        for i, x in enumerate(np.arange(-9.,length+11.,2.2 if length < 30 else 4.)):
            y = side * rng.uniform(3.18, 3.75)
            decor(world, (x,y,level), (rng.uniform(.50,1.05),.5,rng.uniform(.24,.59)),
                  (".32 .54 .40 1", ".42 .59 .38 1")[i%2], "ellipsoid")
        decor(world, (length/2,side*7.5,level+.30), (length/2+18,.15,.42), ".64 .71 .69 1")
        for x in np.arange(-12.,length+16.,7.):
            h = rng.uniform(1.4,3.7)
            decor(world, (x,side*rng.uniform(11,15),level+h), (3.,2.6,h), ".68 .76 .79 1")


def goal(world, scene):
    if scene.case == "edge":
        return
    x,y = scene.goal[:2]
    h = scene.floor_height(x,y) if hasattr(scene,"floor_height") else 0.
    # Dashed finish stripe. The ground contact geometry remains unchanged.
    for i in range(-4,5):
        decor(world,(x,y+i*.114,h+.002),(.031,.038,.0015),TEAL)
    for side in (-1,1):
        decor(world,(x,y+side*.54,h+.002),(.075,.015,.0016),TEAL)


def course_markings(world):
    from walk_circuit import ORIGIN, DOCK, HALF, PATHS
    from math import atan2, hypot
    stripe=".075 .115 .135 1"
    for point,w,h in [((2.5,0.),2.5,.009),((2.5,4.),2.5,.009),
                      ((0.,2.),.009,2.),((5.,2.),.009,2.)]:
        decor(world,(*(ORIGIN-point),.001),(w,h,.001),INK)
    paths=[[DOCK,(4.70,2.60)],[(3.20,3.68),(2.26,3.68)],
           [(1.55,2.96)]+[p[:2] for segment in PATHS for p in segment]+[DOCK]]
    for path in paths:
        for a,b in zip(path,path[1:]):
            start,end=ORIGIN-a,ORIGIN-b
            delta=end-start
            centre=(start+end)*.5
            decor(world,(*centre,.00085),(hypot(*delta)*.5+.01,.05,.00065),stripe,
                  euler=f"0 0 {atan2(delta[1],delta[0])}")
    for i,path in enumerate(PATHS):
        xy=ORIGIN-path[-1][:2]
        decor(world,(*xy,.0025),(.053,.001),AMBER if i!=2 else ".88 .16 .12 1","cylinder")
    decor(world,(*(ORIGIN-DOCK),.003),(*HALF,.0014),".07 .34 .63 1")
    for geo in world.findall("geom"):
        key=geo.get("name","")
        if key.startswith("baffle_"):
            x,y,z=map(float,geo.get("pos").split())
            dx,dy,h=map(float,geo.get("size").split())
            decor(world,(x,y,z+h+.001),(dx+.001,dy+.001,.002),
                  AMBER if "station" in key else TEAL)


def decorate(root, scene, name):
    lighting(root)
    world = root.find("worldbody")
    if name in ("steps","hurdle","circuit"):
        for g in world.findall("geom"):
            key=g.get("name","")
            if key.startswith("stair_"):
                x,y,z=map(float,g.get("pos").split())
                a,b,h=map(float,g.get("size").split())
                g.set("rgba",(".30 .43 .47 1",".35 .52 .56 1",".36 .60 .60 1")[int(key[-1])-1])
                for side in (-1,1):
                    decor(world,(x+side*(a-.009),y,z+h+.001),(.008,b,.001),WHITE)
                    decor(world,(x,y+side*(b-.009),z+h+.001),(a,.008,.001),WHITE)
            elif key=="bar":
                g.set("rgba",".94 .35 .09 1")
                x,y,z=map(float,g.get("pos").split())
                for offset in (-.47,-.31,.31,.47):
                    decor(world,(x,y+offset,2*z+.001),(.019,.038,.001),WHITE)
        if name=="circuit":
            course_markings(world)
        elif name=="hurdle":
            for sign in (-1,1):
                decor(world,(.95,sign*.67,.001),(2.1,.008,.001),TEAL)
        else:
            x,y=scene.goal
            for i in range(-4,5):
                decor(world,(x+i*.114,y,.002),(.038,.028,.0015),TEAL)
        return
    if name == "passage":
        for g in world.findall("geom"):
            key = g.get("name","")
            if key.startswith("trackmark"):
                continue
            if "lane_" not in key:
                continue
            tint = ".99 .43 .16 1" if key.startswith("lane_0") else TEAL
            x,y,z = map(float,g.get("pos").split())
            a,b,h = map(float,g.get("size").split())
            if "baffle" in key:
                g.set("rgba", ".34 .42 .48 1" if "panel" in key else ".51 .59 .63 1")
                decor(world,(x,y,z+h+.001),(a,b,.002),tint)
            else:
                g.set("rgba", ".41 .49 .55 1" if key.endswith("_2") else ".31 .38 .44 1")
                for sign in (-1,1):
                    decor(world,(x+sign*(a-.009),y,z+h+.001),(.009,b,.001),WHITE)
                    decor(world,(x,y+sign*(b-.009),z+h+.001),(a,.009,.001),WHITE)
        decor(world,(-.64,0,.001),(3.35,.009,.0008),".44 .53 .56 1")
        return
    if scene is None:
        for x in range(-6, 26, 2):
            for y in (-1.45, 1.45):
                decor(world, (x,y,.001), (.055,.012,.0008), TEAL)
        return
    outdoors = scene.case in ("sidewalk","ramp","curb","depth_loss","edge")
    field = hasattr(scene, "grid")
    dist = float(scene.goal[0])
    for g in world.findall("geom"):
        key = g.get("name", "")
        if key == "floor":
            if field:
                g.set("rgba", ".68 .64 .48 1")
            elif outdoors:
                g.set("rgba", ".48 .63 .48 1")
            else:
                g.attrib.pop("rgba", None)
                g.set("material", "groundplane")
        elif key.startswith("terrain_"):
            g.set("rgba", ".72 .75 .76 1")
            if key == "terrain_threshold":
                g.set("rgba", ".70 .44 .24 1")
            if "_joint_" in key:
                g.set("rgba", ".53 .60 .63 1")
            if key in ("terrain_curb", "terrain_ramp", "terrain_ramp_top"):
                g.set("rgba", ".58 .67 .70 1")
        elif key.startswith(("patch_", "tile_")):
            g.set("rgba", (".68 .71 .72 1", ".57 .64 .67 1", ".69 .67 .61 1")[int(key.split("_")[-1])%3])
        elif "bollard" in key or "verge" in key:
            g.set("rgba", INK)
            x,y,z = map(float, g.get("pos").split())
            a,b,h = map(float, g.get("size").split())
            for dz,clr in ((.075,AMBER),(.14,WHITE)):
                decor(world,(x,y,z+h-dz),(a+.001,b+.001,.018),clr,
                      name=f"trim_{key}_{int(dz*1000)}")
        elif "chair" in key or "table" in key:
            g.set("rgba", INK if "leg" in key else ".72 .47 .28 1")
        elif key.startswith("hazard_trunk_"):
            x,y,z=map(float,g.get("pos").split())
            r,h=map(float,g.get("size").split())
            g.set("rgba",".36 .265 .203 1")
            for dz,dy,scale in ((.18,.09,1.),(.61,-.05,.78)):
                decor(world,(x,y+dy,z+h+dz),(.52*scale,.54*scale,.68*scale),
                      ".20 .43 .30 1","ellipsoid")
            decor(world,(x,y,.52),(r+.002,.024),AMBER,"cylinder")
        elif key.startswith("hazard_stone_"):
            g.set("rgba",".42 .475 .46 1")
        elif "post_" in key:
            g.set("rgba", ".33 .42 .48 1")
    if outdoors:
        level = -.40 if scene.case == "edge" else -.16
        if field:
            level = scene.minimum-.12
            decor(world, (dist/2,0,level), (dist/2+36,32,.01), ".48 .61 .47 1")
            for x in np.arange(0,dist,5.):
                for side in (-1,1):
                    y = side*2.08
                    decor(world,(x,y,.10),(.018,.018,.26),WHITE)
                    decor(world,(x,y,.34),(.019,.019,.045),TEAL)
        else:
            w = scene.half_width
            endpoint = scene.feature_x if scene.case=="edge" else dist+2.
            for side in (-1,1):
                y = side*(w-.027)
                decor(world,((endpoint-4.)*.5,y,.001),((endpoint+4.)*.5,.009,.001),WHITE)
                if scene.case in ("curb", "ramp"):
                    a = scene.feature_end_x
                    decor(world,((a+8)*.5,y,scene.height+.001),((8-a)*.5,.009,.001),WHITE)
                for x in np.arange(-2,endpoint-.08,1.):
                    decor(world,(x,y-side*.043,.001),(.008,.035,.001),INK)
            if scene.case=="edge":
                for y in np.arange(-w+.06,w-.02,.13):
                    decor(world,(endpoint-.051,y,.001),(.044,.037,.001),AMBER,euler="0 0 -.31")
        park(world, dist, level)
    else:
        # Distant walls and windows, clear of all physical furniture.
        for side in (-1,1):
            y = side*3.7
            decor(world,(1,y,1.55),(7.5,.06,1.55),".84 .86 .85 1")
            decor(world,(1,y-side*.07,.12),(7.5,.02,.085),INK)
            for x in np.arange(-4,8,1.7):
                decor(world,(x,y-side*.075,1.64),(.77,.02,.89),".49 .69 .78 1")
                decor(world,(x,y-side*.109,1.7),(.77,.02,.019),WHITE)
        decor(world,(7,0,1.6),(.05,4,1.6),".80 .84 .85 1")
    goal(world, scene)


def display_model(robot, scene, name):
    root = ET.parse(ASSETS / "walk.xml").getroot()
    if name in ("steps","hurdle","circuit"):
        scene.install(root)
    elif scene is not None:
        for world in root.findall("worldbody"):
            for g in world.findall("geom[@name='floor']"):
                world.remove(g)
        ET.SubElement(root.find(".//body[@name='trunk']"), "camera", name="depth_camera")
        scene.install(root)
    decorate(root, scene, name)
    assets = {m.get("file"): (ASSETS / "assets" / m.get("file")).read_bytes()
              for m in root.findall("asset/mesh")}
    model = mujoco.MjModel.from_xml_string(ET.tostring(root, encoding="unicode"), assets=assets)
    if scene is not None and model.nhfield:
        scene.populate(model)
    if model.nq != robot.model.nq or model.nmocap != robot.model.nmocap:
        raise ValueError("显示模型与物理模型的关节或行人状态数量不一致")
    return model
