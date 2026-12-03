"""Multi-room buildings for the simulator, generated from short floor plans (2026-12-03).

    python -m sim_env.buildings            # (re)writes sim_env/scene_packages/<id>/ for every building

Three buildings, each several rooms joined by 1 m doorways (the real tests use 2 buildings; these give the
mission and the policy more variety than the single house):

  csi_apartment   10 x 7 m   living room, kitchen, bedroom, bathroom, study
  csi_office      14 x 8 m   corridor, 4 offices, open-plan area, meeting room
  csi_warehouse   12 x 9 m   racked storage bay (aisles), lab, site office

Same package layout as csi_simple_room and the simulator's houses: scene.xml with visible group-1 geoms (no
contacts) and group-3 collision boxes, index.json, spawn.json; plus rooms.json (room name -> rectangle) so
reports can say which room a point of interest is in. Walls 2.6 m high, 10 cm thick, no ceiling.
"""
from __future__ import annotations

import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
PACKAGES = HERE / "scene_packages"
WALL_H, WALL_T = 2.6, 0.10

MATERIALS = {
    "wall": "0.80 0.78 0.73 1", "wall2": "0.70 0.74 0.78 1", "wood": "0.55 0.38 0.22 1",
    "wood_dark": "0.32 0.22 0.14 1", "fabric": "0.35 0.40 0.48 1", "fabric2": "0.55 0.50 0.40 1",
    "white": "0.90 0.90 0.88 1", "metal": "0.55 0.57 0.60 1", "steel_blue": "0.25 0.35 0.55 1",
    "grey": "0.45 0.45 0.48 1", "green": "0.30 0.45 0.32 1", "orange": "0.85 0.55 0.15 1",
}
FLOORS = {   # checker textures: rgb1, rgb2
    "wood": ("0.62 0.50 0.36", "0.58 0.46 0.33"), "tile": ("0.80 0.80 0.78", "0.72 0.72 0.70"),
    "carpet": ("0.42 0.44 0.48", "0.40 0.42 0.46"), "concrete": ("0.60 0.60 0.58", "0.57 0.57 0.55"),
    "lino": ("0.70 0.72 0.62", "0.66 0.68 0.58"),
}


def _walls(segments):
    """Axis-aligned wall segments ((x0, y0), (x1, y1), [doors]) -> boxes (cx, cy, sx, sy) with door gaps.
    A door is (centre along the segment from its start, width)."""
    out = []
    for seg in segments:
        (x0, y0), (x1, y1) = seg[0], seg[1]
        doors = sorted(seg[2] if len(seg) > 2 else [])
        horiz = abs(y1 - y0) < 1e-9
        a, b = (min(x0, x1), max(x0, x1)) if horiz else (min(y0, y1), max(y0, y1))
        pieces, s = [], a
        for c, w in doors:
            pieces.append((s, a + c - w / 2))
            s = a + c + w / 2
        pieces.append((s, b))
        for p0, p1 in pieces:
            if p1 - p0 < 0.02:
                continue
            m, L = (p0 + p1) / 2, (p1 - p0) / 2
            # walls overlap at corners by half a thickness so there are no gaps
            if horiz:
                out.append((m, y0, L + WALL_T / 2, WALL_T / 2))
            else:
                out.append((x0, m, WALL_T / 2, L + WALL_T / 2))
    return out


BUILDINGS = {
    "csi_apartment": {
        "label": "CSI apartment (10 x 7 m, 5 rooms)",
        "size": (10.0, 7.0), "floor": "wood", "spawn": (3.2, 2.4, 0.0),
        "rooms": {"living room": (0, 0, 5.5, 4.5), "kitchen": (5.5, 0, 10, 4.5), "bedroom": (0, 4.5, 4.5, 7),
                  "bathroom": (4.5, 4.5, 7, 7), "study": (7, 4.5, 10, 7)},
        "room_floors": {"kitchen": "tile", "bathroom": "tile", "bedroom": "carpet"},
        "walls": [((0, 0), (10, 0)), ((0, 7), (10, 7)), ((0, 0), (0, 7)), ((10, 0), (10, 7)),
                  ((5.5, 0), (5.5, 4.5), [(2.2, 1.0)]),                          # living <-> kitchen
                  ((0, 4.5), (10, 4.5), [(2.4, 1.0), (6.1, 0.9), (8.6, 1.0)]),   # bedroom, bathroom, study
                  ((4.5, 4.5), (4.5, 7)), ((7, 4.5), (7, 7))],
        "furniture": [
            ("sofa_seat", (2.6, 0.55, 0.22), (1.9, 0.75, 0.44), "fabric"),
            ("sofa_back", (2.6, 0.18, 0.5), (1.9, 0.2, 1.0), "fabric"),
            ("coffee_table", (2.6, 1.6, 0.21), (1.0, 0.55, 0.42), "wood"),
            ("tv_unit", (0.9, 4.2, 0.3), (1.4, 0.4, 0.6), "wood_dark"),
            ("armchair", (0.55, 2.4, 0.4), (0.8, 0.8, 0.8), "fabric2"),
            ("bookshelf", (5.2, 3.6, 0.9), (0.4, 1.0, 1.8), "wood"),
            ("counter_east", (9.65, 1.9, 0.45), (0.6, 3.0, 0.9), "white"),
            ("counter_south", (7.9, 0.3, 0.45), (2.2, 0.6, 0.9), "white"),
            ("fridge", (9.6, 4.0, 0.9), (0.7, 0.7, 1.8), "metal"),
            ("dining_table", (7.4, 2.6, 0.38), (1.2, 0.8, 0.75), "wood"),
            ("bed", (1.4, 6.0, 0.25), (1.6, 2.0, 0.5), "fabric2"),
            ("headboard", (1.4, 6.93, 0.55), (1.6, 0.1, 1.1), "wood_dark"),
            ("wardrobe", (3.95, 6.65, 1.0), (1.0, 0.6, 2.0), "wood_dark"),
            ("bathtub", (5.75, 6.6, 0.28), (1.6, 0.7, 0.56), "white"),
            ("sink", (4.85, 5.2, 0.42), (0.5, 0.45, 0.85), "white"),
            ("desk", (8.5, 6.6, 0.38), (1.4, 0.7, 0.75), "wood"),
            ("study_shelf", (9.75, 5.6, 0.9), (0.4, 1.2, 1.8), "wood"),
        ],
    },
    "csi_office": {
        "label": "CSI office floor (14 x 8 m, corridor + 6 rooms)",
        "size": (14.0, 8.0), "floor": "carpet", "spawn": (1.0, 4.0, 0.0),
        "rooms": {"corridor": (0, 3.3, 14, 4.7), "office 1": (0, 0, 4, 3.3), "office 2": (4, 0, 8, 3.3),
                  "office 3": (8, 0, 11, 3.3), "store room": (11, 0, 14, 3.3), "open plan": (0, 4.7, 8, 8),
                  "meeting room": (8, 4.7, 14, 8)},
        "room_floors": {"corridor": "lino", "store room": "concrete"},
        "wall_mat": "wall2",
        "walls": [((0, 0), (14, 0)), ((0, 8), (14, 8)), ((0, 0), (0, 8)), ((14, 0), (14, 8)),
                  ((0, 3.3), (14, 3.3), [(2.6, 1.0), (6.6, 1.0), (9.5, 1.0), (12.5, 1.0)]),
                  ((0, 4.7), (14, 4.7), [(2.5, 1.6), (6.2, 1.2), (10.0, 1.0)]),
                  ((4, 0), (4, 3.3)), ((8, 0), (8, 3.3)), ((11, 0), (11, 3.3)), ((8, 4.7), (8, 8))],
        "furniture": [
            ("desk_1", (1.5, 0.5, 0.38), (1.6, 0.8, 0.75), "wood"),
            ("cabinet_1", (3.7, 1.6, 0.6), (0.5, 0.9, 1.2), "grey"),
            ("desk_2", (6.0, 0.5, 0.38), (1.6, 0.8, 0.75), "wood"),
            ("bookcase_2", (4.25, 2.3, 0.9), (0.4, 1.1, 1.8), "wood_dark"),
            ("desk_3", (9.5, 0.5, 0.38), (1.4, 0.8, 0.75), "wood"),
            ("shelf_store_a", (13.7, 1.6, 0.9), (0.5, 2.6, 1.8), "metal"),
            ("shelf_store_b", (11.9, 0.3, 0.9), (1.6, 0.5, 1.8), "metal"),
            ("boxes_store", (12.4, 2.2, 0.25), (0.6, 0.5, 0.5), "orange"),
            ("open_desks_a", (2.0, 6.6, 0.38), (2.4, 1.4, 0.75), "white"),
            ("open_desks_b", (5.8, 6.6, 0.38), (2.4, 1.4, 0.75), "white"),
            ("printer", (7.6, 5.2, 0.5), (0.6, 0.6, 1.0), "grey"),
            ("plant", (0.4, 5.1, 0.6), (0.5, 0.5, 1.2), "green"),
            ("meeting_table", (11.0, 6.4, 0.38), (3.0, 1.2, 0.75), "wood"),
            ("credenza", (13.7, 6.4, 0.45), (0.5, 1.8, 0.9), "wood_dark"),
            ("corridor_bench", (4.4, 4.5, 0.23), (1.2, 0.35, 0.45), "steel_blue"),
        ],
    },
    "csi_warehouse": {
        "label": "CSI warehouse (12 x 9 m, storage bay + lab + office)",
        "size": (12.0, 9.0), "floor": "concrete", "spawn": (1.2, 0.9, 1.5708),
        "rooms": {"storage bay": (0, 0, 8, 9), "lab": (8, 0, 12, 5), "site office": (8, 5, 12, 9)},
        "room_floors": {"lab": "lino", "site office": "carpet"},
        "walls": [((0, 0), (12, 0)), ((0, 9), (12, 9)), ((0, 0), (0, 9)), ((12, 0), (12, 9)),
                  ((8, 0), (8, 9), [(2.5, 1.2), (7.2, 1.0)]),
                  ((8, 5), (12, 5), [(2.0, 1.0)])],
        "furniture": [   # storage racks in rows: 1.6 m aisles between them
            ("rack_a", (2.9, 2.3, 0.9), (3.2, 0.6, 1.8), "steel_blue"),
            ("rack_b", (2.9, 4.5, 0.9), (3.2, 0.6, 1.8), "steel_blue"),
            ("rack_c", (2.9, 6.7, 0.9), (3.2, 0.6, 1.8), "steel_blue"),
            ("pallet_1", (6.4, 1.2, 0.35), (1.2, 1.0, 0.7), "wood"),
            ("pallet_2", (6.8, 7.9, 0.35), (1.2, 1.0, 0.7), "wood"),
            ("crates", (0.5, 8.4, 0.4), (0.8, 0.8, 0.8), "orange"),
            ("bench_lab_a", (10.0, 0.4, 0.45), (3.0, 0.7, 0.9), "white"),
            ("bench_lab_b", (11.65, 2.8, 0.45), (0.7, 2.4, 0.9), "white"),
            ("lab_island", (9.9, 2.8, 0.45), (1.4, 0.8, 0.9), "white"),
            ("fume_hood", (8.5, 4.4, 1.1), (0.9, 0.8, 2.2), "metal"),
            ("office_desk", (10.6, 8.5, 0.38), (1.6, 0.8, 0.75), "wood"),
            ("filing", (11.7, 6.0, 0.65), (0.5, 1.2, 1.3), "grey"),
            ("office_sofa", (8.5, 6.4, 0.3), (0.8, 1.6, 0.6), "fabric"),
        ],
    },
}


def scene_xml(bid, b):
    W, H = b["size"]
    wm = b.get("wall_mat", "wall")
    fl = FLOORS[b["floor"]]
    tex = [f'<texture type="2d" name="bld_floor_tex" builtin="checker" rgb1="{fl[0]}" rgb2="{fl[1]}" width="256" '
           f'height="256"/>', f'<material name="bld_floor" texture="bld_floor_tex" texrepeat="{W:g} {H:g}" rgba="1 1 1 1" '
           f'specular="0.1"/>']
    for k, (r1, r2) in FLOORS.items():
        tex.append(f'<texture type="2d" name="bld_ftex_{k}" builtin="checker" rgb1="{r1}" rgb2="{r2}" width="128" '
                   f'height="128"/>')
        tex.append(f'<material name="bld_floor_{k}" texture="bld_ftex_{k}" texrepeat="4 4" rgba="1 1 1 1" specular="0.1"/>')
    mats = [f'<material name="bld_{k}" rgba="{v}" specular="0.08"/>' for k, v in MATERIALS.items()]
    g = []

    def box(name, c, half, mat, collide=True):
        g.append(f'<geom name="{name}_visual_visual" type="box" pos="{c[0]:.4g} {c[1]:.4g} {c[2]:.4g}" '
                 f'size="{half[0]:.4g} {half[1]:.4g} {half[2]:.4g}" material="{mat}" group="1" contype="0" '
                 f'conaffinity="0"/>')
        if collide:
            g.append(f'<geom name="{name}_collision" type="box" pos="{c[0]:.4g} {c[1]:.4g} {c[2]:.4g}" '
                     f'size="{half[0]:.4g} {half[1]:.4g} {half[2]:.4g}" group="3" contype="1" conaffinity="1" '
                     f'rgba="0.2 0.8 0.3 0.001"/>')

    box(f"room_geometry_{bid}_floor", (W / 2, H / 2, -0.05), (W / 2, H / 2, 0.05), "bld_floor")
    for room, mat in b.get("room_floors", {}).items():          # visual floor finish per room (no contacts)
        x0, y0, x1, y1 = b["rooms"][room]
        box(f"floorfinish_{room.replace(' ', '_')}", ((x0 + x1) / 2, (y0 + y1) / 2, 0.0005),
            ((x1 - x0) / 2, (y1 - y0) / 2, 0.0005), f"bld_floor_{mat}", collide=False)
    for i, (cx, cy, sx, sy) in enumerate(_walls(b["walls"])):
        box(f"room_geometry_{bid}_wall_{i}", (cx, cy, WALL_H / 2), (sx, sy, WALL_H / 2), f"bld_{wm}")
    for name, (cx, cy, cz), (sx, sy, sz), mat in b["furniture"]:
        box(name, (cx, cy, cz), (sx / 2, sy / 2, sz / 2), f"bld_{mat}")
    return f"""<mujoco model="{bid}">
  <!-- Generated by sim_env/buildings.py: {b['label']}. No ceiling, like the houses.
       Visible geoms: group 1 (no contacts); colliders: group 3 boxes, as in scenesmith houses. -->
  <compiler angle="radian"/>
  <visual>
    <headlight ambient="0.4 0.4 0.4" diffuse="0.8 0.8 0.8" specular="0.1 0.1 0.1"/>
  </visual>
  <asset>
    <texture type="skybox" name="skybox" builtin="gradient" rgb1="0.3 0.5 0.7" rgb2="0 0 0" width="512" height="3072"/>
    {chr(10).join('    ' + t for t in tex + mats).strip()}
  </asset>
  <worldbody>
    <light name="room_light" pos="{W / 2:g} {H / 2:g} 3.0" dir="0 0 -1" directional="false" diffuse="0.25 0.25 0.25" castshadow="false"/>
    {chr(10).join('    ' + x for x in g).strip()}
  </worldbody>
</mujoco>
"""


def write_package(bid):
    b = BUILDINGS[bid]
    d = PACKAGES / bid
    d.mkdir(parents=True, exist_ok=True)
    (d / "scene.xml").write_text(scene_xml(bid, b))
    (d / "index.json").write_text('["scene.xml"]\n')
    x, y, yaw = b["spawn"]
    (d / "spawn.json").write_text(json.dumps({"schemaVersion": 1, "position": [x, y], "yaw": yaw,
                                              "clearanceMeters": 0.8, "robotRadiusMeters": 0.5,
                                              "method": "hand-placed", "sceneId": bid}, indent=2) + "\n")
    (d / "rooms.json").write_text(json.dumps({"size": list(b["size"]), "rooms": b["rooms"]}, indent=1) + "\n")
    (d / "NOTICE.md").write_text(f"# {bid}\n\n{b['label']}, generated by `sim_env/buildings.py` for the Phase 2 Crime "
                                 "Scene Investigator project. Same package layout as the simulator's environments "
                                 "(`scene.xml`, `index.json`, `spawn.json`) plus `rooms.json`. Original work, same "
                                 "license as this repository.\n")
    return d


def room_of(bid, xy):
    """Name of the room containing xy (first match), or None."""
    for name, (x0, y0, x1, y1) in BUILDINGS[bid]["rooms"].items():
        if x0 <= xy[0] <= x1 and y0 <= xy[1] <= y1:
            return name
    return None


if __name__ == "__main__":
    for bid in BUILDINGS:
        print("wrote", write_package(bid))
