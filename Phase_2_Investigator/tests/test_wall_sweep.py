"""Wall sweep waypoints, photo-tour view directions and the no-turn rule in narrow corridors."""
import types

import numpy as np

from navigation.local import PurePursuit
from navigation.occupancy import OccupancyGrid
from navigation.photo_tour import view_directions
from navigation.planner import CostField
from navigation.wall_sweep import wall_waypoints


def room(w=4.0, h=3.0):
    """A seen, free w x h room with occupied walls round it."""
    g = OccupancyGrid(origin=(-0.5, -0.5), size=(w + 1.0, h + 1.0), res=0.05)
    g.seen[:] = True
    g.logodds[:] = -2.0
    r0, c0 = g.to_cell((0.0, 0.0))
    r1, c1 = g.to_cell((w, h))
    g.logodds[:r0 + 1, :] = g.logodds[r1:, :] = 3.0
    g.logodds[:, :c0 + 1] = g.logodds[:, c1:] = 3.0
    return g


def test_wall_waypoints_hug_the_walls_and_face_them():
    g = room()
    fld = CostField(g, g.costmap(robot_radius=0.24), (2.0, 1.5))
    wps = wall_waypoints(g, fld, band=(0.45, 0.8), spacing=1.0)
    assert len(wps) >= 8                                   # all the way round a 4 x 3 m room
    for p, q in wps:
        wall = min(p[0], p[1], 4.0 - p[0], 3.0 - p[1])
        assert 0.4 <= wall <= 0.85                         # in the band from the nearest wall
        assert 0.4 <= np.linalg.norm(np.asarray(q) - p) <= 0.85   # facing that wall


def test_view_directions_prefer_where_it_was_seen_from():
    s = lambda xy, sim: types.SimpleNamespace(cam_xy=np.array(xy, float), sim=sim)
    c = types.SimpleNamespace(xyz=np.array([1.0, 1.0, 0.3]), surface="wall", normal=np.array([0.0, -1.0, 0.0]),
                              sightings=[s((1.0, 3.0), 0.4), s((3.0, 1.0), 0.9)])
    v = view_directions(c)
    assert np.allclose(v[0], [1.0, 0.0])                   # the most vinyl-like photo's direction first
    assert np.allclose(v[1], [0.0, 1.0])
    assert any(np.allclose(u, [0.0, -1.0]) for u in v[:3])  # then the wall's normal
    assert len(v) > 10                                      # then a ring round it


def test_no_turning_where_there_is_no_room():
    st = types.SimpleNamespace(position=np.array([0.0, 0.0, 0.3]), yaw=0.0)
    path = np.array([[0.0, 0.0], [-1.0, 0.0]])            # the goal is behind
    f = PurePursuit()
    vx, vy, wz, _ = f.command_omni(st, path)
    assert wz != 0.0                                        # room: turns while it backs off
    vx, vy, wz, _ = f.command_omni(st, path, can_turn=False)
    assert wz == 0.0 and vx < 0.0 and vy == 0.0             # corridor: straight back along its axis
    path = np.array([[0.0, 0.0], [-0.6, 1.0]])            # behind and to the side: still straight back
    vx, vy, wz, _ = f.command_omni(st, path, can_turn=False)
    assert wz == 0.0 and vy == 0.0 and vx < 0.0


def test_room_to_turn_only_refused_in_a_corridor():
    from navigation.explorer import Navigator
    g = room(4.0, 0.95)                                    # a 0.95 m corridor
    nav = types.SimpleNamespace(grid=g, _dist=g.obstacle_distance(), _turn_anyway=[], turn_room=0.49)
    nav._clear_at = types.MethodType(Navigator._clear_at, nav)
    assert not Navigator.room_to_turn(nav, (2.0, 0.475))   # walls on both sides: never turn here
    g = room(4.0, 3.0)
    nav.grid, nav._dist = g, g.obstacle_distance()
    assert Navigator.room_to_turn(nav, (2.0, 0.33))        # one wall 0.33 m away, open behind: may turn
    assert Navigator.room_to_turn(nav, (2.0, 1.5))         # open floor
    nav.grid, nav._dist = room(4.0, 0.95), room(4.0, 0.95).obstacle_distance()
    nav._turn_anyway = [np.array([2.0, 0.475])]
    assert Navigator.room_to_turn(nav, (2.1, 0.475))       # reversing already failed here: turn anyway
