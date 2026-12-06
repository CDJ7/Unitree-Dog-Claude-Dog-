"""The planner lets a boxed-in robot plan its way out (real dog 2026-12-05, run 18)."""
import numpy as np

from navigation.occupancy import OccupancyGrid
from navigation.planner import CostField


def open_room():
    g = OccupancyGrid(origin=(0, 0), size=(6, 6))
    g.seen[:] = True
    g.logodds[:] = -2.0
    return g


def test_boxed_in_by_a_ring_of_obstacles_still_plans_out():
    g = open_room()
    at = np.array([3.0, 3.0])
    rr, cc = np.mgrid[0:g.shape[0], 0:g.shape[1]]
    xy = g.to_xy(rr, cc)
    d = np.linalg.norm(xy - at, axis=-1)
    g.logodds[(d > 0.25) & (d < 0.35)] = 3.0              # a ring around the dog (someone's legs, a box)
    f = CostField(g, g.costmap(robot_radius=0.24), at)
    assert np.isfinite(f.cum[g.to_cell((5.0, 5.0))])      # it can still plan to the far side of the room
    assert f.escape_used > 0.35


def test_normal_case_uses_the_small_escape():
    g = open_room()
    f = CostField(g, g.costmap(robot_radius=0.24), (3.0, 3.0))
    assert f.escape_used == 0.35 and np.isfinite(f.cum[g.to_cell((5.0, 5.0))])
