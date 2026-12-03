# Room 101: map and zones for the Go2

| File | What |
|---|---|
| `room101_merged.yaml` + `.pgm` | The Room 101 LiDAR map, copied unchanged from APEx-2.0 `ros2_ws/src/apex_mapping/Connor_Room101/maps/` (commit 6cc92fb): CAD walls, glass and doors plus TurtleBot 4 SLAM of everything inside the room. Room frame: x along the long walls (0–19.6 m), y along the end walls (0–9.95 m), origin at the floor's lower-left corner; 5 cm cells |
| `room101_merge.json` | How that map was made (fit to the CAD blueprint, 96 % of the floor seen) |
| `room101_dock.yaml` | The TurtleBot dock's pose in the room frame (19.00, 2.31), used for the Go2's start spot |
| `zones.yaml` | **The Go2's zones**, digitised from the user's drawing (1 Dec 2026): zone_1 yellow, zone_2 blue, zone_3 red, zone_4 cyan; plus the start spot (1 m in front of the dock, facing away from it) |

`python scripts/import_room_map.py` turns these into `outputs/zone_map/room101/` (map.npz, zones.json,
zone_map.png) for `goto_zone.py` and `record_zones.py --map`. If APEx updates its map, copy the new
`room101_merged.*` here and rerun the import. The walkthrough is `../LAB.md`, section "Room 101".
