# Crime-dog mission in the simulator buildings

Policy: `mission_policy.pt` (single decision loop), real-dog code path (10 cm guard, red-vinyl detector, object tracks). A vinyl piece counts as found when a confirmed / probable point of interest is within 0.5 m.

| Building | Vinyl confirmed | + probable | False confirmed | Floor mapped | Mission | Path | Collisions |
|---|---|---|---|---|---|---|---|
| CSI apartment (10 x 7 m, 5 rooms) | 8/8 | 0 | 0 | 98% | 8.03 min | 127 m | 0 |
| CSI office floor (14 x 8 m, corridor + 6 rooms) | 5/8 | 0 | 0 | 83% | 4.49 min | 74 m | 0 |
| CSI warehouse (12 x 9 m, storage bay + lab + office) | 6/7 | 0 | 0 | 98% | 10.03 min | 173 m | 0 |

## CSI apartment (10 x 7 m, 5 rooms)

![3-D LiDAR map](../buildings_s6_lidar3d.png)

![2-D map](../buildings_s6_map.png)

| Room | Vinyl | Confirmed | Probable |
|---|---|---|---|
| living room | 3 | 3 | 0 |
| kitchen | 2 | 2 | 0 |
| bedroom | 1 | 1 | 0 |
| bathroom | 1 | 1 | 0 |
| study | 1 | 1 | 0 |

| Piece | Room | Surface | Photos | Verdict | Error |
|---|---|---|---|---|---|
| v1 | living room | floor | 63 | confirmed | 0.0 m |
| v2 | living room | floor | 62 | confirmed | 0.01 m |
| v3 | living room | wall | 31 | confirmed | 0.05 m |
| v4 | kitchen | floor | 32 | confirmed | 0.0 m |
| v5 | kitchen | wall | 45 | confirmed | 0.06 m |
| v6 | bedroom | floor | 36 | confirmed | 0.01 m |
| v7 | bathroom | floor | 26 | confirmed | 0.02 m |
| v8 | study | wall | 5 | confirmed | 0.05 m |

## CSI office floor (14 x 8 m, corridor + 6 rooms)

![3-D LiDAR map](../buildings_s7_lidar3d.png)

![2-D map](../buildings_s7_map.png)

| Room | Vinyl | Confirmed | Probable |
|---|---|---|---|
| corridor | 2 | 2 | 0 |
| office 1 | 1 | 1 | 0 |
| office 2 | 1 | 0 | 0 |
| office 3 | 1 | 1 | 0 |
| store room | 1 | 0 | 0 |
| open plan | 1 | 1 | 0 |
| meeting room | 1 | 0 | 0 |

| Piece | Room | Surface | Photos | Verdict | Error |
|---|---|---|---|---|---|
| v1 | corridor | floor | 32 | confirmed | 0.0 m |
| v2 | corridor | floor | 27 | confirmed | 0.01 m |
| v3 | office 1 | floor | 17 | confirmed | 0.0 m |
| v4 | office 2 | wall | 0 | never seen |  |
| v5 | office 3 | floor | 22 | confirmed | 0.01 m |
| v6 | store room | floor | 0 | never seen |  |
| v7 | open plan | floor | 18 | confirmed | 0.01 m |
| v8 | meeting room | wall | 0 | never seen |  |

## CSI warehouse (12 x 9 m, storage bay + lab + office)

![3-D LiDAR map](../buildings_s8_lidar3d.png)

![2-D map](../buildings_s8_map.png)

| Room | Vinyl | Confirmed | Probable |
|---|---|---|---|
| storage bay | 4 | 4 | 0 |
| lab | 2 | 2 | 0 |
| site office | 1 | 0 | 0 |

| Piece | Room | Surface | Photos | Verdict | Error |
|---|---|---|---|---|---|
| v1 | storage bay | floor | 21 | confirmed | 0.0 m |
| v2 | storage bay | floor | 40 | confirmed | 0.01 m |
| v3 | storage bay | wall | 60 | confirmed | 0.05 m |
| v4 | storage bay | floor | 62 | confirmed | 0.01 m |
| v5 | lab | floor | 31 | confirmed | 0.01 m |
| v6 | lab | wall | 16 | confirmed | 0.04 m |
| v7 | site office | floor | 2 | seen, not confirmed |  |
