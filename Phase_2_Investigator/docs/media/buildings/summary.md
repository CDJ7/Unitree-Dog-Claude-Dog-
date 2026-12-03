# Crime-dog mission in the simulator buildings

Policy: `mission_policy.pt` (single decision loop), real-dog code path (10 cm guard, red-vinyl detector, object tracks). A vinyl piece counts as found when a confirmed / probable point of interest is within 0.5 m.

| Building | Vinyl confirmed | + probable | False confirmed | Floor mapped | Mission | Path | Collisions |
|---|---|---|---|---|---|---|---|
| CSI apartment (10 x 7 m, 5 rooms) | 5/8 | 0 | 0 | 97% | 3.97 min | 63 m | 0 |
| CSI office floor (14 x 8 m, corridor + 6 rooms) | 4/8 | 1 | 0 | 89% | 5.57 min | 75 m | 0 |
| CSI warehouse (12 x 9 m, storage bay + lab + office) | 5/7 | 0 | 0 | 99% | 3.73 min | 65 m | 0 |

## CSI apartment (10 x 7 m, 5 rooms)

![3-D LiDAR map](../buildings_s6_lidar3d.png)

![2-D map](../buildings_s6_map.png)

| Room | Vinyl | Confirmed | Probable |
|---|---|---|---|
| living room | 3 | 2 | 0 |
| kitchen | 2 | 1 | 0 |
| bedroom | 1 | 1 | 0 |
| bathroom | 1 | 1 | 0 |
| study | 1 | 0 | 0 |

| Piece | Room | Surface | Photos | Verdict | Error |
|---|---|---|---|---|---|
| v1 | living room | floor | 19 | confirmed | 0.13 m |
| v2 | living room | floor | 9 | confirmed | 0.12 m |
| v3 | living room | wall | 0 | never seen |  |
| v4 | kitchen | floor | 36 | confirmed | 0.09 m |
| v5 | kitchen | wall | 3 | seen, not confirmed |  |
| v6 | bedroom | floor | 11 | confirmed | 0.14 m |
| v7 | bathroom | floor | 23 | confirmed | 0.15 m |
| v8 | study | wall | 0 | never seen |  |

## CSI office floor (14 x 8 m, corridor + 6 rooms)

![3-D LiDAR map](../buildings_s7_lidar3d.png)

![2-D map](../buildings_s7_map.png)

| Room | Vinyl | Confirmed | Probable |
|---|---|---|---|
| corridor | 2 | 1 | 1 |
| office 1 | 1 | 1 | 0 |
| office 2 | 1 | 0 | 0 |
| office 3 | 1 | 1 | 0 |
| store room | 1 | 0 | 0 |
| open plan | 1 | 1 | 0 |
| meeting room | 1 | 0 | 0 |

| Piece | Room | Surface | Photos | Verdict | Error |
|---|---|---|---|---|---|
| v1 | corridor | floor | 12 | probable | 0.19 m |
| v2 | corridor | floor | 34 | confirmed | 0.13 m |
| v3 | office 1 | floor | 9 | confirmed | 0.19 m |
| v4 | office 2 | wall | 0 | never seen |  |
| v5 | office 3 | floor | 10 | confirmed | 0.12 m |
| v6 | store room | floor | 0 | never seen |  |
| v7 | open plan | floor | 27 | confirmed | 0.13 m |
| v8 | meeting room | wall | 4 | seen, not confirmed |  |

## CSI warehouse (12 x 9 m, storage bay + lab + office)

![3-D LiDAR map](../buildings_s8_lidar3d.png)

![2-D map](../buildings_s8_map.png)

| Room | Vinyl | Confirmed | Probable |
|---|---|---|---|
| storage bay | 4 | 3 | 0 |
| lab | 2 | 1 | 0 |
| site office | 1 | 1 | 0 |

| Piece | Room | Surface | Photos | Verdict | Error |
|---|---|---|---|---|---|
| v1 | storage bay | floor | 9 | confirmed | 0.14 m |
| v2 | storage bay | floor | 20 | confirmed | 0.12 m |
| v3 | storage bay | wall | 0 | never seen |  |
| v4 | storage bay | floor | 72 | confirmed | 0.08 m |
| v5 | lab | floor | 10 | confirmed | 0.19 m |
| v6 | lab | wall | 0 | never seen |  |
| v7 | site office | floor | 11 | confirmed | 0.08 m |
