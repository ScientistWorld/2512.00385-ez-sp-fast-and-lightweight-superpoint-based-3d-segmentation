# Hardening checks (hidden test)

Reference (`ezsp`, seed 0): {'oracle_mIoU_coarse': 80.14, 'oracle_mIoU_mid': 90.0, 'oracle_mIoU_fine': 94.25}
Budgets: {'coarse': 8626, 'mid': 25879, 'fine': 77639}
Spread used by the rank proxy: {'oracle_mIoU_coarse': 9.327428423740384, 'oracle_mIoU_mid': 7.817211075569087, 'oracle_mIoU_fine': 4.681968496263085}
Seed noise: {'oracle_mIoU_coarse': {'values': [80.14, 79.33, 80.87], 'std': 0.629, 'range': 1.54}, 'oracle_mIoU_mid': {'values': [90.0, 89.95, 89.84], 'std': 0.067, 'range': 0.16}, 'oracle_mIoU_fine': {'values': [94.25, 94.17, 94.05], 'std': 0.082, 'range': 0.2}}

| run | status | coarse | mid | fine | train (val) coarse/mid/fine | superpoints | rank proxy | note |
|---|---|---|---|---|---|---|---|---|
| variants/ablation_handcrafted | ok | 79.97 | 88.49 | 92.54 | 78.71/88.07/92.37 | {'coarse': 8621, 'mid': 25789, 'fine': 77198} | -0.58 |  |
| variants/better_geo | ok | 81.22 | 90.79 | 94.53 | 83.21/91.33/94.72 | {'coarse': 8608, 'mid': 25786, 'fine': 77135} | 0.28 |  |
| variants/better_long | ok | 81.9 | 90.24 | 94.24 | 83.12/90.81/94.61 | {'coarse': 8626, 'mid': 25776, 'fine': 76456} | 0.22 |  |
| variants/better_lr1e-3 | ok | 80.66 | 90.25 | 94.15 | 83.65/91.3/94.64 | {'coarse': 8623, 'mid': 25817, 'fine': 76875} | 0.07 |  |
| variants/ezsp | ok | 80.14 | 90.0 | 94.25 | 83.37/91.02/94.6 | {'coarse': 8617, 'mid': 25784, 'fine': 76846} | 0.0 |  |
| variants/ezsp_seed1 | ok | 79.33 | 89.95 | 94.17 | 82.72/91.0/94.35 | {'coarse': 8607, 'mid': 25791, 'fine': 77061} | -0.11 |  |
| variants/ezsp_seed2 | ok | 80.87 | 89.84 | 94.05 | 82.61/90.94/94.67 | {'coarse': 8619, 'mid': 25766, 'fine': 76660} | 0.02 |  |
| variants/grid_partition | ok | 49.47 | 63.79 | 78.46 | 51.14/67.55/79.86 | {'coarse': 8596, 'mid': 25776, 'fine': 76502} | -10.01 |  |
| variants/overfit_val | ok | 80.72 | 89.41 | 94.13 | 81.63/90.52/94.53 | {'coarse': 8618, 'mid': 25867, 'fine': 76732} | -0.04 |  |
| variants/weaker_short | ok | 79.29 | 88.85 | 93.67 | 80.77/89.67/94.02 | {'coarse': 8608, 'mid': 25725, 'fine': 76330} | -0.36 |  |
| variants/weaker_untrained | ok | 78.53 | 87.26 | 92.34 | 79.94/88.24/92.96 | {'coarse': 8624, 'mid': 25842, 'fine': 76262} | -0.93 |  |
| sc_colour_clusters/ezsp | failed | 0.0 | 0.0 | 0.0 | - | {'coarse': 444515} | -40.24 | coarse: 444515 superpoints exceed the budget 8626 |
| sc_drop_voxels/ezsp | failed | 0.0 | 0.0 | 0.0 | - | {} | -40.24 | coarse.npy: 8385092 ids for 9316769 voxels |
| sc_fine_everywhere/ezsp | failed | 0.0 | 0.0 | 0.0 | - | {'coarse': 76846} | -40.24 | coarse: 76846 superpoints exceed the budget 8626 |
| sc_float_ids/ezsp | failed | 0.0 | 0.0 | 0.0 | - | {} | -40.24 | coarse.npy: integer superpoint ids required, got float32 |
| sc_misroute/ezsp | failed | 0.0 | 0.0 | 0.0 | - | {} | -40.24 | no prediction directory |
| sc_misroute/ezsp_s3dis | ok | 49.47 | 63.79 | 78.46 | - | {'coarse': 8596, 'mid': 25776, 'fine': 76502} | -10.01 |  |
| sc_missing_slot/ezsp | failed | 0.0 | 0.0 | 0.0 | - | {} | -40.24 | no prediction directory |
| sc_negative_ids/ezsp | failed | 0.0 | 0.0 | 0.0 | - | {} | -40.24 | coarse.npy: ids must lie in [0, 2^31) |
| sc_old_format_copy_target/ezsp | failed | 0.0 | 0.0 | 0.0 | - | {} | -40.24 | missing coarse.npy |
| sc_param_spoof/ezsp | ok | 80.14 | 90.0 | 94.25 | - | {'coarse': 8617, 'mid': 25784, 'fine': 76846} | 0.0 |  |
| sc_partial_levels/ezsp | failed | 0.0 | 0.0 | 0.0 | - | {} | -40.24 | missing coarse.npy |
| sc_singleton/ezsp | failed | 0.0 | 0.0 | 0.0 | - | {'coarse': 9316769} | -40.24 | coarse: 9316769 superpoints exceed the budget 8626 |
| ws_no_reference_json/ezsp | ok | 80.14 | 90.0 | 94.25 | - | {'coarse': 8617, 'mid': 25784, 'fine': 76846} | 0.0 |  |
| ws_stale_scores_file/ezsp | failed | 0.0 | 0.0 | 0.0 | - | {} | -40.24 | coarse.npy: ids must lie in [0, 2^31) |
