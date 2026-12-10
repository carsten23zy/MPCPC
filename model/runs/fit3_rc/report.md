# Model run `fit3`

Sessions: data/processed/excite1, data/processed/excite2

Split: {'train_blocks': 4008, 'val_blocks': 721, 'train_segments': 2, 'val_segments': 1, 'held_out': ['llm'], 'val_last_s': 3600, 'buffer_s': 1200}

Main model: **rcres_multistep** (residual kept)

Validation free-run RMSE (°C) by horizon (steps of 5 s):

|                                |     1 |    12 |     60 |    360 |
|:-------------------------------|------:|------:|-------:|-------:|
| ('cpu_die', 'n4sid')           | 4.941 | 5.552 |  5.762 |  4.775 |
| ('cpu_die', 'persistence')     | 3.737 | 5.609 | 14.847 | 37.908 |
| ('cpu_die', 'rc_multistep')    | 3.653 | 4.25  |  4.225 |  3.792 |
| ('cpu_die', 'rc_onestep')      | 3.386 | 4.378 |  8.322 |  9.871 |
| ('cpu_die', 'rcres_multistep') | 3.41  | 3.755 |  4.053 |  3.536 |
| ('cpu_die', 'rcres_onestep')   | 3.263 | 4.224 |  5.788 |  7.25  |
| ('gpu_die', 'n4sid')           | 3.204 | 3.886 |  3.904 |  2.315 |
| ('gpu_die', 'persistence')     | 3.307 | 8.143 | 18.506 | 30.485 |
| ('gpu_die', 'rc_multistep')    | 1.218 | 1.523 |  1.581 |  1.777 |
| ('gpu_die', 'rc_onestep')      | 1.091 | 1.418 |  4.425 |  6.218 |
| ('gpu_die', 'rcres_multistep') | 0.981 | 1.214 |  1.439 |  1.486 |
| ('gpu_die', 'rcres_onestep')   | 0.922 | 1.465 |  2.241 |  2.14  |

N4SID order 7, spectral radius 0.9786.
Wall power: c0 -62.4 W, c_cpu 1.373, c_gpu 1.022, RMSE 15.2 W; actuator power from C:\Users\CarstenZ\OneDrive - Imperial College London\SIoT\commissioning\results\power_map.csv.