# Dependency contracts

| Repository | Integration role |
| --- | --- |
| [GW-Core](https://github.com/guillaumeboileaupro/GW-Core) | Spectral integration (optional extra) |
| [LISA-Noise](https://github.com/guillaumeboileaupro/LISA-Noise) | Optional adapter or integration |

Each integration records the compatible release and shared schema version in its manifest. Package dependency constraints are added only after the referenced artifacts and their interfaces are available. Optional GPU, scheduler, model and framework adapters do not prevent basic independent installation.

The `spectral` extra consumes GW-Core schema 1. The tested development
revision and numerical backend are pinned in `requirements-test.txt`.

The optional finite sampled covariance integration requires both `lisa_tdi_native`
and the pinned `gw-rust-native` in `requirements-covariance.txt`, alongside
`requirements-test.txt`. It never falls back to a Python production kernel.

Physical constants: see the [audit of literals](CONSTANTS.md).
