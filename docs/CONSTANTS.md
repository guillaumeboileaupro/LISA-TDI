# Physical constants

LISA-TDI takes physical constants from one pinned revision of
[GW-Constants](https://github.com/guillaumeboileaupro/GW-Constants) (`9fe32be`), in
Python and in Rust. `tests/test_constants.py` checks that:

- `pyproject.toml`, `Cargo.toml` and the requirements files pin the same revision;
- each catalog value equals the nearest binary64 of its decimal definition;
- the Rust light time over 8 c metres is exactly 8 s, so both languages use the same
  speed of light;
- no catalog value is written again in `src`, `scripts` or production Rust, even
  rounded to 0.1 %.

## Audit of the remaining literals (2027-01-01)

Production code, Python and Rust, uses the catalog only for the speed of light. Three
other values have no catalog entry and stay next to their reference:

| Value | File | Reference |
|---|---|---|
| L_B = 1.550519768e-8 | `relativistic.py` | IAU 2006 Resolution B3, defining constant |
| Mean obliquity 84381.448 arcsec | `sky_map.py` | IAU 1976, J2000 |
| Galactic pole and node, 3 angles | `anisotropic_sky.py` | J2000 convention |

They define frames and time scales: changing one changes a convention, not a
precision. Other production literals are tolerances, size limits and random-stream
identifiers.

In `scripts`, these stay explicit on purpose:

- noise levels, laser and clock settings, spectra, sources: model inputs;
- planetary GM values (JPL DE440, rounded) and the solar GM of `lisaconstants`, used
  to compare with LISA Orbits on its own inputs;
- solar mass and parsec of LAL, used with LAL waveforms;
- 86400 s, 3600 s and 365.25 days: exact unit conversions, absent from the pinned
  catalog.

Unit tests keep their own numbers, so that they stay independent of the code.

One copy was found: the 2.5e9 m arm of `velocity_response_pilot.py`. It now uses
`LISA_NOMINAL_ARM_M`; the binary64 value is the same, so results do not change.
