# LISA-TDI - Development guide

## Scope

LISA time-delay interferometry observables, delay operators and detector response.

## Ownership and interface boundaries

Own measurement links, delay composition and LISA channel response. Consume noise and source contracts, not statistical inference implementations.

## Working on this repository

- Keep domain responsibilities and interface contracts explicit.
- Maintain documented units, parameter conventions, error handling and validation fixtures.
- Add tests for changed behavior and boundary conditions.
- For numerical changes, record reference comparisons and tolerances.
- For optimization changes, compare elapsed time, peak memory and numerical agreement.
- Keep dependency releases and contracts compatible with their documented versions.

## Development sequence

1. Select a task and checkpoint in [TODO.md](TODO.md); read its acceptance criteria in [DEV_PLAN.md](DEV_PLAN.md).
2. Define input/output contracts, units, supported domain, failure states and the smallest independent fixture before implementing behavior.
3. Keep optional backends independently installable. Compare scientifically meaningful outputs using an independently justified tolerance; record runtime and peak memory for performance changes.
4. Extend tests for normal, boundary and invalid cases. Distinguish contract fixtures from physical reference results. Update the matching task only when evidence exists.

## Domain priorities

- TDI-01.1: Specify directed links and time-dependent delays.
- TDI-02.1: Implement generation-specific TDI combinations.
- TDI-03.1: Develop directional response maps.
- TDI-04.1: Build SGWB injection and channel diagnostics.
- TDI-05.1: Validate complex channel-basis covariance.

## Checks

```bash
python3 -m pip install -r requirements-test.txt -e ".[spectral]"
python3 -m unittest discover -s tests -v
```

See [requirements](SPECIFICATIONS.md), [architecture](ARCHITECTURE.md) and [validation](docs/VALIDATION.md).
