"""Remove the reference phase before fitting the phase slope of each acquisition."""

import numpy as np

from experiment_utils import report, table


def main() -> None:
    rng = np.random.default_rng(3)
    t = np.arange(256) / 1000
    ref = np.exp((-12 + 2j * np.pi * 60) * t)
    rows, raw, corrected = [], [], []
    for i in range(24):
        hz = rng.uniform(-8, 8)
        phase = rng.uniform(-np.pi, np.pi)
        sigma = 0.03 if i < 20 else 0.6
        fid = ref * np.exp(1j * (2 * np.pi * hz * t + phase))
        fid += sigma * (rng.normal(size=t.size) + 1j * rng.normal(size=t.size))
        # Fit only the first 80 ms to avoid phase unwrapping errors as the signal decays.
        angle = np.unwrap(np.angle(fid[:80] * ref[:80].conj()))
        slope, offset = np.polyfit(t[:80], angle, 1)
        corrected.append(fid * np.exp(-1j * (slope * t + offset)))
        raw.append(fid)
        rows.append(
            dict(
                id=i,
                noise=sigma,
                hz_error=abs(hz - slope / (2 * np.pi)),
                rad_error=abs(np.angle(np.exp(1j * (phase - offset)))),
            )
        )
    table("drift", rows)
    report(
        before=np.linalg.norm(np.mean(raw, 0) - ref),
        after=np.linalg.norm(np.mean(corrected, 0) - ref),
    )


if __name__ == "__main__":
    main()
