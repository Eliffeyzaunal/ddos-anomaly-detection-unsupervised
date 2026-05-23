from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd


def main() -> None:
    rng = np.random.default_rng(42)
    n_normal = 2500
    n_attack = 700

    normal = pd.DataFrame(
        {
            "Flow Duration": rng.normal(1200, 250, n_normal).clip(1),
            "Total Fwd Packets": rng.poisson(15, n_normal),
            "Total Backward Packets": rng.poisson(12, n_normal),
            "Flow Bytes/s": rng.normal(4000, 800, n_normal).clip(1),
            "Flow Packets/s": rng.normal(20, 5, n_normal).clip(1),
            "Packet Length Mean": rng.normal(520, 80, n_normal).clip(1),
            "SYN Flag Count": rng.poisson(1, n_normal),
            "ACK Flag Count": rng.poisson(10, n_normal),
            "Protocol": rng.choice([6, 17], n_normal, p=[0.75, 0.25]),
            "Label": "BENIGN",
        }
    )

    attack = pd.DataFrame(
        {
            "Flow Duration": rng.normal(250, 90, n_attack).clip(1),
            "Total Fwd Packets": rng.poisson(90, n_attack),
            "Total Backward Packets": rng.poisson(3, n_attack),
            "Flow Bytes/s": rng.normal(45000, 9000, n_attack).clip(1),
            "Flow Packets/s": rng.normal(350, 70, n_attack).clip(1),
            "Packet Length Mean": rng.normal(900, 180, n_attack).clip(1),
            "SYN Flag Count": rng.poisson(35, n_attack),
            "ACK Flag Count": rng.poisson(2, n_attack),
            "Protocol": rng.choice([6, 17], n_attack, p=[0.55, 0.45]),
            "Label": "DDoS",
        }
    )

    df = pd.concat([normal, attack], ignore_index=True).sample(frac=1, random_state=42)
    out = Path("data/raw/ddos_dataset.csv")
    out.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(out, index=False)
    print(f"Örnek veri üretildi: {out} | Satır: {len(df)}")


if __name__ == "__main__":
    main()
