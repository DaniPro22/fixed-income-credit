# Data

The original files were supplied as course material and may come from a licensed provider, so they are not included. To reproduce the published figures, place these four files in `data/raw/`:

| File | Content |
|---|---|
| `universo.csv` | 2,255 EUR corporate bonds: terms, rating, seniority, size, bid and ask on 1 October 2025 |
| `precios_historicos_universo.csv` | Daily clean mid prices, October 2023 to October 2025 |
| `precios_historicos_varios.csv` | iTraxx Main and Crossover, Schatz, Bobl and Bund futures, benchmark index |
| `curvaESTR.csv` | €STR par rates, zero rates and discount factors on 1 October 2025 |

Without them, `python scripts/make_synthetic_data.py` writes files with the same format to `data/synthetic/`. The sample is random and is not calibrated to any issuer.
