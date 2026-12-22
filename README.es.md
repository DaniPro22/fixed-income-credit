# Renta fija corporativa: valoración, cartera con mandato y coberturas

*[English version](README.md)*

**¿Qué paga realmente una cartera de bonos corporativos y cuáles de sus riesgos se pueden cubrir?** Este proyecto valora 2.255 bonos corporativos en euros, construye una cartera con un mandato realista, la cubre y contrasta una estrategia de valor relativo, con precios del 1 de octubre de 2025.

**Respuesta corta: paga por asumir crédito, y cubrir los tipos de interés no cambia eso.** Vender futuros sobre tipos elimina entre el 8 % y el 33 % de la varianza semanal de la cartera. Al añadir protección con iTraxx Main se llega al 58 %, o al 67 % si se dimensiona con la beta medida en la misma muestra.

![Coberturas](reports/figures/06_hedging.png)

## Resultados

| Pregunta | Hallazgo |
|---|---|
| ¿Es fiable la curva de partida? | No. Los tipos cero suministrados están entre 6 y 8 pb por encima de lo que implican los tipos par del mismo fichero, entre 4 y 9 años. Se reconstruye. |
| ¿Cuánta prima de crédito hay? | El *Z-spread* medio sobre €STR es de 75 pb y todos los bonos cotizan por debajo de su valor sin riesgo. |
| ¿Es prima de liquidez? | No de forma medible. El quintil menos líquido paga 54 pb más que el más líquido, y 3 pb más al controlar por plazo, rating y prelación. |
| ¿Qué rinde el mandato? | Un 3,32 % con 12 bonos y duración 3,0. Las salvaguardas de concentración, rating y liquidez cuestan unos 15 pb. |
| ¿Bate al índice la cartera equiponderada? | Por 0,7 puntos al año, con beta de 1,20 y un universo de supervivientes. Es riesgo y sesgo, no habilidad. |
| ¿Rinden más los bonos baratos? | 15 pb más al mes, netos de costes, que bajan a 7 pb en la segunda mitad de la muestra. Pierden cuando el crédito se amplía. |

![Mandato](reports/figures/05_mandate.png)

## Método

1. **Valoración.** Flujos con cupón corrido ICMA, factores de descuento log-lineales y *Z-spreads*, vectorizados para todo el universo.
2. **Bonos con opción de compra.** *Yield to worst*: la amortización anticipada solo se supone cuando reduce la rentabilidad. Amortizar todo en la primera fecha equivaldría a recomprar a 100 bonos que cotizan a 94.
3. **Modelo de *spreads*.** Regresión de sección cruzada con errores agrupados por emisor.
4. **Mandato.** Programación lineal entera mixta (HiGHS) que maximiza la rentabilidad al precio de compra, con hasta 20 bonos, duración de hasta 3 años, límites por emisión y emisor, y un 10 % de *high yield* que incluye los bonos sin rating.
5. **Coberturas.** DV01, CS01 y sensibilidades por tramos, contrastadas con el P&L semanal realizado y sin los días de cambio de contrato.
6. **Valor relativo.** Rentabilidad residual mensual frente a bonos comparables, operada con un día de retraso y con el coste de la horquilla.

El razonamiento completo está en el [notebook](notebooks/credit_portfolio_analysis.ipynb).

![Valor relativo](reports/figures/07_relative_value.png)

## Límites

- **Supervivencia.** El fichero solo contiene bonos vivos en octubre de 2025. Favorece a todos los *backtests*, sobre todo a los que compran rentabilidades altas.
- **Información futura.** Rating, tamaño y horquilla son los del último día.
- **Muestra corta.** Dos años y 23 observaciones mensuales, sin ninguna crisis de crédito.
- **Bonos de fijo a flotante.** Se valoran hasta su fecha de *call*, porque no se conoce el cupón posterior. 150 de los 345 cotizan bajo par y tienen riesgo de extensión.
- **La tabla de escenarios es optimista.** Supone que el índice de CDS se mueve igual que los bonos. En el último año la cartera se movió 1,8 veces su sensibilidad teórica.

## Cómo reproducirlo

```bash
pip install -r requirements.txt -e .
pytest
python scripts/make_synthetic_data.py   # muestra aleatoria con el formato original
python scripts/run_analysis.py          # menos de un minuto
```

Los datos originales eran material del máster y [no se incluyen](data/README.md). La muestra sintética ejecuta todo el proceso, pero no reproduce las cifras anteriores. Los resultados agregados con los datos originales están en [`reports/results.json`](reports/results.json).

---

*El trabajo original se entregó para el Instituto BME y fue realizado por Daniel Gallego Sánchez, Alonso Díaz Tapia y Cristian Camilo Morales Tapias. Este repositorio es una versión nueva y ampliada por Daniel Gallego Sánchez.*
