# Ball NN — Neuro-evolutie Sandbox

Een kleine, interactieve browser-demo om een neuraal netwerk live te zien trainen op een 2D-fysicaveld met ballen.

**Doel:** alle ballen delen één klein neuraal netwerk en proberen zo ver mogelijk bij hun dichtstbijzijnde buur vandaan te blijven.

## Wat erin zit

- **Neuraal netwerk (`src/nn.ts`)**: `7 → 10 → 2` MLP met `tanh`-activatie (geen frameworks).
  - *Inputs (egocentrisch):* relatieve hoek (`sin`/`cos`) + nabijheid dichtstbijzijnde bal, relatieve hoek (`sin`/`cos`) + nabijheid dichtstbijzijnde muur, voorwaartse snelheid.
  - *Outputs:* `thrust` (vooruit/achteruit) en `turn` (draaisnelheid).
- **2D-fysica (`src/sim.ts`)**: vaste `dt` (`1/60s`), massa, lineaire weerstand (met eindsnelheid `F / (m · k)`), draaisnelheid, elastische botsingen en overlap-resolutie.
- **Neuro-evolutie in Web Worker (`src/evolution.ts`, `src/trainer.worker.ts`)**: traint in een aparte thread zodat de UI vloeiend blijft. Populatie van 36, elitism (top 4), tournament selection, crossover en Gaussian mutatie.
- **Visualisatie (`src/render.ts`)**:
  - Ballen met een oogje dat de kijkrichting aangeeft.
  - Klik op een bal om live zijn netwerkactivaties te bekijken.
  - Fitness-grafiek (beste & gemiddelde per generatie).
  - Live sliders voor ballen (ongelimiteerd via invoerveld), grootte, max force, massa, weerstand, draaisnelheid en mutatie.

## Lokaal draaien

```bash
npm install
npm run dev
```

Build & typecheck:

```bash
npm run build
```
