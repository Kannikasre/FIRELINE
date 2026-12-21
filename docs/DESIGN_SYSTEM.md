# Design system

Source of truth: `web/src/styles/tokens.css`. Components never hard-code colours.

## Colour
- Neutrals: a 12-step cool-grey scale (`--n-1` to `--n-12`), separately defined for light and dark.
- One accent (blue, `--accent`). Status colours (`--success`, `--warning`, `--critical`) each have a soft background variant.
- Map palette (`--m-*`): grass, cropland, shrub, forest, non-fuel (water), burning, burnt, suppressed. Cropland is straw yellow because an earlier green was nearly identical to grass.
- Fire intensity uses an inferno-style lookup table (`web/src/lib/palette.ts`), which is monotone in luminance. Burning, burnt and suppressed also differ by pattern (hatching for suppressed), not by hue alone.
- Contrast: axe (wcag2a, wcag2aa, wcag21, wcag22aa) reports 0 violations on all 6 routes in light and dark (`reports/axe.json`).
- Colour-vision-deficiency check: not run with a simulator. The palette was chosen to rely on luminance and pattern, but I have not verified it under a deficiency simulation. Treat this as unchecked.

## Type
Inter (UI) and JetBrains Mono (numbers, coordinates), self-hosted via `@fontsource`, so the app needs no network. Sizes 11 to 24 px (`--fs-1` to `--fs-7`). Numeric values use tabular mono.

## Spacing, shape, motion
4 px base scale (`--sp-1` to `--sp-6`), 6 px radius, 150 ms ease. Focus ring uses `--focus`.

## Rules
- Every synthetic view carries a SYNTHETIC badge (top bar and on each map).
- Deltas against baseline are shown as chips with text (`-64 vs base`), not colour alone.
- Tables have a scrollable, focusable region with a label.
- Charts have a table alternative.
