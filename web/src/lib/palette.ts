export type RGB = [number, number, number];

export function hex(h: string): RGB {
  const v = parseInt(h.replace("#", ""), 16);
  return [(v >> 16) & 255, (v >> 8) & 255, v & 255];
}

export const FUEL_COLOURS: RGB[] = [
  hex("#8d9db0"), // 0 non-fuel
  hex("#c4d6a4"), // 1 grass
  hex("#86ab73"), // 2 shrub
  hex("#3f6f4c"), // 3 forest
  hex("#d9cf8e"), // 4 cropland (straw yellow, distinct from grass)
];
export const FUEL_NAMES = ["Non-fuel (water)", "Grass", "Shrub", "Forest", "Cropland"];
export const STATE_NAMES = ["Unburnt", "Burning", "Burnt", "Suppressed", "Non-fuel"];
export const BURNING = hex("#ff6a1a");
export const BURNT = hex("#26272b");
export const SUPPRESSED = hex("#3aa9d6");

/** Sequential, perceptually ordered map for risk and probability (viridis-like "inferno" stops). */
const INFERNO = ["#000004", "#1b0c41", "#4a0c6b", "#781c6d", "#a52c60", "#cf4446", "#ed6925", "#fb9b06", "#f7d13d", "#fcffa4"].map(hex);
export function inferno(t: number): RGB {
  const x = Math.min(1, Math.max(0, t)) * (INFERNO.length - 1);
  const i = Math.min(INFERNO.length - 2, Math.floor(x));
  const f = x - i;
  const a = INFERNO[i], b = INFERNO[i + 1];
  return [a[0] + (b[0] - a[0]) * f, a[1] + (b[1] - a[1]) * f, a[2] + (b[2] - a[2]) * f];
}
export const INFERNO_CSS = `linear-gradient(90deg, ${["#000004", "#1b0c41", "#4a0c6b", "#781c6d", "#a52c60", "#cf4446", "#ed6925", "#fb9b06", "#f7d13d", "#fcffa4"].join(",")})`;

/** Elevation shading: light grey scale with relief from a hillshade-like term. */
export function terrain(z: number, zmin: number, zmax: number, shade: number): RGB {
  const t = (z - zmin) / Math.max(1e-6, zmax - zmin);
  const v = 150 + 80 * t + 60 * shade;
  const c = Math.max(0, Math.min(255, v));
  return [c, c * 0.99, c * 0.96];
}
