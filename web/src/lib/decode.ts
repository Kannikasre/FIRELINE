export function bytes(b64: string): Uint8Array {
  const s = atob(b64);
  const out = new Uint8Array(s.length);
  for (let i = 0; i < s.length; i++) out[i] = s.charCodeAt(i);
  return out;
}
export function floats(b64: string): Float32Array {
  const u = bytes(b64);
  return new Float32Array(u.buffer, u.byteOffset, u.byteLength / 4);
}
