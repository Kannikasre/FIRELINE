import { forwardRef, useEffect, useImperativeHandle, useRef, useState } from "react";
import * as THREE from "three";
import { OrbitControls } from "three/examples/jsm/controls/OrbitControls.js";
import type { CoreMeta, CoreUnit } from "../lib/core";

/** Stylised 3D diorama of the 64x64 grid. Elevation is exaggerated; colours are not photographic. */
const N = 64;
const H_SCALE = 14;
const COVER = [[0.45, 0.46, 0.5], [0.62, 0.74, 0.42], [0.45, 0.62, 0.38], [0.2, 0.42, 0.26]];       // rock, grass, shrub, forest
const UNIT_COL: Record<string, number> = { crew: 0x2f80ed, engine: 0xe5484d, dozer: 0xf5a524, helicopter: 0xffffff };
export interface SceneHandle {
  setState(state: Uint8Array | null): void;
  setOverlay(values: Float32Array | Uint8Array | null, rgb: [number, number, number], scale?: number): void;
  setUnits(units: CoreUnit[], depot: [number, number] | null): void;
  setMarkers(cells: { r: number; c: number; v: number }[]): void;
  setTargets(cells: { r: number; c: number }[]): void;
  setValue(v: Float32Array | null): void;
  setWind(fromDeg: number, speed: number): void;
  resetView(): void;
}
interface Props {
  meta: CoreMeta;
  onPick?: (r: number, c: number, unitId: number | null) => void;
  hover?: (r: number, c: number) => void;
  selectedUnit?: number | null;
  label: string;
}
const pos = (r: number, c: number, y = 0, h?: Float32Array) => new THREE.Vector3(c - 31.5, (h ? h[r * N + c] : 0) + y, -(r - 31.5));

export const Scene3D = forwardRef<SceneHandle, Props>(function Scene3D({ meta, onPick, hover, selectedUnit, label }, ref) {
  const host = useRef<HTMLDivElement>(null);
  const api = useRef<SceneHandle | null>(null);
  const cb = useRef({ onPick, hover, selectedUnit });
  cb.current = { onPick, hover, selectedUnit };
  const [err, setErr] = useState<string | null>(null);
  useImperativeHandle(ref, () => ({
    setState: (s) => api.current?.setState(s), setOverlay: (v, c, s) => api.current?.setOverlay(v, c, s), setUnits: (u, d) => api.current?.setUnits(u, d),
    setMarkers: (m) => api.current?.setMarkers(m), setTargets: (t) => api.current?.setTargets(t), setValue: (v) => api.current?.setValue(v),
    setWind: (d, s) => api.current?.setWind(d, s), resetView: () => api.current?.resetView(),
  }), []);

  useEffect(() => {
    const el = host.current!;
    let renderer: THREE.WebGLRenderer;
    try { renderer = new THREE.WebGLRenderer({ antialias: true, alpha: false }); } catch { setErr("WebGL is not available in this browser, so the 3D view cannot be shown."); return; }
    const reduce = matchMedia("(prefers-reduced-motion: reduce)").matches;
    renderer.setPixelRatio(Math.min(devicePixelRatio, 2));
    el.appendChild(renderer.domElement);
    renderer.domElement.setAttribute("aria-label", label);
    const dark = document.documentElement.dataset.theme === "dark";
    const scene = new THREE.Scene();
    scene.background = new THREE.Color(dark ? 0x0c1014 : 0xdfe6ee);
    scene.fog = new THREE.Fog(scene.background as THREE.Color, 120, 260);
    const camera = new THREE.PerspectiveCamera(40, 1, 0.5, 600);
    const controls = new OrbitControls(camera, renderer.domElement);
    controls.enableDamping = true; controls.maxPolarAngle = Math.PI * 0.48; controls.minDistance = 15; controls.maxDistance = 160;
    const home = () => { camera.position.set(0, 62, 62); controls.target.set(0, 0, 0); controls.update(); };
    home();
    scene.add(new THREE.HemisphereLight(0xffffff, dark ? 0x223040 : 0x8899aa, dark ? 0.7 : 1.0));
    const sun = new THREE.DirectionalLight(0xfff1dc, dark ? 1.0 : 1.6); sun.position.set(-40, 70, 30); scene.add(sun);

    // ---- terrain
    const [e0, e1] = meta.elev_range;
    const height = new Float32Array(N * N);
    for (let i = 0; i < N * N; i++) height[i] = ((meta.elevation[i] - e0) / Math.max(1, e1 - e0)) * H_SCALE;
    const geo = new THREE.BufferGeometry();
    const P = new Float32Array(N * N * 3), C = new Float32Array(N * N * 3);
    for (let r = 0; r < N; r++) for (let c = 0; c < N; c++) { const i = r * N + c; P[i * 3] = c - 31.5; P[i * 3 + 1] = height[i]; P[i * 3 + 2] = -(r - 31.5); }
    const idx: number[] = [];
    for (let r = 0; r < N - 1; r++) for (let c = 0; c < N - 1; c++) { const a = r * N + c, b = a + 1, d = a + N, e = d + 1; idx.push(a, b, d, b, e, d); }
    geo.setAttribute("position", new THREE.BufferAttribute(P, 3)); geo.setAttribute("color", new THREE.BufferAttribute(C, 3));
    geo.setIndex(idx); geo.computeVertexNormals();
    const terrain = new THREE.Mesh(geo, new THREE.MeshStandardMaterial({ vertexColors: true, roughness: 0.95, metalness: 0, flatShading: false }));
    scene.add(terrain);
    const base = new THREE.Mesh(new THREE.BoxGeometry(65, 3, 65), new THREE.MeshStandardMaterial({ color: dark ? 0x1a2028 : 0x9aa5b1 }));
    base.position.set(0, -1.6, 0); scene.add(base);

    // ---- state
    let state: Uint8Array | null = null, overlay: Float32Array | null = null, ovRGB: [number, number, number] = [1, 0.2, 0.2], ovScale = 1;
    let valueMap: Float32Array | null = null;
    const paint = (t: number) => {
      for (let i = 0; i < N * N; i++) {
        const cov = meta.cover[i] ?? 1; const shade = 0.9 + 0.2 * ((i * 2654435761 >>> 0) % 100) / 100;
        let [rr, gg, bb] = COVER[cov] ?? COVER[1]; rr *= shade; gg *= shade; bb *= shade;
        if (valueMap && valueMap[i] > 2) { const k = Math.min(0.55, (valueMap[i] - 2) / 12); rr += (1 - rr) * k * 0.9; gg += (0.85 - gg) * k * 0.7; bb += (0.2 - bb) * k * 0.5; }
        const s = state ? state[i] : 0;
        if (s === 1) { const f = reduce ? 0.8 : 0.65 + 0.35 * Math.sin(t * 6 + i); rr = 1; gg = 0.25 + 0.3 * f; bb = 0.05; }
        else if (s === 2) { rr = 0.1; gg = 0.1; bb = 0.11; }
        else if (s === 3) { rr = 0.23; gg = 0.66; bb = 0.84; }
        if (overlay) { const a = Math.min(1, overlay[i] * ovScale); rr += (ovRGB[0] - rr) * a * 0.85; gg += (ovRGB[1] - gg) * a * 0.85; bb += (ovRGB[2] - bb) * a * 0.85; }
        C[i * 3] = rr; C[i * 3 + 1] = gg; C[i * 3 + 2] = bb;
      }
      geo.attributes.color.needsUpdate = true;
    };

    // ---- flames
    const MAXF = 1500;
    const flames = new THREE.InstancedMesh(new THREE.ConeGeometry(0.42, 1.5, 6), new THREE.MeshBasicMaterial({ color: 0xff7a1a, transparent: true, opacity: 0.85 }), MAXF);
    flames.count = 0; flames.frustumCulled = false; scene.add(flames);
    const dummy = new THREE.Object3D();
    const updateFlames = (t: number) => {
      let n = 0;
      if (state) for (let i = 0; i < N * N && n < MAXF; i++) if (state[i] === 1) {
        const f = reduce ? 1 : 0.75 + 0.5 * Math.abs(Math.sin(t * 7 + i * 1.7));
        dummy.position.set((i % N) - 31.5, height[i] + 0.8 * f, -(Math.floor(i / N) - 31.5)); dummy.scale.set(1, f * 1.1, 1);
        dummy.updateMatrix(); flames.setMatrixAt(n++, dummy.matrix);
      }
      flames.count = n; flames.instanceMatrix.needsUpdate = true;
    };

    // ---- units
    const unitGroup = new THREE.Group(); scene.add(unitGroup);
    const meshes = new Map<number, { g: THREE.Group; target: THREE.Vector3; line: THREE.Line; info: CoreUnit }>();
    const ring = new THREE.Mesh(new THREE.RingGeometry(1.1, 1.4, 24), new THREE.MeshBasicMaterial({ color: 0xffe14d, side: THREE.DoubleSide })); ring.rotation.x = -Math.PI / 2; ring.visible = false; scene.add(ring);
    const depotMesh = new THREE.Mesh(new THREE.OctahedronGeometry(1.1), new THREE.MeshStandardMaterial({ color: 0x24b36b })); depotMesh.visible = false; scene.add(depotMesh);
    const shapeFor = (type: string) => {
      const m = new THREE.MeshStandardMaterial({ color: UNIT_COL[type] ?? 0xcccccc, roughness: 0.5 });
      if (type === "helicopter") { const g = new THREE.Group(); const b = new THREE.Mesh(new THREE.SphereGeometry(0.8, 12, 8), m); const rotor = new THREE.Mesh(new THREE.CylinderGeometry(1.6, 1.6, 0.05, 16), new THREE.MeshBasicMaterial({ color: 0xffffff, transparent: true, opacity: 0.35 })); rotor.position.y = 0.9; rotor.name = "rotor"; g.add(b, rotor); return g; }
      if (type === "dozer") return new THREE.Mesh(new THREE.BoxGeometry(1.8, 0.9, 1.3), m);
      if (type === "engine") return new THREE.Mesh(new THREE.BoxGeometry(1.5, 0.8, 0.9), m);
      return new THREE.Mesh(new THREE.ConeGeometry(0.7, 1.4, 8), m);
    };
    const markers = new THREE.Group(); scene.add(markers);
    const targets = new THREE.Group(); scene.add(targets);

    // ---- wind arrow
    let arrow = new THREE.ArrowHelper(new THREE.Vector3(1, 0, 0), new THREE.Vector3(-26, 22, 26), 9, 0x2f80ed, 3, 2); scene.add(arrow);

    api.current = {
      setState: (s) => { state = s; },
      setOverlay: (v, rgb, sc = 1) => { overlay = v ? Float32Array.from(v as ArrayLike<number>) : null; ovRGB = rgb; ovScale = sc; },
      setValue: (v) => { valueMap = v; },
      setUnits: (units, depot) => {
        const seen = new Set<number>();
        for (const u of units) {
          seen.add(u.id);
          let m = meshes.get(u.id);
          if (!m) {
            const g = new THREE.Group(); const body = shapeFor(u.type); g.add(body); g.userData.id = u.id; body.traverse((o) => { o.userData.id = u.id; });
            const line = new THREE.Line(new THREE.BufferGeometry().setFromPoints([new THREE.Vector3(), new THREE.Vector3()]), new THREE.LineBasicMaterial({ color: UNIT_COL[u.type] ?? 0xffffff }));
            scene.add(line); unitGroup.add(g);
            g.position.copy(pos(u.r, u.c, u.type === "helicopter" ? 4 : 0.9, height)); m = { g, target: g.position.clone(), line, info: u }; meshes.set(u.id, m);
          }
          m.info = u; m.target = pos(u.r, u.c, u.type === "helicopter" ? 4 : 0.9, height);
          m.g.visible = true; m.g.traverse((o) => { const mt = (o as THREE.Mesh).material as THREE.MeshStandardMaterial | undefined; if (mt && "color" in mt && !(mt instanceof THREE.MeshBasicMaterial)) mt.color.setHex(u.lost ? 0x555555 : UNIT_COL[u.type] ?? 0xcccccc); });
          const tp = u.target && !u.lost ? pos(u.target[0], u.target[1], 0.5, height) : null;
          m.line.visible = !!tp; if (tp) m.line.geometry.setFromPoints([m.target, tp]);
        }
        for (const [id, m] of meshes) if (!seen.has(id)) { m.g.visible = false; m.line.visible = false; }
        if (depot) { depotMesh.visible = true; depotMesh.position.copy(pos(depot[0], depot[1], 1.4, height)); }
      },
      setMarkers: (cells) => {
        markers.clear();
        if (!cells.length) return;
        const g = new THREE.BufferGeometry(); const p = new Float32Array(cells.length * 3), col = new Float32Array(cells.length * 3);
        cells.forEach((c, i) => { const v = pos(c.r, c.c, 0.35, height); p.set([v.x, v.y, v.z], i * 3); const k = Math.min(1, c.v); col.set([0.2 + 0.8 * k, 0.85 - 0.5 * k, 1 - 0.8 * k], i * 3); });
        g.setAttribute("position", new THREE.BufferAttribute(p, 3)); g.setAttribute("color", new THREE.BufferAttribute(col, 3));
        markers.add(new THREE.Points(g, new THREE.PointsMaterial({ size: 0.75, vertexColors: true, sizeAttenuation: true })));
      },
      setTargets: (cells) => {
        targets.clear();
        for (const c of cells) { const m = new THREE.Mesh(new THREE.TorusGeometry(0.9, 0.12, 6, 20), new THREE.MeshBasicMaterial({ color: 0xffe14d })); m.rotation.x = Math.PI / 2; m.position.copy(pos(c.r, c.c, 0.5, height)); targets.add(m); }
      },
      setWind: (fromDeg, speed) => {
        scene.remove(arrow);
        const to = ((fromDeg + 180) % 360) * Math.PI / 180;
        arrow = new THREE.ArrowHelper(new THREE.Vector3(Math.sin(to), 0, -Math.cos(to)), new THREE.Vector3(-26, 22, 26), 4 + speed, 0x2f80ed, 3, 2); scene.add(arrow);
      },
      resetView: home,
    };

    // ---- picking
    const ray = new THREE.Raycaster(); const mouse = new THREE.Vector2();
    const cellAt = (ev: PointerEvent | MouseEvent) => {
      const rect = renderer.domElement.getBoundingClientRect();
      mouse.set(((ev.clientX - rect.left) / rect.width) * 2 - 1, -((ev.clientY - rect.top) / rect.height) * 2 + 1); ray.setFromCamera(mouse, camera);
      const u = ray.intersectObjects(unitGroup.children, true)[0];
      const h = ray.intersectObject(terrain)[0];
      return { unit: u ? (u.object.userData.id as number) : null, cell: h ? { r: Math.min(N - 1, Math.max(0, Math.round(-h.point.z + 31.5))), c: Math.min(N - 1, Math.max(0, Math.round(h.point.x + 31.5))) } : null };
    };
    let down: { x: number; y: number } | null = null;
    const onDown = (e: PointerEvent) => { down = { x: e.clientX, y: e.clientY }; };
    const onUp = (e: PointerEvent) => {
      if (!down || Math.hypot(e.clientX - down.x, e.clientY - down.y) > 5) return;
      const p = cellAt(e); if (p.cell || p.unit !== null) cb.current.onPick?.(p.cell?.r ?? 0, p.cell?.c ?? 0, p.unit);
    };
    const onMove = (e: PointerEvent) => { const p = cellAt(e); if (p.cell) cb.current.hover?.(p.cell.r, p.cell.c); };
    renderer.domElement.addEventListener("pointerdown", onDown); renderer.domElement.addEventListener("pointerup", onUp); renderer.domElement.addEventListener("pointermove", onMove);

    const resize = () => { const w = el.clientWidth, h = Math.max(200, el.clientHeight); renderer.setSize(w, h, false); renderer.domElement.style.width = "100%"; renderer.domElement.style.height = "100%"; camera.aspect = w / h; camera.updateProjectionMatrix(); };
    const ro = new ResizeObserver(resize); ro.observe(el); resize();

    let raf = 0; const clock = new THREE.Clock();
    const loop = () => {
      raf = requestAnimationFrame(loop);
      const t = clock.getElapsedTime();
      paint(t); updateFlames(t);
      for (const m of meshes.values()) {
        m.g.position.lerp(m.target, 0.18);
        const rotor = m.g.getObjectByName("rotor"); if (rotor && !reduce) rotor.rotation.y += 0.6;
        if (m.info.id === cb.current.selectedUnit) { ring.visible = true; ring.position.set(m.g.position.x, m.g.position.y - 0.6, m.g.position.z); }
      }
      if (cb.current.selectedUnit == null || !meshes.has(cb.current.selectedUnit)) ring.visible = false;
      controls.update(); renderer.render(scene, camera);
    };
    loop();
    return () => {
      cancelAnimationFrame(raf); ro.disconnect(); controls.dispose();
      renderer.domElement.removeEventListener("pointerdown", onDown); renderer.domElement.removeEventListener("pointerup", onUp); renderer.domElement.removeEventListener("pointermove", onMove);
      scene.traverse((o) => { const m = o as THREE.Mesh; m.geometry?.dispose?.(); const mt = m.material as THREE.Material | THREE.Material[] | undefined; if (Array.isArray(mt)) mt.forEach((x) => x.dispose()); else mt?.dispose?.(); });
      renderer.dispose(); renderer.domElement.remove(); api.current = null;
    };
  }, [meta, label]);

  return (
    <div className="scene3d" ref={host} role="img" aria-label={label}>
      {err && <div className="error" role="alert"><strong>3D view unavailable</strong><div className="small">{err}</div></div>}
      <div className="scene-note small">Stylised 3D rendering · elevation exaggerated · drag to orbit, scroll to zoom, right-drag to pan</div>
    </div>
  );
});
