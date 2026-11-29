// 3D hero: a stylised dental arch (upper + lower) with a scanning plane and glowing landmark points.
import * as THREE from '../vendor/three.module.min.js';

export function startHero(canvas) {
  const reduce = matchMedia('(prefers-reduced-motion: reduce)').matches;
  const renderer = new THREE.WebGLRenderer({ canvas, antialias: true, alpha: true });
  renderer.setPixelRatio(Math.min(devicePixelRatio, 2));
  renderer.toneMapping = THREE.ACESFilmicToneMapping;
  const scene = new THREE.Scene();
  const camera = new THREE.PerspectiveCamera(35, 1, 0.1, 100);
  camera.position.set(0, 1.6, 9.5);

  scene.add(new THREE.HemisphereLight(0xcfe8ff, 0x0b1020, 1.1));
  const key = new THREE.DirectionalLight(0xffffff, 2.2); key.position.set(4, 6, 5); scene.add(key);
  const rim = new THREE.DirectionalLight(0x38bdf8, 2.0); rim.position.set(-5, 2, -4); scene.add(rim);

  const jaw = new THREE.Group(); scene.add(jaw);
  const enamel = new THREE.MeshPhysicalMaterial({ color: 0xf4f1ea, roughness: 0.28, clearcoat: 1, clearcoatRoughness: 0.15, sheen: 0.4 });
  const gumMat = new THREE.MeshPhysicalMaterial({ color: 0xd0697c, roughness: 0.5, clearcoat: 0.5, sheen: 0.6, sheenColor: 0xffb3c1 });

  // Tooth = crown (rounded capsule, flattened per tooth type) + short root(s) hidden in the gum
  function tooth(type) {
    const g = new THREE.Group();
    const [w, d, h] = { incisor: [0.42, 0.2, 0.62], canine: [0.4, 0.34, 0.7], premolar: [0.42, 0.42, 0.5], molar: [0.62, 0.58, 0.48] }[type];
    const crown = new THREE.Mesh(new THREE.CapsuleGeometry(0.2, 0.2, 8, 20), enamel);
    crown.scale.set(w / 0.4, h / 0.6, d / 0.4);
    g.add(crown);
    const roots = type === 'molar' ? [-0.13, 0.13] : [0];
    for (const dx of roots) {
      const root = new THREE.Mesh(new THREE.CylinderGeometry(0.1, 0.035, 0.6, 14), enamel);
      root.position.set(dx, h * 0.5 + 0.22, 0); g.add(root);
    }
    return g;
  }
  const types = ['incisor', 'incisor', 'canine', 'premolar', 'premolar', 'molar', 'molar'];
  // parabolic dental arch: x = +-width, z = depth
  const archPt = (u, side) => new THREE.Vector3(side * (0.28 + Math.sin(u * Math.PI * 0.5) * 1.45), 0, 1.25 - u * u * 2.5);
  function arch(upper) {
    const a = new THREE.Group();
    const curvePts = [];
    for (let i = 24; i >= 0; i--) curvePts.push(archPt(i / 24 * 1.02, -1));
    for (let i = 0; i <= 24; i++) curvePts.push(archPt(i / 24 * 1.02, 1));
    // Spread the teeth evenly along the arch by arc length
    const curve = new THREE.CatmullRomCurve3(curvePts);
    const widths = types.map(t => ({ incisor: 0.44, canine: 0.42, premolar: 0.44, molar: 0.64 }[t]));
    const half = widths.reduce((x, y) => x + y, 0), L = curve.getLength();
    for (const side of [-1, 1]) {
      let acc = 0;
      types.forEach((t, i) => {
        acc += widths[i];
        const pos = curve.getPointAt(Math.min(0.999, Math.max(0.001, 0.5 + side * (acc - widths[i] / 2) / L)));
        const tan = curve.getTangentAt(Math.min(0.999, Math.max(0.001, 0.5 + side * (acc - widths[i] / 2) / L)));
        const th = tooth(t);
        th.position.copy(pos);
        th.rotation.y = Math.atan2(tan.x, tan.z) + Math.PI / 2;
        if (!upper) th.rotation.x = Math.PI;               // lower teeth: roots point down
        a.add(th);
      });
    }
    const gum = new THREE.Mesh(new THREE.TubeGeometry(curve, 80, 0.3, 16, false), gumMat);
    gum.scale.set(1, 1.25, 1);
    gum.position.y = upper ? 0.62 : -0.62;
    a.add(gum);
    a.position.y = upper ? 0.5 : -0.5;
    return a;
  }
  const up = arch(true), low = arch(false);
  jaw.add(up, low);

  // Scanning plane
  const scan = new THREE.Mesh(new THREE.PlaneGeometry(7, 5),
    new THREE.MeshBasicMaterial({ color: 0x38bdf8, transparent: true, opacity: 0.08, side: THREE.DoubleSide, depthWrite: false }));
  scan.rotation.y = Math.PI / 2; scene.add(scan);
  const scanEdge = new THREE.Mesh(new THREE.PlaneGeometry(0.02, 5), new THREE.MeshBasicMaterial({ color: 0x7dd3fc, transparent: true, opacity: 0.9 }));
  scanEdge.rotation.y = Math.PI / 2; scene.add(scanEdge);

  // Landmark points orbiting the arch
  const dots = new THREE.Group(); scene.add(dots);
  const dotMat = new THREE.MeshBasicMaterial({ color: 0x5eead4 });
  for (let i = 0; i < 19; i++) {
    const d = new THREE.Mesh(new THREE.SphereGeometry(0.045, 12, 12), dotMat.clone());
    const a = (i / 19) * Math.PI * 2;
    d.userData = { a, r: 3.1 + (i % 3) * 0.25, y: Math.sin(i * 1.7) * 1.3, s: 0.15 + (i % 5) * 0.03 };
    dots.add(d);
  }
  // particles
  const pg = new THREE.BufferGeometry(), N = 500, pos = new Float32Array(N * 3);
  for (let i = 0; i < N; i++) { pos[i * 3] = (Math.random() - 0.5) * 16; pos[i * 3 + 1] = (Math.random() - 0.5) * 9; pos[i * 3 + 2] = (Math.random() - 0.5) * 10 - 2; }
  pg.setAttribute('position', new THREE.BufferAttribute(pos, 3));
  scene.add(new THREE.Points(pg, new THREE.PointsMaterial({ color: 0x7dd3fc, size: 0.025, transparent: true, opacity: 0.55 })));

  let mx = 0, my = 0, scanning = 0, side = 1;
  addEventListener('pointermove', e => { mx = e.clientX / innerWidth - 0.5; my = e.clientY / innerHeight - 0.5; });
  function resize() {
    const { clientWidth: w, clientHeight: h } = canvas;
    renderer.setSize(w, h, false); camera.aspect = w / h; camera.updateProjectionMatrix();
    const wide = w >= 860; camera.position.z = wide ? 12.5 : 21;
    jaw.position.set(wide ? 2.6 * side : 0, wide ? 0.2 : 4.6, 0); dots.position.copy(jaw.position);
  }
  new ResizeObserver(resize).observe(canvas); resize();

  const clock = new THREE.Clock();
  function frame() {
    const t = clock.getElapsedTime();
    jaw.rotation.y = (reduce ? 0.5 : t * 0.25) + mx * 0.6;
    jaw.rotation.x = 0.22 + my * 0.2;
    const open = 0.06 + Math.max(0, Math.sin(t * 0.8)) * 0.22 * (reduce ? 0 : 1);
    up.position.y = 0.5 + open; low.position.y = -0.5 - open;
    const sx = jaw.position.x + Math.sin(t * (scanning ? 2.2 : 0.7)) * 2.4;
    scan.position.x = sx; scanEdge.position.x = sx;
    scan.material.opacity = scanning ? 0.16 : 0.07;
    dots.children.forEach(d => {
      const u = d.userData, a = u.a + t * u.s;
      d.position.set(Math.cos(a) * u.r, u.y + Math.sin(t + u.a) * 0.15, Math.sin(a) * u.r * 0.7);
      const near = Math.abs(d.position.x + jaw.position.x - sx) < 0.4;
      d.material.color.setHSL(0.47, 0.8, near ? 0.85 : 0.6);
      d.scale.setScalar(near ? 1.8 : 1);
    });
    renderer.render(scene, camera);
    requestAnimationFrame(frame);
  }
  frame();
  return { setScanning(v) { scanning = v; }, setSide(v) { side = v; resize(); } };
}
