/* Vẽ cảnh đầu trang bằng WebGL theo kích thước màn hình và vị trí cuộn. Giữ hình CSS nếu thiếu WebGL, dừng vẽ khi người đọc không nhìn thấy cảnh. */
import * as THREE from 'three';
import { RoomEnvironment } from '/vendor/three/RoomEnvironment.js';

const hero = document.querySelector('.hero');
const canvas = document.getElementById('hero3d');
const calm = window.matchMedia('(prefers-reduced-motion: reduce)').matches;
const low = (navigator.hardwareConcurrency || 8) <= 4 || (navigator.deviceMemory || 8) <= 4 || window.innerWidth < 720;

// Vẽ dải chuyển giữa hai màu trên canvas để dùng làm bề mặt quả cầu.
function gradientTexture(a, b) {
  const c = document.createElement('canvas'); c.width = 4; c.height = 256;
  const g = c.getContext('2d'), grad = g.createLinearGradient(0, 0, 0, 256);
  grad.addColorStop(0, a); grad.addColorStop(0.42, a); grad.addColorStop(1, b);
  g.fillStyle = grad; g.fillRect(0, 0, 4, 256);
  const t = new THREE.CanvasTexture(c); t.colorSpace = THREE.SRGBColorSpace; return t;
}

// Khởi tạo cảnh 3D và gắn các thao tác điều khiển theo con trỏ, cuộn và kích thước màn hình.
function start() {
  const renderer = new THREE.WebGLRenderer({ canvas, alpha: true, antialias: !low, powerPreference: 'high-performance' });
  renderer.setPixelRatio(Math.min(window.devicePixelRatio || 1, low ? 1.25 : 1.75));
  renderer.toneMapping = THREE.NeutralToneMapping;   // Giữ độ bão hòa màu của cảnh.
  renderer.toneMappingExposure = 0.95;
  renderer.outputColorSpace = THREE.SRGBColorSpace;

  const scene = new THREE.Scene();
  const pmrem = new THREE.PMREMGenerator(renderer);
  scene.environment = pmrem.fromScene(new RoomEnvironment(), 0.04).texture;
  pmrem.dispose();

  const camera = new THREE.PerspectiveCamera(35, 1, 0.1, 100);
  camera.position.set(0, 0, 12);

  const key = new THREE.DirectionalLight(0xffe2c4, 1.6); key.position.set(-4, 6, 6); scene.add(key);
  const rim = new THREE.PointLight(0x7178e6, 40, 30); rim.position.set(6, -2, 3); scene.add(rim);
  const warm = new THREE.PointLight(0xff9a4d, 30, 30); warm.position.set(-6, -3, 2); scene.add(warm);

  // Tọa độ tâm tính theo phần khung nhìn, bán kính tính theo đơn vị của cảnh.
  const spec = [
    { nx: -0.66, ny: -0.12, z: 1.2, r: 0.62, nyN: -0.5, a: '#ff6aa9', b: '#3fe0c5', irid: 0.6 },
    { nx: 0.02, ny: 0.74, z: -4, r: 0.34, nyN: 0.8, a: '#e9ff7a', b: '#36d17e', irid: 0.3 },
    { nx: -0.78, ny: -0.58, z: 0.4, r: 0.26, a: '#ff8a8a', b: '#ff3d8b', irid: 0.2 },
    { nx: 0.74, ny: -0.3, z: 0.8, r: 0.5, a: '#ff8f7a', b: '#ff3d8b', irid: 0.5 },
    { nx: 0.86, ny: -0.72, z: 2.0, r: 0.2, a: '#e9ff7a', b: '#36d17e', irid: 0.2 },
    { nx: -0.5, ny: 0.5, z: -2.5, r: 0.34, a: '#c9a2ff', b: '#7178e6', irid: 0.7 },
    { nx: 0.62, ny: 0.42, z: -3.2, r: 0.28, a: '#ffd84d', b: '#ff9a4d', irid: 0.4 },
  ].slice(0, low ? 5 : 7);
  const geo = new THREE.SphereGeometry(1, low ? 40 : 72, low ? 28 : 48);
  const balls = spec.map((s, i) => {
    const mat = new THREE.MeshPhysicalMaterial({ map: gradientTexture(s.a, s.b), roughness: 0.16, metalness: 0.0,
      clearcoat: 1, clearcoatRoughness: 0.05, envMapIntensity: 0.55, iridescence: low ? 0 : s.irid * 0.35, iridescenceIOR: 1.3 });
    const m = new THREE.Mesh(geo, mat);
    m.rotation.set(-0.5 + i * 0.4, 0.3 * i, 0.6);
    m.userData = { ...s, phase: i * 1.37, speed: 0.55 + (i % 3) * 0.17, pop: 0 };
    m.scale.setScalar(0.0001);
    scene.add(m);
    return m;
  });

  const ring = new THREE.Group();
  const core = new THREE.Mesh(new THREE.TorusGeometry(1.5, 0.02, 12, 220), new THREE.MeshBasicMaterial({ color: 0xffb070 }));
  const haze = new THREE.Mesh(new THREE.TorusGeometry(1.5, 0.09, 12, 160),
    new THREE.MeshBasicMaterial({ color: 0xff8a3d, transparent: true, opacity: 0.22, blending: THREE.AdditiveBlending, depthWrite: false }));
  const inner = new THREE.Mesh(new THREE.TorusGeometry(1.36, 0.008, 8, 200), new THREE.MeshBasicMaterial({ color: 0xffcf8a, transparent: true, opacity: 0.6 }));
  ring.add(core, haze, inner);
  ring.rotation.set(1.15, 0.35, 0.2);
  scene.add(ring);

  let dust = null;
  if (!low) {
    const n = 260, pos = new Float32Array(n * 3);
    for (let i = 0; i < n; i++) { pos[i * 3] = (Math.random() - 0.5) * 22; pos[i * 3 + 1] = (Math.random() - 0.5) * 12; pos[i * 3 + 2] = -Math.random() * 8; }
    const g = new THREE.BufferGeometry(); g.setAttribute('position', new THREE.BufferAttribute(pos, 3));
    dust = new THREE.Points(g, new THREE.PointsMaterial({ color: 0xffffff, size: 0.028, transparent: true, opacity: 0.35, depthWrite: false }));
    scene.add(dust);
  }

  // Tính chiều rộng và chiều cao vùng camera nhìn thấy tại độ sâu đã cho.
  const frameAt = (z) => { const d = camera.position.z - z, h = 2 * Math.tan(THREE.MathUtils.degToRad(camera.fov / 2)) * d; return { w: h * camera.aspect, h }; };
  // Chỉnh camera và vị trí các vật thể theo kích thước canvas.
  function layout() {
    const w = canvas.clientWidth, h = canvas.clientHeight;
    if (!w || !h) return;
    renderer.setSize(w, h, false);
    camera.aspect = w / h; camera.updateProjectionMatrix();
    const narrow = w < 720;
    for (const m of balls) {
      const s = m.userData, f = frameAt(s.z);
      const nx = narrow ? s.nx * 1.12 : s.nx;
      const ny = narrow && s.nyN !== undefined ? s.nyN : s.ny;   // Dịch quả cầu để tránh che chữ trên điện thoại.
      m.userData.base = new THREE.Vector3(nx * f.w / 2, ny * f.h / 2, s.z);
      m.userData.radius = s.r * (narrow ? 0.62 : 1) * Math.min(1.25, Math.max(0.8, f.h / 9));
    }
    const fr = frameAt(0);
    ring.position.set(fr.w * (narrow ? 0.38 : 0.31), fr.h * (narrow ? 0.46 : 0.2), -1.2);
    ring.scale.setScalar(narrow ? 0.5 : 0.82);
  }

  const pointer = { x: 0, y: 0, tx: 0, ty: 0 };
  if (window.matchMedia('(pointer: fine)').matches && !calm) {
    hero.addEventListener('pointermove', (e) => { const r = hero.getBoundingClientRect(); pointer.tx = (e.clientX - r.left) / r.width - 0.5; pointer.ty = (e.clientY - r.top) / r.height - 0.5; });
    hero.addEventListener('pointerleave', () => { pointer.tx = 0; pointer.ty = 0; });
  }
  let progress = 0;
  // Giới hạn tiến độ cuộn trong khoảng từ 0 đến 1 và vẽ lại khi giảm chuyển động.
  window.EduHero = { setProgress(p) { progress = Math.min(1, Math.max(0, p)); if (calm) draw(0, true); } };

  const clock = new THREE.Clock();
  let visible = true, running = false, frames = 0;
  // Tính độ nảy để vật thể đi quá vị trí đích một chút rồi trở về.
  const easeOutBack = (x) => 1 + 2.2 * Math.pow(x - 1, 3) + 1.2 * Math.pow(x - 1, 2);
  // Vẽ một khung hình theo thời gian, tiến độ cuộn và vị trí con trỏ.
  function draw(t, still = false) {
    pointer.x += (pointer.tx - pointer.x) * 0.06; pointer.y += (pointer.ty - pointer.y) * 0.06;
    camera.position.x = pointer.x * 0.9; camera.position.y = -pointer.y * 0.6;
    camera.position.z = 12 - progress * 5.5;                          // Đưa máy ảnh tiến vào khi người đọc cuộn xuống.
    camera.lookAt(0, progress * 0.8, 0);
    balls.forEach((m, i) => {
      const s = m.userData;
      s.pop = still ? 1 : Math.min(1, s.pop + 0.016 * (t > i * 0.09 + 0.2 ? 1 : 0));
      const k = still ? 1 : easeOutBack(s.pop);
      const spread = 1 + progress * 0.7;                              // Tách các quả cầu để mở khoảng trống trước máy ảnh.
      m.position.set(s.base.x * spread, s.base.y * spread + (still ? 0 : Math.sin(t * s.speed + s.phase) * 0.16), s.base.z + progress * 1.5);
      m.scale.setScalar(Math.max(0.0001, s.radius * k));
      if (!still) { m.rotation.y += 0.0025; m.rotation.x += 0.0012; }
    });
    if (!still) { ring.rotation.z = t * 0.12; ring.rotation.y = 0.35 + Math.sin(t * 0.3) * 0.12; }
    haze.material.opacity = 0.18 + (still ? 0 : Math.sin(t * 1.6) * 0.05);
    if (dust) { dust.rotation.y = t * 0.01; dust.position.z = progress * 3; }
    renderer.render(scene, camera);
    frames++; window.__heroFrames = frames;
  }
  // Vẽ khung hình kế tiếp khi hoạt ảnh còn chạy.
  function loop() {
    if (!running) return;
    draw(clock.getElapsedTime());
    requestAnimationFrame(loop);
  }
  // Bắt đầu vòng vẽ khi cảnh đang hiển thị và người dùng cho phép chuyển động.
  const play = () => { if (calm || running || !visible || document.hidden) return; running = true; requestAnimationFrame(loop); };
  // Dừng vòng vẽ trước khi cập nhật khung hình tiếp theo.
  const stop = () => { running = false; };

  new ResizeObserver(() => { layout(); if (calm || !running) draw(clock.getElapsedTime(), true); }).observe(canvas);
  new IntersectionObserver(([e]) => { visible = e.isIntersecting && !hero.closest('[hidden]'); visible ? play() : stop(); }).observe(hero);
  document.addEventListener('visibilitychange', () => (document.hidden ? stop() : play()));
  canvas.addEventListener('webglcontextlost', (e) => { e.preventDefault(); stop(); hero.classList.remove('webgl-on'); });

  layout();
  draw(0, calm);
  hero.classList.add('webgl-on');
  window.__heroWebGL = true;
  play();
}

try {
  const probe = document.createElement('canvas');
  if (hero && canvas && (probe.getContext('webgl2') || probe.getContext('webgl'))) start();
  else window.__heroWebGL = false;
} catch (error) {
  window.__heroWebGL = false;
  console.warn('WebGL hero unavailable, keeping the CSS orbs.', error);
}
