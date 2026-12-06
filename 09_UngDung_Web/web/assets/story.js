/* Đọc vị trí cuộn và con trỏ để vẽ đường nối các bước xử lí và điều khiển chuyển động. Giữ trọn từng từ tiếng Việt để dấu không bị tách khỏi chữ. */
(() => {
  'use strict';
  const calm = window.matchMedia('(prefers-reduced-motion: reduce)').matches;
  const fine = window.matchMedia('(pointer: fine)').matches;
  const G = window.gsap, ST = window.ScrollTrigger;
  // Tìm phần tử đầu tiên bằng $ hoặc lấy danh sách mọi phần tử khớp bộ chọn bằng $$.
  const $ = (s, r = document) => r.querySelector(s), $$ = (s, r = document) => [...r.querySelectorAll(s)];
  const hero = $('.hero');

  /* Tính lại đường nối từ vị trí các ô khi khung nhìn đổi kích thước. */
  const LINKS = [['n-img', 'n-vit'], ['n-vit', 'n-qf'], ['n-qf', 'n-t5', 'down'], ['n-q', 'n-tr1'], ['n-tr1', 'n-t5'], ['n-t5', 'n-tr2', 'up'], ['n-tr2', 'n-out', 'down']];
  const pipe = $('#pipe'), svg = $('#pipeLines'), NS = 'http://www.w3.org/2000/svg';
  let paths = [], pulses = [];
  // Vẽ lại các đường nối SVG và các điểm sáng theo vị trí hiện tại của các ô.
  function drawPipe() {
    if (!pipe || !svg) return [];
    svg.replaceChildren();
    if (getComputedStyle(svg).display === 'none') { paths = []; pulses = []; return paths; }
    const box = pipe.getBoundingClientRect();
    svg.setAttribute('viewBox', `0 0 ${box.width} ${box.height}`);
    const defs = document.createElementNS(NS, 'defs');
    defs.innerHTML = `<linearGradient id="pipeGrad" gradientUnits="userSpaceOnUse" x1="0" y1="0" x2="${box.width}" y2="0">
      <stop offset="0" stop-color="#e8f46a"/><stop offset=".6" stop-color="#ffb070"/><stop offset="1" stop-color="#b391d8"/></linearGradient>`;
    svg.append(defs);
    // Tính tọa độ cạnh và tâm của một ô so với vùng sơ đồ.
    const rel = (el) => { const r = el.getBoundingClientRect(); return { l: r.left - box.left, r: r.right - box.left, t: r.top - box.top, b: r.bottom - box.top, cx: r.left - box.left + r.width / 2, cy: r.top - box.top + r.height / 2 }; };
    paths = LINKS.map(([a, b, dir]) => {
      const A = rel($('.' + a, pipe)), B = rel($('.' + b, pipe));
      let d;
      if (dir === 'down') d = `M${A.cx},${A.b} C${A.cx},${A.b + 18} ${B.cx},${B.t - 18} ${B.cx},${B.t}`;
      else if (dir === 'up') { const mx = (A.r + B.l) / 2; d = `M${A.r},${A.cy} C${mx},${A.cy} ${mx},${B.cy} ${B.l},${B.cy}`; }
      else { const mx = (A.r + B.l) / 2; d = `M${A.r},${A.cy} C${mx},${A.cy} ${mx},${B.cy} ${B.l},${B.cy}`; }
      const p = document.createElementNS(NS, 'path'); p.setAttribute('d', d); svg.append(p);
      const len = p.getTotalLength(); p.style.strokeDasharray = len; p.style.strokeDashoffset = calm ? 0 : len;
      return { p, len };
    });
    pulses = calm ? [] : paths.map(({ p, len }, i) => {
      const c = document.createElementNS(NS, 'circle'); c.setAttribute('r', 3.2); c.setAttribute('class', 'pulse'); c.style.opacity = 0; svg.append(c);
      return { c, p, len, offset: i * 0.13 };
    });
    return paths;
  }

  /* Hiển thị trạng thái hoàn chỉnh khi thiếu thư viện hoặc người dùng muốn giảm chuyển động. */
  function still() {
    drawPipe();
    $$('.node').forEach((n) => n.classList.add('on'));
    window.addEventListener('resize', drawPipe);
    if (window.EduHero) window.EduHero.setProgress(0);
  }
  if (calm || !G || !ST) { if (document.readyState === 'complete') still(); else window.addEventListener('load', still); return; }

  G.registerPlugin(ST);

  /* Cuộn mượt. */
  let lenis = null;
  if (window.Lenis) {
    lenis = new window.Lenis({ lerp: 0.12, smoothWheel: true, wheelMultiplier: 1, touchMultiplier: 1.2 });
    lenis.on('scroll', ST.update);
    G.ticker.add((time) => lenis.raf(time * 1000));
    G.ticker.lagSmoothing(0);
    window.EduLenis = lenis;
  }

  /* Hiện lần lượt các từ trong tiêu đề rồi đưa máy ảnh tiến vào cảnh theo vị trí cuộn. */
  const title = $('.hero .title');
  if (title) {
    const parts = [];
    for (const node of [...title.childNodes]) {
      if (node.nodeType === 3) {
        node.textContent.split(/(\s+)/).forEach((chunk) => {
          if (!chunk) return;
          if (/^\s+$/.test(chunk)) parts.push(document.createTextNode(chunk));
          else { const s = document.createElement('span'); s.className = 'w'; s.textContent = chunk; parts.push(s); }
        });
      } else { node.classList.add('w'); parts.push(node); }
    }
    title.replaceChildren(...parts);
    G.timeline({ defaults: { ease: 'expo.out' } })
      .from('.hero .title .w', { yPercent: 70, opacity: 0, rotateX: -35, transformOrigin: '50% 100%', duration: 1.1, stagger: 0.07 })
      .from('.hero .sub', { y: 24, opacity: 0, duration: 0.9 }, '-=0.75')
      .from('.hero > .cta', { y: 20, opacity: 0, scale: 0.94, duration: 0.9 }, '-=0.7')
      .from('.hero .dots, .hero .cross', { opacity: 0, duration: 1.4, stagger: 0.1 }, '-=0.9');
  }
  ST.create({ trigger: hero, start: 'top top', end: 'bottom top', scrub: true,
    // Chuyển tiến độ cuộn sang cảnh 3D nếu cảnh đã khởi tạo.
    onUpdate: (self) => window.EduHero && window.EduHero.setProgress(self.progress) });
  G.to(['.hero .title', '.hero .sub', '.hero > .cta'], { yPercent: -40, opacity: 0, ease: 'none', stagger: 0.04,
    scrollTrigger: { trigger: hero, start: 'top top', end: 'bottom 15%', scrub: true } });

  /* Mỗi phần nội dung chỉ chuyển động khi xuất hiện lần đầu. */
  const arrive = (targets, trigger, extra = {}) => G.from(targets, { y: 48, opacity: 0, duration: 1, ease: 'expo.out', stagger: 0.08,
    scrollTrigger: { trigger, start: 'top 85%', once: true }, ...extra });
  arrive('#workbench .panel', '#workbench');
  arrive(['.tips-wrap .section-title'], '.tips-wrap');
  arrive('.tips .card', '.tips', { y: 70, rotateX: 12, transformPerspective: 900 });
  arrive(['.pipe-wrap .section-title', '.pipe-wrap .section-sub'], '.pipe-wrap');
  arrive(['.team-big', '.team-list > div'], '.foot');

  /* Vẽ đường nối và làm sáng từng bước theo thứ tự xử lí. */
  const nodes = $$('.node');
  nodes.forEach((n) => G.set(n, { opacity: 0.35 }));
  let pipeProgress = 0;
  // Cập nhật các đường nối và các bước đang hiện theo tiến độ cuộn.
  function paint(p) {
    pipeProgress = p;
    const order = [0, 1, 3, 4, 2, 5, 6];   // Hiện hai nhánh ảnh và chữ trước khi ghép chúng ở đầu ra.
    paths.forEach(({ p: path, len }, i) => {
      const k = Math.min(1, Math.max(0, p * 7 - order[i] * 0.85));
      path.style.strokeDashoffset = len * (1 - k);
    });
    nodes.forEach((n) => {
      const on = p * 6 >= Number(n.dataset.step) - 1;
      n.classList.toggle('on', on);
      G.to(n, { opacity: on ? 1 : 0.35, duration: 0.4, overwrite: 'auto' });
    });
  }
  drawPipe();
  // Vẽ sơ đồ theo tiến độ khi cuộn qua vùng mô tả mô hình.
  ST.create({ trigger: '#pipeline', start: 'top 70%', end: 'bottom 55%', scrub: 0.6, onUpdate: (self) => paint(self.progress),
    // Tính lại đường nối và khôi phục tiến độ hiển thị sau khi đo lại bố cục.
    onRefresh: () => { drawPipe(); paint(pipeProgress); } });
  let pipeVisible = false;
  // Ghi nhận sơ đồ còn trong khung nhìn để điều khiển các điểm sáng.
  ST.create({ trigger: '#pipeline', start: 'top bottom', end: 'bottom top', onToggle: (self) => { pipeVisible = self.isActive; } });
  G.ticker.add((time) => {
    if (!pipeVisible || !pulses.length || pipeProgress < 0.98) { pulses.forEach((u) => (u.c.style.opacity = 0)); return; }
    for (const u of pulses) {
      const f = ((time * 0.35 + u.offset) % 1), pt = u.p.getPointAtLength(f * u.len);
      u.c.setAttribute('cx', pt.x); u.c.setAttribute('cy', pt.y); u.c.style.opacity = Math.sin(f * Math.PI).toFixed(2);
    }
  });

  /* Phản hồi vị trí con trỏ ở thẻ nội dung và nút lớn. */
  if (fine) {
    $$('.card').forEach((card) => {
      const rx = G.quickTo(card, 'rotateX', { duration: 0.5, ease: 'power3' }), ry = G.quickTo(card, 'rotateY', { duration: 0.5, ease: 'power3' });
      G.set(card, { transformPerspective: 900 });
      card.addEventListener('pointermove', (e) => { const r = card.getBoundingClientRect(); ry(((e.clientX - r.left) / r.width - 0.5) * 12); rx(-((e.clientY - r.top) / r.height - 0.5) * 10); });
      card.addEventListener('pointerleave', () => { rx(0); ry(0); });
    });
    $$('.cta').forEach((btn) => {
      const mx = G.quickTo(btn, 'x', { duration: 0.6, ease: 'power3' }), my = G.quickTo(btn, 'y', { duration: 0.6, ease: 'power3' });
      btn.addEventListener('pointermove', (e) => { if (btn.disabled) return; const r = btn.getBoundingClientRect(); mx((e.clientX - r.left - r.width / 2) * 0.18); my((e.clientY - r.top - r.height / 2) * 0.3); });
      btn.addEventListener('pointerleave', () => { mx(0); my(0); });
    });
  }

  /* Tính lại mốc cuộn khi đổi màn hình hoặc khi phông chữ đã tải xong. */
  window.addEventListener('hashchange', () => setTimeout(() => ST.refresh(), 60));
  if (document.fonts) document.fonts.ready.then(() => ST.refresh());
  window.addEventListener('load', () => ST.refresh());
})();
