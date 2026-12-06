/* Nhận ảnh và câu hỏi từ biểu mẫu rồi hiển thị phản hồi của máy chủ. Gắn văn bản bằng textContent và lưu lịch sử trong trình duyệt. */
(() => {
  'use strict';
  // Tìm phần tử giao diện theo mã định danh.
  const $ = (id) => document.getElementById(id);
  const M = window.Motion;
  const calm = window.matchMedia('(prefers-reduced-motion: reduce)').matches;
  const EASE = [0.2, 0.7, 0.2, 1];
  const MAX_BYTES = 8 * 1024 * 1024;
  const KEY = 'eduvqa.history.v1';
  const VIEWS = { hoi: 'Hỏi một câu', 'lich-su': 'Các câu đã hỏi', 've-mo-hinh': 'Về mô hình' };
  let file = null, previewUrl = null, status = null, busy = false, first = true;

  // Tạo phần tử HTML, gắn thuộc tính và thêm các nút con.
  const h = (tag, props = {}, ...kids) => {
    const node = document.createElement(tag);
    for (const [k, v] of Object.entries(props)) {
      if (k === 'class') node.className = v; else if (k === 'text') node.textContent = v;
      else if (k.startsWith('on')) node.addEventListener(k.slice(2), v); else node.setAttribute(k, v);
    }
    for (const kid of kids.flat()) if (kid != null) node.append(kid);
    return node;
  };
  const store = {
    // Đọc lịch sử trong trình duyệt và trả về danh sách rỗng nếu không đọc được.
    read() { try { return JSON.parse(localStorage.getItem(KEY) || '[]'); } catch { return []; } },
    // Lưu danh sách câu đã hỏi và trả về trạng thái ghi thành công.
    write(list) { try { localStorage.setItem(KEY, JSON.stringify(list)); return true; } catch { return false; } },
  };
  // Đổi thời điểm đã lưu thành nhãn thời gian để hiển thị trong lịch sử.
  const fmtTime = (t) => {
    const s = (Date.now() - t) / 1000;
    if (s < 60) return 'vừa xong';
    if (s < 3600) return `${Math.floor(s / 60)} phút trước`;
    if (s < 86400) return `${Math.floor(s / 3600)} giờ trước`;
    if (s < 172800) return 'Hôm qua';
    return new Date(t).toLocaleDateString('vi-VN');
  };
  // Cho các phần tử lần lượt hiện ra khi người dùng cho phép chuyển động.
  const reveal = (nodes) => {
    if (!M || calm) return;
    M.animate(nodes, { opacity: [0, 1], y: [10, 0] }, { duration: 0.5, delay: M.stagger(0.07), ease: EASE });
  };
  // Làm phần tử hiện ra với hiệu ứng đàn hồi.
  const settle = (node) => {
    if (!M || calm) return;
    M.animate(node, { scale: [1.05, 1], rotate: [-1.6, 0], opacity: [0, 1] }, { type: 'spring', stiffness: 240, damping: 20 });
  };
  // Đặt độ rộng thanh theo tỉ lệ và thêm chuyển động nếu được phép.
  const grow = (node, ratio) => {
    node.style.width = `${(ratio * 100).toFixed(1)}%`;
    if (M && !calm) M.animate(node, { scaleX: [0, 1] }, { duration: 0.9, ease: EASE });
    node.style.transformOrigin = 'left center';
  };

  /* Dùng bộ cuộn đã khởi tạo để thao tác cuộn đến kết quả khớp với cuộn bằng tay. */
  const scrollTo = (el, block = 'start') => {
    if (window.EduLenis && !calm) window.EduLenis.scrollTo(el, { offset: block === 'center' ? -window.innerHeight / 3 : -24, duration: 0.8 });
    else el.scrollIntoView({ block, behavior: calm ? 'auto' : 'smooth' });
  };

  /* Chuyển giữa các màn hình. */
  function show(view) {
    const name = VIEWS[view] ? view : 'hoi';
    for (const key of Object.keys(VIEWS)) {
      $(`view-${key}`).hidden = key !== name;
      const link = document.querySelector(`.nav-item[data-view="${key}"]`);
      if (key === name) link.setAttribute('aria-current', 'page'); else link.removeAttribute('aria-current');
    }
    $('topbarName').textContent = VIEWS[name];
    document.title = `${VIEWS[name]} · EduVQA-VN`;
    $('nav').classList.remove('open'); $('menuBtn').setAttribute('aria-expanded', 'false');
    if (name === 'lich-su') renderHistory();
    if (name === 'hoi') renderRecent();
    const heading = $(`view-${name}`).querySelector('h1');
    const initial = first; first = false;
    heading.tabIndex = -1; if (!initial) heading.focus({ preventScroll: true });
    if (!initial || name !== 'hoi') reveal([...$(`view-${name}`).querySelectorAll('.page-head, .panel')]);
  }
  // Mở màn hình ứng với phần sau dấu thăng của địa chỉ.
  const route = () => show((location.hash.match(/^#\/([\w-]+)/) || [])[1]);

  /* Đọc trạng thái máy chủ trước khi gửi câu hỏi. */
  async function loadStatus() {
    const badge = $('modeBadge');
    try {
      const r = await fetch('/api/status'); status = await r.json();
      if (status.demo) { badge.className = 'mode demo'; badge.replaceChildren(h('b', { text: 'Chế độ thử giao diện' }), document.createTextNode('. Chưa gọi mô hình.')); }
      else { badge.className = 'mode'; badge.replaceChildren(h('b', { text: 'Mô hình đang chạy' }), document.createTextNode(`. ${status.model.adapter || ''}`)); }
      const f = $('facts'); f.replaceChildren();
      const rows = [['Chế độ', status.demo ? 'Thử giao diện (chưa gọi mô hình)' : 'Mô hình thật'],
        ['Mô hình', status.model.name], ['Bản huấn luyện', status.model.adapter || 'chưa kết nối'],
        ['Bộ dịch', status.model.translator || 'chưa kết nối'], ['Giới hạn ảnh', `${status.limits.max_image_mb} MB`]];
      for (const [k, v] of rows) f.append(h('div', {}, h('dt', { text: k }), h('dd', { text: v })));
    } catch {
      badge.className = 'mode demo'; badge.textContent = 'Không nối được máy chủ.';
    }
  }

  /* Chọn và xem trước ảnh. */
  function setFile(f) {
    const error = !f ? null : !/^image\/(png|jpeg|webp)$/.test(f.type) ? 'Chỉ nhận ảnh PNG, JPEG hoặc WebP.'
      : f.size > MAX_BYTES ? 'Ảnh lớn hơn 8 MB.' : null;
    if (error) { formError(error); return; }
    formError('');
    if (previewUrl) URL.revokeObjectURL(previewUrl);
    file = f; previewUrl = f ? URL.createObjectURL(f) : null;
    $('drop').classList.toggle('has', !!f);
    $('dropEmpty').hidden = !!f; $('sheet').hidden = !f; $('clearBtn').hidden = !f;
    if (f) { $('preview').src = previewUrl; $('previewName').textContent = f.name; settle($('sheet')); }
  }
  // Hiển thị lỗi của biểu mẫu hoặc ẩn thông báo khi nội dung rỗng.
  const formError = (msg) => { const e = $('formError'); e.textContent = msg; e.hidden = !msg; };

  // Thu nhỏ ảnh xem trước để lưu cùng câu hỏi trong lịch sử.
  function thumbnail(img) {
    try {
      const c = document.createElement('canvas'), s = 96, r = Math.min(s / img.naturalWidth, s / img.naturalHeight, 1);
      c.width = Math.round(img.naturalWidth * r); c.height = Math.round(img.naturalHeight * r);
      c.getContext('2d').drawImage(img, 0, 0, c.width, c.height);
      return c.toDataURL('image/jpeg', 0.7);
    } catch { return null; }
  }

  // Lấy vùng nội dung dành cho câu trả lời.
  const body = () => $('answerBody');
  // Tạo một mục mô tả bước xử lí gồm tiêu đề và dòng giải thích.
  const step = (main, sub) => h('li', {}, h('span', { text: main }), h('span', { class: 'path-sub', text: sub }));
  // Hiển thị hướng dẫn bốn bước khi chưa có câu trả lời.
  function renderEmpty() {
    body().replaceChildren(h('div', { class: 'empty-frame' }, h('p', { text: 'Câu trả lời sẽ hiện ở đây sau khi bạn tải ảnh và đặt câu hỏi. Câu hỏi sẽ đi qua bốn bước:' }),
      h('ol', { class: 'path' },
        step('Bạn gõ câu hỏi bằng tiếng Việt.', 'Hỏi một việc, nêu rõ vật hoặc ký hiệu trong hình.'),
        step('Câu hỏi được dịch sang tiếng Anh.', 'Lỗi hay gặp ở các từ chỉ hướng như trái, phải, cùng chiều, ngược chiều.'),
        step('Mô hình đọc ảnh và trả lời bằng tiếng Anh.', 'Mô hình mới được tinh chỉnh trên khoảng 600 mẫu Vật lí 12.'),
        step('Câu trả lời được dịch lại sang tiếng Việt.', 'Nếu thấy lạ, mở "Đường đi của câu hỏi" để đọc bản tiếng Anh.'))));
  }
  // Hiển thị trạng thái chờ trong lúc máy chủ xử lí câu hỏi.
  function renderLoading() {
    body().replaceChildren(h('div', { 'aria-hidden': 'true' }, h('div', { class: 'bar-skel lg' }), h('div', { class: 'bar-skel w90' }),
      h('div', { class: 'bar-skel w75' }), h('div', { class: 'bar-skel w55' })),
      h('p', { class: 'hint', text: 'Mô hình đang đọc ảnh. Lần đầu có thể mất vài chục giây.' }));
  }
  // Hiển thị lỗi và thêm nút thử lại nếu có hàm để gửi lại yêu cầu.
  function renderError(message, retry) {
    body().replaceChildren(h('div', { class: 'error-block', role: 'alert' }, h('p', { text: message }),
      retry ? h('button', { class: 'text-btn', type: 'button', text: 'Thử lại', onclick: retry }) : null));
  }
  // Tạo một dòng kết quả theo nhãn và dùng dấu gạch khi thiếu giá trị.
  function stepRow(label, value) {
    const dash = !value;
    return h('li', {}, h('span', { class: 'route-k', text: label }), h('span', { class: `route-v${dash ? ' dash' : ''}`, text: dash ? '–' : value }));
  }
  // Hiển thị đáp án, lời giải và các bước dịch từ phản hồi của máy chủ.
  function renderResult(r, animate = true) {
    const s = r.steps, kids = [];
    if (r.demo) kids.push(h('p', { class: 'notice', text: 'Chế độ thử giao diện: nội dung dưới đây không do mô hình tạo ra.' }));
    kids.push(h('p', { class: 'answer-line', text: s.answer_vi || 'Mô hình không đưa ra câu trả lời ngắn.' }));
    if (s.explanation_vi) kids.push(h('p', { class: 'explain', text: s.explanation_vi }));
    let fill = null;
    if (r.confidence) {
      const pct = Math.round(r.confidence.value * 100);
      fill = h('div', { class: 'fill' });
      kids.push(h('div', { class: 'meter' },
        h('div', { class: 'meter-top' }, h('span', { class: 'meter-label', text: 'Độ chắc chắn của mô hình' }), h('span', { class: 'meter-value', text: `${pct}%` })),
        h('div', { class: 'track', role: 'img', 'aria-label': `Độ chắc chắn ${pct} trên 100` }, fill),
        h('div', { class: 'track-ends' }, h('span', { text: '0%' }), h('span', { text: '100%' })),
        h('p', { class: 'meter-note', text: r.confidence.note })));
    }
    kids.push(h('details', { class: 'route', open: '' }, h('summary', { text: 'Đường đi của câu hỏi' }),
      h('ol', { class: 'route-list' }, stepRow('Câu hỏi của bạn', r.question_vi), stepRow('Mô hình nhận được (tiếng Anh)', s.question_en),
        stepRow('Mô hình trả lời (tiếng Anh)', [s.answer_en, s.explanation_en].filter(Boolean).join(' ')), stepRow('Dịch lại sang tiếng Việt', [s.answer_vi, s.explanation_vi].filter(Boolean).join(' '))),
      r.total_ms && !r.demo ? h('p', { class: 'timing', text: `Tổng thời gian ${(r.total_ms / 1000).toLocaleString('vi-VN', { minimumFractionDigits: 1, maximumFractionDigits: 1 })} giây` }) : null));
    body().replaceChildren(...kids);
    if (animate) { reveal([...body().children]); if (fill) grow(fill, r.confidence.value); }
    else if (fill) fill.style.width = `${(r.confidence.value * 100).toFixed(1)}%`;
  }

  /* Gửi câu hỏi kèm ảnh tới máy chủ. */
  async function ask() {
    if (busy) return;
    const q = $('question').value.replace(/\s+/g, ' ').trim();
    if (!file) { formError('Hãy chọn một ảnh trước.'); return; }
    if (q.length < 3) { formError('Câu hỏi cần ít nhất 3 ký tự.'); $('question').focus(); return; }
    formError(''); busy = true; $('ask').disabled = true; $('askLabel').textContent = 'Đang hỏi…';
    $('answerPanel').setAttribute('aria-busy', 'true'); renderLoading();
    const data = new FormData(); data.append('image', file); data.append('question', q);
    const ctl = new AbortController(), timer = setTimeout(() => ctl.abort(), 180000);
    try {
      const res = await fetch('/api/ask', { method: 'POST', body: data, signal: ctl.signal });
      const json = await res.json().catch(() => ({}));
      if (!res.ok) throw new Error(typeof json.detail === 'string' ? json.detail : 'Máy chủ chưa trả lời được. Hãy kiểm tra ảnh và câu hỏi rồi thử lại.');
      renderResult(json); save(json);
    } catch (e) {
      renderError(e.name === 'AbortError' ? 'Máy chủ không trả lời trong 3 phút. Hãy thử lại.' : e.message, ask);
    } finally {
      clearTimeout(timer); busy = false; $('ask').disabled = false; $('askLabel').textContent = 'Hỏi mô hình'; $('answerPanel').setAttribute('aria-busy', 'false');
    }
  }
  // Lưu câu hỏi và kết quả kèm ảnh thu nhỏ vào lịch sử trình duyệt.
  function save(r) {
    const img = $('preview');
    const entry = { id: String(Date.now()), t: Date.now(), q: r.question_vi, a: r.steps.answer_vi || '', e: r.steps.explanation_vi || '',
      conf: r.confidence ? r.confidence.value : null, note: r.confidence ? r.confidence.note : '', demo: r.demo, thumb: thumbnail(img),
      qen: r.steps.question_en, aen: r.steps.answer_en, een: r.steps.explanation_en, ms: r.total_ms };
    const list = [entry, ...store.read()].slice(0, 40);
    if (!store.write(list)) store.write(list.map((x) => ({ ...x, thumb: null })).slice(0, 15));
    renderRecent(); updateCount();
  }
  // Chuyển mục lịch sử về cấu trúc kết quả để hiển thị lại.
  const asResult = (x) => ({ demo: x.demo, question_vi: x.q, total_ms: x.ms, confidence: x.conf == null ? null : { value: x.conf, note: x.note },
    steps: { answer_vi: x.a, explanation_vi: x.e, question_en: x.qen, answer_en: x.aen, explanation_en: x.een } });

  // Tạo dòng lịch sử có thể mở lại câu hỏi và đáp án.
  function rowFor(x, open) {
    return h('li', {}, h('button', { class: 'row', type: 'button', onclick: () => open(x) },
      x.thumb ? h('img', { class: 'thumb', src: x.thumb, alt: '' }) : h('span', { class: 'thumb' }),
      h('span', { class: 'row-main' }, h('span', { class: 'row-q', text: x.q }),
        h('span', { class: 'row-a' }, x.demo ? h('span', { class: 'pill', text: 'Thử giao diện' }) : null, document.createTextNode(x.a || '–'))),
      h('span', { class: 'row-time', text: fmtTime(x.t) })));
  }
  // Mở lại kết quả đã lưu trên màn hình hỏi đáp rồi cuộn đến phần trả lời.
  const openEntry = (x) => { location.hash = '#/hoi'; setTimeout(() => { renderResult(asResult(x)); scrollTo($('answerPanel')); }, 30); };
  // Hiển thị tối đa ba câu đã hỏi gần nhất.
  function renderRecent() {
    const list = store.read(), ul = $('recent');
    ul.replaceChildren(...(list.length ? list.slice(0, 3).map((x) => rowFor(x, openEntry))
      : [h('li', { class: 'empty-line', text: 'Chưa có câu nào. Các câu bạn hỏi sẽ được lưu ở đây, chỉ trong trình duyệt này.' })]));
    $('seeAll').hidden = list.length <= 3;
  }
  // Hiển thị danh sách lịch sử cùng tổng số câu đã hỏi.
  function renderHistory() {
    const list = store.read(), ul = $('historyList');
    $('historyTotal').textContent = list.length ? `${list.length} câu` : '';
    $('clearHistory').hidden = !list.length;
    ul.replaceChildren(...(list.length ? list.map((x) => rowFor(x, openEntry))
      : [h('li', { class: 'empty-line', text: 'Chưa có câu nào. Hãy hỏi mô hình một câu ở mục "Hỏi một câu".' })]));
  }
  // Cập nhật số câu trên nút lịch sử và ẩn con số khi lịch sử rỗng.
  function updateCount() {
    const n = store.read().length, c = $('historyCount'); c.hidden = !n; c.textContent = n;
  }

  /* Gắn thao tác bàn phím và chuột vào biểu mẫu. */
  function init() {
    $('dropBtn').addEventListener('click', () => $('file').click());
    $('file').addEventListener('change', (e) => { if (e.target.files[0]) setFile(e.target.files[0]); e.target.value = ''; });
    $('clearBtn').addEventListener('click', () => setFile(null));
    const drop = $('drop');
    ['dragenter', 'dragover'].forEach((t) => drop.addEventListener(t, (e) => { e.preventDefault(); drop.classList.add('over'); }));
    ['dragleave', 'drop'].forEach((t) => drop.addEventListener(t, (e) => { e.preventDefault(); drop.classList.remove('over'); }));
    drop.addEventListener('drop', (e) => { const f = e.dataTransfer.files[0]; if (f) setFile(f); });
    $('form').addEventListener('submit', (e) => { e.preventDefault(); ask(); });
    $('question').addEventListener('input', (e) => { $('qcount').textContent = e.target.value.length; if ($('formError').textContent) formError(''); });
    $('question').addEventListener('keydown', (e) => { if (e.key === 'Enter' && (e.ctrlKey || e.metaKey)) { e.preventDefault(); ask(); } });
    document.querySelectorAll('.tip').forEach((b) => b.addEventListener('click', () => {
      const q = $('question'); q.value = b.dataset.q; q.dispatchEvent(new Event('input'));
      scrollTo(q, 'center'); q.focus({ preventScroll: true });
    }));
    $('heroCta').addEventListener('click', (e) => {
      e.preventDefault(); scrollTo($('workbench')); $('dropBtn').focus({ preventScroll: true });
    });
    document.addEventListener('visibilitychange', () => document.querySelector('.frame').classList.toggle('paused', document.hidden));
    $('clearHistory').addEventListener('click', () => { if (confirm('Xóa toàn bộ các câu đã hỏi trong trình duyệt này?')) { store.write([]); renderHistory(); renderRecent(); updateCount(); } });
    $('menuBtn').addEventListener('click', () => {
      const open = $('nav').classList.toggle('open'); $('menuBtn').setAttribute('aria-expanded', String(open));
    });
    ['dragover', 'drop'].forEach((t) => window.addEventListener(t, (e) => e.preventDefault()));   // Giữ nguyên trang khi thả ảnh ra ngoài ô nhận.
    document.addEventListener('keydown', (e) => { if (e.key === 'Escape' && $('nav').classList.contains('open')) { $('nav').classList.remove('open'); $('menuBtn').setAttribute('aria-expanded', 'false'); $('menuBtn').focus(); } });
    window.addEventListener('hashchange', route);
    renderEmpty(); updateCount(); loadStatus(); route();
  }
  init();
})();
