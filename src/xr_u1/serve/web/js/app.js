/* Page shell: tabs, composer controls, job submission and the result stage. */
import { SceneGen } from './scene_gen.js';
import { SizeControl } from './size_control.js';
import { RecordsPanel } from './records.js';
import { t, getLang, setLang, applyI18n, onLangChange } from './i18n.js';

const $ = (selector, root = document) => root.querySelector(selector);
const $$ = (selector, root = document) => [...root.querySelectorAll(selector)];
const POLL_MS = 1500;
// i18n keys; translated at render time so a language switch only needs a re-render.
const VIEW_LABELS = {
  head: 'view.head', left_wrist: 'view.left_wrist', right_wrist: 'view.right_wrist',
  ego: 'view.head', wrist_left: 'view.left_wrist', wrist_right: 'view.right_wrist',
};
const THREE_VIEWS = ['view.head', 'view.left_wrist', 'view.right_wrist'];
const SLOT_LABELS = {
  x2i: [1, 2, 3, 4].map(n => () => t('slot.ref_n', { n })),
  scene_edit: THREE_VIEWS.map(key => () => t(key)),
};
const PLACEHOLDERS = {
  t2i: ['ph.result'], x2i: ['ph.reference', 'ph.result'], scene_gen: THREE_VIEWS, scene_edit: THREE_VIEWS,
};
const EMPTY_TEXT = {
  t2i: 'empty.t2i', x2i: 'empty.x2i', scene_gen: 'empty.scene_gen', scene_edit: 'empty.scene_edit',
};

export function toast(message, kind = 'error') {
  const box = $('#toast');
  box.textContent = message;
  box.className = `toast ${kind}`;
  box.hidden = false;
  clearTimeout(toast.timer);
  toast.timer = setTimeout(() => { box.hidden = true; }, kind === 'error' ? 8000 : 3000);
}

async function api(path, { method = 'GET', body } = {}) {
  const response = await fetch(path, {
    method, headers: body ? { 'Content-Type': 'application/json' } : undefined,
    body: body ? JSON.stringify(body) : undefined,
  });
  const text = await response.text();
  let data = null;
  try { data = text ? JSON.parse(text) : null; } catch { /* non-JSON error page */ }
  if (!response.ok) {
    const detail = data?.detail;
    throw new Error(typeof detail === 'string' ? detail : JSON.stringify(detail || text).slice(0, 400));
  }
  return data;
}

const fileToBase64 = file => new Promise((resolve, reject) => {
  const reader = new FileReader();
  reader.onload = () => resolve(String(reader.result).split(',', 2)[1]);
  reader.onerror = () => reject(reader.error);
  reader.readAsDataURL(file);
});
const pngUrl = b64 => `data:image/png;base64,${b64}`;
const escapeHtml = text => String(text ?? '').replace(/[&<>"']/g,
  c => ({ '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;', "'": '&#39;' }[c]));

function openLightbox(src) {
  const box = document.createElement('div');
  box.className = 'lightbox';
  box.innerHTML = `<img src="${src}" alt="">`;
  box.addEventListener('click', () => box.remove());
  document.addEventListener('keydown', function close(event) {
    if (event.key === 'Escape') { box.remove(); document.removeEventListener('keydown', close); }
  });
  document.body.append(box);
}

// ------------------------------------------------------------ image slots
class ImageSlots {
  /* progressive: show the filled slots plus one empty slot (x2i); otherwise all slots (fixed views). */
  /* labelFns: one function per slot returning its (translated) label. */
  constructor(host, labelFns, { progressive = false } = {}) {
    this.host = host;
    this.labelFns = labelFns;
    this.progressive = progressive;
    this.items = labelFns.map(() => null); // {b64, url}
    this.render();
    onLangChange(() => this.render());
  }

  get labels() {
    return this.labelFns.map(fn => fn());
  }

  render() {
    this.host.innerHTML = '';
    const lastFilled = this.items.reduce((acc, item, i) => (item ? i : acc), -1);
    const visible = this.progressive ? Math.min(this.labels.length, lastFilled + 2) : this.labels.length;
    this.labels.slice(0, visible).forEach((label, index) => {
      const item = this.items[index];
      const slot = document.createElement('div');
      slot.className = `slot${item ? ' filled' : ''}`;
      slot.tabIndex = 0;
      slot.setAttribute('role', 'button');
      slot.setAttribute('aria-label', item ? t('slot.replace', { label }) : t('slot.add', { label }));
      slot.innerHTML = item
        ? `<img src="${item.url}" alt=""><span class="slot-name">${label}</span><button class="slot-clear" title="${t('slot.remove')}" aria-label="${t('slot.remove_label', { label })}">✕</button>`
        : `<span>${label}<br>${t('slot.drop')}</span>`;
      const input = document.createElement('input');
      input.type = 'file';
      input.accept = 'image/*';
      input.hidden = true;
      input.addEventListener('click', event => event.stopPropagation());
      input.addEventListener('change', () => input.files[0] && this.set(index, input.files[0]));
      slot.append(input);
      slot.addEventListener('click', event => {
        if (event.target.classList.contains('slot-clear')) { this.items[index] = null; this.render(); return; }
        input.click();
      });
      slot.addEventListener('keydown', event => { if (event.key === 'Enter' || event.key === ' ') { event.preventDefault(); input.click(); } });
      slot.addEventListener('dragover', event => { event.preventDefault(); slot.classList.add('drag'); });
      slot.addEventListener('dragleave', () => slot.classList.remove('drag'));
      slot.addEventListener('drop', event => {
        event.preventDefault();
        slot.classList.remove('drag');
        const files = [...event.dataTransfer.files].filter(f => f.type.startsWith('image/'));
        files.forEach((file, k) => index + k < this.labels.length && this.set(index + k, file));
      });
      this.host.append(slot);
    });
  }

  async set(index, file) {
    const b64 = await fileToBase64(file);
    this.items[index] = { b64, url: URL.createObjectURL(file) };
    this.render();
  }

  /* Replace all slots with the images at these URLs (used by the examples). */
  async setUrls(urls) {
    const blobs = await Promise.all(urls.map(async url => {
      const response = await fetch(url);
      if (!response.ok) throw new Error(`${url}: HTTP ${response.status}`);
      return response.blob();
    }));
    this.items = this.labels.map(() => null);
    for (const [i, blob] of blobs.entries()) {
      if (i < this.labels.length) this.items[i] = { b64: await fileToBase64(blob), url: URL.createObjectURL(blob) };
    }
    this.render();
  }

  /* Filled slots in order; a gap in the middle is an error. */
  values() {
    const last = this.items.reduce((acc, item, i) => (item ? i : acc), -1);
    const used = this.items.slice(0, last + 1);
    if (used.some(item => !item)) throw new Error(t('err.slot_gap'));
    return used;
  }
}

// ------------------------------------------------------------ result stage
function monitor(src, title, detail, { input = false, download = '' } = {}) {
  return `<figure class="monitor${input ? ' input' : ''}"><img src="${src}" alt="${escapeHtml(title)}">
    <figcaption><span><strong>${escapeHtml(title)}</strong>${detail ? ` ${escapeHtml(detail)}` : ''}</span>
    ${download ? `<a href="${src}" download="${download}.png">${t('res.download')}</a>` : ''}</figcaption></figure>`;
}

function wall(job) {
  const result = job.result;
  const names = result.view_names || result.generated_images.map((_, i) => `output_${i + 1}`);
  const outputs = result.generated_images.map((b64, i) => ({
    src: job.outputSrcs ? job.outputSrcs[i] : pngUrl(b64), title: VIEW_LABELS[names[i]] ? t(VIEW_LABELS[names[i]]) : (names.length > 1 ? t('res.result_n', { n: i + 1 }) : t('ph.result')),
    detail: result.image_sizes[i].join('×'), download: `${job.task_type}_${names[i]}`,
  }));
  const inputs = (job.inputs || []).map((src, i) => ({ src, title: (job.inputLabels || [])[i] || t('res.input_n', { n: i + 1 }) }));
  // Paired views (scene_edit): one column per view, original above result.
  if (inputs.length && inputs.length === outputs.length && outputs.length > 1) {
    return `<div class="wall" style="grid-template-columns: repeat(${outputs.length}, minmax(0, 1fr))">
      <div class="row-label">${t('res.original')}</div>${inputs.map(v => monitor(v.src, v.title, '', { input: true })).join('')}
      <div class="row-label">${t('res.generated')}</div>${outputs.map(v => monitor(v.src, v.title, v.detail, { download: v.download })).join('')}
    </div>`;
  }
  // Single output with references (x2i): references and result side by side.
  if (inputs.length) {
    const columns = inputs.length + outputs.length;
    return `<div class="wall" style="grid-template-columns: repeat(${inputs.length}, minmax(0, 1fr)) repeat(${outputs.length}, minmax(0, ${Math.max(1, inputs.length)}fr)); max-width: ${columns > 2 ? 1400 : 1200}px">
      ${inputs.map(v => monitor(v.src, v.title, t('res.reference'), { input: true })).join('')}
      ${outputs.map(v => monitor(v.src, v.title, v.detail, { download: v.download })).join('')}
    </div>`;
  }
  if (outputs.length === 1) {
    return `<div class="wall single">${monitor(outputs[0].src, outputs[0].title, outputs[0].detail, { download: outputs[0].download })}</div>`;
  }
  return `<div class="wall" style="grid-template-columns: repeat(${outputs.length}, minmax(0, 1fr))">
    ${outputs.map(v => monitor(v.src, v.title, v.detail, { download: v.download })).join('')}</div>`;
}

function readout(result) {
  const info = result.prompt_info || {};
  const rows = [];
  rows.push([t('ro.input'), escapeHtml(info.input_instruction)]);
  if (info.processed_instruction && info.processed_instruction !== info.input_instruction) {
    rows.push([t(info.enhanced ? 'ro.rewritten' : 'ro.used'), `<span class="prompt-text">${escapeHtml(info.processed_instruction)}</span>`]);
  } else if (!info.enhanced) {
    rows.push([t('ro.rewrite'), t('ro.no_vlm')]);
  }
  if (info.edits?.length) {
    rows.push([t('ro.edits'), `<ul class="edit-list">${info.edits.map(e =>
      `<li><span class="kind">${escapeHtml(e.type)}</span><span>${escapeHtml(e.sentence)}</span></li>`).join('')}</ul>`]);
  }
  if (info.rewrite_problems?.length) rows.push([t('ro.rewrite_failed'), escapeHtml(info.rewrite_problems.join('\n'))]);
  if (info.multiview_consistency) rows.push([t('ro.multiview'), info.multiview_consistency]);
  if (info.requested_size) {
    const [rw, rh] = info.requested_size;
    rows.push([t('ro.size'), info.size_mismatch
      ? `<span class="warn-text">${t('ro.size_mismatch', { ratio: info.aspect_ratio, w: rw, h: rh, got: result.image_sizes.map(s => s.join('×')).join(t('sep.list')) })}</span>`
      : t('ro.size_ok', { ratio: info.aspect_ratio, tier: info.image_area === 262144 ? '512×512' : '1024×1024', w: rw, h: rh })]);
  }
  if (info.robot_arm_type) {
    rows.push([t('sg.arm'), escapeHtml(info.robot_arm_type + (info.default_pose_id ? t('ro.default_pose', { id: info.default_pose_id }) : ''))]);
  }
  const timings = result.timings || {};
  rows.push([t('ro.time'), t('ro.time_value', { total: result.elapsed_sec, prompt: timings.prompt_sec ?? '-', gen: timings.generate_sec ?? '-' })
    + (result.attempts > 1 ? t('ro.retries', { n: result.attempts - 1 }) : '')]);
  if (result.usage?.completion_tokens) {
    rows.push([t('ro.token'), t('ro.token_value', { prompt: result.usage.prompt_tokens, completion: result.usage.completion_tokens })]);
  }
  const dl = `<dl class="readout">${rows.map(([k, v]) => `<dt>${k}</dt><dd>${v}</dd>`).join('')}</dl>`;
  const raw = { ...result, generated_images: t('ro.images_n', { n: result.generated_images.length }) };
  return `${dl}<details class="raw"><summary>${t('ro.raw')}</summary><pre>${escapeHtml(JSON.stringify(raw, null, 2))}</pre></details>`;
}

function renderStage(panel, job) {
  const body = $('.stage-body', panel);
  body.dataset.empty = '0';
  if (job.status === 'failed') {
    body.innerHTML = `<div class="failure"><strong>${escapeHtml(t('res.failed', { code: job.error?.status_code }))}</strong><p>${escapeHtml(job.error?.detail)}</p></div>`;
    return;
  }
  body.innerHTML = wall(job) + readout(job.result);
  bindImages(body);
}

function bindImages(container) {
  $$('.monitor img', container).forEach(img => img.addEventListener('click', () => openLightbox(img.src)));
}

// ------------------------------------------------------------ task panels
class TaskPanel {
  constructor(task, panel, { slots = null, extraPayload = null, onResult = null } = {}) {
    this.task = task;
    this.panel = panel;
    this.slots = slots;
    this.extraPayload = extraPayload;
    this.onResult = onResult;
    this.history = [];
    this.current = null;      // history entry shown on the stage, null while a placeholder is shown
    this.activeId = null;     // highlighted filmstrip frame
    this.rewriteJob = null;   // last argument of showRewrite()
    $('.options-slot', panel).replaceWith($('#tpl-options').content.cloneNode(true));
    $('.actions-slot', panel).append($('#tpl-actions').content.cloneNode(true));
    applyI18n(panel);
    this.button = $('[data-action="generate"]', panel);
    this.status = $('.job-status', panel);
    this.filmstrip = $('.filmstrip', panel);
    this.showPlaceholder(EMPTY_TEXT[task]);
    this.setRunning(false);
    this.renderFilmstrip(null);
    this.button.addEventListener('click', () => this.submit().catch(error => {
      toast(error.message);
      this.setRunning(false, 'status.not_submitted', null, true);
    }));
    $('[data-field="instruction"]', panel).addEventListener('keydown', event => {
      if (event.key === 'Enter' && (event.ctrlKey || event.metaKey)) this.button.click();
    });
    this.defaults = {};
    $$('[data-sampling]', panel).forEach(input => {
      input.addEventListener('input', () => this.markSampling());
      input.addEventListener('change', () => this.markSampling());
    });
    $('[data-action="reset-sampling"]', panel).addEventListener('click', () => this.resetSampling());
    this.enhanceButton = $('[data-action="enhance"]', panel);
    this.undoButton = $('[data-action="undo-enhance"]', panel);
    this.enhanceNote = $('.enhance-note', panel);
    this.enhanceButton.addEventListener('click', () => this.enhanceNow().catch(error => {
      this.enhanceNote.textContent = t('enh.failed', { msg: error.message });
    }).finally(() => { this.enhanceButton.disabled = !vlmEnabled(); }));
    this.undoButton.addEventListener('click', () => this.undoEnhance());
    onHealth(() => this.renderEnhanceAvailability());
    onLangChange(() => this.relocalize());
  }

  /* Re-render every JS-written string in the current language; form values and results are kept. */
  relocalize() {
    this.renderStatus();
    this.updateSamplingPlaceholders();
    this.markSampling();
    this.showRewrite(this.rewriteJob);
    this.renderFilmstrip(this.activeId);
    if (this.current) this.renderEntry(this.current);
    else this.showPlaceholder(...this.placeholder);
  }

  // ---------------------------------------------------------- prompt rewriting on its own
  /* Ask the gateway's VLM to rewrite the instruction (POST /api/enhance) without generating. The
   * rewrite replaces the instruction text so it can be edited; automatic rewriting is then switched
   * off so the model receives exactly that text. */
  async enhanceNow() {
    const field = $('[data-field="instruction"]', this.panel);
    const instruction = field.value.trim();
    if (!instruction) throw new Error(t('err.no_text'));
    const body = { task_type: this.task, instruction };
    if (this.slots) {
      const items = this.slots.values();
      if (this.task === 'scene_edit' && !items.length) throw new Error(t('err.no_image'));
      body.images = items.map(item => item.b64);
    }
    this.enhanceButton.disabled = true;
    this.enhanceNote.textContent = t('enh.running');
    const result = await api('/api/enhance', { method: 'POST', body });
    if (!result.enhanced) {
      const why = result.rewrite_problems?.length ? result.rewrite_problems.join(t('sep.clause'))
        : (result.input_was_structured ? t('rw.structured') : t('rw.unavailable'));
      this.enhanceNote.textContent = t('enh.unchanged', { why });
      return;
    }
    this.beforeEnhance = field.value;
    field.value = result.processed_instruction;
    field.dispatchEvent(new Event('input', { bubbles: true }));
    $('[data-field="enhance_prompt"]', this.panel).checked = false;
    this.undoButton.hidden = false;
    const edits = result.edits?.length ? ' ' + t('rw.edits', { n: result.edits.length, types: result.edits.map(e => e.type).join(t('sep.list')) }) : '';
    this.enhanceNote.textContent = t('enh.done', { sec: result.elapsed_sec, model: result.vlm_model || 'VLM' }) + edits;
  }

  undoEnhance() {
    if (this.beforeEnhance === undefined) return;
    const field = $('[data-field="instruction"]', this.panel);
    field.value = this.beforeEnhance;
    field.dispatchEvent(new Event('input', { bubbles: true }));
    $('[data-field="enhance_prompt"]', this.panel).checked = vlmEnabled();
    this.beforeEnhance = undefined;
    this.undoButton.hidden = true;
    this.enhanceNote.textContent = '';
  }

  renderEnhanceAvailability() {
    const on = vlmEnabled();
    this.enhanceButton.disabled = !on;
    this.enhanceButton.title = on ? '' : t('enh.not_configured');
    if (!on && !this.enhanceNote.textContent) this.enhanceNote.textContent = t('enh.not_configured');
    if (on && this.enhanceNote.textContent === t('enh.not_configured')) this.enhanceNote.textContent = '';
  }

  // ---------------------------------------------------------- sampling parameters
  /* Fill the sampling fields with this task's defaults (GET /api/sampling_defaults). */
  setSamplingDefaults(defaults) {
    this.defaults = defaults || {};
    this.resetSampling();
  }

  resetSampling() {
    $$('[data-sampling]', this.panel).forEach(input => {
      const value = this.defaults[input.dataset.sampling];
      input.value = value ?? '';
    });
    this.updateSamplingPlaceholders();
    this.markSampling();
  }

  updateSamplingPlaceholders() {
    $$('input[data-sampling]', this.panel).forEach(input => {
      const value = this.defaults[input.dataset.sampling];
      input.placeholder = value === undefined ? t('opt.sampling_default') : String(value);
    });
  }

  /* Only fields that differ from the task default are sent; an emptied field means "use the default". */
  changedSampling() {
    const changed = {};
    $$('[data-sampling]', this.panel).forEach(input => {
      if (input.value === '') return;
      const key = input.dataset.sampling;
      const value = input.dataset.kind === 'text' ? input.value : Number(input.value);
      if (typeof value === 'number' && !Number.isFinite(value)) return;
      if (value !== this.defaults[key]) changed[key] = value;
    });
    return changed;
  }

  markSampling() {
    const changed = this.changedSampling();
    $$('[data-sampling]', this.panel).forEach(input => input.classList.toggle('changed', input.dataset.sampling in changed));
    const count = Object.keys(changed).length;
    $('.sampling-changed', this.panel).textContent = count ? t('opt.sampling_changed', { n: count }) : '';
  }

  // ---------------------------------------------------------- rewritten instruction
  /* Show the instruction the model actually received, and whether the VLM rewrote it. */
  showRewrite(job) {
    const box = $('.rewrite-text', this.panel);
    const state = $('.rewrite-state', this.panel);
    const note = $('.rewrite-note', this.panel);
    const set = (value, stateName, stateText, noteText = '') => {
      box.value = value;
      state.dataset.state = stateName;
      state.textContent = stateText;
      note.textContent = noteText;
    };
    this.rewriteJob = job;
    if (!job) return set('', 'idle', '');
    if (job.status === 'running' || job.status === 'queued') {
      return set('', 'running', t('rw.waiting'), t('rw.waiting_note'));
    }
    if (job.status === 'failed') return set('', 'failed', t('rw.none'), t('rw.failed_note'));
    const info = job.result?.prompt_info || {};
    const text = info.processed_instruction ?? '';
    if (info.enhanced) {
      const edits = info.edits?.length
        ? t('rw.edits', { n: info.edits.length, types: info.edits.map(e => e.type).join(t('sep.list')) }) : '';
      return set(text, 'rewritten', t('rw.done'), edits);
    }
    if (info.rewrite_problems?.length) {
      return set(text, 'fallback', t('rw.fallback'), t('rw.reason', { reasons: info.rewrite_problems.join(t('sep.clause')) }));
    }
    if (info.input_was_structured) return set(text, 'original', t('rw.structured'));
    return set(text, 'original', t(job.payload?.enhance_prompt === false ? 'rw.off' : 'rw.unavailable'));
  }

  /* Empty / running state: outlines of where the results will appear, labelled by view. */
  showPlaceholder(textKey, running = false) {
    this.current = null;
    this.placeholder = [textKey, running];
    const body = $('.stage-body', this.panel);
    const names = PLACEHOLDERS[this.task];
    body.dataset.empty = '1';
    body.innerHTML = `<div class="placeholder${running ? ' running' : ''}">
      <div class="ghost-wall" style="grid-template-columns: repeat(${names.length}, minmax(0, 1fr))">
        ${names.map(name => `<div class="ghost"><span>${t(name)}</span></div>`).join('')}</div>
      <p>${escapeHtml(t(textKey))}</p></div>`;
  }

  payload() {
    const instruction = $('[data-field="instruction"]', this.panel).value.trim();
    if (!instruction) throw new Error(t('err.no_text'));
    const sampling = this.changedSampling();
    const payload = { task_type: this.task, instruction, enhance_prompt: $('[data-field="enhance_prompt"]', this.panel).checked };
    if (Object.keys(sampling).length) payload.sampling = sampling;
    return payload;
  }

  /* statusKey / vars: i18n key and values of the status line next to the button. */
  setRunning(running, statusKey = '', vars = null, error = false) {
    this.runState = { running, statusKey, vars, error };
    this.renderStatus();
  }

  renderStatus() {
    const { running, statusKey, vars, error } = this.runState;
    this.button.disabled = running;
    this.button.textContent = t(running ? 'action.generating' : 'action.generate');
    const text = statusKey ? t(statusKey, vars) : '';
    this.status.textContent = statusKey === 'status.failed' ? text.slice(0, 80) : text;
    this.status.classList.toggle('error', error);
  }

  async submit() {
    const payload = this.payload();
    let inputs = [];
    if (this.slots) {
      const items = this.slots.values();
      if (!items.length) throw new Error(t('err.no_image'));
      payload.images = items.map(item => item.b64);
      inputs = items.map(item => item.url);
    }
    if (this.extraPayload) Object.assign(payload, this.extraPayload());
    this.setRunning(true, 'status.submitting');
    this.showPlaceholder('ph.running', true);
    const job = await api('/api/jobs', { method: 'POST', body: payload });
    const entry = { id: job.job_id, inputs, created: new Date(), payload, status: 'running' };
    this.history.unshift(entry);
    this.history = this.history.slice(0, 30);
    this.renderFilmstrip(entry.id);
    this.showRewrite({ status: 'running' });
    await this.poll(entry);
  }

  async poll(entry) {
    for (;;) {
      const job = await api(`/api/jobs/${entry.id}`);
      if (job.status === 'done' || job.status === 'failed') {
        entry.status = job.status;
        entry.job = { ...job, inputs: entry.inputs };
        if (job.status === 'done') this.setRunning(false, 'status.done', { sec: job.run_sec });
        else this.setRunning(false, 'status.failed', { detail: job.error?.detail || '' }, true);
        this.renderFilmstrip(entry.id);
        this.show(entry);
        return;
      }
      if (job.status === 'queued') this.setRunning(true, 'status.queued', { sec: job.queue_sec });
      else this.setRunning(true, 'status.running', { sec: job.run_sec });
      await new Promise(resolve => setTimeout(resolve, POLL_MS));
    }
  }

  show(entry) {
    this.renderEntry(entry);
    this.onResult?.(entry);
  }

  renderEntry(entry) {
    this.current = entry;
    renderStage(this.panel, { ...entry.job, inputLabels: this.slots?.labels });
    this.showRewrite({ ...entry.job, payload: entry.payload });
  }

  renderFilmstrip(activeId) {
    this.activeId = activeId;
    this.filmstrip.dataset.emptyText = t('stage.history_empty'); // shown by CSS while empty
    this.filmstrip.innerHTML = '';
    for (const entry of this.history) {
      const frame = document.createElement('button');
      frame.className = `frame ${entry.id === activeId ? 'active' : ''} ${entry.status}`;
      const first = entry.job?.result?.generated_images?.[0];
      if (first) frame.style.backgroundImage = `url(${pngUrl(first)})`;
      else if (entry.status === 'failed') frame.append(t('common.failed'));
      frame.title = entry.payload.instruction;
      frame.disabled = !entry.job;
      const time = document.createElement('time');
      time.textContent = entry.created.toTimeString().slice(0, 5);
      frame.append(time);
      frame.addEventListener('click', () => { this.renderFilmstrip(entry.id); this.show(entry); });
      this.filmstrip.append(frame);
    }
  }
}

// ------------------------------------------------------------ startup
function bindTabs(onShow) {
  $$('.tabs button').forEach(button => button.addEventListener('click', () => {
    $$('.tabs button').forEach(b => b.setAttribute('aria-selected', String(b === button)));
    $$('.workspace').forEach(p => { p.hidden = p.dataset.panel !== button.dataset.tab; });
    onShow(button.dataset.tab);
  }));
}

let lastHealth = null; // null: not checked yet, false: gateway unreachable, else the /health response
const healthListeners = [];
const onHealth = fn => healthListeners.push(fn);
const vlmEnabled = () => Boolean(lastHealth && lastHealth.vlm_enabled);

function renderHealth() {
  const box = $('#health');
  box.title = '';
  if (lastHealth === null) {
    box.dataset.state = 'unknown';
    box.textContent = t('health.connecting');
  } else if (lastHealth === false) {
    box.dataset.state = 'down';
    box.textContent = t('health.down');
  } else {
    box.dataset.state = lastHealth.backend_ready ? 'ok' : 'degraded';
    box.textContent = t(lastHealth.backend_ready ? 'health.ready' : 'health.not_ready');
    box.title = t('health.title', {
      url: lastHealth.backend_url, vlm: lastHealth.vlm_enabled ? lastHealth.vlm_model : t('health.vlm_none'),
    });
  }
}

async function checkHealth() {
  try {
    lastHealth = await api('/health');
  } catch {
    lastHealth = false;
  }
  renderHealth();
  healthListeners.forEach(fn => fn());
}

/* Header button: shows 中文 / EN with the current language highlighted and switches on click. */
function setupLangToggle() {
  const button = $('#lang-toggle');
  const render = () => $$('[data-lang]', button).forEach(span => span.classList.toggle('on', span.dataset.lang === getLang()));
  button.addEventListener('click', () => setLang(getLang() === 'zh' ? 'en' : 'zh'));
  onLangChange(render);
  render();
}

/* English variants of example fields live next to the Chinese ones as `<field>_en`. */
const localized = (example, field) => (getLang() === 'en' && example[`${field}_en`]) || example[field];

/* Example chips at the top of each tab (data/examples.json). `apply[task](example)` fills the
 * task-specific inputs; the instruction text is filled here for every task. Chips are re-rendered
 * on a language switch; text already filled into the form is left alone. */
async function setupExamples(panels, apply) {
  let examples;
  try {
    const response = await fetch('data/examples.json');
    if (!response.ok) throw new Error(`HTTP ${response.status}`);
    examples = await response.json();
  } catch (error) {
    toast(t('ex.load_failed', { msg: error.message }));
    return;
  }
  for (const [task, list] of Object.entries(examples)) {
    const panel = panels[task]?.panel;
    const slot = panel && $('.examples-slot', panel);
    if (!slot || !list.length) continue;
    let activeIndex = null;
    const render = () => {
      slot.innerHTML = `<section class="block examples-block"><div class="block-title">${t('ex.title')}</div>
        <div class="example-chips">${list.map((ex, i) => `<button type="button" class="example-chip${i === activeIndex ? ' active' : ''}" data-index="${i}">${escapeHtml(localized(ex, 'label'))}</button>`).join('')}</div></section>`;
      $$('.example-chip', slot).forEach(chip => chip.addEventListener('click', async () => {
        activeIndex = Number(chip.dataset.index);
        const ex = { ...list[activeIndex], instruction: localized(list[activeIndex], 'instruction') };
        $$('.example-chip', slot).forEach(c => c.classList.toggle('active', c === chip));
        try {
          if (task !== 'scene_gen') $('[data-field="instruction"]', panel).value = ex.instruction;
          await apply[task]?.(ex);
        } catch (error) {
          toast(t('ex.apply_failed', { msg: error.message }));
        }
      }));
    };
    render();
    onLangChange(render);
  }
}

function main() {
  applyI18n(document);
  setupLangToggle();
  renderHealth();
  onLangChange(renderHealth);
  const panel = task => $(`.workspace[data-panel="${task}"]`);
  const t2iSize = new SizeControl({ areaHost: $('#t2i-area'), ratioHost: $('#t2i-ratio'), note: $('#t2i-size-note') });
  const panels = {
    t2i: new TaskPanel('t2i', panel('t2i'), { extraPayload: () => t2iSize.payload() }),
    x2i: new TaskPanel('x2i', panel('x2i'),
      { slots: new ImageSlots($('[data-slots="x2i"]'), SLOT_LABELS.x2i, { progressive: true }) }),
    scene_edit: new TaskPanel('scene_edit', panel('scene_edit'),
      { slots: new ImageSlots($('[data-slots="scene_edit"]'), SLOT_LABELS.scene_edit) }),
  };
  const sceneGen = new SceneGen(panel('scene_gen'), { toast, api });
  panels.scene_gen = new TaskPanel('scene_gen', panel('scene_gen'), {
    extraPayload: () => sceneGen.payload(),
    onResult: entry => sceneGen.onResult(entry),
  });
  setupExamples(panels, {
    t2i: ex => { t2iSize.set(ex.aspect_ratio, ex.image_area); },
    x2i: ex => panels.x2i.slots.setUrls(ex.images),
    scene_edit: ex => panels.scene_edit.slots.setUrls(ex.images),
    scene_gen: ex => sceneGen.applyExample(ex),
  });
  api('/api/sampling_defaults')
    .then(defaults => Object.entries(panels).forEach(([task, p]) => p.setSamplingDefaults(defaults[task])))
    .catch(error => toast(t('err.sampling_defaults', { msg: error.message })));
  const recordsPanel = new RecordsPanel(panel('records'), { api, toast, render: { wall, readout, bindImages } });
  bindTabs(tab => {
    if (tab === 'scene_gen') sceneGen.activate();
    if (tab === 'records') recordsPanel.activate();
  });
  checkHealth();
  setInterval(checkHealth, 30000);
}

main();
