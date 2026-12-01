/* Records tab: browse every recorded request (GET /api/records) and inspect its inputs and outputs. */
import { t, onLangChange } from './i18n.js';

const PAGE = 40;
const TASKS = ['t2i', 'x2i', 'scene_gen', 'scene_edit'];
const taskLabel = type => (TASKS.includes(type) ? t(`tab.${type}`) : type);
const numbered = (key, n) => Array.from({ length: n }, (_, i) => t(key, { n: i + 1 }));
const INPUT_LABELS = {
  scene_edit: n => (n === 3 ? [t('view.head'), t('view.left_wrist'), t('view.right_wrist')] : numbered('rec.view_n', n)),
  x2i: n => numbered('slot.ref_n', n),
};

const escapeHtml = text => String(text ?? '').replace(/[&<>"']/g,
  c => ({ '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;', "'": '&#39;' }[c]));

function formatTime(seconds) {
  const d = new Date(seconds * 1000);
  const pad = n => String(n).padStart(2, '0');
  return `${d.getMonth() + 1}-${pad(d.getDate())} ${pad(d.getHours())}:${pad(d.getMinutes())}:${pad(d.getSeconds())}`;
}

export class RecordsPanel {
  /* render: { wall(job), readout(result), bindImages(container) } from app.js */
  constructor(panel, { api, toast, render }) {
    Object.assign(this, { panel, api, toast, render });
    this.$ = selector => panel.querySelector(selector);
    this.filters = { task_type: '', status: '', q: '' };
    this.items = [];
    this.total = 0;
    this.activeId = null;
    this.loaded = false;    // a list response has arrived
    this.disabled = false;  // the gateway has recording turned off
    this.record = null;     // record shown in the detail pane
    for (const [id, key] of [['#rec-task', 'task_type'], ['#rec-status', 'status']]) {
      this.$(id).querySelectorAll('button').forEach(button => button.addEventListener('click', () => {
        this.$(id).querySelectorAll('button').forEach(b => b.classList.toggle('active', b === button));
        this.filters[key] = button.dataset.value;
        this.reload();
      }));
    }
    let timer;
    this.$('#rec-query').addEventListener('input', event => {
      clearTimeout(timer);
      timer = setTimeout(() => { this.filters.q = event.target.value.trim(); this.reload(); }, 300);
    });
    this.$('#rec-refresh').addEventListener('click', () => this.reload());
    this.showEmpty('rec.empty');
    onLangChange(() => {
      if (this.loaded) this.renderList();
      if (this.record) this.renderDetail();
      else this.showEmpty(this.emptyKey);
    });
  }

  activate() {
    this.reload();
  }

  query(offset) {
    const params = new URLSearchParams({ limit: PAGE, offset });
    for (const [key, value] of Object.entries(this.filters)) if (value) params.set(key, value);
    return this.api(`/api/records?${params}`);
  }

  async reload() {
    try {
      const data = await this.query(0);
      this.loaded = true;
      this.disabled = !data.enabled;
      this.items = this.disabled ? [] : data.items;
      this.total = this.disabled ? 0 : data.total;
      this.renderList();
    } catch (error) {
      this.toast(t('rec.load_failed', { msg: error.message }));
    }
  }

  async loadMore() {
    const data = await this.query(this.items.length);
    this.items.push(...data.items);
    this.total = data.total;
    this.renderList();
  }

  renderList() {
    const list = this.$('#rec-list');
    const filtered = this.filters.task_type || this.filters.status || this.filters.q;
    let count;
    if (this.disabled) count = t('rec.disabled');
    else if (this.total) count = t(filtered ? 'rec.count_filtered' : 'rec.count_all', { n: this.total });
    else count = t(filtered ? 'rec.none_filtered' : 'rec.none');
    this.$('#rec-count').textContent = count;
    list.innerHTML = this.items.map(item => `
      <button class="record-item ${item.id === this.activeId ? 'active' : ''}" role="listitem" data-id="${item.id}">
        <span class="rec-thumb">${item.has_thumb ? `<img loading="lazy" src="/api/records/${item.id}/files/thumb.jpg" alt="">` : ''}</span>
        <span class="rec-meta">
          <span class="rec-line"><span class="rec-task">${escapeHtml(taskLabel(item.task_type))}</span>
            <span class="rec-status ${item.status}">${item.status === 'done' ? t('rec.sec', { sec: item.elapsed_sec }) : t('common.failed')}</span>
            <time>${formatTime(item.created_at)}</time></span>
          <span class="rec-text">${escapeHtml(item.instruction)}</span>
          ${item.error ? `<span class="rec-error">${escapeHtml(item.error)}</span>` : ''}
        </span>
      </button>`).join('')
      + (this.items.length < this.total ? `<button class="ghost-btn rec-more" type="button">${t('rec.more')}</button>` : '');
    list.querySelectorAll('.record-item').forEach(el => el.addEventListener('click', () => this.open(el.dataset.id)));
    list.querySelector('.rec-more')?.addEventListener('click', () => this.loadMore().catch(e => this.toast(e.message)));
  }

  showEmpty(key) {
    this.emptyKey = key;
    const body = this.$('#rec-detail');
    body.dataset.empty = '1';
    body.innerHTML = `<p>${escapeHtml(t(key))}</p>`;
  }

  async open(id) {
    this.activeId = id;
    this.panel.querySelectorAll('.record-item').forEach(el => el.classList.toggle('active', el.dataset.id === id));
    try {
      this.record = await this.api(`/api/records/${id}`);
    } catch (error) {
      this.toast(t('rec.load_failed', { msg: error.message }));
      return;
    }
    this.renderDetail();
  }

  renderDetail() {
    const record = this.record;
    const id = record.id;
    const file = name => `/api/records/${id}/files/${name}`;
    const inputs = record.files.inputs.map(file);
    const labels = (INPUT_LABELS[record.task_type] || (n => numbered('res.input_n', n)))(inputs.length);
    const head = `<div class="rec-head">
        <strong>${escapeHtml(taskLabel(record.task_type))}</strong>
        <span>${formatTime(record.created_at)}</span>
        <span class="rec-status ${record.status}">${record.status === 'done' ? t('rec.done') : t('rec.failed_http', { code: record.error?.status_code })}</span>
        <span>${t('rec.total', { sec: record.elapsed_sec })}</span>
        <code>${record.id}</code>
        <a href="/api/records/${id}" target="_blank" rel="noopener">record.json</a>
      </div>`;
    let body = head;
    if (record.status === 'failed') {
      body += `<div class="failure"><strong>${escapeHtml(record.error?.detail)}</strong></div>`;
      if (inputs.length) {
        body += `<div class="wall" style="grid-template-columns: repeat(${Math.min(inputs.length, 4)}, minmax(0, 1fr)); margin-top: 18px">
          ${inputs.map((src, i) => `<figure class="monitor input"><img src="${src}" alt=""><figcaption><span><strong>${labels[i]}</strong></span></figcaption></figure>`).join('')}</div>`;
      }
    } else {
      const result = { ...record.result, generated_images: record.files.outputs.map(file) };
      const job = { task_type: record.task_type, result, inputs, inputLabels: labels, outputSrcs: result.generated_images };
      body += this.render.wall(job) + this.render.readout(result);
    }
    body += `<details class="raw"><summary>${t('rec.request')}</summary><pre>${escapeHtml(JSON.stringify(record.request, null, 2))}</pre></details>`;
    const detail = this.$('#rec-detail');
    detail.dataset.empty = '0';
    detail.innerHTML = body;
    this.render.bindImages(detail);
  }
}
