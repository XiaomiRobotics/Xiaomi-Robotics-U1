/* UI language (zh / en): one dictionary, `{name}` interpolation, and a change subscription.
 *
 * Static markup uses data-i18n (textContent), data-i18n-html, data-i18n-placeholder,
 * data-i18n-title and data-i18n-aria-label; applyI18n() fills them. Text that JS writes
 * is produced with t() and re-rendered from onLangChange() callbacks. */

const STORAGE_KEY = 'xr_u1_lang';
const LANGS = ['zh', 'en'];

const DICT = {
  // ---------------------------------------------------------------- header
  'lang.switch': { zh: '切换语言', en: 'Switch language' },
  'nav.aria': { zh: '推理方式', en: 'Task' },
  'tab.t2i': { zh: '文生图', en: 'Text to image' },
  'tab.x2i': { zh: '图文生图', en: 'Image + text to image' },
  'tab.scene_gen': { zh: '场景生成', en: 'Scene generation' },
  'tab.scene_edit': { zh: '场景编辑', en: 'Scene editing' },
  'tab.records': { zh: '记录', en: 'Records' },
  'health.connecting': { zh: '正在连接后端', en: 'Connecting to backend' },
  'health.ready': { zh: '后端就绪', en: 'Backend ready' },
  'health.not_ready': { zh: '后端未就绪', en: 'Backend not ready' },
  'health.title': { zh: '模型后端：{url}\nVLM：{vlm}', en: 'Model backend: {url}\nVLM: {vlm}' },
  'health.vlm_none': { zh: '未配置', en: 'not configured' },
  'health.down': { zh: '连不上网关', en: 'Gateway unreachable' },

  // ---------------------------------------------------------------- t2i
  't2i.title': { zh: '描述想要的画面', en: 'Describe the image' },
  't2i.placeholder': { zh: '一只橘猫趴在窗台上晒太阳', en: 'An orange cat sunbathing on a windowsill' },
  'size.title': { zh: '图像尺寸', en: 'Image size' },
  'size.ratio': { zh: '宽高比', en: 'Aspect ratio' },
  'size.area': { zh: '面积', en: 'Area' },
  'size.auto': { zh: '自动', en: 'Auto' },
  'size.auto_note': {
    zh: '由模型决定宽高比和尺寸（通常在 512×512 左右），面积档位不起作用。',
    en: 'The model picks the aspect ratio and size (usually around 512×512); the area tier has no effect.',
  },
  'size.note': { zh: '输出 {w}×{h}，约 {tokens} 个图像 token', en: 'Output {w}×{h}, about {tokens} image tokens' },
  'size.note_slow': { zh: '，耗时约为 512×512 档的 4 倍。', en: ', about 4× the time of the 512×512 tier.' },
  'size.note_end': { zh: '。', en: '.' },

  // ---------------------------------------------------------------- shared stage
  'stage.history': { zh: '本次会话的历史结果', en: 'Results from this session' },
  'stage.history_empty': { zh: '本次会话生成的结果会排在这里', en: 'Results from this session will line up here' },

  // ---------------------------------------------------------------- x2i
  'x2i.refs': { zh: '参考图', en: 'Reference images' },
  'x2i.refs_hint': {
    zh: '按顺序放入 1~4 张。输出尺寸和第一张一致。',
    en: 'Add 1 to 4 images in order. The output matches the size of the first one.',
  },
  'x2i.title': { zh: '要怎么改', en: 'What to change' },
  'x2i.placeholder': { zh: '把桌面换成白色大理石', en: 'Make the tabletop white marble' },

  // ---------------------------------------------------------------- scene_gen
  'sg.arm': { zh: '机械臂', en: 'Robot arm' },
  'sg.preset': { zh: '初始姿态', en: 'Initial pose' },
  'sg.ee_pose': { zh: '末端位姿', en: 'End-effector pose' },
  'sg.side_aria': { zh: '编辑哪只手', en: 'Arm to edit' },
  'side.left': { zh: '左臂', en: 'Left arm' },
  'side.right': { zh: '右臂', en: 'Right arm' },
  'sg.position': { zh: '位置（米）', en: 'Position (m)' },
  'sg.orientation': { zh: '朝向（四元数）', en: 'Orientation (quaternion)' },
  'sg.gripper': { zh: '夹爪', en: 'Gripper' },
  'sg.grip_left': { zh: '左夹爪', en: 'Left gripper' },
  'sg.grip_left_num': { zh: '左夹爪数值', en: 'Left gripper value' },
  'sg.grip_right': { zh: '右夹爪', en: 'Right gripper' },
  'sg.grip_right_num': { zh: '右夹爪数值', en: 'Right gripper value' },
  'sg.text_title': { zh: '场景描述', en: 'Scene description' },
  'sg.random': { zh: '换一条示例', en: 'Another example' },
  'sg.placeholder': {
    zh: '一句话就行，中文也可以。开启改写时会扩写成 Workspace / Objects / Lighting / Background 四段。',
    en: 'One sentence is enough, in any language. With rewrite on, it is expanded into four sections: Workspace / Objects / Lighting / Background.',
  },
  'sg.proprio_summary': { zh: '写进 prompt 的 proprio', en: 'Proprio written into the prompt' },
  'sg.mode_aria': { zh: '拖动方式', en: 'Drag mode' },
  'sg.translate': { zh: '移动', en: 'Move' },
  'sg.rotate': { zh: '旋转', en: 'Rotate' },
  'sg.key_w': { zh: '快捷键 W', en: 'Shortcut: W' },
  'sg.key_e': { zh: '快捷键 E', en: 'Shortcut: E' },
  'sg.key_q': { zh: '快捷键 Q', en: 'Shortcut: Q' },
  'sg.space_world': { zh: '世界坐标', en: 'World frame' },
  'sg.space_local': { zh: '局部坐标', en: 'Local frame' },
  'sg.frame': { zh: '重置视角', en: 'Reset view' },
  'sg.color': { zh: '左右着色', en: 'Color by side' },
  'sg.view3d': { zh: '3D 视图', en: '3D view' },
  'sg.view3d_hint': {
    zh: '拖动坐标轴移动末端，Tab 切换左右手',
    en: 'Drag the gizmo to move the end effector; Tab switches arms',
  },
  'sg.overlay': { zh: '叠在生成的头部图上', en: 'Overlay on the generated head image' },
  'sg.head_cam': { zh: '头部相机', en: 'Head camera' },
  'sg.loading_arm': { zh: '正在加载机械臂', en: 'Loading robot arm' },
  'sg.load_failed': { zh: '加载失败：{msg}', en: 'Failed to load: {msg}' },
  'sg.loading': { zh: '正在加载 {arm}', en: 'Loading {arm}' },
  'sg.calibrated': { zh: '{arm}，标定相机视角', en: '{arm}, calibrated camera view' },
  'sg.grip_max_open': { zh: '{min} 闭合，{max} 张开', en: '{min} closed, {max} open' },
  'sg.grip_min_open': { zh: '{min} 张开，{max} 闭合', en: '{min} open, {max} closed' },
  'sg.invalid_pose': {
    zh: '位置和四元数必须是有效数字，四元数不能为零',
    en: 'Position and quaternion must be valid numbers, and the quaternion cannot be zero',
  },
  'sg.unreachable': {
    zh: '{side}够不到这个目标，停在了最近的可达位置（差 {mm} mm、{deg}°）',
    en: '{side} cannot reach this target and stopped at the closest reachable pose ({mm} mm, {deg}° off)',
  },
  'sg.reached': { zh: '{side}已到达，误差 {mm} mm、{deg}°', en: '{side} reached the target, error {mm} mm, {deg}°' },
  'sg.range_warn': {
    zh: '超出训练数据的范围，生成效果可能变差：{list}',
    en: 'Outside the training data range, results may degrade: {list}',
  },
  'sg.not_ready': { zh: '机械臂模型还在加载，稍等再生成', en: 'The robot model is still loading; try again in a moment' },
  'pm.axis_range': { zh: '{axis} = {value}（数据范围 {min} ~ {max}）', en: '{axis} = {value} (data range {min} to {max})' },
  'pm.gripper_range': { zh: '夹爪 = {value}（数据范围 {min} ~ {max}）', en: 'gripper = {value} (data range {min} to {max})' },
  'err.mesh_format': { zh: '网格数据格式不正确', en: 'Invalid mesh data format' },

  // ---------------------------------------------------------------- scene_edit
  'se.views': { zh: '同一场景的多个视角', en: 'Multiple views of the same scene' },
  'se.views_hint': {
    zh: '按头部、左腕、右腕的顺序放入，也可以只放一张。',
    en: 'Add them in order: head, left wrist, right wrist. A single image also works.',
  },
  'se.title': { zh: '编辑指令', en: 'Edit instruction' },
  'se.placeholder': {
    zh: '把灯光改成冷蓝色的月光，再在桌上加一个黄色的橡皮鸭',
    en: 'Change the lighting to cold blue moonlight, and add a yellow rubber duck on the table',
  },
  'se.hint': {
    zh: '可以一次写多条，改写时会拆成训练数据的固定句式，最多 4 条。',
    en: 'You can write several edits at once. The rewrite splits them into the fixed sentence forms of the training data, up to 4.',
  },

  // ---------------------------------------------------------------- options / actions template
  'opt.sent': { zh: '实际送入模型的指令', en: 'Instruction sent to the model' },
  'opt.rewrite_placeholder': {
    zh: '生成后在这里显示 VLM 改写后的指令，用来检查改写是否合理。',
    en: 'After generation, the VLM-rewritten instruction appears here so you can check it.',
  },
  'opt.enhance': { zh: '生成时自动用 VLM 改写和扩写', en: 'Rewrite and expand with the VLM when generating' },
  'opt.enhance_now': { zh: '只润色，不生成', en: 'Rewrite only' },
  'opt.enhance_undo': { zh: '恢复原文', en: 'Restore original' },
  'enh.running': { zh: 'VLM 改写中…', en: 'Rewriting with the VLM…' },
  'enh.done': {
    zh: '已用 {model} 改写（{sec} 秒）并填入上方指令，可以直接修改；自动改写已关闭，生成时按原样发送。',
    en: 'Rewritten by {model} in {sec} s and put into the instruction above, where you can edit it. Automatic rewriting is now off, so it is sent as is.',
  },
  'enh.unchanged': { zh: '没有改写：{why}', en: 'Not rewritten: {why}' },
  'enh.failed': { zh: '改写失败：{msg}', en: 'Rewrite failed: {msg}' },
  'enh.not_configured': {
    zh: '网关没有配置 VLM（VLM_URL），指令将原样使用。',
    en: 'No VLM is configured on the gateway (VLM_URL); instructions are used as given.',
  },
  'opt.sampling': { zh: '采样参数', en: 'Sampling parameters' },
  'opt.sampling_hint': {
    zh: '已填入这个任务的默认值，改动的项会高亮，只有改动的项随请求提交。',
    en: "Prefilled with this task's defaults. Changed fields are highlighted, and only those are sent with the request.",
  },
  'opt.reset': { zh: '恢复默认', en: 'Reset to defaults' },
  'opt.sampling_default': { zh: '默认', en: 'default' },
  'opt.sampling_changed': { zh: '（已改 {n} 项）', en: '({n} changed)' },
  'action.generate': { zh: '生成', en: 'Generate' },
  'action.generating': { zh: '生成中', en: 'Generating' },

  // ---------------------------------------------------------------- image slots
  'view.head': { zh: '头部', en: 'Head' },
  'view.left_wrist': { zh: '左腕', en: 'Left wrist' },
  'view.right_wrist': { zh: '右腕', en: 'Right wrist' },
  'slot.ref_n': { zh: '参考图 {n}', en: 'Reference {n}' },
  'slot.replace': { zh: '{label}，点击替换', en: '{label}, click to replace' },
  'slot.add': { zh: '添加{label}', en: 'Add {label}' },
  'slot.remove': { zh: '移除', en: 'Remove' },
  'slot.remove_label': { zh: '移除{label}', en: 'Remove {label}' },
  'slot.drop': { zh: '点击或拖入', en: 'Click or drop here' },
  'err.slot_gap': { zh: '图片需要按顺序放，中间不能空着', en: 'Add images in order without gaps' },

  // ---------------------------------------------------------------- result stage
  'ph.result': { zh: '结果', en: 'Result' },
  'ph.reference': { zh: '参考图', en: 'Reference' },
  'ph.running': { zh: '正在生成，结果出来后显示在这里。', en: 'Generating. Results will appear here.' },
  'empty.t2i': { zh: '在左边写下想要的画面，点“生成”。', en: 'Describe the image on the left and click "Generate".' },
  'empty.x2i': { zh: '放入参考图并写下要怎么改，点“生成”。', en: 'Add reference images, describe the change and click "Generate".' },
  'empty.scene_gen': {
    zh: '摆好机械臂、写好场景描述后点“生成”，三个视角的结果会显示在这里。',
    en: 'Pose the robot arm, describe the scene and click "Generate". Results for all three views will appear here.',
  },
  'empty.scene_edit': {
    zh: '放入同一场景的多个视角并写下编辑指令，点“生成”。',
    en: 'Add several views of the same scene, write an edit instruction and click "Generate".',
  },
  'res.download': { zh: '下载', en: 'Download' },
  'res.result_n': { zh: '结果 {n}', en: 'Result {n}' },
  'res.input_n': { zh: '输入 {n}', en: 'Input {n}' },
  'res.original': { zh: '原图', en: 'Original' },
  'res.generated': { zh: '生成', en: 'Generated' },
  'res.reference': { zh: '参考', en: 'reference' },
  'res.failed': { zh: '生成失败（HTTP {code}）', en: 'Generation failed (HTTP {code})' },
  'ro.input': { zh: '你的输入', en: 'Your input' },
  'ro.rewritten': { zh: 'VLM 改写后', en: 'After VLM rewrite' },
  'ro.used': { zh: '实际使用', en: 'Used' },
  'ro.rewrite': { zh: '改写', en: 'Rewrite' },
  'ro.no_vlm': { zh: '未经过 VLM，原样使用', en: 'Not rewritten by the VLM, used as is' },
  'ro.edits': { zh: '拆分的编辑', en: 'Split edits' },
  'ro.rewrite_failed': { zh: '改写没有通过', en: 'Rewrite rejected' },
  'ro.multiview': { zh: '多视角一致性', en: 'Multi-view consistency' },
  'ro.size': { zh: '尺寸', en: 'Size' },
  'ro.size_mismatch': {
    zh: '{ratio} 应输出 {w}×{h}，但后端返回了 {got}：后端没有按指定尺寸生成，需要检查模型服务的 vLLM 补丁',
    en: '{ratio} should output {w}×{h}, but the backend returned {got}: the backend ignored the requested size; check the vLLM patch of the model service',
  },
  'ro.size_ok': { zh: '{ratio}，{tier} 档，输出 {w}×{h}', en: '{ratio}, {tier} tier, output {w}×{h}' },
  'ro.default_pose': { zh: '，使用默认姿态 {id}', en: ', default pose {id}' },
  'ro.time': { zh: '耗时', en: 'Time' },
  'ro.time_value': {
    zh: '共 {total} 秒：改写 {prompt} 秒，生成 {gen} 秒',
    en: '{total} s total: rewrite {prompt} s, generation {gen} s',
  },
  'ro.retries': { zh: '，重试 {n} 次', en: ', {n} retries' },
  'ro.token': { zh: 'token', en: 'Tokens' },
  'ro.token_value': { zh: '输入 {prompt}，生成 {completion}', en: 'prompt {prompt}, completion {completion}' },
  'ro.images_n': { zh: '[{n} 张图]', en: '[{n} images]' },
  'ro.raw': { zh: '完整 prompt 和响应', en: 'Full prompt and response' },
  'sep.list': { zh: '、', en: ', ' },
  'sep.clause': { zh: '；', en: '; ' },

  // ---------------------------------------------------------------- rewrite box
  'rw.waiting': { zh: '等待结果', en: 'Waiting' },
  'rw.waiting_note': {
    zh: '改写结果和图片一起返回，生成完成后显示在这里。',
    en: 'The rewrite comes back with the images and appears here when generation finishes.',
  },
  'rw.none': { zh: '没有结果', en: 'No result' },
  'rw.failed_note': { zh: '这次生成失败，没有改写结果。', en: 'This generation failed, so there is no rewrite.' },
  'rw.edits': { zh: '拆成了 {n} 条编辑：{types}。', en: 'Split into {n} edits: {types}.' },
  'rw.done': { zh: 'VLM 已改写', en: 'Rewritten by VLM' },
  'rw.fallback': { zh: '改写没通过，用了原文', en: 'Rewrite rejected, original used' },
  'rw.reason': { zh: '原因：{reasons}', en: 'Reason: {reasons}' },
  'rw.structured': { zh: '原文已是训练格式，未改写', en: 'Already in training format, not rewritten' },
  'rw.off': { zh: '未开启改写，用了原文', en: 'Rewrite off, original used' },
  'rw.unavailable': { zh: 'VLM 不可用，用了原文', en: 'VLM unavailable, original used' },

  // ---------------------------------------------------------------- job status
  'err.no_text': { zh: '先写好文字描述再生成', en: 'Write a description before generating' },
  'err.no_image': { zh: '至少放入一张图片', en: 'Add at least one image' },
  'status.not_submitted': { zh: '没有提交', en: 'Not submitted' },
  'status.submitting': { zh: '正在提交', en: 'Submitting' },
  'status.done': { zh: '完成，用时 {sec} 秒', en: 'Done in {sec} s' },
  'status.failed': { zh: '失败：{detail}', en: 'Failed: {detail}' },
  'status.queued': { zh: '排队中，已等 {sec} 秒', en: 'Queued for {sec} s' },
  'status.running': { zh: '已生成 {sec} 秒，通常需要 20~70 秒', en: 'Running for {sec} s, usually takes 20–70 s' },
  'common.failed': { zh: '失败', en: 'Failed' },

  // ---------------------------------------------------------------- examples / startup
  'ex.title': { zh: '示例', en: 'Examples' },
  'ex.load_failed': { zh: '示例加载失败：{msg}', en: 'Failed to load examples: {msg}' },
  'ex.apply_failed': { zh: '示例填入失败：{msg}', en: 'Failed to apply example: {msg}' },
  'err.sampling_defaults': {
    zh: '没取到默认采样参数，留空的项会用默认值：{msg}',
    en: 'Could not fetch default sampling parameters; empty fields will use the defaults: {msg}',
  },

  // ---------------------------------------------------------------- records
  'rec.task_aria': { zh: '任务类型', en: 'Task type' },
  'rec.status_aria': { zh: '状态', en: 'Status' },
  'rec.all': { zh: '全部', en: 'All' },
  'rec.done': { zh: '成功', en: 'Succeeded' },
  'rec.search': { zh: '搜索指令或 ID', en: 'Search instruction or ID' },
  'rec.refresh': { zh: '刷新', en: 'Refresh' },
  'rec.view_n': { zh: '视角 {n}', en: 'View {n}' },
  'rec.disabled': { zh: '网关没有开启记录（RECORDS_DIR=off）。', en: 'Recording is disabled on the gateway (RECORDS_DIR=off).' },
  'rec.load_failed': { zh: '读取记录失败：{msg}', en: 'Failed to load records: {msg}' },
  'rec.count_filtered': { zh: '符合条件的 {n} 条记录，新的在前', en: '{n} matching records, newest first' },
  'rec.count_all': { zh: '共 {n} 条记录，新的在前', en: '{n} records, newest first' },
  'rec.none_filtered': { zh: '没有符合条件的记录', en: 'No matching records' },
  'rec.none': {
    zh: '还没有记录。在其他页面生成一次，这里就会出现。',
    en: 'No records yet. Generate something in another tab and it will show up here.',
  },
  'rec.sec': { zh: '{sec} 秒', en: '{sec} s' },
  'rec.more': { zh: '加载更多', en: 'Load more' },
  'rec.empty': {
    zh: '在左边选一条记录查看它的输入、输出和完整参数。',
    en: 'Select a record on the left to see its inputs, outputs and full parameters.',
  },
  'rec.failed_http': { zh: '失败（HTTP {code}）', en: 'Failed (HTTP {code})' },
  'rec.total': { zh: '总耗时 {sec} 秒', en: 'Total {sec} s' },
  'rec.request': { zh: '请求参数', en: 'Request parameters' },
};

const listeners = new Set();

function detectLang() {
  try {
    const saved = localStorage.getItem(STORAGE_KEY);
    if (LANGS.includes(saved)) return saved;
  } catch { /* storage disabled */ }
  return /^zh/i.test(navigator.language || '') ? 'zh' : 'en';
}

let lang = detectLang();

export function getLang() {
  return lang;
}

/* Translate `key`, replacing {name} with vars.name. Unknown keys return the key itself. */
export function t(key, vars) {
  const entry = DICT[key];
  if (!entry) {
    console.warn(`i18n: missing key ${key}`);
    return key;
  }
  const text = entry[lang] ?? entry.zh;
  return vars ? text.replace(/\{(\w+)\}/g, (match, name) => (name in vars ? String(vars[name]) : match)) : text;
}

const ATTRS = [['i18nPlaceholder', 'placeholder'], ['i18nTitle', 'title'], ['i18nAriaLabel', 'aria-label']];

/* Fill every data-i18n* element under root (a document, element or DocumentFragment). */
export function applyI18n(root = document) {
  if (root === document) document.documentElement.lang = lang === 'zh' ? 'zh-CN' : 'en';
  const nodes = root.querySelectorAll('[data-i18n], [data-i18n-html], [data-i18n-placeholder], [data-i18n-title], [data-i18n-aria-label]');
  for (const el of nodes) {
    if (el.dataset.i18n) el.textContent = t(el.dataset.i18n);
    if (el.dataset.i18nHtml) el.innerHTML = t(el.dataset.i18nHtml);
    for (const [prop, attr] of ATTRS) if (el.dataset[prop]) el.setAttribute(attr, t(el.dataset[prop]));
  }
}

export function setLang(next) {
  if (!LANGS.includes(next) || next === lang) return;
  lang = next;
  try { localStorage.setItem(STORAGE_KEY, next); } catch { /* storage disabled */ }
  applyI18n(document);
  for (const cb of listeners) {
    try { cb(lang); } catch (error) { console.error(error); }
  }
}

/* Call cb(lang) after every language switch. Returns an unsubscribe function. */
export function onLangChange(cb) {
  listeners.add(cb);
  return () => listeners.delete(cb);
}

/* pose_math.js is a classic script shared with Node tests; it reads t() from here when present. */
globalThis.XrI18n = { t, getLang };
