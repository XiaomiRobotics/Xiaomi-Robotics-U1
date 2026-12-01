/* scene_gen tab: robot pose editing with browser kinematics, proprio for the request. */
import { RobotViewer } from './viewer.js';
import { t, onLangChange } from './i18n.js';

const PoseMath = globalThis.PoseMath;
const { RobotModel } = globalThis.Kinematics;
const SIDES = ['left', 'right'];
const sideName = side => t(`side.${side}`);
const round3 = value => {
  const rounded = Math.round(Number(value) * 1000) / 1000;
  return rounded === 0 ? 0 : rounded; // the training data never writes -0.0
};
const fmt = value => Number(value).toFixed(3);

export class SceneGen {
  constructor(panel, { toast, api }) {
    this.panel = panel;
    this.toast = toast;
    this.api = api;
    this.$ = selector => panel.querySelector(selector);
    this.viewer = null;
    this.robots = [];
    this.model = null;
    this.robot = null;
    this.state = null;   // {qpos, grippers}
    this.lastQuat = { left: null, right: null };
    this.activeSide = 'left';
    this.space = 'world';
    this.scenes = null;
    this.headImage = null;
    this.setStatus('sg.loading_arm');
    this.ready = this.init().catch(error => {
      this.setStatus('sg.load_failed', { msg: error.message });
      this.toast(error.message);
    });
    onLangChange(() => this.relocalize());
  }

  /* Status line under the head camera view, kept as key + vars so it can be re-translated. */
  setStatus(key, vars = null) {
    this.status = [key, vars];
    this.$('#sg-status').textContent = t(key, vars);
  }

  relocalize() {
    this.setStatus(...this.status);
    this.renderSpace();
    if (this.robot) this.renderGripperHints();
    this.updateFields();
  }

  async init() {
    const data = await this.api('/api/scene_gen/robots');
    this.robots = data.robots;
    const select = this.$('#sg-arm');
    select.innerHTML = this.robots.map(r => `<option value="${r.arm_type}">${r.arm_type}</option>`).join('');
    this.bind();
  }

  /* Create the WebGL views only when the tab is visible (hidden canvases have no size). */
  async activate() {
    await this.ready;
    if (this.viewer) return;
    this.viewer = new RobotViewer({
      orbitHost: this.$('#sg-orbit'),
      headHost: this.$('#sg-head'),
      onDrag: (side, pose) => this.onDrag(side, pose),
      onDragEnd: side => this.settle(side),
      onSideSelect: side => this.setActiveSide(side, { fromViewer: true }),
    });
    await this.switchArm(this.$('#sg-arm').value);
  }

  bind() {
    this.$('#sg-arm').addEventListener('change', event => this.switchArm(event.target.value).catch(e => this.toast(e.message)));
    this.$('#sg-preset').addEventListener('change', event => this.applyPreset(event.target.value));
    this.panel.querySelectorAll('#sg-side button').forEach(b => b.addEventListener('click', () => this.setActiveSide(b.dataset.side)));
    this.panel.querySelectorAll('#sg-mode button').forEach(b => b.addEventListener('click', () => this.setMode(b.dataset.mode)));
    this.$('#sg-space').addEventListener('click', () => this.toggleSpace());
    this.$('#sg-frame').addEventListener('click', () => this.viewer?.frameRobot());
    this.$('#sg-color').addEventListener('change', event => this.viewer?.setColorBySide(event.target.checked));
    this.$('#sg-overlay').addEventListener('change', () => this.applyOverlay());
    this.$('#sg-random').addEventListener('click', () => this.randomScene().catch(e => this.toast(e.message)));
    this.panel.querySelectorAll('[data-pose]').forEach(input => input.addEventListener('change', () => this.fromFields()));
    for (const side of SIDES) {
      const slider = this.$(`#sg-grip-${side}`);
      const number = this.$(`#sg-grip-${side}-num`);
      slider.addEventListener('input', () => { number.value = slider.value; this.setGripper(side, Number(slider.value)); });
      number.addEventListener('change', () => { slider.value = number.value; this.setGripper(side, Number(number.value)); });
    }
    document.addEventListener('keydown', event => {
      if (this.panel.hidden || !this.viewer) return;
      if (['INPUT', 'TEXTAREA', 'SELECT'].includes(document.activeElement?.tagName)) return;
      const key = event.key.toLowerCase();
      if (key === 'w') this.setMode('translate');
      else if (key === 'e') this.setMode('rotate');
      else if (key === 'q') this.toggleSpace();
      else if (event.key === 'Tab') { event.preventDefault(); this.setActiveSide(this.activeSide === 'left' ? 'right' : 'left'); }
    });
  }

  // ------------------------------------------------------------ robot loading
  async switchArm(armType) {
    const entry = this.robots.find(r => r.arm_type === armType);
    this.setStatus('sg.loading', { arm: armType });
    const [robot, buffer] = await Promise.all([
      fetch(`robots/${entry.slug}/robot.json`).then(r => { if (!r.ok) throw new Error(`robot.json: HTTP ${r.status}`); return r.json(); }),
      fetch(`robots/${entry.slug}/meshes.bin`).then(r => { if (!r.ok) throw new Error(`meshes.bin: HTTP ${r.status}`); return r.arrayBuffer(); }),
    ]);
    this.robot = robot;
    this.model = new RobotModel(robot);
    this.viewer.setRobot(buffer, robot);
    this.state = { qpos: this.model.initialQpos(), grippers: {} };
    for (const side of SIDES) {
      const g = robot.grippers[side];
      const slider = this.$(`#sg-grip-${side}`);
      const number = this.$(`#sg-grip-${side}-num`);
      Object.assign(slider, { min: g.min, max: g.max, step: g.step });
      Object.assign(number, { min: g.min, max: g.max, step: g.step });
    }
    this.renderGripperHints();
    this.$('#sg-preset').innerHTML = entry.default_poses.map(p => `<option value="${p.id}">${p.id}</option>`).join('');
    this.clearOverlay();
    this.applyPreset(entry.default_poses[0]?.id, { reframe: true });
    this.setStatus('sg.calibrated', { arm: armType });
  }

  renderGripperHints() {
    for (const side of SIDES) {
      const g = this.robot.grippers[side];
      const vars = { min: fmt(g.min), max: fmt(g.max) };
      this.$(`#sg-grip-${side}-hint`).textContent = t(g.open_end === 'max' ? 'sg.grip_max_open' : 'sg.grip_min_open', vars);
    }
  }

  /* Example from data/examples.json: {robot_arm_type, pose_id, instruction}. */
  async applyExample(example) {
    await this.activate();
    if (this.robot?.arm_type !== example.robot_arm_type) {
      this.$('#sg-arm').value = example.robot_arm_type;
      await this.switchArm(example.robot_arm_type);
    }
    if (example.pose_id) {
      this.$('#sg-preset').value = example.pose_id;
      this.applyPreset(example.pose_id, { reframe: true });
    }
    this.$('[data-field="instruction"]').value = example.instruction;
  }

  applyPreset(id, { reframe = false } = {}) {
    const entry = this.robots.find(r => r.arm_type === this.robot.arm_type);
    const pose = entry.default_poses.find(p => p.id === id);
    if (!pose) return;
    const p = pose.proprio;
    for (const side of SIDES) this.state.grippers[side] = p[`${side}_gripper_pos`][0];
    this.state.qpos = this.model.initialQpos();
    for (const side of SIDES) {
      this.solveTo(side, p[`${side}_ee_pos`], p[`${side}_ee_quat_xyzw`]);
      this.lastQuat[side] = null;
    }
    this.refresh();
    if (reframe) this.viewer.frameRobot();
  }

  // ------------------------------------------------------------ kinematics
  solveTo(side, position, quaternion) {
    const result = this.model.settleArm(side, position, quaternion, this.state.qpos, this.state.grippers);
    this.state.qpos = result.qpos;
    this.residual = { side, ...result.residual };
    return result;
  }

  currentState() {
    return this.model.forward(this.model.fullQpos(this.state.qpos, this.state.grippers));
  }

  achieved(state = this.currentState()) {
    const out = {};
    for (const side of SIDES) {
      const pose = this.model.publishedPose(side, state);
      pose.quaternion_xyzw = PoseMath.alignQuat(pose.quaternion_xyzw, this.lastQuat[side]);
      out[side] = pose;
    }
    return out;
  }

  /* Draw the robot, place both handles at the achieved poses, update the form. */
  refresh({ moveHandles = true } = {}) {
    const state = this.currentState();
    this.viewer.updateGeoms(this.model.geomPoses(state));
    const achieved = this.achieved(state);
    for (const side of SIDES) {
      this.lastQuat[side] = achieved[side].quaternion_xyzw;
      if (moveHandles) {
        const world = PoseMath.proprioToWorld(this.robot.frames[side], achieved[side].position, achieved[side].quaternion_xyzw);
        this.viewer.setHandle(side, world.position, world.rotation);
        this.viewer.setGhost(side, null);
      }
    }
    this.achievedPoses = achieved;
    this.updateFields();
  }

  onDrag(side, pose) {
    const target = PoseMath.worldToProprio(this.robot.frames[side], pose.position, pose.quaternion);
    const result = this.model.solveArm(side, target.position, target.quaternion_xyzw, this.state.qpos, this.state.grippers);
    this.state.qpos = result.qpos;
    this.residual = { side, ...result.residual };
    this.refresh({ moveHandles: false });
    const off = result.residual.position_m > 3e-3 || result.residual.rotation_deg > 1;
    if (off) {
      const reached = this.model.publishedPose(side, result.state);
      this.viewer.setGhost(side, PoseMath.proprioToWorld(this.robot.frames[side], reached.position, reached.quaternion_xyzw).position);
    } else {
      this.viewer.setGhost(side, null);
    }
  }

  /* After a drag: round the reached pose to prompt precision and solve for it exactly. */
  settle(side) {
    const reached = this.achievedPoses[side];
    this.solveTo(side, reached.position.map(round3), reached.quaternion_xyzw.map(round3));
    this.refresh();
  }

  fromFields() {
    const get = name => Number(this.$(`[data-pose="${name}"]`).value);
    const position = ['px', 'py', 'pz'].map(get);
    const quaternion = ['qx', 'qy', 'qz', 'qw'].map(get);
    if (![...position, ...quaternion].every(Number.isFinite) || Math.hypot(...quaternion) < 1e-6) {
      this.toast(t('sg.invalid_pose'));
      this.updateFields();
      return;
    }
    this.solveTo(this.activeSide, position, PoseMath.normalizeQuat(quaternion));
    this.refresh();
  }

  setGripper(side, value) {
    if (!Number.isFinite(value)) return;
    this.state.grippers[side] = value;
    this.refresh({ moveHandles: false });
  }

  // ------------------------------------------------------------ UI state
  setActiveSide(side, { fromViewer = false } = {}) {
    this.activeSide = side;
    if (!fromViewer) this.viewer?.setActiveSide(side);
    this.panel.querySelectorAll('#sg-side button').forEach(b => b.classList.toggle('active', b.dataset.side === side));
    this.updateFields();
  }

  setMode(mode) {
    this.viewer?.setMode(mode);
    this.panel.querySelectorAll('#sg-mode button').forEach(b => b.classList.toggle('active', b.dataset.mode === mode));
  }

  toggleSpace() {
    this.space = this.space === 'world' ? 'local' : 'world';
    this.viewer?.setSpace(this.space);
    this.renderSpace();
  }

  renderSpace() {
    this.$('#sg-space').textContent = t(this.space === 'world' ? 'sg.space_world' : 'sg.space_local');
  }

  updateFields() {
    if (!this.achievedPoses) return;
    const pose = this.achievedPoses[this.activeSide];
    const values = { px: pose.position[0], py: pose.position[1], pz: pose.position[2],
      qx: pose.quaternion_xyzw[0], qy: pose.quaternion_xyzw[1], qz: pose.quaternion_xyzw[2], qw: pose.quaternion_xyzw[3] };
    for (const [name, value] of Object.entries(values)) this.$(`[data-pose="${name}"]`).value = fmt(value);
    for (const side of SIDES) {
      const value = this.state.grippers[side];
      this.$(`#sg-grip-${side}`).value = value;
      this.$(`#sg-grip-${side}-num`).value = round3(value);
    }
    const r = this.residual;
    this.$('#sg-ik').textContent = r
      ? (r.position_m > 2e-3 || r.rotation_deg > 0.5
        ? t('sg.unreachable', { side: sideName(r.side), mm: (r.position_m * 1000).toFixed(1), deg: r.rotation_deg.toFixed(1) })
        : t('sg.reached', { side: sideName(r.side), mm: (r.position_m * 1000).toFixed(2), deg: r.rotation_deg.toFixed(2) }))
      : '';
    const warnings = SIDES.flatMap(side => PoseMath.outOfRange(this.robot.stats[side], this.achievedPoses[side].position,
      this.state.grippers[side]).map(text => `${sideName(side)} ${text}`));
    this.$('#sg-range').textContent = warnings.length ? t('sg.range_warn', { list: warnings.join(t('sep.clause')) }) : '';
    this.$('#sg-proprio').textContent = JSON.stringify(this.proprio());
  }

  proprio() {
    const out = {};
    for (const side of SIDES) {
      const pose = this.achievedPoses[side];
      out[`${side}_ee_pos`] = pose.position.map(round3);
      out[`${side}_ee_quat_xyzw`] = pose.quaternion_xyzw.map(round3);
      out[`${side}_gripper_pos`] = [round3(this.state.grippers[side])];
    }
    return out;
  }

  // ------------------------------------------------------------ request / result
  payload() {
    if (!this.model) throw new Error(t('sg.not_ready'));
    return { robot_arm_type: this.robot.arm_type, proprio: this.proprio() };
  }

  onResult(entry) {
    const result = entry.job?.result;
    if (!result || entry.job.status !== 'done') return;
    const index = (result.view_names || []).indexOf('head');
    this.headImage = index >= 0 ? `data:image/png;base64,${result.generated_images[index]}` : null;
    const overlay = this.$('#sg-overlay');
    overlay.disabled = !this.headImage || result.prompt_info?.robot_arm_type !== this.robot.arm_type;
    if (overlay.disabled) overlay.checked = false;
    this.applyOverlay();
  }

  applyOverlay() {
    const on = this.$('#sg-overlay').checked && this.headImage;
    this.$('#sg-head').style.backgroundImage = on ? `url(${this.headImage})` : '';
    this.viewer?.setHeadTransparent(Boolean(on));
    this.viewer?.setRobotOpacity(on ? 0.55 : 1);
  }

  clearOverlay() {
    this.headImage = null;
    const overlay = this.$('#sg-overlay');
    overlay.checked = false;
    overlay.disabled = true;
    this.applyOverlay();
  }

  async randomScene() {
    if (!this.scenes) {
      const response = await fetch('data/scene_examples.json');
      if (!response.ok) throw new Error(`scene_examples.json: HTTP ${response.status}`);
      this.scenes = await response.json();
    }
    this.$('[data-field="instruction"]').value = this.scenes[Math.floor(Math.random() * this.scenes.length)];
  }
}
