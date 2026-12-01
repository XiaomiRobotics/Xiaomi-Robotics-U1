/* Robot kinematics in the browser, from the static robot.json export.
 *
 * Forward kinematics re-implements MuJoCo's mj_kinematics for hinge and slide
 * joints (the only joint types in the four robot models), so geom poses and
 * the published end-effector frame match MuJoCo; tests/test_kinematics.mjs
 * checks this against poses exported from MuJoCo.  IK is the damped
 * least-squares solver of pose_studio (same residual scales and step limits)
 * with an analytic Jacobian.
 *
 * Conventions: vectors are arrays, 3x3 rotations are arrays of rows,
 * MuJoCo quaternions are [w, x, y, z], proprio quaternions are [x, y, z, w].
 */
(function (root, factory) {
  const api = factory();
  if (typeof module === 'object' && module.exports) module.exports = api;
  else root.Kinematics = api;
})(typeof globalThis !== 'undefined' ? globalThis : this, function () {
  'use strict';

  const SIDES = ['left', 'right'];
  const POSITION_SCALE_M = 1e-2;
  const ROTATION_SCALE_RAD = 3e-2;

  // ------------------------------------------------------------ small math
  const add = (a, b) => [a[0] + b[0], a[1] + b[1], a[2] + b[2]];
  const sub = (a, b) => [a[0] - b[0], a[1] - b[1], a[2] - b[2]];
  const scale = (a, s) => [a[0] * s, a[1] * s, a[2] * s];
  const cross = (a, b) => [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]];
  const norm = a => Math.hypot(a[0], a[1], a[2]);
  const matVec = (R, v) => [
    R[0][0] * v[0] + R[0][1] * v[1] + R[0][2] * v[2],
    R[1][0] * v[0] + R[1][1] * v[1] + R[1][2] * v[2],
    R[2][0] * v[0] + R[2][1] * v[1] + R[2][2] * v[2],
  ];
  const transpose = R => [[R[0][0], R[1][0], R[2][0]], [R[0][1], R[1][1], R[2][1]], [R[0][2], R[1][2], R[2][2]]];
  const matMul = (A, B) => A.map(row => [0, 1, 2].map(j => row[0] * B[0][j] + row[1] * B[1][j] + row[2] * B[2][j]));

  // MuJoCo quaternions [w, x, y, z]
  function quatMul(a, b) {
    return [
      a[0] * b[0] - a[1] * b[1] - a[2] * b[2] - a[3] * b[3],
      a[0] * b[1] + a[1] * b[0] + a[2] * b[3] - a[3] * b[2],
      a[0] * b[2] - a[1] * b[3] + a[2] * b[0] + a[3] * b[1],
      a[0] * b[3] + a[1] * b[2] - a[2] * b[1] + a[3] * b[0],
    ];
  }
  function quatNormalize(q) {
    const n = Math.hypot(q[0], q[1], q[2], q[3]);
    return n > 0 ? q.map(v => v / n) : [1, 0, 0, 0];
  }
  function quatToMat(q) {
    const [w, x, y, z] = q;
    return [
      [1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)],
      [2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)],
      [2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)],
    ];
  }
  function axisAngleQuat(axis, angle) {
    const n = norm(axis) || 1;
    const s = Math.sin(angle / 2) / n;
    return [Math.cos(angle / 2), axis[0] * s, axis[1] * s, axis[2] * s];
  }
  /* Proprio [x, y, z, w] <-> rotation matrix. */
  function xyzwToMat(q) {
    const n = Math.hypot(q[0], q[1], q[2], q[3]);
    return quatToMat([q[3] / n, q[0] / n, q[1] / n, q[2] / n]);
  }
  function matToXyzw(R) {
    const trace = R[0][0] + R[1][1] + R[2][2];
    let x, y, z, w;
    if (trace > 0) {
      const s = Math.sqrt(trace + 1) * 2;
      w = 0.25 * s; x = (R[2][1] - R[1][2]) / s; y = (R[0][2] - R[2][0]) / s; z = (R[1][0] - R[0][1]) / s;
    } else if (R[0][0] > R[1][1] && R[0][0] > R[2][2]) {
      const s = Math.sqrt(1 + R[0][0] - R[1][1] - R[2][2]) * 2;
      w = (R[2][1] - R[1][2]) / s; x = 0.25 * s; y = (R[0][1] + R[1][0]) / s; z = (R[0][2] + R[2][0]) / s;
    } else if (R[1][1] > R[2][2]) {
      const s = Math.sqrt(1 + R[1][1] - R[0][0] - R[2][2]) * 2;
      w = (R[0][2] - R[2][0]) / s; x = (R[0][1] + R[1][0]) / s; y = 0.25 * s; z = (R[1][2] + R[2][1]) / s;
    } else {
      const s = Math.sqrt(1 + R[2][2] - R[0][0] - R[1][1]) * 2;
      w = (R[1][0] - R[0][1]) / s; x = (R[0][2] + R[2][0]) / s; y = (R[1][2] + R[2][1]) / s; z = 0.25 * s;
    }
    const n = Math.hypot(x, y, z, w);
    return [x / n, y / n, z / n, w / n];
  }
  /* Rotation vector of R (axis * angle). */
  function rotvec(R) {
    const cos = Math.min(1, Math.max(-1, (R[0][0] + R[1][1] + R[2][2] - 1) / 2));
    const angle = Math.acos(cos);
    if (angle < 1e-9) return [(R[2][1] - R[1][2]) / 2, (R[0][2] - R[2][0]) / 2, (R[1][0] - R[0][1]) / 2];
    if (Math.PI - angle < 1e-6) {
      // Near 180 degrees: axis from the diagonal.
      const q = matToXyzw(R);
      const s = Math.hypot(q[0], q[1], q[2]) || 1;
      return [q[0] / s * angle, q[1] / s * angle, q[2] / s * angle];
    }
    const k = angle / (2 * Math.sin(angle));
    return [(R[2][1] - R[1][2]) * k, (R[0][2] - R[2][0]) * k, (R[1][0] - R[0][1]) * k];
  }
  /* Solve the symmetric positive-definite system A x = b (Gaussian elimination, small n). */
  function solve(A, b) {
    const n = b.length;
    const M = A.map((row, i) => [...row, b[i]]);
    for (let c = 0; c < n; c++) {
      let p = c;
      for (let r = c + 1; r < n; r++) if (Math.abs(M[r][c]) > Math.abs(M[p][c])) p = r;
      [M[c], M[p]] = [M[p], M[c]];
      for (let r = c + 1; r < n; r++) {
        const f = M[r][c] / M[c][c];
        for (let k = c; k <= n; k++) M[r][k] -= f * M[c][k];
      }
    }
    const x = new Array(n).fill(0);
    for (let r = n - 1; r >= 0; r--) {
      let s = M[r][n];
      for (let k = r + 1; k < n; k++) s -= M[r][k] * x[k];
      x[r] = s / M[r][r];
    }
    return x;
  }
  const clamp = (v, lo, hi) => Math.min(hi, Math.max(lo, v));

  // ------------------------------------------------------------ robot model
  class RobotModel {
    constructor(robot) {
      this.robot = robot;
      this.k = robot.kinematics;
      this.chains = robot.chains;
      this.grippers = robot.grippers;
      this.frames = robot.frames;
      this.nbody = this.k.body_parent.length;
    }

    initialQpos() {
      return { left: [...this.robot.initial_qpos.left], right: [...this.robot.initial_qpos.right] };
    }

    clampArm(side, q) {
      const c = this.chains[side];
      return q.map((v, i) => clamp(v, c.lower[i], c.upper[i]));
    }

    /* Full model qpos as the evaluator's adapter installs it. */
    fullQpos(armQpos, grippers) {
      const qpos = [...this.k.base_qpos];
      for (const side of SIDES) {
        const chain = this.chains[side];
        const q = this.clampArm(side, armQpos[side]);
        chain.qpos_addresses.forEach((address, i) => { qpos[address] = q[i]; });
        const lut = this.grippers[side];
        if (lut.addresses.length) {
          const values = lut.values;
          const g = clamp(Number(grippers[side]), values[0], values[values.length - 1]);
          let i = 0;
          while (i < values.length - 2 && g > values[i + 1]) i++;
          const span = values[i + 1] - values[i];
          const t = span > 0 ? (g - values[i]) / span : 0;
          lut.addresses.forEach((address, j) => {
            qpos[address] = lut.qpos[i][j] * (1 - t) + lut.qpos[i + 1][j] * t;
          });
        }
      }
      return qpos;
    }

    /* mj_kinematics: body poses, plus world axis and anchor of every joint. */
    forward(qpos) {
      const k = this.k;
      const xpos = [[0, 0, 0]];
      const xquat = [[1, 0, 0, 0]];
      const xmat = [[[1, 0, 0], [0, 1, 0], [0, 0, 1]]];
      const xaxis = [];
      const xanchor = [];
      for (let b = 1; b < this.nbody; b++) {
        const parent = k.body_parent[b];
        let pos = add(xpos[parent], matVec(xmat[parent], k.body_pos[b]));
        let quat = quatMul(xquat[parent], k.body_quat[b]);
        for (const j of k.body_joints[b]) {
          const adr = k.jnt_qposadr[j];
          const delta = qpos[adr] - k.qpos0[adr];
          const R = quatToMat(quat);
          if (k.jnt_type[j] === 'hinge') {
            const anchor = add(pos, matVec(R, k.jnt_pos[j]));
            xanchor[j] = anchor;
            xaxis[j] = matVec(R, k.jnt_axis[j]);
            quat = quatMul(quat, axisAngleQuat(k.jnt_axis[j], delta));
            pos = sub(anchor, matVec(quatToMat(quat), k.jnt_pos[j]));
          } else {
            const axis = matVec(R, k.jnt_axis[j]);
            xaxis[j] = axis;
            xanchor[j] = add(pos, matVec(R, k.jnt_pos[j]));
            pos = add(pos, scale(axis, delta));
          }
        }
        quat = quatNormalize(quat);
        xpos[b] = pos;
        xquat[b] = quat;
        xmat[b] = quatToMat(quat);
      }
      return { xpos, xmat, xaxis, xanchor };
    }

    /* 12 numbers per visible geom: position and row-major rotation (viewer.js updateGeoms). */
    geomPoses(state) {
      const out = [];
      for (const geom of this.k.geoms) {
        const R = state.xmat[geom.body];
        const position = add(state.xpos[geom.body], matVec(R, geom.pos));
        const rotation = matMul(R, quatToMat(geom.quat));
        out.push(...position, ...rotation[0], ...rotation[1], ...rotation[2]);
      }
      return out;
    }

    /* Proprio position and [x, y, z, w] quaternion of one arm. */
    publishedPose(side, state) {
      const c = this.chains[side];
      const Rt = state.xmat[c.target_body];
      const RtT = transpose(Rt);
      const position = sub(matVec(RtT, sub(state.xpos[c.end_body], state.xpos[c.target_body])), c.position_offset);
      const rotation = matMul(matMul(RtT, state.xmat[c.end_body]), c.end_to_published);
      return { position, quaternion_xyzw: matToXyzw(rotation) };
    }

    /* World goal of the end body for a proprio target. */
    goal(side, state, position, quaternionXyzw) {
      const c = this.chains[side];
      const Rt = state.xmat[c.target_body];
      return {
        position: add(state.xpos[c.target_body], matVec(Rt, add(position, c.position_offset))),
        rotation: matMul(matMul(Rt, xyzwToMat(quaternionXyzw)), transpose(c.end_to_published)),
      };
    }

    _error(side, state, goal) {
      const c = this.chains[side];
      const positionError = sub(goal.position, state.xpos[c.end_body]);
      const rotationError = rotvec(matMul(goal.rotation, transpose(state.xmat[c.end_body])));
      return { positionError, rotationError, position: norm(positionError), rotation: norm(rotationError) };
    }

    /* Damped least squares for one arm, warm-started from armQpos[side]. */
    solveArm(side, position, quaternionXyzw, armQpos, grippers, options = {}) {
      const {
        iterations = 60, positionTolerance = 2e-4, rotationToleranceDeg = 0.1,
        damping = 1e-2, maxStep = 0.2,
      } = options;
      const c = this.chains[side];
      const qposState = { left: [...armQpos.left], right: [...armQpos.right] };
      let q = this.clampArm(side, qposState[side]);
      const rotationTolerance = rotationToleranceDeg * Math.PI / 180;
      const lambda2 = damping * damping;
      let state = null;
      let goal = null;
      let error = null;
      const jointIds = c.qpos_addresses.map(address => this.k.jnt_qposadr.indexOf(address));
      for (let it = 0; it <= iterations; it++) {
        qposState[side] = q;
        state = this.forward(this.fullQpos(qposState, grippers));
        if (!goal) goal = this.goal(side, state, position, quaternionXyzw);
        error = this._error(side, state, goal);
        if (it === iterations || (error.position <= positionTolerance && error.rotation <= rotationTolerance)) break;
        const end = state.xpos[c.end_body];
        // 6 x n Jacobian scaled like the evaluator's residual.
        const J = [[], [], [], [], [], []];
        jointIds.forEach(j => {
          const axis = state.xaxis[j];
          const lin = this.k.jnt_type[j] === 'hinge' ? cross(axis, sub(end, state.xanchor[j])) : axis;
          const ang = this.k.jnt_type[j] === 'hinge' ? axis : [0, 0, 0];
          for (let r = 0; r < 3; r++) {
            J[r].push(lin[r] / POSITION_SCALE_M);
            J[r + 3].push(ang[r] / ROTATION_SCALE_RAD);
          }
        });
        const e = [...scale(error.positionError, 1 / POSITION_SCALE_M), ...scale(error.rotationError, 1 / ROTATION_SCALE_RAD)];
        const JJt = J.map((rowA, a) => J.map((rowB, b) => rowA.reduce((s, v, i) => s + v * rowB[i], 0) + (a === b ? lambda2 : 0)));
        const x = solve(JJt, e);
        let step = q.map((_, i) => J.reduce((s, row, r) => s + row[i] * x[r], 0));
        const stepNorm = Math.hypot(...step);
        if (stepNorm > maxStep) step = step.map(v => v * maxStep / stepNorm);
        q = this.clampArm(side, q.map((v, i) => v + step[i]));
      }
      qposState[side] = q;
      return {
        qpos: qposState, state,
        residual: { position_m: error.position, rotation_deg: error.rotation * 180 / Math.PI },
      };
    }

    /* Levenberg-Marquardt with adaptive damping: a step is kept only if it lowers the scaled residual. */
    refineArm(side, position, quaternionXyzw, armQpos, grippers, { iterations = 150 } = {}) {
      const c = this.chains[side];
      const qposState = { left: [...armQpos.left], right: [...armQpos.right] };
      const jointIds = c.qpos_addresses.map(address => this.k.jnt_qposadr.indexOf(address));
      const evaluate = q => {
        qposState[side] = q;
        const state = this.forward(this.fullQpos(qposState, grippers));
        return { q, state };
      };
      let current = evaluate(this.clampArm(side, qposState[side]));
      const goal = this.goal(side, current.state, position, quaternionXyzw);
      const residual = state => {
        const e = this._error(side, state, goal);
        const vec = [...scale(e.positionError, 1 / POSITION_SCALE_M), ...scale(e.rotationError, 1 / ROTATION_SCALE_RAD)];
        return { e, vec, cost: vec.reduce((s, v) => s + v * v, 0) };
      };
      let res = residual(current.state);
      let lambda = 1e-2;
      for (let it = 0; it < iterations && lambda < 1e8; it++) {
        if (res.e.position <= 2e-4 && res.e.rotation <= 0.1 * Math.PI / 180) break;
        const end = current.state.xpos[c.end_body];
        const J = [[], [], [], [], [], []];
        jointIds.forEach(j => {
          const axis = current.state.xaxis[j];
          const hinge = this.k.jnt_type[j] === 'hinge';
          const lin = hinge ? cross(axis, sub(end, current.state.xanchor[j])) : axis;
          for (let r = 0; r < 3; r++) {
            J[r].push(lin[r] / POSITION_SCALE_M);
            J[r + 3].push((hinge ? axis[r] : 0) / ROTATION_SCALE_RAD);
          }
        });
        const n = jointIds.length;
        // (J^T J + lambda diag) dq = J^T e
        const JtJ = Array.from({ length: n }, (_, a) => Array.from({ length: n }, (_, b) => J.reduce((s, row) => s + row[a] * row[b], 0)));
        const Jte = Array.from({ length: n }, (_, a) => J.reduce((s, row, r) => s + row[a] * res.vec[r], 0));
        const A = JtJ.map((row, a) => row.map((v, b) => v + (a === b ? lambda * (1 + JtJ[a][a]) : 0)));
        let step = solve(A, Jte);
        const stepNorm = Math.hypot(...step);
        if (stepNorm > 0.5) step = step.map(v => v * 0.5 / stepNorm);
        const trial = evaluate(this.clampArm(side, current.q.map((v, i) => v + step[i])));
        const trialRes = residual(trial.state);
        if (trialRes.cost < res.cost) {
          current = trial; res = trialRes; lambda = Math.max(lambda / 3, 1e-6);
        } else {
          lambda *= 4;
        }
      }
      qposState[side] = current.q;
      return {
        qpos: qposState, state: current.state,
        residual: { position_m: res.e.position, rotation_deg: res.e.rotation * 180 / Math.PI },
      };
    }

    /* Final solve: warm start, qpos0 and random restarts (LM); keeps the smallest residual. */
    settleArm(side, position, quaternionXyzw, armQpos, grippers, { restarts = 24, seed = 1 } = {}) {
      const c = this.chains[side];
      const starts = [armQpos[side], c.qpos0];
      let s = seed;
      const rand = () => { s = (s * 16807) % 2147483647; return s / 2147483647; };
      for (let i = 0; i < restarts; i++) starts.push(c.lower.map((lo, j) => lo + (c.upper[j] - lo) * rand()));
      let best = null;
      for (const start of starts) {
        const result = this.refineArm(side, position, quaternionXyzw, { ...armQpos, [side]: [...start] }, grippers);
        const cost = result.residual.position_m / POSITION_SCALE_M + result.residual.rotation_deg * Math.PI / 180 / ROTATION_SCALE_RAD;
        if (!best || cost < best.cost) best = { ...result, cost };
        if (result.residual.position_m < 2e-3 && result.residual.rotation_deg < 0.5) break;
      }
      return best;
    }
  }

  return { RobotModel, SIDES, matToXyzw, xyzwToMat, rotvec, quatToMat };
});
