/* Pose and camera math shared by the page and the Node tests.
 *
 * 3x3 rotations are arrays of rows, as the server sends them.  A proprio
 * frame is {position, rotation, offset}: the robot's target body in MuJoCo
 * world coordinates plus the adapter's fixed position offset, so
 *   world position = frame.position + frame.rotation (p + offset)
 *   world rotation = frame.rotation R(q)
 * for a proprio position p and xyzw quaternion q.
 */
(function (root, factory) {
  const api = factory();
  if (typeof module === 'object' && module.exports) module.exports = api;
  else root.PoseMath = api;
})(typeof globalThis !== 'undefined' ? globalThis : this, function () {
  'use strict';

  const matVec = (R, v) => R.map(row => row[0] * v[0] + row[1] * v[1] + row[2] * v[2]);
  const transpose = R => [0, 1, 2].map(j => [R[0][j], R[1][j], R[2][j]]);
  const matMul = (A, B) => A.map(row => [0, 1, 2].map(j => row[0] * B[0][j] + row[1] * B[1][j] + row[2] * B[2][j]));
  const add = (a, b) => a.map((value, index) => value + b[index]);
  const sub = (a, b) => a.map((value, index) => value - b[index]);
  const dot = (a, b) => a.reduce((sum, value, index) => sum + value * b[index], 0);

  function normalizeQuat(q) {
    const norm = Math.hypot(q[0], q[1], q[2], q[3]);
    if (!(norm > 1e-12)) throw new Error('quaternion must not be zero');
    return q.map(value => value / norm);
  }

  function quatToMat(q) {
    const [x, y, z, w] = normalizeQuat(q);
    return [
      [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
      [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
      [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)],
    ];
  }

  function matToQuat(R) {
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
    return normalizeQuat([x, y, z, w]);
  }

  /* Flip q to the hemisphere of reference so a drag never changes sign
   * abruptly.  The server picks the final sign from the training data. */
  function alignQuat(q, reference) {
    return reference && dot(q, reference) < 0 ? q.map(value => -value) : q;
  }

  function proprioToWorld(frame, position, quaternion) {
    const rotation = matMul(frame.rotation, quatToMat(quaternion));
    return {
      position: add(frame.position, matVec(frame.rotation, add(position, frame.offset))),
      rotation,
      quaternion: matToQuat(rotation),
    };
  }

  function worldToProprio(frame, worldPosition, worldQuaternion) {
    const inverse = transpose(frame.rotation);
    return {
      position: sub(matVec(inverse, sub(worldPosition, frame.position)), frame.offset),
      quaternion_xyzw: matToQuat(matMul(inverse, quatToMat(worldQuaternion))),
    };
  }

  /* MuJoCo renders with glFrustum(center - width, center + width, bottom, top). */
  function frustumBounds(frustum) {
    return {
      left: frustum.center - frustum.width,
      right: frustum.center + frustum.width,
      top: frustum.top,
      bottom: frustum.bottom,
      near: frustum.near,
      far: frustum.far,
    };
  }

  /* Column-major 4x4, identical to three.js Matrix4.makePerspective. */
  function perspectiveMatrix(bounds) {
    const { left, right, top, bottom, near, far } = bounds;
    const x = 2 * near / (right - left);
    const y = 2 * near / (top - bottom);
    const a = (right + left) / (right - left);
    const b = (top + bottom) / (top - bottom);
    const c = -(far + near) / (far - near);
    const d = -2 * far * near / (far - near);
    return [x, 0, 0, 0, 0, y, 0, 0, a, b, c, -1, 0, 0, d, 0];
  }

  /* Pixel coordinates [u, v, depth] of a world point in the head view. */
  function projectPoint(camera, point) {
    const local = matVec(transpose(camera.rotation), sub(point, camera.position));
    const b = frustumBounds(camera.frustum);
    const xNdc = (2 * b.near / (b.right - b.left) * local[0] + (b.right + b.left) / (b.right - b.left) * local[2]) / -local[2];
    const yNdc = (2 * b.near / (b.top - b.bottom) * local[1] + (b.top + b.bottom) / (b.top - b.bottom) * local[2]) / -local[2];
    return [(xNdc + 1) * 0.5 * camera.width, (1 - yNdc) * 0.5 * camera.height, -local[2]];
  }

  /* Only used to size the transform gizmo in the head view. */
  function verticalFovDeg(frustum) {
    return 2 * Math.atan((frustum.top - frustum.bottom) / (2 * frustum.near)) * 180 / Math.PI;
  }

  /* Page translation (js/i18n.js sets globalThis.XrI18n); Node tests fall back to the Chinese text. */
  function tr(key, vars, fallback) {
    const i18n = typeof globalThis === 'object' ? globalThis.XrI18n : undefined;
    return i18n ? i18n.t(key, vars) : fallback;
  }

  /* Axes and gripper values outside the range seen in the benchmark data. */
  function outOfRange(stats, position, gripper, margin = 0.02) {
    const problems = [];
    ['x', 'y', 'z'].forEach((axis, index) => {
      if (position[index] < stats.position_min[index] - margin || position[index] > stats.position_max[index] + margin) {
        const vars = { axis, value: position[index].toFixed(3),
          min: stats.position_min[index].toFixed(3), max: stats.position_max[index].toFixed(3) };
        problems.push(tr('pm.axis_range', vars, `${vars.axis} = ${vars.value}（数据范围 ${vars.min} ~ ${vars.max}）`));
      }
    });
    if (gripper < stats.gripper_min || gripper > stats.gripper_max) {
      const vars = { value: gripper, min: stats.gripper_min, max: stats.gripper_max };
      problems.push(tr('pm.gripper_range', vars, `夹爪 = ${vars.value}（数据范围 ${vars.min} ~ ${vars.max}）`));
    }
    return problems;
  }

  return {
    alignQuat, frustumBounds, matMul, matToQuat, matVec, normalizeQuat, outOfRange,
    perspectiveMatrix, projectPoint, proprioToWorld, quatToMat, transpose, verticalFovDeg, worldToProprio,
  };
});
