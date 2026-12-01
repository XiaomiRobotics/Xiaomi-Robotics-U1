/* three.js scene with a free 3D view and the calibrated head-camera view.
 *
 * The geom poses come from kinematics.js (browser forward kinematics on the
 * exported MuJoCo model).
 * The head camera uses the exact frustum
 * MuJoCo renders with.
 */
import * as THREE from 'three';
import { OrbitControls } from 'three/addons/controls/OrbitControls.js';
import { TransformControls } from 'three/addons/controls/TransformControls.js';
import { t } from './i18n.js';

const PoseMath = globalThis.PoseMath;
const SIDES = ['left', 'right'];
const SIDE_COLORS = { left: 0xd9644f, right: 0x4d82d6 };
const BODY_COLOR = 0xaab2bb;
const GIZMO_LAYERS = { orbit: 1, head: 2 };

export function parseMeshBundle(buffer) {
  const magic = new TextDecoder().decode(new Uint8Array(buffer, 0, 4));
  if (magic !== 'PSMB') throw new Error(t('err.mesh_format'));
  const headerLength = new DataView(buffer).getUint32(4, true);
  const header = JSON.parse(new TextDecoder().decode(new Uint8Array(buffer, 8, headerLength)));
  const base = 8 + headerLength;
  const meshes = header.meshes.map(mesh => ({
    positions: new Float32Array(buffer, base + mesh.vertex_offset, mesh.vertex_count * 3),
    indices: new Uint32Array(buffer, base + mesh.index_offset, mesh.index_count),
  }));
  return { header, meshes };
}

function matrixFrom(position, rows) {
  return new THREE.Matrix4().set(
    rows[0][0], rows[0][1], rows[0][2], position[0],
    rows[1][0], rows[1][1], rows[1][2], position[1],
    rows[2][0], rows[2][1], rows[2][2], position[2],
    0, 0, 0, 1,
  );
}

function makeHandle(side) {
  const group = new THREE.Group();
  group.name = `handle-${side}`;
  const sphere = new THREE.Mesh(
    new THREE.SphereGeometry(0.014, 24, 16),
    new THREE.MeshStandardMaterial({ color: SIDE_COLORS[side], emissive: SIDE_COLORS[side], emissiveIntensity: 0.35, transparent: true, opacity: 0.9, depthTest: false }),
  );
  sphere.renderOrder = 10;
  sphere.userData.side = side;
  const axes = new THREE.AxesHelper(0.07);
  axes.material.depthTest = false;
  axes.renderOrder = 10;
  group.add(sphere, axes);
  group.userData.sphere = sphere;
  return group;
}

function makeGhost(side) {
  const ghost = new THREE.Mesh(
    new THREE.SphereGeometry(0.01, 16, 12),
    new THREE.MeshBasicMaterial({ color: SIDE_COLORS[side], wireframe: true, depthTest: false }),
  );
  ghost.renderOrder = 9;
  ghost.visible = false;
  return ghost;
}

export class RobotViewer {
  constructor({ orbitHost, headHost, onDrag, onDragEnd, onSideSelect }) {
    this.callbacks = { onDrag, onDragEnd, onSideSelect };
    this.scene = new THREE.Scene();
    this.robot = new THREE.Group();
    this.scene.add(this.robot);
    this.meshes = [];
    this.geometries = [];
    this.colorBySide = true;
    this.materials = {
      body: new THREE.MeshStandardMaterial({ color: BODY_COLOR, roughness: 0.62, metalness: 0.08, flatShading: true }),
      left: new THREE.MeshStandardMaterial({ color: SIDE_COLORS.left, roughness: 0.6, metalness: 0.05, flatShading: true }),
      right: new THREE.MeshStandardMaterial({ color: SIDE_COLORS.right, roughness: 0.6, metalness: 0.05, flatShading: true }),
    };
    this.scene.add(new THREE.HemisphereLight(0xffffff, 0x58606b, 1.6));
    const key = new THREE.DirectionalLight(0xffffff, 1.8);
    key.position.set(1.5, -1.0, 3.0);
    const fill = new THREE.DirectionalLight(0xffffff, 0.7);
    fill.position.set(-2.0, 2.0, 1.0);
    this.scene.add(key, fill);
    this.grid = new THREE.GridHelper(2.4, 24, 0x8c96a3, 0xc9d0d8);
    this.grid.rotation.x = Math.PI / 2;
    this.grid.layers.set(GIZMO_LAYERS.orbit); // floor grid only in the 3D view
    this.scene.add(this.grid);
    this.handles = {};
    this.ghosts = {};
    for (const side of SIDES) {
      this.handles[side] = makeHandle(side);
      this.ghosts[side] = makeGhost(side);
      this.scene.add(this.handles[side], this.ghosts[side]);
    }
    this.activeSide = 'left';
    this.headCamera = null;
    this.orbit = this.createView(orbitHost, 'orbit');
    this.head = this.createView(headHost, 'head');
    this.setActiveSide('left');
    const loop = () => {
      this.orbit.controls.update();
      for (const view of [this.orbit, this.head]) view.renderer.render(this.scene, view.camera);
      requestAnimationFrame(loop);
    };
    requestAnimationFrame(loop);
  }

  createView(host, name) {
    const renderer = new THREE.WebGLRenderer({ antialias: true, alpha: true });
    renderer.setPixelRatio(Math.min(window.devicePixelRatio || 1, 2));
    renderer.setClearColor(name === 'orbit' ? 0xeef1f5 : 0x1d2127, 1);
    renderer.domElement.classList.add('view-canvas');
    host.prepend(renderer.domElement);
    const camera = new THREE.PerspectiveCamera(45, 1, 0.01, 50);
    camera.up.set(0, 0, 1);
    camera.layers.enable(GIZMO_LAYERS[name]);
    const view = { name, host, renderer, camera, controls: null, transform: null };
    if (name === 'orbit') {
      view.controls = new OrbitControls(camera, renderer.domElement);
      view.controls.enableDamping = true;
      view.controls.dampingFactor = 0.12;
      camera.position.set(1.2, -1.2, 1.1);
    }
    const transform = new TransformControls(camera, renderer.domElement);
    transform.setSize(name === 'head' ? 0.9 : 0.8);
    // Each view sees only its own gizmo; the shared raycaster must hit both layers.
    const helper = transform.getHelper();
    helper.traverse(object => object.layers.set(GIZMO_LAYERS[name]));
    transform.getRaycaster().layers.enableAll();
    transform.addEventListener('dragging-changed', event => {
      if (view.controls) view.controls.enabled = !event.value;
      if (!event.value) this.callbacks.onDragEnd?.(this.activeSide);
    });
    transform.addEventListener('objectChange', () => {
      this.callbacks.onDrag?.(this.activeSide, this.handlePose(this.activeSide));
    });
    this.scene.add(helper);
    view.transform = transform;
    renderer.domElement.addEventListener('pointerdown', event => this.pick(view, event));
    new ResizeObserver(() => this.resize(view)).observe(host);
    return view;
  }

  pick(view, event) {
    if (view.transform.dragging || view.transform.axis) return;
    const rect = view.renderer.domElement.getBoundingClientRect();
    const pointer = new THREE.Vector2(
      ((event.clientX - rect.left) / rect.width) * 2 - 1,
      -((event.clientY - rect.top) / rect.height) * 2 + 1,
    );
    const raycaster = new THREE.Raycaster();
    raycaster.setFromCamera(pointer, view.camera);
    const spheres = SIDES.map(side => this.handles[side].userData.sphere);
    const hit = raycaster.intersectObjects(spheres, false)[0];
    if (hit && hit.object.userData.side !== this.activeSide) {
      this.setActiveSide(hit.object.userData.side);
      this.callbacks.onSideSelect?.(hit.object.userData.side);
    }
  }

  resize(view) {
    const width = Math.max(1, view.host.clientWidth);
    const height = Math.max(1, view.host.clientHeight);
    view.renderer.setSize(width, height, false);
    if (view.name === 'orbit') {
      view.camera.aspect = width / height;
      view.camera.updateProjectionMatrix();
    }
  }

  setRobot(buffer, info) {
    for (const mesh of this.meshes) this.robot.remove(mesh);
    for (const geometry of this.geometries) geometry.dispose();
    const { header, meshes } = parseMeshBundle(buffer);
    this.geometries = meshes.map(mesh => {
      const geometry = new THREE.BufferGeometry();
      geometry.setAttribute('position', new THREE.BufferAttribute(mesh.positions, 3));
      geometry.setIndex(new THREE.BufferAttribute(mesh.indices, 1));
      geometry.computeBoundingSphere();
      return geometry;
    });
    this.meshes = header.geoms.map(geom => {
      const mesh = new THREE.Mesh(this.geometries[geom.mesh]);
      mesh.matrixAutoUpdate = false;
      mesh.userData.side = geom.side;
      this.robot.add(mesh);
      return mesh;
    });
    this.applyMaterials();
    this.setHeadCamera(info.camera);
  }

  applyMaterials() {
    for (const mesh of this.meshes) {
      const side = mesh.userData.side;
      mesh.material = this.colorBySide && side ? this.materials[side] : this.materials.body;
    }
  }

  setColorBySide(enabled) {
    this.colorBySide = Boolean(enabled);
    this.applyMaterials();
  }

  setHeadCamera(info) {
    const camera = this.head.camera;
    const bounds = PoseMath.frustumBounds(info.frustum);
    const projection = new THREE.Matrix4().fromArray(PoseMath.perspectiveMatrix(bounds));
    camera.near = bounds.near;
    camera.far = bounds.far;
    camera.fov = PoseMath.verticalFovDeg(info.frustum);
    camera.projectionMatrix.copy(projection);
    camera.projectionMatrixInverse.copy(projection).invert();
    // Keep MuJoCo's off-center frustum; three.js would recompute a centered one.
    camera.updateProjectionMatrix = () => {};
    const pose = matrixFrom(info.position, info.rotation);
    camera.matrixAutoUpdate = false;
    pose.decompose(camera.position, camera.quaternion, camera.scale);
    camera.matrix.copy(pose);
    camera.updateMatrixWorld(true);
    this.headCamera = info;
    // Same aspect for both views so the two cards line up.
    this.head.host.style.aspectRatio = `${info.width} / ${info.height}`;
    this.orbit.host.style.aspectRatio = `${info.width} / ${info.height}`;
  }

  updateGeoms(values) {
    this.meshes.forEach((mesh, index) => {
      const v = values.slice(index * 12, index * 12 + 12);
      mesh.matrix.set(v[3], v[4], v[5], v[0], v[6], v[7], v[8], v[1], v[9], v[10], v[11], v[2], 0, 0, 0, 1);
      mesh.matrixWorldNeedsUpdate = true;
    });
  }

  setHandle(side, position, rotation) {
    const handle = this.handles[side];
    handle.position.set(position[0], position[1], position[2]);
    handle.quaternion.setFromRotationMatrix(matrixFrom([0, 0, 0], rotation));
    handle.updateMatrixWorld(true);
  }

  handlePose(side) {
    const handle = this.handles[side];
    return {
      position: handle.position.toArray(),
      quaternion: [handle.quaternion.x, handle.quaternion.y, handle.quaternion.z, handle.quaternion.w],
    };
  }

  setGhost(side, position) {
    const ghost = this.ghosts[side];
    ghost.visible = Boolean(position);
    if (position) ghost.position.set(position[0], position[1], position[2]);
  }

  setActiveSide(side) {
    this.activeSide = side;
    for (const view of [this.orbit, this.head]) view.transform.attach(this.handles[side]);
    for (const name of SIDES) {
      const scale = name === side ? 1.25 : 0.8;
      this.handles[name].userData.sphere.scale.setScalar(scale);
    }
  }

  setMode(mode) {
    for (const view of [this.orbit, this.head]) view.transform.setMode(mode);
  }

  setSpace(space) {
    for (const view of [this.orbit, this.head]) view.transform.setSpace(space);
  }

  setHeadTransparent(transparent) {
    this.head.renderer.setClearColor(0x1d2127, transparent ? 0 : 1);
  }

  /* Semi-transparent robot to compare with a generated head image. */
  setRobotOpacity(opacity) {
    for (const material of Object.values(this.materials)) {
      material.transparent = opacity < 1;
      material.opacity = opacity;
      material.needsUpdate = true;
    }
  }

  frameRobot() {
    const box = new THREE.Box3().setFromObject(this.robot);
    if (box.isEmpty()) return;
    const center = box.getCenter(new THREE.Vector3());
    const size = box.getSize(new THREE.Vector3()).length();
    this.grid.position.set(center.x, center.y, box.min.z);
    const target = SIDES.reduce((sum, side) => sum.add(this.handles[side].position), new THREE.Vector3()).multiplyScalar(0.5);
    const forward = new THREE.Vector3();
    if (this.headCamera) {
      const rows = this.headCamera.rotation;
      forward.set(-rows[0][2], -rows[1][2], 0);
    }
    if (forward.lengthSq() < 1e-6) forward.set(1, 0, 0);
    forward.normalize();
    const distance = Math.max(0.8, size * 0.9);
    const camera = this.orbit.camera;
    camera.position.copy(target).addScaledVector(forward, -distance).add(new THREE.Vector3(0, 0, distance * 0.55));
    this.orbit.controls.target.copy(target);
    camera.near = 0.01;
    camera.far = Math.max(20, size * 10);
    camera.updateProjectionMatrix();
    this.orbit.controls.update();
  }
}
