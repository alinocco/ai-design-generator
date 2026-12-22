// Просмотрщик 3D: сцена из JSON (render/viewer.py) — стены, окна, двери, полы, мебель, свет.
// Мебель строит buildFurniture из furniture.js (модели floorplan-3d / kvartira-3d, MIT).
// Ожидает в области видимости: THREE, OrbitControls, RoomEnvironment, CSS2DRenderer, CSS2DObject,
// buildFurniture, setEnv, setEnvMap, floorMat, mat, box, rod, lathe, cyl, glassMat.

export function mountViewer(host, S, opts = {}){
  const H = S.ceiling / 1000;
  const OX = S.center[0], OY = S.center[1];
  const wx = x => (x - OX) / 1000, wz = y => (y - OY) / 1000;
  const W = () => host.clientWidth || 800, Hh = () => host.clientHeight || 560;

  const renderer = new THREE.WebGLRenderer({antialias: true, preserveDrawingBuffer: true});
  renderer.setPixelRatio(Math.min(devicePixelRatio, 2));
  renderer.setSize(W(), Hh());
  renderer.shadowMap.enabled = true; renderer.shadowMap.type = THREE.PCFSoftShadowMap;
  renderer.toneMapping = THREE.ACESFilmicToneMapping; renderer.toneMappingExposure = 1.05;
  host.appendChild(renderer.domElement);
  const labels = new CSS2DRenderer();
  labels.setSize(W(), Hh());
  Object.assign(labels.domElement.style, {position: 'absolute', inset: '0', pointerEvents: 'none'});
  host.appendChild(labels.domElement);

  setEnv({renderer, H, OX, OY, cut: H});
  const scene = new THREE.Scene();
  scene.background = new THREE.Color('#ece9e3');
  const pmrem = new THREE.PMREMGenerator(renderer);
  const envTex = pmrem.fromScene(new RoomEnvironment(), .04).texture;
  setEnvMap(envTex, 1);

  const span = Math.max(S.size[0], S.size[1]) / 1000;
  const hemi = new THREE.HemisphereLight(0xfff8ee, 0xb9a88f, 1.1);
  const sun = new THREE.DirectionalLight(0xfff1dd, 2.6);
  sun.position.set(-span * .6, span * 1.2, span * .8);
  sun.castShadow = true; sun.shadow.mapSize.setScalar(4096);
  Object.assign(sun.shadow.camera, {left: -span, right: span, top: span, bottom: -span, near: .5, far: span * 4});
  sun.shadow.bias = -0.0004; sun.shadow.normalBias = .02;
  scene.add(hemi, sun);
  const ground = new THREE.Mesh(new THREE.PlaneGeometry(span * 8, span * 8), new THREE.MeshStandardMaterial({color: 0xf2eee7, roughness: 1}));
  ground.rotation.x = -Math.PI / 2; ground.position.y = -.03; ground.receiveShadow = true;
  scene.add(ground);

  // плоский полигон плана (мм) → Shape в метрах; после rotateX(-π/2) y фигуры уходит в −z
  const shape = (pts, holes = []) => {
    const s = new THREE.Shape(pts.map(([x, y]) => new THREE.Vector2(wx(x), -wz(y))));
    holes.forEach(h => s.holes.push(new THREE.Path(h.map(([x, y]) => new THREE.Vector2(wx(x), -wz(y))))));
    return s;
  };
  const prism = (pts, holes, y0, h, m) => {
    const g = new THREE.ExtrudeGeometry(shape(pts, holes), {depth: h, bevelEnabled: false});
    g.rotateX(-Math.PI / 2); g.translate(0, y0, 0);
    const o = new THREE.Mesh(g, m); o.castShadow = o.receiveShadow = true; return o;
  };

  const arch = new THREE.Group(), walls = new THREE.Group(), furn = new THREE.Group(), lamps = new THREE.Group(), tags = new THREE.Group();
  const ceilings = new THREE.Group();
  scene.add(arch, walls, furn, lamps, tags, ceilings);
  const wallMat = mat('#f4f1eb', {roughness: .92}), capMat = mat('#34312d', {roughness: .9});

  // полы: текстура по назначению комнаты
  for (const r of S.rooms){
    const g = new THREE.ShapeGeometry(shape(r.poly));
    g.rotateX(-Math.PI / 2);
    const o = new THREE.Mesh(g, floorMat(r.floor)); o.position.y = .002; o.receiveShadow = true;
    arch.add(o);
    const cg = new THREE.ShapeGeometry(shape(r.poly)); cg.rotateX(-Math.PI / 2);
    const ce = new THREE.Mesh(cg, mat('#fbfaf7', {roughness: 1, side: THREE.BackSide, emissive: '#efe9df', emissiveIntensity: .45})); ce.position.y = H; ce.receiveShadow = true;
    ceilings.add(ce);
    if (opts.labels !== false && r.name){
      const el = document.createElement('div');
      el.className = 'vtag'; el.innerHTML = `<b>${r.name}</b> ${r.area.toFixed(1)} м²`;
      const t = new CSS2DObject(el); t.position.set(wx(r.at[0]), 1.0, wz(r.at[1])); tags.add(t);
    }
  }
  // стены (с вырезанными проёмами), над/под проёмами — перемычки и подоконники
  for (const w of S.walls){
    walls.add(prism(w.outer, w.holes, 0, H, wallMat));
    walls.add(prism(w.outer, w.holes, H, .02, capMat));
  }
  const frame = mat('#5d6166', {roughness: .5, metalness: .4}), leaf = mat('#ded5c8', {roughness: .6});
  for (const o of S.openings){
    const head = o.head / 1000, sill = o.sill / 1000;
    if (head < H) walls.add(prism(o.poly, [], head, H - head, wallMat));
    if (o.kind === 'window'){
      walls.add(prism(o.poly, [], 0, sill, wallMat));
      walls.add(prism(o.poly, [], sill, .03, mat('#f7f5f0', {roughness: .5})));  // подоконник
      const [a, b] = o.axis, L = Math.hypot(b[0] - a[0], b[1] - a[1]) / 1000;
      const cx = wx((a[0] + b[0]) / 2), cz = wz((a[1] + b[1]) / 2), ang = Math.atan2(b[1] - a[1], b[0] - a[0]);
      const pane = new THREE.Mesh(new THREE.BoxGeometry(L, head - sill - .03, .01), glassMat);
      pane.position.set(cx, (sill + head + .03) / 2, cz); pane.rotation.y = -ang; walls.add(pane);
      const n = Math.max(1, Math.round(L / .9));
      for (let k = 0; k <= n; k++){  // импосты
        const t = -L / 2 + k * L / n, m = new THREE.Mesh(new THREE.BoxGeometry(.05, head - sill - .03, .06), frame);
        m.position.set(cx + Math.cos(ang) * t, (sill + head + .03) / 2, cz + Math.sin(ang) * t); m.rotation.y = -ang; walls.add(m);
      }
    } else if (o.kind === 'entrance'){
      const [a, b] = o.axis, L = Math.hypot(b[0] - a[0], b[1] - a[1]) / 1000, ang = Math.atan2(b[1] - a[1], b[0] - a[0]);
      const m = new THREE.Mesh(new THREE.BoxGeometry(L - .04, head - .03, .07), mat('#5a4a3c', {roughness: .5}));
      m.position.set(wx((a[0] + b[0]) / 2), (head - .03) / 2, wz((a[1] + b[1]) / 2)); m.rotation.y = -ang;
      m.castShadow = m.receiveShadow = true; walls.add(m);
    } else if (o.leaf){  // створка двери, приоткрыта
      const [h0, h1] = o.leaf, L = Math.hypot(h1[0] - h0[0], h1[1] - h0[1]) / 1000;
      const ang = Math.atan2(h1[1] - h0[1], h1[0] - h0[0]);
      const m = new THREE.Mesh(new THREE.BoxGeometry(L, head - .07, .04), leaf);
      m.position.set(wx((h0[0] + h1[0]) / 2), (head - .07) / 2, wz((h0[1] + h1[1]) / 2)); m.rotation.y = -ang;
      m.castShadow = m.receiveShadow = true; walls.add(m);
    }
  }

  // мебель, декор и свет
  const lightsNight = [];
  for (const f of S.items){
    if (f.type === 'ceiling' || f.type === 'pendant'){
      const g = new THREE.Group(), y = f.type === 'pendant' ? (f.h || 1900) / 1000 : H - .02;
      if (f.type === 'pendant'){
        g.add(rod([0, y + .2, 0], [0, H, 0], .003, '#222'));
        g.add(lathe([[0, 0], [.17, 0], [.14, .14], [.04, .22], [.01, .23]], mat('#e9e4da', {roughness: .5, side: THREE.DoubleSide}), 0, y, 0, 40));
      } else {
        g.add(cyl(.22, .22, .02, mat('#ffffff', {emissive: '#fff6e5', emissiveIntensity: .25}), 0, y - .02, 0, 40));
      }
      const p = new THREE.PointLight(0xffd9a8, 0, 9, 1.3); p.position.y = y - .05; g.add(p); lightsNight.push(p);
      g.traverse(o => { if (o.isMesh){ o.castShadow = false; o.receiveShadow = false; } });
      g.position.set(wx(f.cx), 0, wz(f.cy)); lamps.add(g); continue;
    }
    if (f.type === 'hood'){
      const g = new THREE.Group(), st = mat('#b9c0c4', {metalness: .8, roughness: .3}), w = f.w / 1000, d = f.d / 1000;
      g.add(box(w, .08, d, st, 0, 1.62, 0), box(.26, H - 1.7, .26, st, 0, 1.7, -d / 2 + .13));
      g.position.set(wx(f.cx), 0, wz(f.cy)); g.rotation.y = -f.rot * Math.PI / 180;
      furn.add(g); continue;
    }
    try { furn.add(buildFurniture(f)); } catch (e){ console.warn('model', f.type, e); }
  }

  // камера и управление
  const camera = new THREE.PerspectiveCamera(42, W() / Hh(), .05, 200);
  const ctl = new OrbitControls(camera, renderer.domElement);
  ctl.enableDamping = true; ctl.maxPolarAngle = Math.PI * .49; ctl.minDistance = 1.5; ctl.maxDistance = span * 4;
  const fov = f => { camera.fov = f; camera.updateProjectionMatrix(); };
  const home = () => { fov(42); tags.children.forEach(t => t.visible = opts.labels !== false); const k = Math.max(1, 1.5 / camera.aspect); camera.position.set(span * .45 * k, span * .8 * k, span * .62 * k); ctl.target.set(0, 0, 0); ctl.update(); };
  home();

  const state = {night: false, cut: opts.cut !== false};  // по умолчанию стены срезаны: видно мебель
  const apply = () => {
    walls.scale.y = state.cut ? 1.2 / H : 1; setEnv({cut: state.cut ? 1.2 : H});
    lamps.children.forEach(g => g.children.forEach(c => { if (c.isMesh) c.visible = !state.cut; }));
    ceilings.visible = !state.cut;
    hemi.intensity = state.night ? .3 : 1.1; sun.intensity = state.night ? 0 : 2.6;
    lightsNight.forEach(p => p.intensity = state.night ? 5 : 0);
    renderer.toneMappingExposure = state.night ? 1.0 : 1.05;
    scene.background.set(state.night ? '#1d2027' : '#ece9e3');
    host.querySelectorAll('.vbar button[data-k]').forEach(b => b.setAttribute('aria-pressed', String(state[b.dataset.k])));
  };
  apply();
  let api;
  if (opts.toolbar !== false){
    if (!document.getElementById('vcss')){
      const st = document.createElement('style'); st.id = 'vcss';
      st.textContent = `.vbar{position:absolute;top:10px;left:10px;display:flex;gap:6px;z-index:2;flex-wrap:wrap}
.vbar button{font:13px/1.2 system-ui,sans-serif;padding:7px 12px;border:1px solid #cfc8bd;background:#fffdf9;color:#2b2724;border-radius:8px;cursor:pointer;min-height:32px}
.vbar button[aria-pressed=true]{background:#2b2724;color:#fff;border-color:#2b2724}
.vtag{background:#fffdf9;border-radius:12px;padding:3px 9px;box-shadow:0 1px 4px rgba(0,0,0,.15);font:12px system-ui,sans-serif;white-space:nowrap;color:#2b2724}
.vtag b{font-weight:600}`;
      document.head.appendChild(st);
    }
    const bar = document.createElement('div'); bar.className = 'vbar';
    const btn = (label, f, k) => { const b = document.createElement('button'); b.textContent = label;
      if (k){ b.dataset.k = k; b.setAttribute('aria-pressed', String(state[k])); }
      b.onclick = f; bar.appendChild(b); };
    let wi = 0;
    btn('Ночь', () => api.toggleNight(), 'night'); btn('Срез стен', () => api.toggleCut(), 'cut');
    btn('Вид сверху', () => api.home());
    btn('Изнутри', () => { const rs = S.rooms.filter(r => r.area > 6); api.walk((rs[wi++ % rs.length] || {}).id); });
    host.appendChild(bar);
  }
  api = {
    toggleNight(){ state.night = !state.night; apply(); return state.night; },
    toggleCut(){ state.cut = !state.cut; apply(); return state.cut; },
    home,
    look(x, y, h, tx, ty, th){ camera.position.set(wx(x), h, wz(y)); ctl.target.set(wx(tx), th, wz(ty)); ctl.update(); },
    // взгляд человека: из угла комнаты через всю комнату
    walk(id){
      const r = S.rooms.find(r => r.id === id) || S.rooms.find(r => r.type === 'kitchen_living') || S.rooms.find(r => r.type === 'living') || S.rooms[0];
      const inside = ([x, y]) => { let c = false; const P = r.poly;
        for (let i = 0, j = P.length - 1; i < P.length; j = i++){ const [xi, yi] = P[i], [xj, yj] = P[j];
          if ((yi > y) !== (yj > y) && x < (xj - xi) * (y - yi) / (yj - yi) + xi) c = !c; } return c; };
      const soft = new Set(['ceiling', 'pendant', 'rug', 'art', 'curtain', 'mirror', 'tv', 'floatcab', 'hood', 'acwall', 'towelrail']);
      const blocked = ([x, y]) => S.items.some(f => { if (soft.has(f.type)) return false;
        const a = -f.rot * Math.PI / 180, dx = x - f.cx, dy = y - f.cy;
        const lx = dx * Math.cos(a) - dy * Math.sin(a), ly = dx * Math.sin(a) + dy * Math.cos(a);
        return Math.abs(lx) < f.w / 2 + 250 && Math.abs(ly) < f.d / 2 + 250; })
        || S.openings.some(o => o.kind !== 'window' && Math.hypot(x - (o.axis[0][0] + o.axis[1][0]) / 2, y - (o.axis[0][1] + o.axis[1][1]) / 2) < 1300);
      const P = r.poly, cand = [...P, ...P.map((v, i) => { const u = P[(i + 1) % P.length]; return [(v[0] + u[0]) / 2, (v[1] + u[1]) / 2]; })];
      let best = null;
      for (const v of cand){ for (const k of [.85, .75, .65, .5, .35]){
        const c = [r.at[0] + k * (v[0] - r.at[0]), r.at[1] + k * (v[1] - r.at[1])];
        const d = Math.hypot(v[0] - r.at[0], v[1] - r.at[1]) * k;
        if (inside(c) && !blocked(c) && (!best || d > best.d)){ best = {c, d, v}; } } }
      if (!best) return api.home();
      const t = [r.at[0] - .6 * (best.v[0] - r.at[0]), r.at[1] - .6 * (best.v[1] - r.at[1])];
      if (state.cut){ state.cut = false; apply(); }
      fov(68); api.labels(false); api.look(best.c[0], best.c[1], 1.6, t[0], t[1], 1.0);
    },
    labels(on){ tags.children.forEach(t => t.visible = on); },
    getView(){ return {p: camera.position.toArray(), t: ctl.target.toArray(), fov: camera.fov}; },
    setView(v){ camera.position.fromArray(v.p); ctl.target.fromArray(v.t); fov(v.fov); ctl.update(); },
    render(){ renderer.render(scene, camera); labels.render(scene, camera); },
    renderer, scene, camera,
  };
  const ro = new ResizeObserver(() => { camera.aspect = W() / Hh(); camera.updateProjectionMatrix(); renderer.setSize(W(), Hh()); labels.setSize(W(), Hh()); });
  ro.observe(host);
  let alive = true;
  const loop = () => { if (!alive) return; requestAnimationFrame(loop); ctl.update(); api.render(); };
  if (opts.animate !== false) loop(); else api.render();
  api.dispose = () => { alive = false; ro.disconnect(); renderer.dispose(); host.innerHTML = ''; };
  return api;
}
