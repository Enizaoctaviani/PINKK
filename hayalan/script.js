(() => {
  'use strict';

  const W = 1920;
  const H = 1080;
  const TAU = Math.PI * 2;
  const TARGET_FPS = 30;
  const FRAME_INTERVAL = 1000 / TARGET_FPS;

  const canvas = document.getElementById('scene');
  const ctx = canvas.getContext('2d', { alpha: false });
  if (!ctx) return;
  ctx.imageSmoothingEnabled = true;
  ctx.imageSmoothingQuality = 'high';

  // -------------------------------------------------------------------------
  // deterministic randomness
  // -------------------------------------------------------------------------
  function mulberry32(seed) {
    let a = seed >>> 0;
    return function random() {
      a |= 0;
      a = (a + 0x6D2B79F5) | 0;
      let t = Math.imul(a ^ (a >>> 15), 1 | a);
      t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
      return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
    };
  }
  const rand = mulberry32(0x50A117);
  const randomRange = (a, b) => a + (b - a) * rand();
  const pick = (arr) => arr[(rand() * arr.length) | 0];
  const clamp = (v, a, b) => (v < a ? a : v > b ? b : v);
  const smoothstep = (a, b, x) => {
    const t = clamp((x - a) / (b - a), 0, 1);
    return t * t * (3 - 2 * t);
  };

  // -------------------------------------------------------------------------
  // assets
  // -------------------------------------------------------------------------
  const pad2 = (n) => String(n).padStart(2, '0');
  const assetPaths = {
    sky: 'assets/backgrounds/sky_base.png',
    land: 'assets/backgrounds/landscape_base.png',
    cloudFar: 'assets/clouds/cloud_layer_far.png',
    cloudNear: 'assets/clouds/cloud_layer_near.png',
    canopyBack: 'assets/trees/canopy_back.png',
    canopyMid: 'assets/trees/canopy_mid.png',
    canopyFront: 'assets/trees/canopy_front.png',
    fgLeft: 'assets/flowers/foreground_left.png',
    fgRight: 'assets/flowers/foreground_right.png',
    petals: Array.from({ length: 8 }, (_, i) => `assets/particles/petal_${pad2(i + 1)}.png`),
    butterflies: Array.from({ length: 4 }, (_, i) => `assets/particles/butterfly_${pad2(i + 1)}.png`),
  };

  function loadImage(src) {
    return new Promise((resolve) => {
      const img = new Image();
      img.decoding = 'async';
      img.onload = () => {
        if (img.decode) {
          img.decode().then(() => resolve(img)).catch(() => resolve(img));
        } else {
          resolve(img);
        }
      };
      img.onerror = () => {
        console.warn('[Pink Serenity] Missing asset:', src);
        resolve(null);
      };
      img.src = src;
    });
  }

  async function loadAll() {
    const keys = Object.keys(assetPaths);
    const entries = await Promise.all(keys.map(async (key) => {
      const value = assetPaths[key];
      if (Array.isArray(value)) {
        return [key, await Promise.all(value.map(loadImage))];
      }
      return [key, await loadImage(value)];
    }));
    return Object.fromEntries(entries);
  }

  // -------------------------------------------------------------------------
  // scene layers (positions match the painted assets)
  // -------------------------------------------------------------------------
  const CLOUDS = [
    { key: 'cloudFar', y: 18, x: 60, speed: 3.7 },
    { key: 'cloudNear', y: 14, x: -130, speed: 6.9 },
  ];

  const CANOPY = [
    { key: 'canopyBack', x: 0, y: 10, amp: 0.0046, period: 12.8, phase: 0.2 },
    { key: 'canopyMid', x: 0, y: 10, amp: 0.0066, period: 11.2, phase: 1.1 },
    { key: 'canopyFront', x: 0, y: 10, amp: 0.0088, period: 9.8, phase: 2.3 },
  ];
  const TREE_PIVOT = { x: 250, y: 900 };

  const FOREGROUND = [
    { key: 'fgLeft', x: 0, y: 650, pivotX: 0, pivotY: 1080, amp: 0.0052, period: 8.6, phase: 0.6 },
    { key: 'fgRight', x: 1180, y: 690, pivotX: 1920, pivotY: 1080, amp: 0.0046, period: 9.8, phase: 1.8 },
  ];

  // -------------------------------------------------------------------------
  // petals
  // -------------------------------------------------------------------------
  const PETAL_ZONES = [
    [110, 290], [230, 220], [360, 240], [500, 290], [620, 360],
    [175, 420], [330, 400], [470, 470], [600, 520], [690, 290],
    [60, 500], [420, 330], [540, 380],
  ];
  const petalSlots = [];

  function resetPetal(p, initial) {
    const zone = pick(PETAL_ZONES);
    p.x0 = zone[0] + (rand() + rand() - 1) * 78;
    p.y0 = zone[1] + (rand() + rand() - 1) * 58;
    p.size = randomRange(25, 47) * (rand() < 0.14 ? 1.24 : 1);
    p.sprite = (rand() * 8) | 0;
    p.vx = randomRange(7, 17);
    p.vy = randomRange(14, 29);
    p.swayAmp = randomRange(20, 52);
    p.swayW = randomRange(0.42, 0.92);
    p.swayPh = rand() * TAU;
    p.rot0 = rand() * TAU;
    p.rotSpeed = randomRange(-0.85, 0.85);
    p.flutterW = randomRange(0.7, 1.5);
    p.flutterPh = rand() * TAU;
    p.endY = randomRange(925, 1062);
    p.life = Math.max(16, ((p.endY - p.y0) / p.vy) * randomRange(0.94, 1.24));
    p.alpha = randomRange(0.80, 0.96);
    p.delay = randomRange(2.0, 9.5);
    p.age = initial ? rand() * p.life : -p.delay;
  }

  for (let i = 0; i < 27; i += 1) {
    const p = {};
    resetPetal(p, true);
    petalSlots.push(p);
  }

  function updatePetals(dt) {
    for (let i = 0; i < petalSlots.length; i += 1) {
      const p = petalSlots[i];
      p.age += dt;
      if (p.age > p.life) {
        resetPetal(p, false);
        p.age = -p.delay;
      }
    }
  }

  function drawPetals(t, images) {
    const petals = images.petals || [];
    const wind = 1 + 0.26 * Math.sin(t * 0.11 + 0.4) + 0.07 * Math.sin(t * 0.27 + 1.7);
    for (let i = 0; i < petalSlots.length; i += 1) {
      const p = petalSlots[i];
      if (p.age <= 0) continue;
      const age = p.age;
      const img = petals[p.sprite];
      if (!img) continue;

      const x = p.x0 + p.vx * wind * age
        + p.swayAmp * (Math.sin(p.swayW * age + p.swayPh) - Math.sin(p.swayPh))
        + 10 * Math.sin(age * 0.25 + p.swayPh * 0.7);
      const y = p.y0 + p.vy * age
        + 7 * Math.sin(p.swayW * age * 0.9 + p.swayPh * 1.3)
        - 7 * Math.sin(p.swayPh * 1.3);
      if (y >= p.endY) continue;

      const alpha = p.alpha
        * smoothstep(0, 1.6, age)
        * smoothstep(0, 2.8, p.life - age)
        * smoothstep(0, 24, p.endY - y);
      if (alpha <= 0.01) continue;

      const rot = p.rot0 + p.rotSpeed * age + 0.38 * Math.sin(p.swayW * age * 0.8 + p.swayPh);
      const flip = 0.56 + 0.44 * Math.abs(Math.cos(p.flutterW * age + p.flutterPh));
      const s = p.size;

      ctx.save();
      ctx.translate(x, y);
      ctx.rotate(rot);
      ctx.scale(flip, 1);
      ctx.globalAlpha = alpha;
      ctx.drawImage(img, -s * 0.5, -s * 0.5, s, s);
      ctx.restore();
    }
    ctx.globalAlpha = 1;
  }

  // -------------------------------------------------------------------------
  // butterflies
  // -------------------------------------------------------------------------
  const butterflies = [];

  function wakeButterfly(b, initial) {
    b.sprite = (rand() * 4) | 0;
    b.cx = randomRange(640, 1720);
    b.cy = randomRange(770, 900);
    b.rx = randomRange(115, 235);
    b.ry = randomRange(22, 56);
    b.w = randomRange(0.13, 0.24);
    b.ph = rand() * TAU;
    b.ph2 = rand() * TAU;
    b.life = randomRange(32, 52);
    b.flap = randomRange(4.8, 6.7);
    b.flapPh = rand() * TAU;
    b.size = randomRange(56, 84);
    b.alpha = randomRange(0.78, 0.92);
    b.delay = randomRange(7, 19);
    b.age = initial ? randomRange(4, b.life * 0.7) : 0;
  }

  for (let i = 0; i < 4; i += 1) {
    const b = { active: false, age: 0, delay: 2 + rand() * 15 };
    butterflies.push(b);
  }
  // two butterflies present early, two arrive later
  wakeButterfly(butterflies[0], true);
  wakeButterfly(butterflies[1], true);
  butterflies[0].active = true;
  butterflies[1].active = true;

  function updateButterflies(dt) {
    for (let i = 0; i < butterflies.length; i += 1) {
      const b = butterflies[i];
      if (!b.active) {
        b.delay -= dt;
        if (b.delay <= 0) {
          wakeButterfly(b, false);
          b.active = true;
        }
      } else {
        b.age += dt;
        if (b.age >= b.life) {
          b.active = false;
          b.delay = b.delay;
        }
      }
    }
  }

  function drawButterflies(images) {
    const sprites = images.butterflies || [];
    for (let i = 0; i < butterflies.length; i += 1) {
      const b = butterflies[i];
      if (!b.active) continue;
      const img = sprites[b.sprite];
      if (!img) continue;
      const u = b.age * b.w;
      const x = b.cx + b.rx * Math.sin(u + b.ph) + 32 * Math.sin(2.28 * u + b.ph2);
      const y = b.cy + b.ry * Math.sin(1.72 * u + b.ph * 1.3) + 13 * Math.sin(3.36 * u + b.ph2);
      const dx = b.rx * Math.cos(u + b.ph) + 32 * 2.28 * Math.cos(2.28 * u + b.ph2);
      const dy = b.ry * 1.72 * Math.cos(1.72 * u + b.ph * 1.3) + 13 * 3.36 * Math.cos(3.36 * u + b.ph2);
      const rot = Math.atan2(dy, dx) + Math.PI * 0.5;
      const alpha = b.alpha * smoothstep(0, 2.6, b.age) * smoothstep(0, 3.0, b.life - b.age);
      if (alpha <= 0.01) continue;
      const flap = 0.56 + 0.44 * Math.abs(Math.cos(b.age * b.flap + b.flapPh));
      const dw = b.size * 1.22;
      const dh = dw * (img.naturalHeight / img.naturalWidth);

      ctx.save();
      ctx.translate(x, y);
      ctx.rotate(rot);
      ctx.scale(flap, 1);
      ctx.globalAlpha = alpha;
      ctx.drawImage(img, -dw * 0.5, -dh * 0.5, dw, dh);
      ctx.restore();
    }
    ctx.globalAlpha = 1;
  }

  // -------------------------------------------------------------------------
  // cottage smoke puffs
  // -------------------------------------------------------------------------
  const smokePuffs = [];
  const SMOKE_ORIGIN = { x: 1336, y: 421 };
  let smokeSprite = null;

  function makeSmokeSprite() {
    const c = document.createElement('canvas');
    c.width = 96;
    c.height = 96;
    const g = c.getContext('2d');
    const grad = g.createRadialGradient(48, 48, 2, 48, 48, 46);
    grad.addColorStop(0, 'rgba(255, 246, 235, 0.95)');
    grad.addColorStop(0.38, 'rgba(252, 225, 221, 0.58)');
    grad.addColorStop(0.72, 'rgba(240, 199, 213, 0.22)');
    grad.addColorStop(1, 'rgba(238, 196, 214, 0)');
    g.fillStyle = grad;
    g.fillRect(0, 0, 96, 96);
    return c;
  }

  function setupSmoke() {
    smokeSprite = makeSmokeSprite();
    for (let i = 0; i < 10; i += 1) {
      smokePuffs.push({
        age: rand() * 19,
        life: randomRange(17, 22),
        ph: rand() * TAU,
        drift: randomRange(5.6, 8.0),
        rise: randomRange(10.5, 14.0),
        size0: randomRange(12, 17),
        grow: randomRange(1.8, 2.5),
        sway: randomRange(5, 13),
        alpha: randomRange(0.10, 0.17),
      });
    }
  }

  function updateSmoke(dt) {
    for (let i = 0; i < smokePuffs.length; i += 1) {
      const s = smokePuffs[i];
      s.age += dt;
      if (s.age > s.life) {
        s.age -= s.life;
        s.life = randomRange(17, 22);
        s.ph = rand() * TAU;
        s.drift = randomRange(5.6, 8.0);
        s.rise = randomRange(10.5, 14.0);
        s.size0 = randomRange(12, 17);
        s.grow = randomRange(1.8, 2.5);
        s.sway = randomRange(5, 13);
        s.alpha = randomRange(0.10, 0.17);
      }
    }
  }

  function drawSmoke() {
    if (!smokeSprite) return;
    for (let i = 0; i < smokePuffs.length; i += 1) {
      const s = smokePuffs[i];
      const a = s.alpha
        * smoothstep(0, 3.5, s.age)
        * smoothstep(0, 5.0, s.life - s.age)
        * (1 - 0.35 * (s.age / s.life));
      if (a <= 0.006) continue;
      const x = SMOKE_ORIGIN.x + s.drift * s.age + Math.sin(s.age * 0.42 + s.ph) * s.sway * Math.min(1, s.age / 4);
      const y = SMOKE_ORIGIN.y - s.rise * s.age - 0.16 * s.age * s.age;
      const r = s.size0 + s.grow * s.age;
      ctx.globalAlpha = a;
      ctx.drawImage(smokeSprite, x - r, y - r, r * 2, r * 2);
    }
    ctx.globalAlpha = 1;
  }

  // -------------------------------------------------------------------------
  // sky / clouds / swaying layers
  // -------------------------------------------------------------------------
  function positiveMod(n, m) {
    return ((n % m) + m) % m;
  }

  function drawCloud(img, y, startX, speed, t) {
    if (!img) return;
    const w = img.naturalWidth;
    if (!w) return;
    const phase = positiveMod(startX - speed * t, w);
    const first = phase - w;
    if (first + w > 0) ctx.drawImage(img, first, y);
    if (phase < W) ctx.drawImage(img, phase, y);
    if (phase + w < W) ctx.drawImage(img, phase + w, y);
  }

  function swayAngle(t, amp, period, phase) {
    const gust = 0.72 + 0.24 * Math.sin(t * 0.083 + phase * 0.6) + 0.06 * Math.sin(t * 0.21 + phase);
    return amp * gust * Math.sin((TAU * t) / period + phase);
  }

  function drawSwayLayer(img, x, y, pivotX, pivotY, angle) {
    if (!img) return;
    ctx.save();
    ctx.translate(pivotX, pivotY);
    ctx.rotate(angle);
    ctx.translate(-pivotX, -pivotY);
    ctx.drawImage(img, x, y);
    ctx.restore();
  }

  // -------------------------------------------------------------------------
  // breathing sunset glow (a small, normal-blended canvas sprite)
  // -------------------------------------------------------------------------
  let glowSprite = null;

  function makeGlowSprite() {
    const c = document.createElement('canvas');
    c.width = 640;
    c.height = 400;
    const g = c.getContext('2d');
    const w = c.width;
    const h = c.height;
    g.save();
    g.translate(w * 0.5, h * 0.5);
    g.scale(1, h / w);
    const grad = g.createRadialGradient(0, 0, 0, 0, 0, w * 0.5);
    grad.addColorStop(0, 'rgba(255, 246, 219, 0.76)');
    grad.addColorStop(0.26, 'rgba(255, 229, 192, 0.50)');
    grad.addColorStop(0.54, 'rgba(255, 196, 192, 0.22)');
    grad.addColorStop(0.78, 'rgba(255, 178, 192, 0.06)');
    grad.addColorStop(1, 'rgba(255, 178, 192, 0)');
    g.fillStyle = grad;
    g.fillRect(-w, -h, w * 2, h * 2);
    g.restore();
    return c;
  }

  function setupAmbient() {
    glowSprite = makeGlowSprite();
  }

  function drawSunsetGlow(t) {
    if (!glowSprite) return;
    const pulse = 0.5 + 0.5 * Math.sin((TAU * t) / 22 - 1.45);
    ctx.globalAlpha = 0.46 + 0.26 * pulse;
    ctx.drawImage(glowSprite, 770, 95, 1130, 730);
    ctx.globalAlpha = 1;
  }

  // -------------------------------------------------------------------------
  // rendering
  // -------------------------------------------------------------------------
  function render(t) {
    const images = loaded;
    // 1. sky
    if (images.sky) {
      ctx.drawImage(images.sky, 0, 0, W, H);
    } else {
      ctx.fillStyle = '#f5c9d9';
      ctx.fillRect(0, 0, W, H);
    }

    // 2. drifting sunset clouds (wrapped seamlessly)
    for (let i = 0; i < CLOUDS.length; i += 1) {
      const c = CLOUDS[i];
      drawCloud(images[c.key], c.y, c.x, c.speed, t);
    }

    // 3. soft breathing sunset glow on the sky and clouds
    drawSunsetGlow(t);

    // 4. static landscape (hills, meadow, path, cottage, trunk)
    if (images.land) ctx.drawImage(images.land, 0, 0);

    // 5. chimney smoke
    drawSmoke();

    // 6. cherry blossom canopy, three gently swaying layers
    for (let i = 0; i < CANOPY.length; i += 1) {
      const c = CANOPY[i];
      const ang = swayAngle(t, c.amp, c.period, c.phase);
      drawSwayLayer(images[c.key], c.x, c.y, TREE_PIVOT.x, TREE_PIVOT.y, ang);
    }

    // 7. foreground wildflower clusters
    for (let i = 0; i < FOREGROUND.length; i += 1) {
      const f = FOREGROUND[i];
      const ang = swayAngle(t, f.amp, f.period, f.phase);
      drawSwayLayer(images[f.key], f.x, f.y, f.pivotX, f.pivotY, ang);
    }

    // 8. butterflies and drifting petals
    drawButterflies(images);
    drawPetals(t, images);
  }

  // -------------------------------------------------------------------------
  // timing / lifecycle
  // -------------------------------------------------------------------------
  let loaded = {};
  let booted = false;
  let running = false;
  let playbackPaused = false;
  let rafId = 0;
  let simTime = 0;
  let lastDrawTime = 0;
  let nextFrameTime = 0;
  const reduceMotion = window.matchMedia
    ? window.matchMedia('(prefers-reduced-motion: reduce)')
    : { matches: false };

  function tick(now) {
    if (!running) return;
    rafId = requestAnimationFrame(tick);
    if (!nextFrameTime) {
      lastDrawTime = now;
      nextFrameTime = now + FRAME_INTERVAL;
      return;
    }
    if (now + 0.75 < nextFrameTime) return;
    nextFrameTime += FRAME_INTERVAL;
    if (nextFrameTime <= now) nextFrameTime = now + FRAME_INTERVAL;
    const dt = Math.min(0.09, Math.max(0.008, (now - lastDrawTime) / 1000));
    lastDrawTime = now;
    simTime += dt;
    updateSmoke(dt);
    updatePetals(dt);
    updateButterflies(dt);
    render(simTime);
  }

  function start() {
    if (!booted || running || playbackPaused) return;
    running = true;
    document.body.classList.remove('is-paused');
    if (reduceMotion.matches) {
      render(0);
      return;
    }
    nextFrameTime = 0;
    lastDrawTime = performance.now();
    rafId = requestAnimationFrame(tick);
  }

  function stop() {
    if (!running) return;
    running = false;
    cancelAnimationFrame(rafId);
    document.body.classList.add('is-paused');
  }

  document.addEventListener('visibilitychange', () => {
    if (document.hidden) {
      stop();
    } else {
      start();
    }
  });

  window.addEventListener('pagehide', stop);
  window.addEventListener('pageshow', () => {
    if (!document.hidden) start();
  });

  // Lively invokes this global hook when "--pause-event true" is set in LivelyInfo.json.
  function livelyPlaybackChanged(data) {
    let detail = data;
    if (typeof detail === 'string') {
      try {
        detail = JSON.parse(detail);
      } catch (err) {
        detail = null;
      }
    }
    const paused = typeof detail === 'boolean'
      ? !detail
      : Boolean(detail && (detail.IsPaused ?? detail.isPaused ?? detail.paused));
    playbackPaused = paused;
    if (paused) {
      stop();
      document.body.classList.add('is-paused');
    } else if (!document.hidden) {
      start();
    }
  }
  window.livelyWallpaperPlaybackChanged = livelyPlaybackChanged;
  window.addEventListener('livelyWallpaperPlaybackChanged', (event) => {
    livelyPlaybackChanged(event.detail);
  });

  if (reduceMotion && reduceMotion.addEventListener) {
    reduceMotion.addEventListener('change', () => {
      const wasRunning = running;
      stop();
      if (wasRunning && !document.hidden) start();
    });
  }

  async function boot() {
    loaded = await loadAll();
    setupSmoke();
    setupAmbient();
    booted = true;
    simTime = 0;
    render(0);
    document.body.classList.add('is-ready');
    if (!document.hidden) start();
  }

  boot().catch((err) => {
    console.error('[Pink Serenity] Failed to start:', err);
    booted = true;
    setupSmoke();
    setupAmbient();
    render(0);
    document.body.classList.add('is-ready');
    if (!document.hidden) start();
  });
})();
