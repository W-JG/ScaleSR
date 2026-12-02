// ScaleSR project page. On wide screens the page plays as a series of one-screen sections, each driven by the
// scroll and settling on section boundaries. On narrow screens (phones, tablets upright) the page scrolls freely and
// each section plays as it comes into view. With reduced motion the layout is static. Requires GSAP and
// ScrollTrigger (loaded before this file).
(() => {
  const qs = (selector, root = document) => root.querySelector(selector);
  const qsa = (selector, root = document) => [...root.querySelectorAll(selector)];
  const px = (element, property) => parseFloat(getComputedStyle(element)[property]) || 0;

  // ---------- BibTeX ----------
  const copy = qs('#copy-bibtex');
  copy?.addEventListener('click', async () => {
    try {
      await navigator.clipboard.writeText(qs('#bibtex-text').textContent);
      copy.textContent = 'Copied';
    } catch {
      copy.textContent = 'Select the text to copy';
    }
    setTimeout(() => { copy.textContent = 'Copy BibTeX'; }, 1800);
  });

  // ---------- typography: no word alone on the last line; image sizes never break ----------
  function glueLastWords(element) {
    const walker = document.createTreeWalker(element, NodeFilter.SHOW_TEXT);
    let last = null;
    while (walker.nextNode()) if (walker.currentNode.nodeValue.trim()) last = walker.currentNode;
    if (last) last.nodeValue = last.nodeValue.replace(/ (\S+\s*)$/, ' $1');
  }
  qsa('main p, main li, main figcaption, main h2, .title-text, .claim-text').forEach(glueLastWords);
  const texts = document.createTreeWalker(document.body, NodeFilter.SHOW_TEXT);
  while (texts.nextNode()) {
    const node = texts.currentNode;
    if (/\d ×/.test(node.nodeValue)) node.nodeValue = node.nodeValue.replace(/(\d) × (\d)/g, '$1 × $2');
  }

  // ---------- stages: zoomable images (hero and 10K tour) ----------
  const boxOf = (detail) => {
    const [x0, y0, x1, y1] = detail.dataset.box.split(/\s+/).map(Number);
    const size = Number(detail.dataset.size);
    return [x0 / size, y0 / size, x1 / size, y1 / size];
  };

  function placeDetails(world) {
    qsa('.detail', world).forEach((detail) => {
      const [x0, y0, x1, y1] = boxOf(detail);
      Object.assign(detail.style, {
        left: `${x0 * 100}%`, top: `${y0 * 100}%`, width: `${(x1 - x0) * 100}%`, height: `${(y1 - y0) * 100}%`,
      });
    });
  }

  // The whole image is a square with equal margins above and below. On wide screens it leaves room on both sides for
  // the notes; on narrow screens the notes are hidden and the image takes nearly the whole width.
  function sizeWorld(stage, world) {
    const share = window.matchMedia('(min-width: 900px)').matches ? 0.56 : 0.94;
    const side = Math.round(Math.min(stage.clientHeight * 0.86, stage.clientWidth * share));
    world.style.width = `${side}px`;
    world.style.height = `${side}px`;
    stage.style.setProperty('--square', `${side}px`);
  }

  // Transform that shows `box` (fractions of the world) covering the stage, or the whole world centred.
  function camera(stage, world, box) {
    const W = stage.clientWidth;
    const H = stage.clientHeight;
    const S = world.offsetWidth;
    if (!box) return { x: (W - S) / 2, y: (H - S) / 2, scale: 1 };
    const bw = (box[2] - box[0]) * S;
    const bh = (box[3] - box[1]) * S;
    const scale = Math.max(W / bw, H / bh);
    const cx = ((box[0] + box[2]) / 2) * S;
    const cy = ((box[1] + box[3]) / 2) * S;
    return { x: W / 2 - cx * scale, y: H / 2 - cy * scale, scale };
  }

  // Minimap frame and pixel readout follow the camera; the widget hides when the whole image is in view.
  function updateHud(stage, world) {
    const scale = gsap.getProperty(world, 'scale');
    const x = gsap.getProperty(world, 'x');
    const y = gsap.getProperty(world, 'y');
    const side = world.offsetWidth * scale;
    if (!side) return;
    const x0 = Math.max(0, -x / side);
    const y0 = Math.max(0, -y / side);
    const x1 = Math.min(1, (stage.clientWidth - x) / side);
    const y1 = Math.min(1, (stage.clientHeight - y) / side);
    Object.assign(qs('.minimap-frame', stage).style, {
      left: `${x0 * 100}%`, top: `${y0 * 100}%`, width: `${(x1 - x0) * 100}%`, height: `${(y1 - y0) * 100}%`,
    });
    const readout = qs('.readout', stage);
    const size = Number(readout.dataset.size);
    qs('.readout-value', readout).textContent =
      `${Math.round((x1 - x0) * size)} × ${Math.round((y1 - y0) * size)} px`;
    stage.classList.toggle('is-whole', x1 - x0 > 0.999 && y1 - y0 > 0.999);
  }

  const setK = (world) => {
    world.style.setProperty('--k', gsap.getProperty(world, 'scale'));
    updateHud(world.parentElement, world);
  };

  function view(world, cam) {
    gsap.set(world, { x: cam.x, y: cam.y, scale: cam.scale, transformOrigin: '0 0' });
    setK(world);
  }

  const heroStage = qs('#hero-stage');
  const heroWorld = qs('#hero-world');
  const heroDetail = qs('.detail', heroWorld);
  const tourStage = qs('.tour-stage');
  const tourWorld = qs('#tour-world');
  placeDetails(heroWorld);
  placeDetails(tourWorld);

  const heroClose = () => camera(heroStage, heroWorld, boxOf(heroDetail));
  const heroWhole = () => camera(heroStage, heroWorld, null);
  const tourWhole = () => camera(tourStage, tourWorld, null);

  function layoutStatic() {
    sizeWorld(heroStage, heroWorld);
    sizeWorld(tourStage, tourWorld);
    view(heroWorld, heroClose());
    view(tourWorld, tourWhole());
  }

  if (typeof gsap === 'undefined' || typeof ScrollTrigger === 'undefined') return;
  gsap.registerPlugin(ScrollTrigger);
  // On phones the address bar shows and hides while scrolling; that changes only the height and needs no new layout.
  ScrollTrigger.config({ ignoreMobileResize: true });

  const root = document.documentElement;
  layoutStatic();
  heroDetail.classList.add('is-comparing', 'autoplay');
  window.addEventListener('resize', () => {
    if (!root.classList.contains('motion') && !root.classList.contains('motion-narrow')) layoutStatic();
  });
  ScrollTrigger.addEventListener('refreshInit', () => {
    sizeWorld(heroStage, heroWorld);
    sizeWorld(tourStage, tourWorld);
  });

  // ---------- reading progress ----------
  const bar = qs('.progress');
  ScrollTrigger.create({ start: 0, end: 'max', onUpdate: (self) => gsap.set(bar, { scaleX: self.progress }) });

  // ---------- spotlight stories: the camera moves to each panel and enlarges it ----------
  // `narrow`: the figure stays at the top of a phone screen above the sentences, so it takes at most 44% of the
  // screen height, and the camera may enlarge a panel more, since the whole figure is small there.
  function storyCamera(story, narrow = false) {
    const frame = qs('.spot-frame', story);
    const world = qs('.spot-world', story);
    const ratio = Number(story.dataset.ratio);
    const scene = story.closest('.scene') || story;
    const head = qs('.chapter-head', scene);
    const list = qs('.story-steps', story);
    const items = qsa('li', list);
    // The whole section (heading, figure, sentence) fits in one screen.
    const reserve = () => (head ? head.offsetHeight + px(story, 'marginTop') : 0)
      + px(list, 'marginTop') + list.offsetHeight + px(scene, 'paddingTop') + px(scene, 'paddingBottom') + 24;
    const geometry = () => {
      const W = frame.clientWidth;
      const imgH = W / ratio;
      const H = narrow ? Math.min(imgH * 2.4, window.innerHeight * 0.44, W * 0.95)
        : Math.min(Math.max(240, window.innerHeight - reserve()), imgH * 1.5);
      return { W, H, imgW: W, imgH };
    };
    const layout = () => {
      list.style.minHeight = '';
      if (!narrow) list.style.minHeight = `${Math.max(...items.map((item) => item.offsetHeight))}px`;
      const g = geometry();
      frame.style.height = `${g.H}px`;
      world.style.width = `${g.imgW}px`;
      world.style.height = `${g.imgH}px`;
    };
    const at = (rect) => {
      const g = geometry();
      const base = Math.min(1, g.H / g.imgH);
      if (!rect) return { x: (g.W - g.imgW * base) / 2, y: (g.H - g.imgH * base) / 2, scale: base };
      const [l, t, w, h] = rect.map((v) => v / 100);
      const scale = Math.max(base, Math.min(0.94 * g.W / (w * g.imgW), 0.94 * g.H / (h * g.imgH), base * (narrow ? 3.2 : 1.8)));
      const sw = g.imgW * scale;
      const sh = g.imgH * scale;
      let x = g.W / 2 - (l + w / 2) * g.imgW * scale;
      let y = g.H / 2 - (t + h / 2) * g.imgH * scale;
      x = sw >= g.W ? Math.min(0, Math.max(g.W - sw, x)) : (g.W - sw) / 2;
      y = sh >= g.H ? Math.min(0, Math.max(g.H - sh, y)) : (g.H - sh) / 2;
      return { x, y, scale };
    };
    const reset = () => {
      list.style.minHeight = '';
      frame.style.height = '';
      world.style.width = '';
      world.style.height = '';
    };
    return { frame, world, list, scene, layout, at, reset };
  }

  // ---------- shared by the wide and the narrow motion ----------

  // The input / ScaleSR sweep of the hero plays only while the camera is close on its detail.
  const heroTags = qsa('.tag', heroStage);
  let heroClosed = true;
  function heroCloseUp(close) {
    if (close === heroClosed) return;
    heroClosed = close;
    heroDetail.classList.toggle('autoplay', close);
    heroDetail.classList.toggle('is-comparing', close);
    gsap.to(heroTags, { opacity: close ? 1 : 0, duration: 0.3, overwrite: true });
  }

  // A counter writes its text whenever GSAP sets its value, including the silent renders of a refresh (a resize),
  // which skip onUpdate callbacks and used to leave "0.0x" on screen.
  const counter = (element) => ({
    shown: Number(element.dataset.count),
    get value() { return this.shown; },
    set value(v) { this.shown = v; element.textContent = `${v.toFixed(1)}${element.dataset.suffix}`; },
  });
  const resetCounters = () => qsa('[data-count]').forEach((element) => {
    element.textContent = `${Number(element.dataset.count).toFixed(1)}${element.dataset.suffix}`;
  });

  // Entrance animations replay every time their section is entered, from above or from below.
  const replayOnEnter = (trigger, timeline) => ScrollTrigger.create({
    trigger, start: 'top 75%', end: 'bottom 25%',
    onEnter: () => timeline.restart(), onEnterBack: () => timeline.restart(),
  });

  // Results table: rows settle in, ScaleSR last.
  const settleRows = () => qsa('table.results').filter((table) => !table.closest('.sequence')).forEach((table) => {
    const rows = gsap.timeline({ paused: true })
      .fromTo(qsa('tbody tr', table), { opacity: 0, y: 14 }, { opacity: 1, y: 0, duration: 0.4, stagger: 0.04, ease: 'power2.out' });
    replayOnEnter(table.closest('.scene') || table, rows);
  });

  const mm = gsap.matchMedia();
  mm.add('(min-width: 900px) and (prefers-reduced-motion: no-preference)', () => {
    document.documentElement.classList.add('motion');

    // Hero and key results, one continuous shot: the input / ScaleSR sweep plays on its own; scrolling pulls the
    // camera back to the whole 4K image with its sentence on both sides; then the image moves aside to become the
    // figure of the key results, the 512 x 512 fine-tuning patch is drawn on it, and the three numbers drop in.
    const claims = qs('#claims');
    heroStage.append(claims);
    const claimsSpot = () => {
      const stage = heroStage.getBoundingClientRect();
      const figure = qs('.claims-image', claims).getBoundingClientRect();
      return { x: figure.left - stage.left, y: figure.top - stage.top, scale: figure.width / heroWorld.offsetWidth };
    };
    const patchRects = qsa('.patch rect', claims);
    const nine = qs('[data-count]', claims);
    const nineState = counter(nine);
    view(heroWorld, heroClose());
    const heroNotes = qsa('.stage-note', heroStage);
    gsap.timeline({
      scrollTrigger: {
        trigger: heroStage, start: 'top top', end: '+=400%', pin: true, scrub: 0.7, invalidateOnRefresh: true,
        onUpdate: (self) => heroCloseUp(self.progress < 0.012),
      },
    })
      .fromTo(heroWorld,
        { x: () => heroClose().x, y: () => heroClose().y, scale: () => heroClose().scale },
        { x: () => heroWhole().x, y: () => heroWhole().y, scale: () => heroWhole().scale,
          duration: 1, ease: 'power2.inOut', onUpdate: () => setK(heroWorld) })
      .fromTo(heroNotes, { opacity: 0, y: 18 }, { opacity: 1, y: 0, duration: 0.2 }, 0.85)
      .to(heroNotes, { opacity: 0, duration: 0.2 }, 1.4)
      .to(heroWorld, { x: () => claimsSpot().x, y: () => claimsSpot().y, scale: () => claimsSpot().scale,
        duration: 0.8, ease: 'power2.inOut', onUpdate: () => setK(heroWorld) }, 1.45)
      .fromTo(qs('.chapter-head', claims), { opacity: 0, y: -16 }, { opacity: 1, y: 0, duration: 0.3 }, 1.9)
      .fromTo(qsa('.claim-list li', claims), { opacity: 0, y: -28 },
        { opacity: 1, y: 0, duration: 0.35, stagger: 0.15, ease: 'power3.out' }, 2.25)
      .fromTo(nineState, { value: 0 }, { value: Number(nine.dataset.count), duration: 0.5, ease: 'power2.out' }, 2.25)
      .fromTo(patchRects, { strokeDasharray: 1, strokeDashoffset: 1 }, { strokeDashoffset: 0, duration: 0.35 }, 2.3)
      .fromTo(patchRects[0], { fillOpacity: 0 }, { fillOpacity: 1, duration: 0.15 }, 2.6)
      .fromTo(qs('.patch-label', claims), { opacity: 0, y: 8 }, { opacity: 1, y: 0, duration: 0.2 }, 2.6)
      .to({}, { duration: 0.45 });

    // Stories over Fig. 1 and Fig. 2.
    const cameras = qsa('.story').map((story) => storyCamera(story));
    const relayout = () => cameras.forEach((camera) => camera.layout());
    ScrollTrigger.addEventListener('refreshInit', relayout);
    qsa('.story').forEach((story, index) => {
      const { world, scene, layout, at } = cameras[index];
      const spot = qs('.spot', story);
      const steps = qsa('.story-steps li', story);
      const rects = steps.map((step) => step.dataset.rect.split(/\s+/).map(Number));
      const setZoom = () => world.style.setProperty('--zk', gsap.getProperty(world, 'scale'));
      layout();
      const start = at(null);
      gsap.set(world, { x: start.x, y: start.y, scale: start.scale, transformOrigin: '0 0' });
      setZoom();
      gsap.set(spot, { left: '0%', top: '0%', width: '100%', height: '100%' });
      steps.forEach((step, i) => step.classList.toggle('is-active', i === 0));
      // Each step: the camera and the window move (1), then rest (0.7); the sentence follows the camera's own time.
      const segment = 1.7;
      const timeline = gsap.timeline({
        onUpdate() {
          const active = Math.max(0, Math.min(steps.length - 1, Math.floor((this.time() - 0.5) / segment)));
          steps.forEach((step, i) => step.classList.toggle('is-active', i === active));
        },
        scrollTrigger: {
          trigger: scene, start: 'top top', end: `+=${steps.length * 60 + 40}%`,
          pin: true, scrub: 0.6, invalidateOnRefresh: true,
        },
      });
      rects.forEach((rect) => {
        timeline
          .to(spot, { left: `${rect[0]}%`, top: `${rect[1]}%`, width: `${rect[2]}%`, height: `${rect[3]}%`,
            duration: 1, ease: 'power3.inOut' })
          .to(world, { x: () => at(rect).x, y: () => at(rect).y, scale: () => at(rect).scale,
            duration: 1, ease: 'power3.inOut', onUpdate: setZoom }, '<')
          .to({}, { duration: segment - 1 });
      });
      timeline
        .to(spot, { left: '0%', top: '0%', width: '100%', height: '100%', duration: 1, ease: 'power3.inOut' })
        .to(world, { x: () => at(null).x, y: () => at(null).y, scale: () => at(null).scale,
          duration: 1, ease: 'power3.inOut', onUpdate: setZoom }, '<');
    });

    // Visual comparisons slide past; the ScaleSR patch lights up when a comparison reaches the centre.
    const track = qs('.gallery-track');
    const shots = qsa('.gallery figure');
    const travel = () => Math.max(0, track.scrollWidth - document.documentElement.clientWidth);
    const focus = () => shots.forEach((shot) => {
      const box = shot.getBoundingClientRect();
      shot.classList.toggle('is-focus', Math.abs(box.left + box.width / 2 - window.innerWidth / 2) < box.width * 0.2);
    });
    gsap.to(track, {
      x: () => -travel(),
      ease: 'none',
      onUpdate: focus,
      scrollTrigger: {
        trigger: qs('#gallery').closest('.scene'), start: 'top top', end: () => `+=${Math.round(travel() * 0.45)}`,
        pin: true, scrub: 0.6, invalidateOnRefresh: true, onUpdate: focus, onToggle: focus,
      },
    });

    settleRows();

    // Sequences: one figure (or table) replaces the other under the heading; the matching sentence lights up.
    qsa('.sequence').forEach((sequence) => {
      const items = qsa('.sequence-item', sequence);
      const lines = qsa('.sequence-text li', sequence);
      gsap.set(items[0], { opacity: 1 });
      lines.forEach((line, i) => line.classList.toggle('is-active', i === 0));
      const timeline = gsap.timeline({
        onUpdate() {
          const active = Math.max(0, Math.min(items.length - 1, Math.floor(this.time() - 0.15)));
          lines.forEach((line, i) => line.classList.toggle('is-active', i === active));
        },
        scrollTrigger: {
          trigger: sequence.closest('.scene'), start: 'top top', end: `+=${items.length * 65}%`, pin: true, scrub: 0.6,
        },
      });
      items.forEach((item, i) => {
        if (i === 0) return;
        timeline.to(items[i - 1], { opacity: 0, scale: 0.97, duration: 0.3 }, i)
          .fromTo(item, { opacity: 0, scale: 1.03 }, { opacity: 1, scale: 1, duration: 0.3 }, i + 0.3);
        const rows = qsa('tbody tr', item);
        if (rows.length) timeline.from(rows, { opacity: 0, y: 12, duration: 0.15, stagger: 0.06 }, i + 0.45);
      });
      timeline.to({}, { duration: 0.6 });
    });

    // 10K tour: opens on the whole image with its sentence, dives into three regions (at each, the input wipes
    // away to the ScaleSR result), and ends on the whole image again.
    view(tourWorld, tourWhole());
    const tourTags = qsa('.tag', tourStage);
    const tourNotes = qsa('.stage-note', tourStage);
    gsap.set(tourTags, { opacity: 0 });
    gsap.set(tourNotes, { opacity: 1 });
    const tour = gsap.timeline({
      scrollTrigger: { trigger: tourStage, start: 'top top', end: '+=490%', pin: true, scrub: 0.7, invalidateOnRefresh: true },
    });
    tour.to({}, { duration: 0.4 }).to(tourNotes, { opacity: 0, duration: 0.2 });
    qsa('.detail', tourWorld).forEach((detail) => {
      const close = () => camera(tourStage, tourWorld, boxOf(detail));
      const lq = qs('.detail-lq', detail);
      const wipe = qs('.wipe', detail);
      tour.to(tourWorld, { x: () => close().x, y: () => close().y, scale: () => close().scale,
        duration: 1, ease: 'power2.inOut', onUpdate: () => setK(tourWorld) })
        .set(detail, { '--split': '100%' })
        .to([lq, wipe, ...tourTags], { opacity: 1, duration: 0.15 })
        .to(detail, { '--split': '0%', duration: 1, ease: 'none' })
        .to([lq, wipe, ...tourTags], { opacity: 0, duration: 0.15 })
        .to({}, { duration: 0.35 })
        .to(tourWorld, { x: () => tourWhole().x, y: () => tourWhole().y, scale: () => tourWhole().scale,
          duration: 1, ease: 'power2.inOut', onUpdate: () => setK(tourWorld) });
    });
    tour.to(tourNotes, { opacity: 1, duration: 0.2 }).to({}, { duration: 0.4 });

    // Sections: inside a section the scroll drives its animation; stopped between two sections, the page settles
    // on the next one in the scroll direction (or back, if it has barely moved).
    const marks = qsa('.scene').filter((scene) => !scene.closest('.stage'))
      .map((scene) => ScrollTrigger.create({ trigger: scene, start: 'top top' }));
    const settle = ScrollTrigger.create({
      start: 0,
      end: 'max',
      snap: {
        snapTo() {
          const max = settle.end;
          const y = window.scrollY;
          const pins = ScrollTrigger.getAll().filter((t) => t.pin);
          if (!max || pins.some((t) => y > t.start + 4 && y < t.end - 4)) return y / max;
          const points = [0, max, ...pins.flatMap((t) => [t.start, t.end]), ...marks.map((t) => t.start)]
            .filter((p) => p >= 0 && p <= max).sort((a, b) => a - b);
          let a = 0;
          let b = max;
          for (const p of points) {
            if (p <= y) a = p;
            else { b = p; break; }
          }
          if (y - a < 4 || b - y < 4 || b <= a) return y / max;
          const passed = (y - a) / (b - a);
          const target = settle.direction >= 0 ? (passed > 0.12 ? b : a) : (passed < 0.88 ? a : b);
          return target / max;
        },
        duration: { min: 0.35, max: 0.9 },
        delay: 0.1,
        ease: 'power2.inOut',
        inertia: false,
      },
    });

    return () => {
      document.documentElement.classList.remove('motion');
      qs('#hero').after(claims);
      ScrollTrigger.removeEventListener('refreshInit', relayout);
      cameras.forEach((camera) => camera.reset());
      resetCounters();
      layoutStatic();
      heroCloseUp(true);
    };
  });

  // ---------- narrow screens: the page scrolls freely, and each section plays as it comes into view ----------
  // No section is pinned and the page never settles on its own: on phones both fight the finger and the address bar.
  mm.add('(max-width: 899px) and (prefers-reduced-motion: no-preference)', (context) => {
    root.classList.add('motion-narrow');
    const listeners = [];
    const listen = (type, callback) => {
      ScrollTrigger.addEventListener(type, callback);
      listeners.push([type, callback]);
    };

    // Hero: the input / ScaleSR sweep plays on its own; scrolling down to the image pulls the camera back to the
    // whole 4K image, and the 512 x 512 fine-tuning patch is drawn on it, so the key results below need no figure.
    const claimsFigure = qs('.claims-image');
    const patch = qs('.patch', claimsFigure);
    const patchLabel = qs('.patch-label', claimsFigure);
    heroWorld.append(patch, patchLabel);
    const patchRects = qsa('rect', patch);
    view(heroWorld, heroClose());
    gsap.timeline({
      scrollTrigger: {
        trigger: heroStage, start: 0, end: 'top top', scrub: 0.5, invalidateOnRefresh: true,
        onUpdate: (self) => heroCloseUp(self.progress < 0.012),
      },
    })
      .fromTo(heroWorld,
        { x: () => heroClose().x, y: () => heroClose().y, scale: () => heroClose().scale },
        { x: () => heroWhole().x, y: () => heroWhole().y, scale: () => heroWhole().scale,
          duration: 1, ease: 'power2.inOut', onUpdate: () => setK(heroWorld) })
      .fromTo(patchRects, { strokeDasharray: 1, strokeDashoffset: 1 }, { strokeDashoffset: 0, duration: 0.3 }, 0.9)
      .fromTo(patchRects[0], { fillOpacity: 0 }, { fillOpacity: 1, duration: 0.15 }, 1.1)
      .fromTo(patchLabel, { opacity: 0, y: 8 }, { opacity: 1, y: 0, duration: 0.2 }, 1.1);

    // Key results: the numbers drop in, and the speed-up counts up.
    const claimList = qs('.claim-list');
    const speed = qs('[data-count]', claimList);
    const speedState = counter(speed);
    replayOnEnter(claimList, gsap.timeline({ paused: true })
      .fromTo(qsa('li', claimList), { opacity: 0, y: -24 }, { opacity: 1, y: 0, duration: 0.45, stagger: 0.15, ease: 'power3.out' })
      .fromTo(speedState, { value: 0 }, { value: Number(speed.dataset.count), duration: 0.7, ease: 'power2.out' }, 0.15));

    // Stories over Fig. 1 and Fig. 2: the figure stays at the top of the screen, and as each sentence passes the
    // middle of the screen the camera moves to its panel; past the last sentence it returns to the whole figure.
    const stories = qsa('.story').map((story, index) => {
      const camera = storyCamera(story, true);
      const { world, list, at } = camera;
      const spot = qs('.spot', story);
      const steps = qsa('li', list);
      const rects = steps.map((step) => step.dataset.rect.split(/\s+/).map(Number));
      const setZoom = () => world.style.setProperty('--zk', gsap.getProperty(world, 'scale'));
      let current = -1;
      const go = context.add(`story${index}`, (step, instant) => {
        current = step;
        steps.forEach((item, i) => item.classList.toggle('is-active', i === step));
        list.classList.toggle('has-active', step >= 0);
        const rect = rects[step];
        const cam = at(rect);
        const box = rect ? { left: `${rect[0]}%`, top: `${rect[1]}%`, width: `${rect[2]}%`, height: `${rect[3]}%` }
          : { left: '0%', top: '0%', width: '100%', height: '100%' };
        if (instant) {
          gsap.set(world, { x: cam.x, y: cam.y, scale: cam.scale, transformOrigin: '0 0' });
          gsap.set(spot, box);
          setZoom();
          return;
        }
        gsap.to(world, { x: cam.x, y: cam.y, scale: cam.scale, duration: 0.9, ease: 'power3.inOut', overwrite: true,
          onUpdate: setZoom });
        gsap.to(spot, { ...box, duration: 0.9, ease: 'power3.inOut', overwrite: true });
      });
      camera.layout();
      go(-1, true);
      steps.forEach((step, i) => ScrollTrigger.create({
        trigger: step, start: 'top 62%', end: 'bottom 62%',
        onEnter: () => go(i), onEnterBack: () => go(i),
        onLeave: () => { if (i === steps.length - 1) go(-1); },
        onLeaveBack: () => { if (i === 0) go(-1); },
      }));
      return { camera, go, current: () => current };
    });
    listen('refreshInit', () => stories.forEach(({ camera }) => camera.layout()));
    listen('refresh', () => stories.forEach(({ go, current }) => go(current(), true)));

    // Visual comparisons: each strip is shown at a readable height and can be swiped sideways; once on screen, it
    // slides from the input to ScaleSR by itself (a touch stops it). The ScaleSR patch lights up while in view.
    const glides = [];
    const panes = qsa('.gallery .shot').map((shot) => {
      const pane = document.createElement('div');
      pane.className = 'shot-pane';
      shot.before(pane);
      pane.append(shot);
      const figure = pane.closest('figure');
      const mark = qs('.mark-ours', shot);
      const focus = () => {
        const box = pane.getBoundingClientRect();
        const patchBox = mark.getBoundingClientRect();
        figure.classList.toggle('is-focus', patchBox.left >= box.left - 1 && patchBox.right <= box.right + 1);
      };
      pane.addEventListener('scroll', focus, { passive: true });
      const glide = { x: 0 };
      glides.push(glide);
      const stop = () => gsap.killTweensOf(glide);
      pane.addEventListener('touchstart', stop, { passive: true });
      pane.addEventListener('pointerdown', stop, { passive: true });
      ScrollTrigger.create({
        trigger: pane, start: 'top 70%', once: true,
        onEnter: () => {
          glide.x = pane.scrollLeft;
          gsap.to(glide, { x: pane.scrollWidth - pane.clientWidth, duration: 2.6, delay: 0.3, ease: 'power2.inOut',
            onUpdate: () => { pane.scrollLeft = glide.x; } });
        },
      });
      return pane;
    });

    settleRows();

    // Sequences: the figure (or table) stays at the top of the screen and changes as each sentence passes the middle.
    qsa('.sequence').forEach((sequence) => {
      const items = qsa('.sequence-item', sequence);
      const lines = qsa('.sequence-text li', sequence);
      const show = (index) => {
        items.forEach((item, i) => item.classList.toggle('is-active', i === index));
        lines.forEach((line, i) => line.classList.toggle('is-active', i === index));
      };
      show(0);
      lines.forEach((line, i) => ScrollTrigger.create({
        trigger: line, start: 'top 62%', end: 'bottom 62%', onToggle: (self) => { if (self.isActive) show(i); },
      }));
    });

    // 10K tour: while the image is on screen, the camera dives into the three regions in turn (at each, the input
    // wipes away to the ScaleSR result) and returns to the whole image, again and again.
    view(tourWorld, tourWhole());
    const tourTags = qsa('.tag', tourStage);
    const tour = gsap.timeline({ paused: true, repeat: -1, repeatDelay: 1.2 });
    tour.to({}, { duration: 0.8 });
    qsa('.detail', tourWorld).forEach((detail) => {
      const close = () => camera(tourStage, tourWorld, boxOf(detail));
      const lq = qs('.detail-lq', detail);
      const wipe = qs('.wipe', detail);
      tour.to(tourWorld, { x: () => close().x, y: () => close().y, scale: () => close().scale,
        duration: 1.4, ease: 'power2.inOut', onUpdate: () => setK(tourWorld) })
        .set(detail, { '--split': '100%' })
        .to([lq, wipe, ...tourTags], { opacity: 1, duration: 0.25 })
        .to(detail, { '--split': '0%', duration: 2, ease: 'power1.inOut' })
        .to({}, { duration: 0.5 })
        .to([lq, wipe, ...tourTags], { opacity: 0, duration: 0.25 })
        .to(tourWorld, { x: () => tourWhole().x, y: () => tourWhole().y, scale: () => tourWhole().scale,
          duration: 1.2, ease: 'power2.inOut', onUpdate: () => setK(tourWorld) })
        .to({}, { duration: 0.4 });
    });
    const tourTrigger = ScrollTrigger.create({
      trigger: tourStage, start: 'top 65%', end: 'bottom 35%',
      onToggle: (self) => (self.isActive ? tour.restart() : tour.pause()),
    });
    listen('refresh', () => {
      tour.pause(0).invalidate();
      view(tourWorld, tourWhole());
      if (tourTrigger.isActive) tour.restart();
    });

    return () => {
      root.classList.remove('motion-narrow');
      listeners.forEach(([type, callback]) => ScrollTrigger.removeEventListener(type, callback));
      claimsFigure.append(patch, patchLabel);
      gsap.killTweensOf(glides);
      panes.forEach((pane) => {
        pane.before(pane.firstElementChild);
        pane.remove();
      });
      qsa('.gallery figure').forEach((figure) => figure.classList.remove('is-focus'));
      qsa('.story-steps, .story-steps li, .sequence-item, .sequence-text li')
        .forEach((element) => element.classList.remove('is-active', 'has-active'));
      stories.forEach(({ camera }) => camera.reset());
      tour.kill();
      resetCounters();
      layoutStatic();
      heroCloseUp(true);
    };
  });
})();
