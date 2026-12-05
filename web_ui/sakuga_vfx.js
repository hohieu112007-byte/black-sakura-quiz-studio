/* Demand-driven shared HTML5 Canvas VFX engine (0% CPU/GPU when idle, prefers-reduced-motion aware) */
(() => {
  const canvas = document.getElementById("sakuga-vfx-canvas");
  if (!canvas) return;
  const ctx = canvas.getContext("2d");
  const reducedMotion = window.matchMedia && window.matchMedia("(prefers-reduced-motion: reduce)").matches;

  let particles = [];
  let slashes = [];
  let sfxLabels = [];
  let rafId = null;
  let enabled = true;

  function resize() {
    const dpr = Math.min(2, window.devicePixelRatio || 1);
    canvas.width = Math.floor(window.innerWidth * dpr);
    canvas.height = Math.floor(window.innerHeight * dpr);
    if (ctx) ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
  }
  resize();
  window.addEventListener("resize", resize);

  function ensureLoop() {
    if (rafId !== null || reducedMotion || !enabled) return;
    rafId = requestAnimationFrame(tick);
  }

  function tick() {
    ctx.clearRect(0, 0, window.innerWidth, window.innerHeight);

    for (let i = particles.length - 1; i >= 0; i--) {
      const p = particles[i];
      p.x += p.vx;
      p.y += p.vy;
      p.vx *= 0.92;
      p.vy = p.vy * 0.92 + p.grav;
      p.life -= p.decay;
      if (p.life <= 0) {
        particles.splice(i, 1);
        continue;
      }
      ctx.save();
      ctx.globalAlpha = Math.max(0, p.life);
      ctx.translate(p.x, p.y);
      ctx.rotate(p.rot);
      ctx.fillStyle = p.color;
      ctx.strokeStyle = "#1a1a1f";
      ctx.lineWidth = 1.6;
      if (p.kind === "puff") {
        ctx.beginPath();
        ctx.arc(0, 0, p.size * (1.2 - p.life * 0.3), 0, Math.PI * 2);
        ctx.fill();
        ctx.stroke();
      } else {
        ctx.fillRect(-p.size / 2, -p.size / 2, p.size, p.size * 0.72);
        ctx.strokeRect(-p.size / 2, -p.size / 2, p.size, p.size * 0.72);
      }
      ctx.restore();
    }

    for (let i = slashes.length - 1; i >= 0; i--) {
      const s = slashes[i];
      s.life -= 0.09;
      if (s.life <= 0) {
        slashes.splice(i, 1);
        continue;
      }
      ctx.save();
      ctx.globalAlpha = Math.max(0, s.life);
      ctx.strokeStyle = s.color;
      ctx.lineWidth = 5 * s.life;
      ctx.lineCap = "round";
      ctx.beginPath();
      ctx.moveTo(s.x1, s.y1);
      ctx.lineTo(s.x2, s.y2);
      ctx.stroke();
      ctx.restore();
    }

    for (let i = sfxLabels.length - 1; i >= 0; i--) {
      const lbl = sfxLabels[i];
      lbl.y -= 0.7;
      lbl.life -= 0.032;
      if (lbl.life <= 0) {
        sfxLabels.splice(i, 1);
        continue;
      }
      ctx.save();
      ctx.globalAlpha = Math.min(1, lbl.life * 1.4);
      ctx.translate(lbl.x, lbl.y);
      ctx.rotate(lbl.tilt);
      ctx.font = "900 17px 'Segoe UI', sans-serif";
      ctx.lineWidth = 3.5;
      ctx.strokeStyle = "#1a1a1f";
      ctx.strokeText(lbl.text, 0, 0);
      ctx.fillStyle = lbl.color;
      ctx.fillText(lbl.text, 0, 0);
      ctx.restore();
    }

    if (particles.length > 0 || slashes.length > 0 || sfxLabels.length > 0) {
      rafId = requestAnimationFrame(tick);
    } else {
      ctx.clearRect(0, 0, window.innerWidth, window.innerHeight);
      rafId = null; // 0% GPU/CPU when idle
    }
  }

  const SakugaVFX = {
    setEnabled(val) {
      enabled = Boolean(val);
      if (!enabled) {
        particles = [];
        slashes = [];
        sfxLabels = [];
        if (rafId !== null) {
          cancelAnimationFrame(rafId);
          rafId = null;
        }
        ctx.clearRect(0, 0, window.innerWidth, window.innerHeight);
      }
    },

    burst(x, y, opts = {}) {
      if (!enabled || reducedMotion) return;
      const color = opts.color || "#ff3366";
      const count = opts.count || 10;
      const sfx = opts.sfx || "";
      for (let i = 0; i < count; i++) {
        const ang = (Math.PI * 2 * i) / count + (Math.random() - 0.5) * 0.4;
        const spd = 2.6 + Math.random() * 4.5;
        particles.push({
          x,
          y,
          vx: Math.cos(ang) * spd,
          vy: Math.sin(ang) * spd - 1.2,
          grav: 0.14,
          size: 5 + Math.random() * 6,
          rot: Math.random() * Math.PI,
          life: 1.0,
          decay: 0.04 + Math.random() * 0.03,
          color: i % 3 === 0 ? "#f59e0b" : i % 3 === 1 ? color : "#ffffff",
          kind: "chip",
        });
      }
      if (sfx) {
        sfxLabels.push({
          x: x - 18,
          y: y - 18,
          text: sfx,
          color,
          tilt: -0.14 + Math.random() * 0.28,
          life: 1.0,
        });
      }
      ensureLoop();
    },

    snap(x, y, color = "#7928ca") {
      this.burst(x, y, { color, count: 12, sfx: "ガチッ!" });
    },

    puff(x, y) {
      if (!enabled || reducedMotion) return;
      for (let i = 0; i < 6; i++) {
        const ang = Math.random() * Math.PI * 2;
        const spd = 1.4 + Math.random() * 2.4;
        particles.push({
          x,
          y,
          vx: Math.cos(ang) * spd,
          vy: Math.sin(ang) * spd - 0.8,
          grav: -0.02,
          size: 7 + Math.random() * 6,
          rot: 0,
          life: 0.95,
          decay: 0.045,
          color: "#ffffff",
          kind: "puff",
        });
      }
      ensureLoop();
    },

    slash(rect, color = "#00b8d9") {
      if (!enabled || reducedMotion || !rect) return;
      slashes.push({
        x1: rect.left + 8,
        y1: rect.bottom - 8,
        x2: rect.right - 8,
        y2: rect.top + 8,
        color,
        life: 1.0,
      });
      sfxLabels.push({
        x: rect.right - 74,
        y: rect.top + 22,
        text: "完了!",
        color,
        tilt: -0.1,
        life: 1.0,
      });
      ensureLoop();
    },
  };

  document.addEventListener("pointerdown", (ev) => {
    const btn = ev.target.closest(".sk-btn, .sk-tab");
    if (!btn) return;
    let color = "#ff3366";
    let sfx = "カチッ!";
    if (btn.classList.contains("sk-btn-lime")) color = "#16a34a";
    else if (btn.classList.contains("sk-btn-cyan")) color = "#00b8d9";
    else if (btn.classList.contains("sk-btn-acc")) { color = "#7928ca"; sfx = "ドン!"; }
    SakugaVFX.burst(ev.clientX, ev.clientY, { color, count: 8, sfx });
  });

  window.SakugaVFX = SakugaVFX;
})();
