/* Shared Course Registry, Navigation, Zoom Filtering, Theme Toggle & Progress Persistence */
(function () {
  const MODULES = [
    {
      id: "01",
      slug: "01-circuits-residual-stream",
      phase: "Phase 1: Foundations",
      title: "Seeing Inside Networks: Circuits and the Residual Stream",
      summary: "Why neural networks are structured circuits rather than opaque soup, and how attention heads read from and write to a shared residual stream.",
      labs: "Distill, Anthropic",
      time: "12 min",
      wall: "Now that we have the wiring diagram, what is the first real algorithm a Transformer invents?"
    },
    {
      id: "02",
      slug: "02-induction-heads",
      phase: "Phase 1: Foundations",
      title: "The First Real Algorithm: Induction Heads and Causal Patching",
      summary: "Watch two attention heads team up to invent in-context learning ([A][B]...[A] -> [B]), then prove causality with activation patching on IOI.",
      labs: "Anthropic, Redwood, DeepMind",
      time: "15 min",
      wall: "Induction heads only use attention. Can networks invent math algorithms and internal world models too?"
    },
    {
      id: "03",
      slug: "03-grokking-world-models",
      phase: "Phase 1: Foundations",
      title: "Emergent Algorithms and World Models: Grokking and Othello-GPT",
      summary: "How a tiny Transformer discovers trigonometry for modular addition, how Othello-GPT builds a live board state, and how Tuned Lens reads middle layers.",
      labs: "DeepMind, Academic, EleutherAI",
      time: "14 min",
      wall: "When we scale up and inspect MLP neurons, why does a single neuron fire for both cats and HTML tags?"
    },
    {
      id: "04",
      slug: "04-superposition",
      phase: "Phase 2: Geometry",
      title: "The Geometric Cheat: Superposition and Polysemanticity",
      summary: "Interact with real trained weights to watch models pack more features than dimensions into pentagons and 3D polytopes.",
      labs: "Anthropic, Academic",
      time: "15 min",
      wall: "If concepts are packed into overlapping directions across neurons, how do we untangle them back into clean features?"
    },
    {
      id: "05",
      slug: "05-sparse-autoencoders",
      phase: "Phase 3: Dictionary Learning",
      title: "The Concept Prism: Sparse Autoencoders and Auto-Interp",
      summary: "Use an overcomplete Sparse Autoencoder to unmix polysemantic neurons into monosemantic features, and use LLMs to automatically label millions of them.",
      labs: "Anthropic, EleutherAI, OpenAI",
      time: "15 min",
      wall: "Dictionary learning works on toy models and GPT-2. Does it scale to frontier Claude, GPT-4, and Gemma?"
    },
    {
      id: "06",
      slug: "06-scaling-saes-steering",
      phase: "Phase 3: Dictionary Learning",
      title: "Scaling the Microscope: Frontier SAEs, Steering, and Benchmarks",
      summary: "Golden Gate Claude, OpenAI TopK SAEs, DeepMind JumpReLU and Gemma Scope, plus the hidden pitfalls exposed by SAEBench and Feature Absorption.",
      labs: "Anthropic, OpenAI, DeepMind",
      time: "16 min",
      wall: "We now have a dictionary of static concepts, but how do concepts wire together across layers to actually think?"
    },
    {
      id: "07",
      slug: "07-attribution-graphs",
      phase: "Phase 4: Dynamic Circuits",
      title: "Watching Thought Happen: Transcoders and Attribution Graphs",
      summary: "Replace dense MLPs with Cross-Layer Transcoders to trace multi-hop reasoning and rhyme planning inside Claude, and ablate thoughts mid-flight.",
      labs: "Redwood, Anthropic",
      time: "16 min",
      wall: "Reverse-engineering dense models after training is brutally hard. What if we trained models to be sparse from day one?"
    },
    {
      id: "08",
      slug: "08-weight-sparse-circuits",
      phase: "Phase 4: Dynamic Circuits",
      title: "Co-Designing Interpretability: Weight-Sparse Transformers",
      summary: "Explore OpenAI's 2025 breakthrough: training transformers where most weights are zero so clean, auditable circuits emerge natively.",
      labs: "OpenAI, Anthropic",
      time: "12 min",
      wall: "When you need to catch a deceptive or misaligned frontier model today, what actually works best in practice?"
    },
    {
      id: "09",
      slug: "09-safety-probes-diffing",
      phase: "Phase 5: Safety and Frontier",
      title: "Pragmatic Safety: Probes, Model Diffing, and Auditing",
      summary: "Why simple linear probes often beat SAEs on sleeper agents, DeepMind's candid 2025 negative results, and Crosscoder model diffing.",
      labs: "Anthropic, DeepMind",
      time: "14 min",
      wall: "What about high-level AI cognition: personas, character traits, functional emotions, and self-awareness?"
    },
    {
      id: "10",
      slug: "10-frontier-personas-introspection",
      phase: "Phase 5: Safety and Frontier",
      title: "The 2026 Frontier: Personas, Emotions, Introspection, and Open Problems",
      summary: "Persona Vectors, the Assistant Axis, Emotion Concepts, Signs of Introspection, Global Workspace, Natural Language Autoencoders, and your first research project.",
      labs: "Anthropic, Multi-Lab",
      time: "16 min",
      wall: "You now hold the full map of Mechanistic Interpretability. Pick an open problem and run your own experiment."
    }
  ];

  window.COURSE_MODULES = MODULES;

  /* Shared theme-safe CSS color resolver (handles light-dark() for Canvas 2D and SVG) */
  let _colorProbe = null;
  window.resolveCourseColor = function (varName, fallback) {
    if (!document.body) return fallback || "#1d4ed8";
    if (!_colorProbe) {
      _colorProbe = document.createElement("span");
      _colorProbe.style.cssText = "position:absolute;visibility:hidden;pointer-events:none;width:0;height:0;";
      document.body.appendChild(_colorProbe);
    }
    const token = varName.startsWith("var(") ? varName : `var(${varName})`;
    _colorProbe.style.color = token;
    const computed = getComputedStyle(_colorProbe).color;
    return computed || fallback || "#1d4ed8";
  };

  /* Shared Retina-safe Canvas 2D setup */
  window.setupHiDPI = function (canvas, logicalW, logicalH) {
    const dpr = Math.min(window.devicePixelRatio || 1, 2);
    canvas.width = Math.round(logicalW * dpr);
    canvas.height = Math.round(logicalH * dpr);
    canvas.style.width = `${logicalW}px`;
    canvas.style.height = `${logicalH}px`;
    const ctx = canvas.getContext("2d");
    ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
    return ctx;
  };

  const STORAGE_DONE_KEY = "mech_interp_completed_modules_v1";

  function getCompleted() {
    try {
      return new Set(JSON.parse(localStorage.getItem(STORAGE_DONE_KEY) || "[]"));
    } catch {
      return new Set();
    }
  }

  function saveCompleted(set) {
    try {
      localStorage.setItem(STORAGE_DONE_KEY, JSON.stringify([...set]));
    } catch {}
  }

  window.CourseProgress = {
    getCompleted,
    isDone(id) { return getCompleted().has(id); },
    toggle(id) {
      const s = getCompleted();
      if (s.has(id)) s.delete(id); else s.add(id);
      saveCompleted(s);
      return s.has(id);
    }
  };

  /* Two-state color-scheme toggle (modern-web-guidance dark-mode-toggle) */
  function getSystemScheme() {
    return window.matchMedia("(prefers-color-scheme: dark)").matches ? "dark" : "light";
  }

  function getRenderedScheme() {
    let stored = null;
    try { stored = localStorage.getItem("color-scheme"); } catch {}
    return stored || getSystemScheme();
  }

  function applyThemeMeta(val) {
    const meta = document.querySelector('meta[name="color-scheme"]');
    if (meta) meta.content = val || "light dark";
  }

  function toggleColorScheme() {
    const current = getRenderedScheme();
    const target = current === "dark" ? "light" : "dark";
    const sys = getSystemScheme();
    try {
      if (target === sys) {
        localStorage.removeItem("color-scheme");
        applyThemeMeta("light dark");
      } else {
        localStorage.setItem("color-scheme", target);
        applyThemeMeta(target);
      }
    } catch {
      applyThemeMeta(target);
    }
    updateThemeButton();
    window.dispatchEvent(new CustomEvent("course-theme-change", { detail: { scheme: target } }));
  }

  function updateThemeButton() {
    const btn = document.getElementById("themeToggleBtn");
    if (!btn) return;
    const scheme = getRenderedScheme();
    btn.textContent = scheme === "dark" ? "Light theme" : "Dark theme";
    btn.setAttribute("aria-label", scheme === "dark" ? "Switch to light theme" : "Switch to dark theme");
  }

  window.addEventListener("storage", (e) => {
    if (e.key === "color-scheme") {
      applyThemeMeta(e.newValue || "light dark");
      updateThemeButton();
      window.dispatchEvent(new CustomEvent("course-theme-change", { detail: { scheme: getRenderedScheme() } }));
    }
  });

  window.matchMedia("(prefers-color-scheme: dark)").addEventListener("change", () => {
    updateThemeButton();
    window.dispatchEvent(new CustomEvent("course-theme-change", { detail: { scheme: getRenderedScheme() } }));
  });

  window.initCourseShell = function (moduleId) {
    const isHub = moduleId === "hub";
    const idx = MODULES.findIndex((m) => m.id === moduleId);
    const mod = idx >= 0 ? MODULES[idx] : null;
    const hubHref = isHub ? "./index.html" : "../../index.html";

    const navHost = document.getElementById("courseNav");
    if (navHost) {
      const doneSet = getCompleted();
      navHost.innerHTML = `
        <div class="course-nav-inner">
          <a class="nav-brand" href="${hubHref}">
            <span>Mech Interp Atlas</span>
            ${mod ? `<span class="nav-context">Module ${mod.id} of ${MODULES.length}</span>` : ""}
          </a>
          <nav class="nav-controls" aria-label="Course navigation">
            <a class="nav-link" href="${hubHref}">Course map (${doneSet.size}/${MODULES.length})</a>
            ${mod ? `<button class="action-btn ${doneSet.has(mod.id) ? "completed" : ""}" id="markDoneBtn" type="button">${doneSet.has(mod.id) ? "Completed" : "Mark complete"}</button>` : ""}
            <button class="action-btn" id="themeToggleBtn" type="button"></button>
          </nav>
        </div>
      `;
      document.getElementById("themeToggleBtn").addEventListener("click", toggleColorScheme);
      updateThemeButton();

      const doneBtn = document.getElementById("markDoneBtn");
      if (doneBtn && mod) {
        doneBtn.addEventListener("click", () => {
          const nowDone = window.CourseProgress.toggle(mod.id);
          doneBtn.classList.toggle("completed", nowDone);
          doneBtn.textContent = nowDone ? "Completed" : "Mark complete";
          const mapLink = navHost.querySelector("a.nav-link");
          if (mapLink) mapLink.textContent = `Course map (${getCompleted().size}/${MODULES.length})`;
        });
      }
    }

    /* Zoom bar filtering */
    const zoomTabs = document.querySelectorAll(".zoom-tab[data-zoom]");
    if (zoomTabs.length) {
      zoomTabs.forEach((tab) => {
        tab.addEventListener("click", () => {
          zoomTabs.forEach((t) => {
            t.classList.remove("active");
            t.setAttribute("aria-selected", "false");
          });
          tab.classList.add("active");
          tab.setAttribute("aria-selected", "true");
          const target = tab.dataset.zoom;
          document.querySelectorAll(".level-section[data-level]").forEach((sec) => {
            sec.classList.toggle("dimmed", target !== "all" && sec.dataset.level !== target);
          });
        });
      });
    }

    /* Footer prev/next cards */
    const footHost = document.getElementById("moduleFooter");
    if (footHost && mod) {
      const prev = idx > 0 ? MODULES[idx - 1] : null;
      const next = idx < MODULES.length - 1 ? MODULES[idx + 1] : null;
      footHost.innerHTML = `
        ${prev ? `
          <a class="footer-nav-link" href="../${prev.slug}/index.html">
            <div class="footer-nav-dir">Previous: Module ${prev.id}</div>
            <div class="footer-nav-title">${prev.title}</div>
          </a>
        ` : `
          <a class="footer-nav-link" href="../../index.html">
            <div class="footer-nav-dir">Back to hub</div>
            <div class="footer-nav-title">Course roadmap and progress</div>
          </a>
        `}
        ${next ? `
          <a class="footer-nav-link" href="../${next.slug}/index.html">
            <div class="footer-nav-dir">Next: Module ${next.id}</div>
            <div class="footer-nav-title">${next.title}</div>
            <div style="font-size:var(--text-sm);color:var(--ink-muted);margin-top:0.3rem;">Next question: ${mod.wall}</div>
          </a>
        ` : `
          <a class="footer-nav-link" href="../../index.html">
            <div class="footer-nav-dir">Course complete</div>
            <div class="footer-nav-title">Return to the Course Atlas</div>
          </a>
        `}
      `;
    }
  };
})();
