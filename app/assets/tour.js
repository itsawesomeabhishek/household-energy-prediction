// Guided tour: scroll to the part being explained and keep a spotlight on it.
// The steps themselves are Python (TOUR in app.py); this only reads the current target.
(() => {
  if (document.getElementById("tour-spot")) return;
  const calm = matchMedia("(prefers-reduced-motion: reduce)").matches;
  const spot = document.body.appendChild(Object.assign(document.createElement("div"), { id: "tour-spot" }));
  let selector, target, box, missing = 0, scrollUntil = 0;
  const stop = new AbortController();
  for (const input of ["wheel", "touchmove", "keydown"]) {
    addEventListener(input, () => { scrollUntil = 0; }, { passive: true, signal: stop.signal }); // the user takes over
  }

  const visible = (element) => {
    const area = element?.getBoundingClientRect();
    return area && area.width > 0 && area.height > 0 && area.right > 0 && area.left < innerWidth;
  };

  const frame = () => {
    const step = document.querySelector(".tour");
    missing = step ? 0 : missing + 1;
    if (missing > 60) { // the tour was closed
      stop.abort();
      return spot.remove();
    }

    if (step && step.dataset.target !== selector) [selector, target] = [step.dataset.target, null];
    if (step && !visible(target)) {
      const wanted = document.querySelector(selector);
      // When the control panel is folded away, point at the button that opens it.
      const folded = wanted?.closest('[data-testid="stSidebar"]') && !visible(wanted);
      target = folded ? document.querySelector('[data-testid="stExpandSidebarButton"]') : wanted;
      step.classList.toggle("folded", Boolean(folded));
      scrollUntil = performance.now() + 3000; // a newly opened tab needs a moment to fill up
    }
    if (visible(target)) {
      const area = target.getBoundingClientRect();
      const gap = area.top - parseFloat(getComputedStyle(target).scrollMarginTop);
      const page = target.closest('[data-testid="stSidebarContent"], [data-testid="stMain"]');
      if (page && performance.now() < scrollUntil && Math.abs(gap) > 1) {
        page.scrollTop += calm ? gap : Math.sign(gap) * Math.max(1, Math.abs(gap) * 0.14);
      }
      const goal = [area.left - 8, area.top - 8, area.width + 16, area.height + 16];
      box = box && !calm ? box.map((side, i) => side + (goal[i] - side) * 0.22) : goal;
      const [left, top, width, height] = box.map((side) => `${side}px`);
      Object.assign(spot.style, { left, top, width, height, opacity: 1 });
    }
    requestAnimationFrame(frame);
  };
  frame();
})();
