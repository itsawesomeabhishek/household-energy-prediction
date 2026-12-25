// Effects of the landing page. Python has already written every number; this only shows and hides them.
(() => {
  window.landingStop?.abort();
  const stop = (window.landingStop = new AbortController());
  const on = (type, run) => document.addEventListener(type, run, { signal: stop.signal });
  const root = document.documentElement;
  const calm = matchMedia("(prefers-reduced-motion: reduce)").matches;
  const all = (selector) => document.querySelectorAll(selector);
  const order = ["normal-evening", "quiet-night", "cooking-dinner", "burst-just-ended"];

  const pick = (moment) => {
    root.dataset.moment = moment;
    const reading = document.querySelector(".house .reading");
    if (reading) reading.textContent = document.querySelector(`.bubble .for-${moment} strong`).textContent;
    all(".moments button").forEach((b) => b.setAttribute("aria-pressed", String(b.dataset.moment === moment)));
  };

  // The day: one column is one hour.
  let hour = 18;
  const showHour = () => {
    const sky = document.querySelector(".sky"), bar = sky?.querySelector(`[data-hour="${hour}"]`);
    if (!bar) return;
    const kind = sky.dataset.kind, bars = [...sky.querySelectorAll("[data-hour]")];
    const value = +bar.dataset[kind], values = bars.map((b) => +b.dataset[kind]);
    const note = value === Math.max(...values) ? "The busiest hour of the day."
      : value === Math.min(...values) ? "The quietest hour of the day."
      : hour < 6 ? "The home is asleep." : value > 110 ? "Someone is busy." : "A calm hour.";
    bars.forEach((b) => b.classList.toggle("on", b === bar));
    sky.querySelector(".now strong").textContent = `${value} Wh`;
    sky.querySelector(".now span").textContent = `${kind === "weekday" ? "Weekdays" : "Weekends"} at ${hour}:00. ${note}`;
    sky.dataset.light = hour < 6 || hour > 21 ? "night" : hour < 9 ? "dawn" : hour < 17 ? "day" : "dusk";
    sky.style.setProperty("--x", hour / 23);
    sky.style.setProperty("--lift", hour < 6 || hour > 21 ? 0.3 : Math.sin((Math.PI * (hour - 5)) / 17));
  };

  const draw = () => {
    const place = document.querySelector('[data-drawing="house"]:empty');
    if (place) { place.innerHTML = window.house; pick(root.dataset.moment || order[0]); showHour(); }
  };
  const redraw = new MutationObserver(draw);
  redraw.observe(document.body, { childList: true, subtree: true });
  stop.signal.addEventListener("abort", () => redraw.disconnect());

  const point = (e) => {
    const bar = e.target.closest?.("[data-hour]");
    if (bar && +bar.dataset.hour !== hour) { hour = +bar.dataset.hour; showHour(); }
    const tree = e.target.closest?.("[data-votes]");
    if (tree) {
      const vote = tree.dataset.votes.split("|")[order.indexOf(root.dataset.moment || order[0])];
      document.querySelector(".tree-says").textContent = `Tree ${[...tree.parentNode.children].indexOf(tree) + 1} says ${vote} Wh.`;
    }
  };
  on("pointerover", point);
  on("focusin", point);

  on("click", (e) => {
    point(e);
    const press = e.target.closest("[data-press]");
    const real = press && !e.ctrlKey && !e.metaKey && document.querySelector(`.st-key-${press.dataset.press} button`);
    if (real) { e.preventDefault(); real.click(); return; }
    const link = e.target.closest('a[href^="#"]'), goal = link && document.getElementById(link.getAttribute("href").slice(1));
    if (goal) { e.preventDefault(); goal.scrollIntoView({ behavior: calm ? "auto" : "smooth" }); return; }
    const moment = e.target.closest("[data-moment]");
    if (moment?.closest(".moments")) return pick(moment.dataset.moment);
    const kind = e.target.closest(".kind [data-kind]");
    if (kind) {
      document.querySelector(".sky").dataset.kind = kind.dataset.kind;
      all(".kind [data-kind]").forEach((b) => b.setAttribute("aria-pressed", String(b === kind)));
      showHour();
    }
  });

  // Wattson and the cat look at the pointer.
  on("pointermove", (e) => {
    const house = document.querySelector("svg.house");
    if (calm || !house) return;
    const box = house.getBoundingClientRect();
    const x = e.clientX - (box.left + box.width * 0.85), y = e.clientY - (box.top + box.height * 0.76), far = Math.hypot(x, y) || 1;
    house.style.setProperty("--ex", `${(x / far) * 5}px`);
    house.style.setProperty("--ey", `${(y / far) * 5}px`);
  });

  draw();
})();
