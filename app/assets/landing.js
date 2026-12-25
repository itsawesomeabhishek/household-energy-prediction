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
    showTrees();
  };

  // The trees: bars of 40 Wh, and one tree whose questions are written out.
  let tree = 1;
  const make = (tag, text, name = "") => Object.assign(document.createElement(tag), { textContent: text, className: name });
  const bin = (vote) => Math.min(Math.floor(vote / 40), 14);
  const showTrees = () => {
    const area = document.querySelector(".decide");
    if (!area) return;
    const votes = window.trees[root.dataset.moment || order[0]], [guess, asked, more] = votes[tree];
    area.querySelector(".asks").replaceChildren(...asked.map(([question, yes]) => {
      const row = make("li", ""), answer = make("span", "", "answer");
      answer.append(make("b", "Yes", yes ? "on" : ""), make("b", "No", yes ? "" : "on"));
      answer.setAttribute("aria-label", yes ? "Yes" : "No");
      row.append(make("span", question.replace(" Wh", "\u00a0Wh")), answer);
      return row;
    }), make("li", `and ${more} more question${more === 1 ? "" : "s"}`, "more"));
    area.querySelector(".guess p").replaceChildren(`Tree ${tree + 1} guesses`, make("strong", `${guess.toFixed(0)} Wh`));
    const counts = Array(15).fill(0);
    votes.forEach(([vote]) => counts[bin(vote)]++);
    const most = Math.max(...counts);
    const place = area.querySelector(".counts");
    if (!place.children.length) place.append(...counts.map((_, n) => {
      const bar = make("button", "");
      bar.type = "button"; bar.dataset.bin = n; bar.append(make("b", ""), make("i", ""));
      return bar;
    }));
    [...place.children].forEach((bar, n) => {
      bar.disabled = !counts[n];
      bar.classList.toggle("on", n === bin(guess));
      bar.setAttribute("aria-label", `${counts[n]} trees guess ${n * 40} to ${n * 40 + 40} Wh`);
      bar.firstChild.textContent = counts[n] || "";
      bar.lastChild.style.height = `${(82 * counts[n]) / most}%`;
    });
    const answer = area.querySelector(`.for-${root.dataset.moment || order[0]} strong`).dataset.answer;
    area.querySelector(".bars-area").style.setProperty("--at", `${answer / 6}%`);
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
    if (place) place.innerHTML = window.house;
    if (place || document.querySelector(".asks:empty")) { pick(root.dataset.moment || order[0]); showHour(); }
  };
  const redraw = new MutationObserver(draw);
  redraw.observe(document.body, { childList: true, subtree: true });
  stop.signal.addEventListener("abort", () => redraw.disconnect());

  const point = (e) => {
    const bar = e.target.closest?.("[data-hour]");
    if (bar && +bar.dataset.hour !== hour) { hour = +bar.dataset.hour; showHour(); }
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
    if (e.target.closest(".another")) { tree = (tree + 1) % window.trees[order[0]].length; return showTrees(); }
    const bar = e.target.closest("[data-bin]");
    if (bar) {  // the next tree in this bar
      const votes = window.trees[root.dataset.moment || order[0]];
      do tree = (tree + 1) % votes.length; while (bin(votes[tree][0]) !== +bar.dataset.bin);
      return showTrees();
    }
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
