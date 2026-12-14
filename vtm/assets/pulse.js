/* Production Pulse: progressive enhancement only.
   Every number is rendered in its final form by the server. This script only
   animates the digits from 0 up to that value, then restores the exact
   server text, so a script failure can never show a different number.
   Nothing runs when the visitor prefers reduced motion. */
(function () {
  if (window.__plPulse) { return; }
  window.__plPulse = true;

  var reduce = window.matchMedia && window.matchMedia("(prefers-reduced-motion: reduce)").matches;

  // lets the gauge rings animate their arc (CSS @property, written here to keep "<" out of the HTML)
  try {
    if (window.CSS && CSS.registerProperty) {
      CSS.registerProperty({ name: "--pv", syntax: "\x3cnumber\x3e", inherits: false, initialValue: "0" });
    }
  } catch (e) { /* already registered */ }

  function fmt(v, dec) {
    return v.toLocaleString("en-US", { minimumFractionDigits: dec, maximumFractionDigits: dec });
  }

  function countUp(el) {
    if (el.getAttribute("data-pl-done")) { return; }
    el.setAttribute("data-pl-done", "1");
    var target = parseFloat(el.getAttribute("data-count"));
    if (reduce || !isFinite(target)) { return; }
    var dec = parseInt(el.getAttribute("data-dec") || "0", 10);
    var delay = parseFloat(el.getAttribute("data-delay") || "0");
    var finalText = el.textContent;
    var dur = 950, t0 = null, done = false;
    el.style.fontVariantNumeric = "tabular-nums";
    function finish() {
      if (done) { return; }
      done = true;
      el.textContent = finalText;          // always end on the exact server text
    }
    function tick() {
      if (done) { return; }
      var now = Date.now();
      if (t0 === null) { t0 = now; }
      var p = Math.min(1, (now - t0) / dur);
      if (p >= 1) { finish(); return; }
      var e = 1 - Math.pow(1 - p, 3);
      el.textContent = fmt(target * e, dec);
      window.setTimeout(tick, 16);
    }
    // the text stays final until the first tick actually runs
    window.setTimeout(tick, delay);
    // hard stop: whatever the timers do (background tabs throttle them), the final value wins
    window.setTimeout(finish, delay + dur + 400);
  }

  // Production Pulse: a click on the timeline is handed to Streamlit through a hidden
  // text input (key "pulse_bridge"); Python checks that the day is a test day.
  function sendDay(day) {
    var input = document.querySelector('[class*="st-key-pulse_bridge"] input');
    if (!input) { return; }
    var setter = Object.getOwnPropertyDescriptor(window.HTMLInputElement.prototype, "value").set;
    setter.call(input, day + "|" + Date.now());
    input.dispatchEvent(new Event("input", { bubbles: true }));
    input.dispatchEvent(new KeyboardEvent("keydown", { key: "Enter", code: "Enter", keyCode: 13, which: 13, bubbles: true }));
  }

  function bindTimeline(gd) {
    if (!gd || gd.__plBound || typeof gd.on !== "function") { return; }
    gd.__plBound = true;
    gd.on("plotly_click", function (ev) {
      if (!ev || !ev.points || !ev.points.length) { return; }
      var x = String(ev.points[0].x).slice(0, 10);
      if (/^\d{4}-\d{2}-\d{2}$/.test(x)) { sendDay(x); }
    });
  }

  function bindAll() {
    var plots = document.querySelectorAll('[class*="st-key-pulse-scan-"] .js-plotly-plot');
    for (var i = 0; i < plots.length; i++) { bindTimeline(plots[i]); }
  }
  window.setInterval(bindAll, 800);      // plots are drawn asynchronously; binding is idempotent

  function scanFor(root) {
    if (!root || root.nodeType !== 1) { return; }
    if (root.matches && root.matches("[data-count]")) { countUp(root); }
    var found = root.querySelectorAll ? root.querySelectorAll("[data-count]") : [];
    for (var i = 0; i < found.length; i++) { countUp(found[i]); }
    var target = root.matches && root.matches("[data-pl-scroll]") ? root
      : (root.querySelector ? root.querySelector("[data-pl-scroll]") : null);
    if (target && !reduce) {
      window.setTimeout(function () { target.scrollIntoView({ behavior: "smooth", block: "nearest" }); }, 120);
    }
  }

  scanFor(document.body);
  new MutationObserver(function (muts) {
    for (var i = 0; i < muts.length; i++) {
      var added = muts[i].addedNodes;
      for (var j = 0; j < added.length; j++) { scanFor(added[j]); }
    }
  }).observe(document.body, { childList: true, subtree: true });
})();
