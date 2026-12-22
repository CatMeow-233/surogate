/* The results page of fork/dev card: theme (automatic, light, dark), copy best.env, filter the full table.
   The page reads fully without this script; it only adds the controls. */
(function () {
  var root = document.documentElement, KEY = "surogate-card-theme";
  var NAMES = { "": "自动", light: "浅色", dark: "深色" }, ORDER = ["", "light", "dark"];
  var btn = document.getElementById("theme");
  function apply(t) {
    if (t) root.setAttribute("data-theme", t); else root.removeAttribute("data-theme");
    if (btn) btn.textContent = "配色：" + NAMES[t || ""];
  }
  var saved = "";
  try { saved = localStorage.getItem(KEY) || ""; } catch (e) { saved = ""; }
  apply(NAMES.hasOwnProperty(saved) ? saved : "");
  if (btn) btn.addEventListener("click", function () {
    var now = root.getAttribute("data-theme") || "";
    var next = ORDER[(ORDER.indexOf(now) + 1) % ORDER.length];
    apply(next);
    try { localStorage.setItem(KEY, next); } catch (e) { /* file pages may not keep storage */ }
  });

  var copy = document.getElementById("copy");
  if (copy) copy.addEventListener("click", function () {
    var pre = document.getElementById(copy.getAttribute("data-target"));
    var text = pre ? pre.textContent : "";
    function done(ok) {
      copy.textContent = ok ? "已复制" : "请手动选中复制";
      setTimeout(function () { copy.textContent = "复制"; }, 2000);
    }
    function fallback() {
      var r = document.createRange(); r.selectNodeContents(pre);
      var s = window.getSelection(); s.removeAllRanges(); s.addRange(r);
      var ok = false;
      try { ok = document.execCommand("copy"); } catch (e) { ok = false; }
      done(ok);
    }
    if (navigator.clipboard && window.isSecureContext) {
      navigator.clipboard.writeText(text).then(function () { done(true); }, fallback);
    } else fallback();
  });

  var filter = document.getElementById("filter");
  var rows = Array.prototype.slice.call(document.querySelectorAll("details.exp"));
  if (filter) filter.addEventListener("input", function () {
    var q = filter.value.trim().toLowerCase(), shown = 0;
    rows.forEach(function (d) {
      var hit = !q || d.getAttribute("data-search").indexOf(q) >= 0;
      d.hidden = !hit;
      if (hit) shown++;
    });
    document.querySelectorAll("h4.fam").forEach(function (h) {
      var el = h.nextElementSibling, any = false;
      while (el && el.matches("details.exp")) { if (!el.hidden) any = true; el = el.nextElementSibling; }
      h.hidden = !any;
    });
    var none = document.querySelector(".none-left");
    if (none) none.hidden = shown > 0;
  });
  var expand = document.getElementById("expand");
  if (expand) expand.addEventListener("click", function () {
    var open = expand.getAttribute("data-open") !== "1";
    rows.forEach(function (d) { if (!d.hidden) d.open = open; });
    expand.setAttribute("data-open", open ? "1" : "0");
    expand.textContent = open ? "全部收起" : "全部展开";
  });
})();
