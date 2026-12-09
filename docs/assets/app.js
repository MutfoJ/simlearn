// simlearn documentation: theme, menu, copy buttons, search, current section.
(function () {
  "use strict";
  var root = document.documentElement;

  // ---- theme: follows the system until the reader picks one
  var themeButton = document.querySelector(".theme-button");
  function isDark() {
    var chosen = root.dataset.theme;
    if (chosen) return chosen === "dark";
    return window.matchMedia("(prefers-color-scheme: dark)").matches;
  }
  function labelTheme() {
    if (themeButton) themeButton.setAttribute("aria-label", isDark() ? "Switch to light theme" : "Switch to dark theme");
  }
  if (themeButton) {
    themeButton.addEventListener("click", function () {
      var next = isDark() ? "light" : "dark";
      root.dataset.theme = next;
      try { localStorage.setItem("theme", next); } catch (e) { /* private mode */ }
      labelTheme();
    });
    labelTheme();
  }

  // ---- menu on narrow screens
  var menuButton = document.querySelector(".menu-button");
  var sidebar = document.getElementById("sidebar");
  function setMenu(open) {
    sidebar.classList.toggle("open", open);
    menuButton.setAttribute("aria-expanded", String(open));
  }
  if (menuButton && sidebar) {
    menuButton.addEventListener("click", function () { setMenu(!sidebar.classList.contains("open")); });
    document.addEventListener("keydown", function (e) {
      if (e.key === "Escape" && sidebar.classList.contains("open")) { setMenu(false); menuButton.focus(); }
    });
    sidebar.addEventListener("click", function (e) { if (e.target.closest("a")) setMenu(false); });
  }

  // ---- copy buttons on code blocks
  document.querySelectorAll(".highlight").forEach(function (block) {
    var pre = block.querySelector("pre");
    if (!pre) return;
    var button = document.createElement("button");
    button.type = "button";
    button.className = "copy";
    button.textContent = "Copy";
    button.setAttribute("aria-label", "Copy code to clipboard");
    button.addEventListener("click", function () {
      navigator.clipboard.writeText(pre.innerText.replace(/\n$/, "")).then(function () {
        button.textContent = "Copied";
        button.setAttribute("data-copied", "");
        setTimeout(function () { button.textContent = "Copy"; button.removeAttribute("data-copied"); }, 1800);
      });
    });
    block.appendChild(button);
  });

  // ---- search over page sections (assets/search.json, loaded on first use)
  var input = document.getElementById("search-input");
  var results = document.getElementById("search-results");
  var status = document.getElementById("search-status");
  var entries = null;

  function load() {
    if (entries) return Promise.resolve(entries);
    return fetch("/assets/search.json").then(function (r) { return r.json(); }).then(function (data) {
      entries = data.map(function (d) {
        d.haystack = (d.page + " " + d.section + " " + d.text).toLowerCase();
        d.title = (d.section + " " + d.page).toLowerCase();
        return d;
      });
      return entries;
    });
  }

  function element(tag, className, text) {
    var node = document.createElement(tag);
    if (className) node.className = className;
    if (text) node.textContent = text;
    return node;
  }

  function show(query) {
    var words = query.toLowerCase().split(/\s+/).filter(Boolean);
    if (!words.length) { results.hidden = true; status.textContent = ""; return; }
    var hits = entries.filter(function (d) {
      return words.every(function (w) { return d.haystack.indexOf(w) !== -1; });
    }).map(function (d) {
      var score = words.reduce(function (s, w) {
        var inText = d.haystack.split(w).length - 1;           // how often the section mentions it
        return s + (d.title.indexOf(w) !== -1 ? 6 : 0) + Math.min(inText, 6);
      }, 0);
      return { d: d, score: score };
    }).sort(function (a, b) { return b.score - a.score; }).slice(0, 8);
    results.replaceChildren();
    if (!hits.length) {
      results.appendChild(element("li", "empty", 'No section mentions "' + query + '". Try a single word.'));
    }
    hits.forEach(function (h) {
      var link = element("a");
      link.href = h.d.url;
      if (h.d.section !== h.d.page) link.appendChild(element("span", "where", h.d.page));
      link.appendChild(element("span", "what", h.d.section));
      var item = element("li");
      item.appendChild(link);
      results.appendChild(item);
    });
    results.hidden = false;
    status.textContent = hits.length ? hits.length + " results" : "No results";
  }

  if (input && results) {
    input.addEventListener("focus", load);
    input.addEventListener("input", function () { load().then(function () { show(input.value.trim()); }); });
    input.addEventListener("keydown", function (e) {
      var links = results.querySelectorAll("a");
      if (e.key === "ArrowDown" && links.length) { e.preventDefault(); links[0].focus(); }
      if (e.key === "Escape") { input.value = ""; results.hidden = true; }
      if (e.key === "Enter" && links.length) { e.preventDefault(); links[0].click(); }
    });
    results.addEventListener("keydown", function (e) {
      var links = Array.prototype.slice.call(results.querySelectorAll("a"));
      var i = links.indexOf(document.activeElement);
      if (e.key === "ArrowDown" && i < links.length - 1) { e.preventDefault(); links[i + 1].focus(); }
      if (e.key === "ArrowUp") { e.preventDefault(); (i > 0 ? links[i - 1] : input).focus(); }
      if (e.key === "Escape") { results.hidden = true; input.focus(); }
    });
    document.addEventListener("click", function (e) {
      if (!e.target.closest(".search")) results.hidden = true;
    });
    document.addEventListener("keydown", function (e) {
      var typing = /input|textarea|select/i.test(document.activeElement.tagName);
      if (e.key === "/" && !typing) { e.preventDefault(); input.focus(); }
    });
  }

  // ---- highlight the section being read in "On this page"
  var tocLinks = document.querySelectorAll(".toc a");
  if (tocLinks.length && "IntersectionObserver" in window) {
    var byId = {};
    tocLinks.forEach(function (a) { byId[a.getAttribute("href").slice(1)] = a; });
    var observer = new IntersectionObserver(function (items) {
      items.forEach(function (item) {
        if (item.isIntersecting && byId[item.target.id]) {
          tocLinks.forEach(function (a) { a.classList.remove("active"); });
          byId[item.target.id].classList.add("active");
        }
      });
    }, { rootMargin: "0px 0px -70% 0px" });
    document.querySelectorAll(".prose h2[id]").forEach(function (h) { observer.observe(h); });
  }
})();
