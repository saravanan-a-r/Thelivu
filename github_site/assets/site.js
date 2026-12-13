// Site chrome for the report pages: the light/dark theme switch, the contents menu on small
// screens, the current-section label and reading progress in the top bar, and "back to top".
// Loaded at the end of the body, after the page's own scripts.
(function () {
  'use strict';

  var root = document.documentElement;
  var body = document.body;
  var byId = function (id) { return document.getElementById(id); };

  // ---------------------------------------------------------------- theme
  // An explicit choice is kept in localStorage; without one the page follows the system setting.
  var THEME_KEY = 'theme';
  var darkScheme = matchMedia('(prefers-color-scheme: dark)');

  function storeTheme(value) {
    try {
      if (value) localStorage.setItem(THEME_KEY, value);
      else localStorage.removeItem(THEME_KEY);
    } catch (e) { /* storage blocked: the choice lasts for this page only */ }
  }

  function savedTheme() {
    try {
      return localStorage.getItem(THEME_KEY);
    } catch (e) {
      return null;
    }
  }

  function isDark() {
    var theme = root.getAttribute('data-theme');
    return theme ? theme === 'dark' : darkScheme.matches;
  }

  function setUpTheme() {
    var saved = savedTheme();
    if (saved === 'light' || saved === 'dark') root.setAttribute('data-theme', saved);

    var button = byId('themeBtn');
    function label() {
      button.querySelector('span').textContent = isDark() ? 'Light' : 'Dark';
      button.setAttribute('aria-label', 'Switch to ' + (isDark() ? 'light' : 'dark') + ' theme');
    }
    button.addEventListener('click', function () {
      var next = isDark() ? 'light' : 'dark';
      root.setAttribute('data-theme', next);
      storeTheme(next);
      label();
    });
    darkScheme.addEventListener('change', label);
    label();
  }

  // ---------------------------------------------------------------- contents menu (small screens)
  function setUpMenu() {
    var button = byId('menuBtn');
    function close() {
      body.classList.remove('menu');
      button.setAttribute('aria-expanded', 'false');
    }
    button.addEventListener('click', function () {
      var open = body.classList.toggle('menu');
      button.setAttribute('aria-expanded', open);
    });
    document.querySelectorAll('.toc a').forEach(function (link) {
      link.addEventListener('click', close);
    });
    addEventListener('keydown', function (event) {
      if (event.key === 'Escape') body.classList.remove('menu');
    });
  }

  // ---------------------------------------------------------------- reading position
  var SECTION_OFFSET = 120; // a section is current once its top is this close to the top of the window
  var SHOW_TOP_AFTER = 900; // px scrolled before "back to top" appears

  function setUpReadingPosition() {
    var links = [].slice.call(document.querySelectorAll('.toc a'));
    var sections = links.map(function (link) { return document.querySelector(link.getAttribute('href')); });
    var now = byId('now');
    var bar = byId('progress');
    var top = byId('top');
    var pending = false;

    function update() {
      pending = false;
      var y = scrollY;
      var height = document.documentElement.scrollHeight - innerHeight;
      var current = 0;
      bar.style.transform = 'scaleX(' + (height > 0 ? Math.min(1, y / height) : 0) + ')';
      for (var i = 0; i < sections.length; i++) {
        if (sections[i] && sections[i].getBoundingClientRect().top < SECTION_OFFSET) current = i;
      }
      links.forEach(function (link, i) {
        link.classList.toggle('on', i === current);
        if (i === current) link.setAttribute('aria-current', 'true');
        else link.removeAttribute('aria-current');
      });
      now.textContent = links[current] ? links[current].textContent : '';
      top.classList.toggle('show', y > SHOW_TOP_AFTER);
    }

    addEventListener('scroll', function () {
      if (!pending) {
        pending = true;
        requestAnimationFrame(update);
      }
    }, { passive: true });
    addEventListener('resize', update);
    update();
    top.addEventListener('click', function () { scrollTo({ top: 0 }); });
  }

  setUpTheme();
  setUpMenu();
  setUpReadingPosition();
})();
