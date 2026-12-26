// Keyboard shortcuts of an item of the page «Разбор» (PLAN_NIR4.md, Задача 18; research/NIR4.md §22).
// 1–4 — the label of the rubric; 5–8 — the number of a defective move (it chooses «дефектный ход» as well); 0 — no
// move; in a packet of two samples 1–5 — the label (the form says which digit is a label: data-key); S or Ctrl+Enter — write the label; N / P — the next / previous item. Keys are taken by their place on the
// keyboard (event.code), so the layout does not matter; keys typed into a field — a text input, a text area, a list,
// an editable element — stay there (except Ctrl+Enter); Alt+… (the access keys of the browser) is the spare way.
// Nothing is sent but the form itself, through HTMX; no network of its own, no eval.
(function () {
  "use strict";
  function pick(form, selector) {
    var input = form.querySelector(selector);
    if (!input) {
      return false;
    }
    input.checked = true;
    return true;
  }
  document.addEventListener("keydown", function (event) {
    var form = document.querySelector("form.label-form");
    if (!form || event.altKey || event.metaKey) {
      return;
    }
    var target = event.target;
    var choice = target && target.tagName === "INPUT" && /^(radio|checkbox|button|submit|reset)$/.test(target.type);
    var typing = target && (target.isContentEditable || target.tagName === "TEXTAREA" || target.tagName === "SELECT" ||
      (target.tagName === "INPUT" && !choice));
    if (event.ctrlKey) {
      if (event.key === "Enter") {
        event.preventDefault();
        form.requestSubmit();
      }
      return;
    }
    if (typing) {
      return;
    }
    var code = event.code;
    var digit = /^(Digit|Numpad)([0-9])$/.exec(code);
    var handled = false;
    if (digit && "12345678".indexOf(digit[2]) >= 0) {
      handled = pick(form, 'input[name="label"][data-key="' + digit[2] + '"]') ||
        (pick(form, 'input[name="move"][data-key="' + digit[2] + '"]') &&
          pick(form, 'input[name="label"][value="defective_move"]'));
    } else if (digit && digit[2] === "0") {
      handled = pick(form, 'input[name="move"][value=""]');
    } else if (code === "KeyS") {
      form.requestSubmit();
      handled = true;
    } else if (code === "KeyN" || code === "KeyP") {
      var link = document.querySelector(code === "KeyN" ? 'a[rel="next"]' : 'a[rel="prev"]');
      if (link) {
        window.location.href = link.href;
        handled = true;
      }
    }
    if (handled) {
      event.preventDefault();
    }
  });
})();
