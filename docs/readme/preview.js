/* All documents, figures and source files are local. */
const outline = document.querySelector("details.outline");
if (outline) {
  document.addEventListener("click", event => {
    if (!outline.contains(event.target) || event.target.closest("nav a")) outline.open = false;
  });
  document.addEventListener("keydown", event => {
    if (event.key === "Escape" && outline.open) {
      outline.open = false;
      outline.querySelector("summary").focus();
    }
  });
}
for (const block of document.querySelectorAll(".snippet")) {
  const code = block.querySelector("pre code");
  const button = document.createElement("button");
  button.type = "button";
  button.className = "copy";
  button.textContent = "Copy";
  button.setAttribute("aria-label", "Copy code");
  button.addEventListener("click", async () => {
    let ok = false;
    try {
      await navigator.clipboard.writeText(code.textContent);
      ok = true;
    } catch {
      const range = document.createRange();
      range.selectNodeContents(code);
      const selection = window.getSelection();
      selection.removeAllRanges();
      selection.addRange(range);
      try { ok = document.execCommand("copy"); } catch { ok = false; }
      if (ok) selection.removeAllRanges();
    }
    button.textContent = ok ? "Copied" : "Selected";
    window.setTimeout(() => {button.textContent = "Copy";}, 1800);
  });
  block.appendChild(button);
}
