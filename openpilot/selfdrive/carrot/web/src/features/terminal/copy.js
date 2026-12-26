// Read the active grid once. The canvas, raw PTY stream and support overlay
// do not represent the text that actually remains in the terminal.
export function terminalSnapshot(term, fallback = "") {
  const buffer = term?.buffer?.active;
  if (!buffer) return { text: fallback, scroll: 1 };
  const parts = [];
  const start = term.getSelectionPosition?.()?.start;
  let offset = 0;
  let selectedAt = -1;
  for (let i = 0; i < buffer.length; i++) {
    const line = buffer.getLine(i);
    if (!line) continue;
    if (i && !line.isWrapped) {
      parts.push("\n");
      offset++;
    }
    if (start?.y === i) selectedAt = offset + line.translateToString(false, 0, start.x).length;
    const row = line.translateToString(true);
    parts.push(row);
    offset += row.length;
  }
  const text = parts.join("").replace(/\n+$/, "");
  const selected = term.getSelection?.().replace(/\r\n/g, "\n");
  const scroll = buffer.baseY ? buffer.viewportY / buffer.baseY : 1;
  const range = selectedAt >= 0 && selected && text.startsWith(selected, selectedAt)
    ? [selectedAt, selectedAt + selected.length] : null;
  return { text, scroll, range };
}

// Most LAN connections to port 7000 use HTTP. Keep the actual read-only
// field selected for the native copy menu when clipboard access is denied.
export async function copyTerminalText(field, all) {
  const doc = field.ownerDocument;
  const text = field.value;
  const start = all ? 0 : field.selectionStart;
  const end = all ? text.length : field.selectionEnd;
  if (end <= start) return false;
  try {
    const clipboard = doc.defaultView.navigator.clipboard;
    if (clipboard?.writeText) {
      await clipboard.writeText(text.slice(start, end));
      return true;
    }
  } catch { /* Try the visible selection below. */ }
  // Permission can resolve after dismissal or after opening a new snapshot.
  if (field.value !== text || !field.isConnected) return false;
  field.focus({ preventScroll: true });
  if (doc.activeElement !== field) return false;
  field.setSelectionRange(start, end);
  try {
    return doc.execCommand("copy") === true;
  } catch {
    return false;
  }
}

export function createTerminalCopy(dialog) {
  if (!dialog) return null;
  const field = dialog.querySelector("#terminalCopyText");
  const hint = dialog.querySelector("#terminalCopyHint");
  const selected = dialog.querySelector("#btnTerminalCopySelected");
  const all = dialog.querySelector("#btnTerminalCopyAll");
  const updateSelection = () => {
    selected.disabled = field.selectionStart === field.selectionEnd;
  };
  let request = 0;
  async function copy(everything) {
    const current = ++request;
    const ok = await copyTerminalText(field, everything);
    if (!dialog.open || request !== current) return;
    const key = everything ? "terminal_copy_all_done" : "terminal_copy_selected_done";
    hint.textContent = ok ? getUIText(key, "Copied") : getUIText("terminal_copy_manual", "Use Copy on the selected text.");
  }

  // The page-wide double-tap guard cancels the next click within 300 ms.
  // Keep native selection and quick Copy → Close taps inside this dialog.
  dialog.addEventListener("touchend", (event) => event.stopPropagation(), { passive: true });
  selected.addEventListener("click", () => copy(false));
  all.addEventListener("click", () => copy(true));
  dialog.querySelector("#btnTerminalCopyClose").addEventListener("click", () => dialog.close());
  field.addEventListener("select", updateSelection);
  dialog.addEventListener("close", () => {
    if (dialog.open) return;
    document.removeEventListener("selectionchange", updateSelection);
    field.value = "";
    hint.textContent = "";
  });

  return {
    open(term, fallback) {
      request++;
      const { text, scroll, range } = terminalSnapshot(term, fallback);
      field.value = text;
      all.disabled = !text.trim();
      hint.textContent = all.disabled
        ? getUIText("terminal_copy_empty", "No output to copy.")
        : getUIText("terminal_copy_hint", "Touch and hold or drag to select.");
      dialog.showModal();
      field.scrollTop = (field.scrollHeight - field.clientHeight) * scroll;
      if (range) {
        field.focus({ preventScroll: true });
        field.setSelectionRange(...range);
      }
      updateSelection();
      document.addEventListener("selectionchange", updateSelection);
    },
    close() { dialog.close(); },
  };
}
