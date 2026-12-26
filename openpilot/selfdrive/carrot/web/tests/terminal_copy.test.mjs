import assert from "node:assert/strict";
import test from "node:test";

import { copyTerminalText, createTerminalCopy, terminalSnapshot } from "../src/features/terminal/copy.js";

test("rapid touches in the copy dialog keep native selection and button clicks", () => {
  const dialog = new EventTarget();
  dialog.querySelector = () => new EventTarget();
  createTerminalCopy(dialog);
  for (let i = 0; i < 2; i++) {
    const tap = new Event("touchend", { bubbles: true, cancelable: true });
    dialog.dispatchEvent(tap);
    assert.equal(tap.cancelBubble, true);
    assert.equal(tap.defaultPrevented, false);
  }
});

function grid(rows) {
  return {
    buffer: {
      active: {
        length: rows.length, baseY: 10, viewportY: 3,
        getLine(index) {
          const [text, isWrapped] = rows[index];
          return { isWrapped, translateToString: (_trim, start, end) => text.slice(start, end) };
        },
      },
    },
  };
}

test("snapshot joins soft wraps, preserves indentation, blank lines and literal markup", () => {
  const term = grid([["주 카메라"], [" 상태", true], [""], ["  <button>"], [""], [""]]);
  const snapshot = terminalSnapshot(term);
  assert.equal(snapshot.text, "주 카메라 상태\n\n  <button>");
  assert.equal(snapshot.scroll, 0.3);
  assert.equal(terminalSnapshot(null, "  fallback").text, "  fallback");
  assert.equal(terminalSnapshot(grid([[""], [""]])).text, "");
});

test("a prior mouse selection uses its buffer location even on repeated lines", () => {
  const term = grid([["abc"], ["abc"], ["abc"]]);
  term.getSelectionPosition = () => ({ start: { x: 1, y: 1 } });
  term.getSelection = () => "bc\r\na";
  const { text, range } = terminalSnapshot(term);
  assert.deepEqual(range, [5, 9]);
  assert.equal(text.slice(...range), "bc\na");
  term.getSelection = () => "stale";
  assert.equal(terminalSnapshot(term).range, null);
});

function makeField(clipboard, legacy = true) {
  const calls = [];
  const field = {
    value: "abc한글def", isConnected: true, selectionStart: 3, selectionEnd: 5,
    focus() { this.ownerDocument.activeElement = this; },
    setSelectionRange(start, end) { this.selectionStart = start; this.selectionEnd = end; },
    ownerDocument: {
      defaultView: { navigator: { clipboard } },
      execCommand(command) {
        calls.push([command, field.value.slice(field.selectionStart, field.selectionEnd)]);
        return legacy;
      },
    },
  };
  return { field, calls };
}

test("HTTPS copies only the chosen range unless all is explicitly requested", async () => {
  const copied = [];
  const { field, calls } = makeField({ writeText: async (value) => copied.push(value) });
  assert.equal(await copyTerminalText(field, false), true);
  assert.equal(await copyTerminalText(field, true), true);
  field.selectionEnd = field.selectionStart;
  assert.equal(await copyTerminalText(field, false), false);
  assert.deepEqual(copied, ["한글", "abc한글def"]);
  assert.deepEqual(calls, []);
});

test("LAN HTTP uses the visible field and preserves native selection on failure", async () => {
  const { field, calls } = makeField();
  assert.equal(await copyTerminalText(field, false), true);
  assert.equal(await copyTerminalText(field, true), true);
  assert.deepEqual(calls, [["copy", "한글"], ["copy", field.value]]);
  const blocked = makeField({ writeText: async () => { throw new Error("blocked"); } }, false);
  assert.equal(await copyTerminalText(blocked.field, false), false);
  assert.deepEqual(blocked.calls, [["copy", "한글"]]);
  assert.equal(blocked.field.ownerDocument.activeElement, blocked.field);
});

test("clipboard denial after closing must not copy a different session or focus the shell", async () => {
  let reject;
  const { field, calls } = makeField({ writeText: () => new Promise((_, fail) => { reject = fail; }) });
  const result = copyTerminalText(field, true);
  field.value = "other session";
  reject(new Error("denied"));
  assert.equal(await result, false);
  assert.equal(field.ownerDocument.activeElement, undefined);
  assert.deepEqual(calls, []);
});
