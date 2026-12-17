// Run the generated guide with stub elements. This checks logic, not browser layout.
"use strict";
const assert = require("node:assert/strict");
const fs = require("node:fs");
const vm = require("node:vm");
const html = fs.readFileSync(process.argv[2], "utf8");
const script = html.match(/<script>([\s\S]*?)<\/script>/)[1];

function element(tag, attrs = {}) {
  return {
    tag, children: [], style: {}, dataset: {}, ...attrs,
    append(...nodes) { this.children.push(...nodes); },
    replaceChildren(...nodes) { this.children = nodes; },
    setAttribute(name, value) { this[name] = value; },
    querySelectorAll(name) { return this.children.filter(node => node.tag === name); },
    querySelector(name) {
      assert.equal(name, ".bar");
      return element("div");
    },
  };
}

const ids = {};
const groups = {"[data-i]": [], "[data-predict]": [], "[data-answer]": []};
for (const [raw, tag] of html.split("<script")[0].matchAll(/<(\w+)[^>]*>/g)) {
  const node = element(tag, {value: raw.match(/ value="([^"]+)"/)?.[1]});
  const id = raw.match(/ id="([^"]+)"/)?.[1];
  if (id) ids[id] = node;
  const attr = raw.match(/ data-(i|predict|answer)="([^"]+)"/);
  if (attr) {
    node.dataset[attr[1]] = attr[2];
    groups["[data-" + attr[1] + "]"].push(node);
  }
}
const option = element("option");
ids.mode.querySelector = name => {
  assert.equal(name, "[value=static_eager]");
  return option;
};
ids.length.value = "128";
ids.workload.value = "prefill";
ids.mode.value = "eager";
ids.evidence = {textContent: html.match(/id="evidence">([\s\S]*?)<\/script>/)[1]};
const rows = JSON.parse(ids.evidence.textContent).results;
const doc = {
  documentElement: {}, getElementById: id => ids[id], querySelectorAll: name => groups[name],
  createElement: element, createElementNS: (_, name) => element(name),
};
vm.runInNewContext(script, {document: doc}, {timeout: 3000});
const gains = {"128": ["+6.59%", "+6.62%", "+22.50%"], "512": ["+6.61%", "+6.50%", "+16.13%"]};
let states = 0;
for (const lang of ["zh", "en"]) {
  ids[lang].onclick();
  assert.equal(doc.documentElement.lang, lang === "zh" ? "zh-CN" : "en");
  for (const el of groups["[data-i]"]) assert.ok(el.textContent, el.dataset.i);
  for (const s of ["128", "512"]) {
    ids.length.value = s;
    ids.length.onchange();
    for (const workload of ["prefill", "rmsnorm"]) {
      const full = workload === "prefill";
      ids.workload.value = workload;
      ids.workload.onchange();
      assert.equal(option.disabled, !full);
      if (!full) assert.equal(ids.mode.value, "graph");
      const modes = full ? ["eager", "static_eager", "graph"] : ["eager", "graph"];
      for (const [i, mode] of modes.entries()) {
        ids.mode.value = mode;
        ids.mode.onchange();
        const row = rows[s][workload][mode];
        const expected = full ? gains[s][i] : row.wall.speedup.toFixed(3) + "×";
        assert.equal(ids.gain.textContent, expected);
        assert.equal(ids.removed.textContent, full ? "112" : "7");
        if (mode === "graph") {
          for (const cell of ids.countRows.children[0].children.slice(1)) assert.equal(cell.textContent, 1);
        }
        const dots = ids.pairs.querySelectorAll("circle");
        assert.equal(dots.length, 30);
        for (const [index, dot] of dots.entries()) {
          dot.onclick();
          const pair = ids.pairValue.textContent;
          assert.ok(pair.startsWith(index % 2 ? "BA" : "AB"));
          assert.ok(pair.includes(row.wall.deltas_us[index].toLocaleString("en-US", {
            minimumFractionDigits: 3, maximumFractionDigits: 3
          }) + " µs"));
        }
        const bins = ids.timeline.children[0].children.filter(x => "data-bin" in x);
        assert.equal(bins.length, 200);
        bins[7].onpointermove({pointerType: "mouse", movementX: 1, movementY: 0});
        assert.equal(ids.bin.value, "8");
        bins[92].onpointermove({pointerType: "mouse", movementX: 0, movementY: 0});
        bins[93].onpointermove({pointerType: "touch", movementX: 0, movementY: 1});
        assert.equal(ids.bin.value, "8");
        bins[22].onclick();
        assert.equal(ids.bin.value, "23");
        assert.equal(ids.binIndex.textContent, "23 / 100");
        // The same cursor selects the same relative interval in both traces.
        const selection = ids.binDetails.textContent;
        bins[122].onclick();
        assert.equal(ids.binDetails.textContent, selection);
        for (const index of [0, 22, 99]) {
          ids.bin.value = String(index + 1);
          ids.bin.oninput();
          const {native, triton} = row.traces;
          assert.ok(ids.binDetails.textContent.includes("Native " + native.counts.all[index] + " "));
          assert.ok(ids.binDetails.textContent.includes("Triton " + triton.counts.all[index] + " "));
          assert.ok(ids.bin["aria-valuetext"].includes(ids.binDetails.textContent));
        }
        assert.equal(ids.compareRows.children[0].children[3]["data-label"],
          lang === "zh" ? "吞吐提升" : "Throughput gain");
        states++;
      }
      if (full) {
        ids.mode.value = "static_eager";
        ids.mode.onchange();
      }
    }
  }
}
groups["[data-predict]"].find(b => b.dataset.predict === "graph").onclick();
groups["[data-answer]"].find(b => b.dataset.answer === "yes").onclick();
assert.match(ids.predictionFeedback.textContent, /Correct/);
assert.match(ids.quizFeedback.textContent, /112/);
ids.timeline.clientWidth = 266;
ids.zoom.value = "20";
ids.zoom.oninput();
assert.equal(ids.timeline.children[0].children.filter(x => "data-bin" in x).length, 40);
assert.equal(ids.bin.max, "20");
assert.equal(ids.bin.value, "20");
assert.equal(ids.binIndex.textContent, "20 / 20");
assert.equal(ids.timeline.children[0].viewBox, "0 0 266 220");
ids.share.value = "100";
ids.localSpeed.value = "2";
ids.share.oninput();
assert.match(ids.amdahlValue.textContent, /2\.000×/);
assert.equal(states, 20);
console.log("PASS · 20 control states, 600 pair selections, histogram, quizzes and sliders.");
