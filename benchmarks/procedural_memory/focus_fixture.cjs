// Isolated Chromium fixture. Only "evaluate" discloses DOM state to the judge.
// Each line on stdin and stdout is one JSON object. No navigation or host input.
const { chromium } = require("playwright-core");
const { createInterface } = require("node:readline");
const { once } = require("node:events");

const viewport = { width: 1920, height: 1080 };
const printable = value => typeof value === "string" && /^[ -~]{1,128}$/.test(value);
const markup = `<!doctype html>
<meta charset="utf-8">
<meta http-equiv="Content-Security-Policy" content="default-src 'none'; style-src 'unsafe-inline'">
<style>
  * { box-sizing:border-box }
  body { margin:0; font:22px Arial,sans-serif; color:#242733; user-select:none }
  main { position:absolute; padding:50px; background:white; border:1px solid #d8dae0; border-radius:18px }
  h1 { font-size:32px; margin:0 0 32px; padding-bottom:20px; border-bottom:2px solid #ebedf0 }
  section { display:grid; gap:15px; align-items:center; margin-top:35px }
  .inline section { grid-template-columns:200px auto }
  label { display:block; width:200px; padding:13px 0; text-align:center; font-weight:bold;
          color:white; background:#585c6b; border-radius:6px }
  input { appearance:none; outline:none; background:white; border:4px solid #a8aab5;
          border-radius:0; width:100%; min-width:0; caret-color:transparent; color:#151515;
          font:26px Arial,sans-serif; padding:0 14px }
  input:focus { border-color:#6a506c }
  #label { background:rgb(31,89,170) }
  #field { border-color:rgb(12,134,115) }
  #field:focus { border-color:rgb(190,82,38) }
</style>
<main>
  <h1></h1>
  <section id="target"><label id="label">Destination</label><input id="field" autocomplete="off"></section>
  <section id="other"><label for="notes">Notes</label><input id="notes" autocomplete="off"></section>
</main>`;

function configure({ variant, mode }) {
    const panel = document.querySelector("main");
    const field = document.querySelector("#field");
    const label = document.querySelector("#label");
    const theme = Math.floor(variant / 8);
    document.body.style.background = ["#eef2f7", "#f5f0e8", "#efeafa", "#e5f1ed", "#f9eaee", "#e3eff8"][theme];
    document.querySelector("h1").textContent =
        ["Travel desk", "Shipping", "New route", "Work order", "Itinerary", "Delivery"][theme];
    Object.assign(panel.style, {
        left: 110 + (variant * 127) % 680 + "px",
        top: 95 + (variant * 89) % 325 + "px",
        width: 746 + (variant * 53) % 328 + "px",
    });
    panel.classList.toggle("inline", Boolean(variant & 1));
    if (variant & 2) panel.append(document.querySelector("#target"));
    for (const input of document.querySelectorAll("input")) {
        input.style.height = 60 + ((variant * 11) % 36) + "px";
    }
    // No hover, active or focus styling reveals the mode before a real focus change.
    if (mode === "label" || mode === "both") label.htmlFor = field.id;
    if (mode === "label" || mode === "blocked") {
        field.addEventListener("mousedown", event => event.preventDefault());
    }
    window.audit = { writes: 0, wrong: false };
    document.addEventListener("input", event => {
        window.audit.writes++;
        if (event.target !== field) window.audit.wrong = true;
    });
}

async function run() {
    const browser = await chromium.launch({ executablePath: process.env.PM_CHROMIUM, headless: true });
    const lines = createInterface({ input: process.stdin, crlfDelay: Infinity });
    let context, page, expected;
    async function dispatch(command) {
        const { op, variant, mode, value, x, y, text } = command;
        if (op === "close") return { ok: true };
        if (op === "reset") {
            if (context) await context.close();
            page = undefined;
            if (!Number.isInteger(variant) || variant < 0 || variant > 47 ||
                !["label", "field", "both", "blocked"].includes(mode) || !printable(value)) {
                return { error: "invalid_reset" };
            }
            context = await browser.newContext({ viewport, deviceScaleFactor: 1, offline: true, serviceWorkers: "block" });
            await context.route("**/*", route => route.abort());
            page = await context.newPage();
            await page.setContent(markup);
            await page.evaluate(configure, { variant, mode });
            expected = value;
        } else if (!page) {
            return { error: "reset_required" };
        } else if (op === "click") {
            if (!Number.isInteger(x) || !Number.isInteger(y) || x < 0 || x >= viewport.width || y < 0 || y >= viewport.height) {
                return { error: "invalid_point" };
            }
            await page.mouse.click(x, y);
        } else if (op === "type") {
            if (!printable(text)) return { error: "invalid_text" };
            await page.keyboard.insertText(text);
        } else if (op === "evaluate") {
            return page.evaluate(goal => {
                const field = document.querySelector("#field");
                return { correct: !window.audit.wrong && field.value === goal, ...window.audit,
                         focused: document.activeElement === field };
            }, expected);
        } else if (op !== "wait") {
            return { error: "invalid_command" };
        }
        return { png: (await page.screenshot({ type: "png", caret: "hide" })).toString("base64") };
    }
    try {
        for await (const line of lines) {
            let response;
            try {
                response = await dispatch(JSON.parse(line));
            } catch {
                page = undefined;
                response = { error: "fixture_error" };
            }
            if (!process.stdout.write(JSON.stringify(response) + "\n")) await once(process.stdout, "drain");
            if (response.ok) break;
        }
    } finally {
        lines.close();
        process.stdin.pause();
        await browser.close();
    }
}

run().catch(() => {
    process.stdout.write('{"error":"browser_error"}\n');
    process.exitCode = 1;
});
