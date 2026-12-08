// Build the slide deck: one self-contained HTML file and its PDF.
//   cd docs/slides && npm install && node build_slides.mjs
// src/slides.src.html  slide content; math as $...$ and $$...$$
// src/vendor.css       embedded fonts (Source Serif 4, DM Sans, IBM Plex Mono, KaTeX) and KaTeX CSS
// Output: LexGraph-VN_slides.html (open in a browser; arrows / click to navigate, F for full screen)
//         Group06_Slide.pdf       (printed with headless Chrome, one 1600x900 page per slide)
import { readFileSync, writeFileSync, existsSync } from "node:fs";
import { execFileSync } from "node:child_process";
import { fileURLToPath, pathToFileURL } from "node:url";
import path from "node:path";
import katex from "katex";

const dir = path.dirname(fileURLToPath(import.meta.url));
const src = readFileSync(path.join(dir, "src/slides.src.html"), "utf8");
const vendor = readFileSync(path.join(dir, "src/vendor.css"), "utf8");

// Render math only in the slide markup, not in the navigation script (which uses ${...}).
const cut = src.indexOf("<script>");
let body = src.slice(0, cut).replace("/*VENDOR*/", () => vendor);
const tex = (s, displayMode) => katex.renderToString(s, { displayMode, output: "html", throwOnError: true });
const head = body.indexOf("</style>");
const css = body.slice(0, head), markup = body.slice(head);
const rendered = markup
  .replace(/\$\$([\s\S]+?)\$\$/g, (_, s) => tex(s.trim(), true))
  .replace(/\$([^$\n]+?)\$/g, (_, s) => tex(s, false));
const html = css + rendered + src.slice(cut);
const outHtml = path.join(dir, "LexGraph-VN_slides.html");
writeFileSync(outHtml, html);
console.log("wrote", outHtml, (html.length / 1024).toFixed(0) + " KiB");

const chromes = [
  process.env.CHROME,
  "/Applications/Google Chrome.app/Contents/MacOS/Google Chrome",
  "/Applications/Microsoft Edge.app/Contents/MacOS/Microsoft Edge",
  "/usr/bin/google-chrome", "/usr/bin/chromium",
].filter(Boolean);
const chrome = chromes.find((c) => existsSync(c));
if (!chrome) { console.log("no Chrome found: skipped the PDF (set CHROME=...)"); process.exit(0); }
const outPdf = path.join(dir, "Group06_Slide.pdf");
execFileSync(chrome, [
  "--headless", "--disable-gpu", "--no-pdf-header-footer", "--virtual-time-budget=4000",
  `--print-to-pdf=${outPdf}`, pathToFileURL(outHtml).href,
], { stdio: ["ignore", "ignore", "ignore"] });
console.log("wrote", outPdf);
