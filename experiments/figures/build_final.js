// ECE 253 final presentation, team =love. Usage: node build_final.js <tiles dir> <out.pptx>
const fs = require("fs");
const path = require("path");
const pptxgen = require("pptxgenjs");
const { applyTheme } = require("/root/.claude/skills/synced/744b117f-001c-4682-b550-0b0ace2aa6f1_6cf1d25b-351e-4561-ba48-2e9cae96c807/pptx/scripts/apply_theme.js");

const TILES = process.argv[2];
const OUT = process.argv[3] || "deck.pptx";
const META = JSON.parse(fs.readFileSync(path.join(TILES, "tiles.json"), "utf8"));
const imgSize = (p) => {
  const b = fs.readFileSync(p);
  if (b[0] === 0x89) return { w: b.readUInt32BE(16), h: b.readUInt32BE(20) };
  let i = 2; // JPEG: walk to the SOF marker
  while (i < b.length) { const m = b[i + 1], len = b.readUInt16BE(i + 2); if (m >= 0xc0 && m <= 0xc3) return { h: b.readUInt16BE(i + 5), w: b.readUInt16BE(i + 7) }; i += 2 + len; }
  throw new Error("size " + p);
};

const THEME = {
  name: "Night Plate",
  headFontFace: "Cambria",
  bodyFontFace: "Calibri",
  colors: {
    dk1: "1B2433", lt1: "FFFFFF", dk2: "0E1726", lt2: "F3F5F8",
    accent1: "2A78D6", accent2: "EB6834", accent3: "17915F", accent4: "EDA100",
    accent5: "5E6B7E", accent6: "C9D1DC", hlink: "2A78D6", folHlink: "5E6B7E",
  },
};
const HEX = THEME.colors;
const pres = new pptxgen();
pres.layout = "LAYOUT_WIDE"; // 13.333 x 7.5 in
pres.title = "When Does Enhancement Help? Final Presentation";
pres.author = "Jingjie Qiu, Tien-Ning Lee";
pres.theme = { headFontFace: THEME.headFontFace, bodyFontFace: THEME.bodyFontFace };
const C = pres.SchemeColor;
const TINT = "EAF2FC"; // light wash of accent1 for the "ours" column

// ---------- layouts ----------
pres.defineSlideMaster({ title: "TITLE_DARK", background: { color: HEX.dk2 }, objects: [] });
pres.defineSlideMaster({
  title: "CONTENT",
  background: { color: HEX.lt1 },
  objects: [
    { placeholder: { options: { name: "title", type: "title", x: 0.6, y: 0.62, w: 12.1, h: 0.72, fontFace: THEME.headFontFace, fontSize: 26, bold: true, color: C.text2, align: "left", valign: "middle", margin: 0 }, text: "" } },
    { text: { text: "=love  ·  ECE 253 Final Presentation", options: { x: 0.6, y: 7.05, w: 6, h: 0.28, fontSize: 10, color: C.accent5, margin: 0 } } },
  ],
  slideNumber: { x: 12.2, y: 7.05, w: 0.5, h: 0.28, fontSize: 10, color: C.accent5, align: "right" },
});

// ---------- helpers ----------
function tag(slide, text) {
  slide.addText(text, {
    x: 0.6, y: 0.28, w: 0.105 * text.length + 0.5, h: 0.32, shape: pres.shapes.ROUNDED_RECTANGLE, rectRadius: 0.16,
    fill: { color: C.text1 }, color: C.background1, fontSize: 11, bold: true, charSpacing: 1.5, align: "center", valign: "middle",
    margin: 0, isTextBox: true, objectName: "section tag",
  });
}
function img(slide, file, x, y, w, h, name, fit = "contain") {
  const p = path.join(TILES, file); const s = imgSize(p);
  let W = w, H = w * s.h / s.w;
  if (fit === "contain" && H > h) { H = h; W = h * s.w / s.h; }
  slide.addImage({ path: p, x: x + (w - W) / 2, y: y + (h - H) / 2, w: W, h: H, altText: name, objectName: name });
  return { x: x + (w - W) / 2, y: y + (h - H) / 2, w: W, h: H };
}
function text(slide, t, o) { slide.addText(t, Object.assign({ isTextBox: true, margin: 0, fontSize: 14, color: C.text1, valign: "top" }, o)); }
function card(slide, x, y, w, h, name, fill) {
  slide.addShape(pres.shapes.ROUNDED_RECTANGLE, { x, y, w, h, rectRadius: 0.12, fill: { color: fill || C.background2 }, line: { color: fill || C.background2, width: 0.5 }, objectName: name });
}
function stat(slide, x, y, w, big, small, name, color) {
  card(slide, x, y, w, 1.12, name + " card");
  text(slide, big, { x: x + 0.25, y: y + 0.12, w: w - 0.5, h: 0.5, fontFace: THEME.headFontFace, fontSize: 24, bold: true, color: color || C.accent1, valign: "middle", objectName: name + " number" });
  text(slide, small, { x: x + 0.25, y: y + 0.62, w: w - 0.5, h: 0.42, fontSize: 12, color: C.accent5, objectName: name + " label" });
}
function arrow(slide, x1, y1, x2, y2, name) {
  slide.addShape(pres.shapes.LINE, { x: Math.min(x1, x2), y: Math.min(y1, y2), w: Math.abs(x2 - x1) || 0.001, h: Math.abs(y2 - y1) || 0.001,
    flipV: y2 < y1, line: { color: HEX.accent5, width: 1.5, endArrowType: "triangle" }, objectName: name });
}
function box(slide, x, y, w, h, t, o = {}) {
  slide.addText(t, Object.assign({ x, y, w, h, shape: pres.shapes.ROUNDED_RECTANGLE, rectRadius: 0.1, fill: { color: C.background2 }, line: { color: C.accent6, width: 1 },
    fontSize: 13, color: C.text1, align: "center", valign: "middle", margin: 0.06, isTextBox: true }, o));
}

// ---------- example slide: 2 own rows + 2 CCPD rows ----------
function examples(slide, key, ownCols, ccpdCols, oursIdx, ownRec, ccpdRec, methods) {
  card(slide, 0.6, 1.4, 12.1, 0.5, "methods strip", TINT);
  text(slide, methods.map((m, i) => [{ text: m[0] + "  ", options: { bold: true, color: C.accent1 } }, { text: m[1], options: { breakLine: i < methods.length - 1 } }]).flat(),
    { x: 0.8, y: 1.43, w: 11.7, h: 0.44, fontSize: 11.5, valign: "middle", objectName: "methods" });
  text(slide, "Our photos: the middle three characters are hidden for privacy, so a ✗ can come from a hidden character.",
    { x: 4.6, y: 7.05, w: 7.4, h: 0.28, fontSize: 10, color: C.accent5, align: "right", objectName: "privacy note" });
  const LX = 0.6, LW = 2.0, CX = 2.75, CW = 2.5, TW = 2.3;
  const bands = [
    { ds: "own", head: "Our photos", rec: ownRec, cols: ownCols, y: 2.0, th: 0.8, pitch: 1.12 },
    { ds: "ccpd", head: "CCPD", rec: ccpdRec, cols: ccpdCols, y: 4.67, th: 0.56, pitch: 0.92 },
  ];
  for (const b of bands) {
    const rowsTop = b.y + 0.42, rowsH = 2 * b.pitch - 0.04;
    card(slide, CX + oursIdx * CW + 0.03, b.y - 0.02, CW - 0.06, rowsTop - b.y + rowsH, `${b.ds} ours column`, TINT);
    text(slide, [{ text: b.head, options: { bold: true, breakLine: true } }, { text: b.rec, options: { fontSize: 11, color: C.accent5 } }],
      { x: LX, y: b.y, w: LW, h: 0.42, fontSize: 15, objectName: `${b.ds} band label` });
    b.cols.forEach((c, i) => text(slide, c, { x: CX + i * CW, y: b.y + 0.04, w: CW, h: 0.34, align: "center", fontSize: 13, bold: i === oursIdx,
      color: i === oursIdx ? C.accent1 : C.text1, objectName: `${b.ds} column ${i}` }));
    for (let r = 0; r < 2; r++) {
      const y = rowsTop + r * b.pitch, lab = META[`${key}_${b.ds}_${r}`].label.split(" · ");
      text(slide, [{ text: lab[0], options: { bold: true, breakLine: true } }, { text: lab.slice(1).join(" · "), options: { color: C.accent5 } }],
        { x: LX, y: y + b.th / 2 - 0.25, w: LW, h: 0.5, fontSize: 12, valign: "middle", objectName: `${b.ds} row ${r} label` });
      for (let c = 0; c < 4; c++) {
        const k = `${key}_${b.ds}_${r}_${c}`, m = META[k];
        img(slide, `${k}.png`, CX + c * CW + (CW - TW) / 2, y, TW, b.th, `${b.ds} row ${r} ${b.cols[c].replace(/\n/g, " ")}`);
        text(slide, [{ text: m.ok ? "✓ " : "✗ ", options: { bold: true } }, { text: m.read }], {
          x: CX + c * CW, y: y + b.th + 0.03, w: CW, h: 0.24, align: "center", fontSize: 12, color: m.ok ? C.accent3 : C.accent5, bold: m.ok, objectName: `${k} read` });
      }
    }
  }
}

// ---------- results slide: two native bar charts + three takeaways ----------
function barChart(slide, x, y, w, h, title, items, name) {
  text(slide, title, { x, y, w, h: 0.32, fontSize: 14, bold: true, objectName: name + " title" });
  const colors = items.map((it) => ({ ref: HEX.accent5, base: HEX.accent6, ours: HEX.accent1 }[it[2]]));
  slide.addChart(pres.charts.BAR, [{ name: "Exact plate accuracy (%)", labels: items.map((i) => i[0]), values: items.map((i) => i[1]) }], {
    x, y: y + 0.36, w, h: h - 0.36, barDir: "bar", catAxisOrientation: "maxMin", chartColors: colors, barGapWidthPct: 45,
    showValue: true, dataLabelPosition: "outEnd", dataLabelFormatCode: '0.0"%"', dataLabelFontSize: 12, dataLabelColor: HEX.dk1, dataLabelFontFace: "+mn-lt",
    catAxisLabelFontSize: 12, catAxisLabelColor: HEX.dk1, catAxisLabelFontFace: "+mn-lt", catAxisLineShow: false,
    valAxisHidden: true, valAxisMinVal: 0, valAxisMaxVal: Math.ceil(Math.max(...items.map((i) => i[1])) * 1.25 / 5) * 5,
    valGridLine: { style: "none" }, catGridLine: { style: "none" }, showLegend: false, showTitle: false, objectName: name,
  });
}
function results(slide, left, right, stats) {
  barChart(slide, 0.6, 1.5, 5.95, 3.95, left.title, left.items, "own results chart");
  barChart(slide, 6.85, 1.5, 5.9, 3.95, right.title, right.items, "CCPD results chart");
  text(slide, [{ text: "■ ", options: { color: C.accent1 } }, { text: "ours     " }, { text: "■ ", options: { color: C.accent5 } }, { text: "no processing     " },
    { text: "■ ", options: { color: C.accent6 } }, { text: "existing methods     ·  exact plate accuracy = every character right" }],
    { x: 0.6, y: 5.45, w: 12.1, h: 0.26, fontSize: 11, color: C.accent5, objectName: "chart key" });
  stats.forEach((s, i) => stat(slide, 0.6 + i * 4.1, 5.82, 3.95, s[0], s[1], `takeaway ${i + 1}`, s[2]));
}

// =============================== SLIDES ===============================
// 1 Title
{
  const s = pres.addSlide({ masterName: "TITLE_DARK" });
  text(s, "ECE 253 · FINAL PRESENTATION", { x: 0.7, y: 1.2, w: 5.6, h: 0.35, fontSize: 13, bold: true, charSpacing: 2, color: C.accent4, objectName: "kicker" });
  text(s, "When Does Enhancement Help?", { x: 0.7, y: 1.7, w: 5.8, h: 1.3, fontFace: THEME.headFontFace, fontSize: 38, bold: true, color: C.background1, objectName: "title" });
  text(s, "Low-light and motion-blur preprocessing for night-time license plate recognition", { x: 0.7, y: 3.05, w: 5.6, h: 0.9, fontSize: 18, color: C.accent6, objectName: "subtitle" });
  text(s, [{ text: "Team =love", options: { bold: true, breakLine: true } }, { text: "Jingjie (Joe) Qiu  ·  Tien-Ning Lee" }], { x: 0.7, y: 4.6, w: 5.6, h: 0.75, fontSize: 16, color: C.background1, objectName: "team" });
  const a = img(s, "hero_in.jpg", 8.6, 0.55, 4.1, 3.0, "dark garage photo as captured", "contain");
  const b = img(s, "hero_out.jpg", 8.6, 3.9, 4.1, 3.0, "same photo after adaptive gamma and NLM", "contain");
  text(s, "As captured (mean brightness 0.7 / 255)", { x: a.x, y: a.y + a.h + 0.04, w: a.w, h: 0.26, fontSize: 11, color: C.accent6, objectName: "hero caption 1" });
  text(s, "After adaptive γ → NLM: plate read correctly", { x: b.x, y: b.y + b.h + 0.04, w: b.w, h: 0.26, fontSize: 11, color: C.accent6, objectName: "hero caption 2" });
  s.addNotes("[Joe] Hi, we're team =love. Our question: at night, does cleaning up an image actually help a plate reader, or does it only make the picture look nicer? On the right is one of our own photos, before and after. (0:15)");
}
// 2 Objective
{
  const s = pres.addSlide({ masterName: "CONTENT" }); tag(s, "OBJECTIVE & ARTIFACTS");
  s.addText("We change what a frozen plate reader sees, then measure the system", { placeholder: "title" });
  const y = 1.75, h = 1.15, ws = [2.0, 1.9, 2.9, 2.35, 2.05], gap = 0.22; let x = 0.6; const xs = [];
  ws.forEach((w) => { xs.push(x); x += w + gap; });
  box(s, xs[0], y, ws[0], h, "Camera frame\nnight street / garage", { objectName: "block camera" });
  box(s, xs[1], y, ws[1], h, "Plate\nlocalization", { objectName: "block localization" });
  box(s, xs[2], y - 0.12, ws[2], h + 0.24, [{ text: "Artifact reduction", options: { bold: true, breakLine: true, fontSize: 15 } }, { text: "our study: low light · motion blur · both" }],
    { fill: { color: TINT }, line: { color: C.accent1, width: 1.5 }, objectName: "block artifact reduction" });
  box(s, xs[3], y, ws[3], h, "Frozen recognizer\nLPRNet · RapidOCR", { objectName: "block recognizer" });
  box(s, xs[4], y, ws[4], h, "Plate string\n→ metrics", { objectName: "block metrics" });
  for (let i = 0; i < 4; i++) arrow(s, xs[i] + ws[i] + 0.02, y + h / 2, xs[i + 1] - 0.02, y + h / 2, `arrow ${i + 1}`);
  const cards = [
    ["Artifacts", "Low light: short exposure, few photons, strong noise\nMotion blur: the camera moves during the exposure\nBoth at once"],
    ["Recognizers (never retrained)", "LPRNet trained on CCPD: Chinese plates\nRapidOCR (PP-OCR): our US plates\nTD-CE learns through LPRNet's loss, LPRNet stays fixed"],
    ["System metrics", "Exact plate accuracy: every character right\nCharacter error rate (CER)\nPlates fixed / broken vs. no processing, McNemar test"],
  ];
  cards.forEach((c, i) => {
    const cx = 0.6 + i * 4.1; card(s, cx, 3.65, 3.95, 2.95, `card ${c[0]}`);
    text(s, c[0], { x: cx + 0.3, y: 3.85, w: 3.4, h: 0.4, fontSize: 16, bold: true, color: i === 2 ? C.accent1 : C.text1, objectName: `card ${i} title` });
    text(s, c[1].split("\n").map((l, j, a) => ({ text: l, options: { bullet: true, breakLine: j < a.length - 1 } })), { x: cx + 0.3, y: 4.35, w: 3.4, h: 2.1, fontSize: 14, paraSpaceAfter: 6, objectName: `card ${i} body` });
  });
  s.addNotes("[Tien-Ning] Our system is the pipeline on top. A camera frame comes in, we crop the plate, and then comes the part we study: artifact reduction. A frozen recognizer reads the string: LPRNet for the Chinese CCPD plates, RapidOCR for our US plates. We never retrain the recognizer; we only change what it sees. The artifacts are low light, where a short exposure leaves few photons and strong noise, and motion blur from a moving camera, plus both at once. Our main metric is exact plate accuracy: every character must be right. We also report character error rate, and count how many plates each method fixed or broke versus doing nothing, tested with McNemar. (0:50)");
}
// 3 Dataset
{
  const s = pres.addSlide({ masterName: "CONTENT" }); tag(s, "DATASET");
  s.addText("Our own night photos for realism, CCPD for statistical power", { placeholder: "title" });
  const conds = [["ref", "Reference"], ["dark", "Dark"], ["blur", "Motion blur"], ["darkblur", "Dark + blur"]], cars = ["car01", "car04", "car05"];
  const X = 0.6, W = 1.72, Hh = 1.29, G = 0.1, Y = 1.85;
  conds.forEach((c, j) => text(s, c[1], { x: X + j * (W + G), y: 1.5, w: W, h: 0.3, fontSize: 13, bold: true, align: "center", objectName: `mosaic header ${c[0]}` }));
  cars.forEach((car, i) => conds.forEach((c, j) => img(s, `ds_${car}_${c[0]}.jpg`, X + j * (W + G), Y + i * (Hh + G), W, Hh, `${car} ${c[1]}`, "cover")));
  text(s, "11/24 night · one iPhone · plates pixelated for privacy", { x: X, y: Y + 3 * (Hh + G) + 0.02, w: 4 * W + 3 * G, h: 0.26, fontSize: 11, color: C.accent5, objectName: "mosaic caption" });
  const RX = 8.15;
  stat(s, RX, 1.5, 4.55, "14 cars · 131 photos", "Collected by us: 16 reference · 37 dark · 56 blur · 22 dark + blur", "own data");
  text(s, "Each car shot in all four conditions; plate strings checked by hand; 93 plate boxes located by OCR, 6 by hand, 31 estimated (plate not recorded).",
    { x: RX, y: 2.8, w: 4.55, h: 0.95, fontSize: 13, color: C.text1, objectName: "own data note" });
  const rows = [["CCPD split", "Images", "Used for"], ["Test sample", "1,693", "all comparisons"], ["Validation", "713", "thresholds, gates only"], ["Training crops", "16,260", "TD-CE only"]];
  s.addTable(rows.map((r, i) => r.map((v) => ({ text: v, options: { bold: i === 0, color: i === 0 ? HEX.lt1 : HEX.dk1, fill: { color: i === 0 ? HEX.dk1 : (i % 2 ? HEX.lt2 : HEX.lt1) } } }))),
    { x: RX, y: 3.95, w: 4.55, colW: [1.6, 1.05, 1.9], rowH: 0.42, fontSize: 13, fontFace: THEME.bodyFontFace, border: { type: "none" }, valign: "middle", margin: 0.08, objectName: "CCPD table" });
  text(s, "CCPD: public Chinese plates. Test = base 393 · DB (dark) 500 · Blur 500 · Challenge 300. The three sets never overlap.",
    { x: RX, y: 5.8, w: 4.55, h: 0.75, fontSize: 12, color: C.accent5, objectName: "CCPD note" });
  s.addNotes("[Tien-Ning] We use two datasets. First, our own: one night, one iPhone, fourteen parked cars, 131 photos. Each car was shot in four conditions: a well-lit reference, short-exposure dark shots, shots while moving the phone, and both together. We checked every plate string by hand. Look at the dark column: the mean brightness is often below one out of 255. Second, CCPD, a public set of Chinese plates. We use a fixed test sample of 1,693 images, a separate validation set only for tuning thresholds, and a disjoint training set for our learned enhancer. Our photos test real conditions; CCPD gives enough images for significance tests. (0:50)");
}
// 4 Low light examples
{
  const s = pres.addSlide({ masterName: "CONTENT" }); tag(s, "ARTIFACT 1 · LOW LIGHT");
  s.addText("Brightening reveals the plate; the right curve makes it readable", { placeholder: "title" });
  examples(s, "ll", ["Input", "Gamma 0.6", "Zero-DCE", "Adaptive γ → NLM\n(ours)"].map((c) => c.replace("\n", " ")),
    ["Input", "Gamma 0.6", "Zero-DCE", "TD-CE (ours)"], 3, "RapidOCR · dark shots", "LPRNet · dark plates", [
    ["Adaptive γ → NLM (ours)", "γ = log 0.4 / log(mean brightness of the crop): darker plates get a stronger curve; non-local-means denoising after the gain"],
    ["TD-CE (ours)", "Zero-DCE-style curve network trained only through the frozen LPRNet's CTC loss on 16k CCPD crops; starts as the identity"]]);
  s.addNotes("[Joe] Here are two of our dark shots on top and two dark CCPD plates below. Under each crop is what the recognizer read; on our photos the middle characters are hidden for privacy. Our inputs are basically black. Gamma helps; Zero-DCE misreads both. Our first method, adaptive gamma, picks the exponent from the crop's own brightness, then denoises after the gain. CCPD plates are dim rather than black, and classical brightening fails there. Our second method, TD-CE, is a small curve network trained only through the recognizer's loss. It barely changes the image, but in exactly the way LPRNet needs. (0:45)");
}
// 5 Low light results
{
  const s = pres.addSlide({ masterName: "CONTENT" }); tag(s, "ARTIFACT 1 · LOW LIGHT · RESULTS");
  s.addText("Enhancement pays off only when the plate is truly dark", { placeholder: "title" });
  results(s,
    { title: "Our dark shots · RapidOCR · n = 36", items: [["No processing", 2.8, "ref"], ["Gamma 0.6", 41.7, "base"], ["CLAHE", 11.1, "base"], ["Zero-DCE", 36.1, "base"], ["Adaptive γ → NLM (ours)", 50.0, "ours"]] },
    { title: "CCPD test · LPRNet · n = 1,693", items: [["No processing", 27.6, "ref"], ["Gamma 0.6", 26.0, "base"], ["CLAHE", 26.5, "base"], ["Zero-DCE", 26.3, "base"], ["TD-CE (ours)", 30.3, "ours"], ["TD-CE + brightness gate", 29.6, "ours"]] },
    [["2.8% → 50.0%", "Our dark shots: 17 fixed, 0 broken (p < 0.001); 81.8% when the plate was recorded"],
     ["27.6% → 30.3%", "CCPD with TD-CE: 140 fixed / 94 broken (p = 0.003); darkest plates 13.9% → 19.0%"],
     ["−1 to −3 points", "Every classical enhancer on CCPD: brightening a normal plate only adds noise"]]);
  s.addNotes("[Joe] Here is the effect on the whole system. On our dark shots, doing nothing reads 3 percent. Gamma gets 42, Zero-DCE 36, and adaptive gamma plus NLM 50 percent, with 17 plates fixed and none broken. Order matters: denoising before the gain gives only 33 percent, because the pixel values are only zero to three. On CCPD the story flips. Every classical enhancer is slightly worse than doing nothing, because most plates are not that dark and brightening only adds noise. TD-CE is the first enhancer that beats doing nothing: 30.3 versus 27.6 percent, significant, with the biggest gain on the darkest plates. A brightness gate keeps well-lit plates untouched. One catch: TD-CE does not transfer to RapidOCR. (0:55)");
}
// 6 Blur examples
{
  const s = pres.addSlide({ masterName: "CONTENT" }); tag(s, "ARTIFACT 2 · MOTION BLUR");
  s.addText("Blind deconvolution adds ringing; learned deblurring is gentler", { placeholder: "title" });
  examples(s, "bl", ["Input", "Wiener (blind PSF)", "DeblurGAN-v2", "Ours: OCR-picked PSF + GAN"],
    ["Input", "Wiener (blind PSF)", "DeblurGAN-v2", "LPRNet-picked PSF"], 3, "RapidOCR · blur shots", "LPRNet · CCPD-Blur", [
    ["Blind Wiener", "motion-PSF length and angle chosen by the gradient L1/L2 sharpness criterion, then Wiener deconvolution (K = 0.01)"],
    ["Ours", "try a grid of motion PSFs, keep the one that raises the recognizer's confidence (or the input if none does), then DeblurGAN-v2"]]);
  s.addNotes("[Tien-Ning] For motion blur we shot while moving the phone. The classical approach is Wiener deconvolution with a blind PSF estimate. In the second column the PSF guess is slightly off, and Wiener turns it into ringing, so the reader fails on both datasets. DeblurGAN-v2 is gentler and sometimes fixes a plate. Our idea is to let the recognizer choose: try a grid of PSFs, keep the one that raises OCR confidence, otherwise keep the input, then apply DeblurGAN. On our photos it works. On CCPD, bottom right, ringing makes LPRNet confident but wrong. (0:45)");
}
// 7 Blur results
{
  const s = pres.addSlide({ masterName: "CONTENT" }); tag(s, "ARTIFACT 2 · MOTION BLUR · RESULTS");
  s.addText("Deblurring helps a little on our photos and never on CCPD", { placeholder: "title" });
  results(s,
    { title: "Our blur shots · RapidOCR · n = 56", items: [["No processing", 10.7, "ref"], ["Wiener (blind PSF)", 0.0, "base"], ["Richardson–Lucy", 1.8, "base"], ["DeblurGAN-v2", 14.3, "base"], ["Ours: OCR-picked PSF + GAN", 16.1, "ours"]] },
    { title: "CCPD-Blur · LPRNet · n = 500", items: [["No processing", 12.0, "ref"], ["Wiener (blind PSF)", 1.2, "base"], ["Richardson–Lucy", 2.0, "base"], ["DeblurGAN-v2", 11.2, "base"], ["LPRNet-picked PSF", 5.0, "ours"], ["Confidence-margin gate", 12.0, "ours"]] },
    [["10.7% → 16.1%", "Our blur shots: 3 fixed, 0 broken; mild blur 23.1% → 34.6%; heavy blur 0% for every method"],
     ["0% / 1.2%", "Blind Wiener on ours / on CCPD: deconvolution destroys more plates than it restores", HEX.accent2],
     ["Gate → no harm", "Validation chose 'never deblur' for CCPD: test stays at 12.0%"]]);
  s.addNotes("[Tien-Ning] On our blur shots, blind Wiener drops accuracy from 11 percent to zero. DeblurGAN reaches 14, and our recognizer-picked PSF plus DeblurGAN reaches 16 percent, with three plates fixed and none broken, and 35 percent on mild blur. Heavy blur, longer than a character, is lost for every method. On CCPD-Blur nothing beats doing nothing; picking the PSF by LPRNet confidence halves accuracy. So we added a margin: deblur only if confidence rises by more than delta, tuned on validation. Validation chose never to deblur, which keeps 12 percent. With these readers, deconvolution hurts more often than it helps. (0:45)");
}
// 8 Combined examples
{
  const s = pres.addSlide({ masterName: "CONTENT" }); tag(s, "COMBINED ARTIFACTS");
  s.addText("With both artifacts, brightness is the bottleneck: enhance first", { placeholder: "title" });
  examples(s, "cb", ["Input", "Enhance only (gamma)", "Deblur only (GAN)", "GAN → gamma"],
    ["Input", "Enhance only (adapt. γ/NLM)", "Deblur only (GAN)", "GAN → adapt. γ/NLM"], 1, "RapidOCR · dark + blur shots", "LPRNet · CCPD-Challenge", [
    ["Pipelines tested", "enhance only · deblur only · enhance → deblur · deblur → enhance, with gamma / Zero-DCE / adaptive γ → NLM and Wiener / DeblurGAN-v2"],
    ["Also tested", "picking the pipeline per image by recognizer confidence (fails: deconvolved images look confident; see results)"]]);
  s.addNotes("[Joe] Now both artifacts at once. On our dark and blurry shots, deblurring alone reads nothing, because nothing is visible yet, while enhancement alone reads both plates. Running DeblurGAN first and then brightening works on the first car but breaks a character on the second. On CCPD-Challenge, which mixes darkness, blur and weather, it depends on the image: the top plate is read only when it is brightened, the bottom plate only by DeblurGAN alone. So whichever artifact dominates decides the right order. (0:40)");
}
// 9 Combined results
{
  const s = pres.addSlide({ masterName: "CONTENT" }); tag(s, "COMBINED ARTIFACTS · RESULTS");
  s.addText("Both artifacts: brighten first, deblur only with a learned model", { placeholder: "title" });
  results(s,
    { title: "Our dark + blur shots · RapidOCR · n = 22 (5 visible)", items: [["No processing", 0.0, "ref"], ["Deblur only (GAN)", 0.0, "base"], ["Enhance only (gamma)", 13.6, "ours"], ["Gamma → Wiener", 13.6, "base"], ["Gamma → GAN", 9.1, "base"], ["GAN → gamma", 9.1, "base"], ["GAN → Zero-DCE", 0.0, "base"]] },
    { title: "CCPD-Challenge · LPRNet · n = 300", items: [["No processing", 34.7, "ref"], ["Deblur only (GAN)", 36.3, "ours"], ["Deblur only (Wiener)", 25.0, "base"], ["Enhance only", 32.0, "base"], ["Enhance → GAN", 32.0, "base"], ["GAN → enhance", 33.3, "base"], ["Pick by confidence", 23.3, "base"]] },
    [["0% → 13.6%", "Our shots: enhancement alone reads 60% of the plates that were recorded; deblurring adds nothing"],
     ["34.7% → 36.3%", "CCPD-Challenge: GAN alone is the only pipeline above no processing (12 / 7, not significant)"],
     ["−10 points", "Every pipeline with Wiener on CCPD-Challenge; confidence-based picking fails the same way", HEX.accent2]]);
  s.addNotes("[Joe] Here are all the orders we tried. On our dark and blurry shots, enhancement alone reaches 14 percent, which is 60 percent of the plates that were recorded at all. Adding Wiener changes nothing, and DeblurGAN before Zero-DCE destroys the result. The evidence is thin: only five plates were visible. On CCPD-Challenge, DeblurGAN alone is the only pipeline above doing nothing, by under two points, not significant. Every pipeline with Wiener loses about ten points, and choosing a pipeline per image by recognizer confidence fails for the same reason as before. So our answer for combined artifacts: fix brightness first, deblur only with a learned model, never blind Wiener. (0:50)");
}
// 10 Final system
{
  const s = pres.addSlide({ masterName: "CONTENT" }); tag(s, "OVERALL SYSTEM");
  s.addText("Final system: decide whether to process before deciding how", { placeholder: "title" });
  const y0 = 1.7;
  box(s, 0.6, y0 + 1.05, 1.7, 0.9, "Plate crop", { objectName: "router crop" });
  box(s, 2.7, y0 + 1.05, 2.1, 0.9, "Mean brightness\nof the crop", { fill: { color: "FFF4DA" }, line: { color: C.accent4, width: 1.5 }, objectName: "router brightness" });
  const br = [["< 5 · almost black", "adaptive γ → NLM"], ["5 – 60 · dim", "TD-CE (trained for the reader)"], ["≥ 60 · well lit", "no enhancement"]];
  br.forEach((b, i) => box(s, 5.5, y0 + i * 1.05, 3.4, 0.85, [{ text: b[0], options: { bold: true, breakLine: true } }, { text: b[1] }],
    { fill: { color: i < 2 ? TINT : C.background2 }, line: { color: i < 2 ? C.accent1 : C.accent6, width: 1.25 }, objectName: `router branch ${i + 1}` }));
  box(s, 9.6, y0 + 1.05, 1.6, 0.9, "Deblur gate\n(margin δ)", { fill: { color: "FFF4DA" }, line: { color: C.accent4, width: 1.5 }, objectName: "router gate" });
  box(s, 11.5, y0 + 1.05, 1.2, 0.9, "Reader", { objectName: "router reader" });
  arrow(s, 2.32, y0 + 1.5, 2.68, y0 + 1.5, "arrow crop");
  br.forEach((_, i) => { arrow(s, 4.82, y0 + 1.5, 5.48, y0 + 0.42 + i * 1.05, `arrow in ${i + 1}`); arrow(s, 8.92, y0 + 0.42 + i * 1.05, 9.58, y0 + 1.5, `arrow out ${i + 1}`); });
  arrow(s, 11.22, y0 + 1.5, 11.48, y0 + 1.5, "arrow reader");
  text(s, "All thresholds and δ tuned on CCPD validation only; the deblur gate learned to keep the input.", { x: 0.6, y: 4.95, w: 12.1, h: 0.3, fontSize: 13, color: C.accent5, objectName: "router note" });
  stat(s, 0.6, 5.5, 3.95, "27.6% → 29.6%", "CCPD test: 56 fixed / 22 broken (p = 0.0002); well-lit plates untouched (base 81.4%)", "system ccpd");
  stat(s, 4.7, 5.5, 3.95, "2.8% → 50.0%", "Our dark shots: 34 of 36 take the adaptive γ → NLM branch", "system own dark");
  stat(s, 8.8, 5.5, 3.95, "No harm on blur", "Our blur shots stay at 10.7%; the gate gives up the 16.1% our own-data method reaches", "system blur", HEX.accent5);
  s.addNotes("[Joe] Our final system first measures how bright the plate crop is. Almost black plates, like ours, go to adaptive gamma and NLM. Dim plates go to TD-CE. Well-lit plates are left alone. Then comes a deblur gate, which learned to keep the input. All thresholds came from CCPD validation only. On the CCPD test set this gives 29.6 versus 27.6 percent, significant, without touching well-lit plates. On our dark photos it goes from 3 to 50 percent. The cost: on our blur shots we give up the 16 percent our own-data method reached. (0:40)");
}
// 11 Conclusion
{
  const s = pres.addSlide({ masterName: "TITLE_DARK" });
  text(s, "CONCLUSION", { x: 0.7, y: 0.6, w: 6, h: 0.35, fontSize: 13, bold: true, charSpacing: 2, color: C.accent4, objectName: "kicker" });
  text(s, "Enhancement helps when the artifact hides the plate, and when it is tuned for the reader", { x: 0.7, y: 1.0, w: 11.9, h: 1.0, fontFace: THEME.headFontFace, fontSize: 30, bold: true, color: C.background1, objectName: "title" });
  const pts = [
    ["Severity decides", "Near-black plates: +47 points. Normal CCPD plates: −1 to −3 points from any classical enhancer."],
    ["Optimise for the reader", "TD-CE, trained through LPRNet's loss, is the only enhancer that beats no processing on CCPD; it does not transfer to RapidOCR."],
    ["Blind deconvolution hurts", "Wiener / RL break plates on both datasets; DeblurGAN-v2 is safe but small."],
    ["Both artifacts: brightness first", "Enhance, then deblur only with a learned model, or not at all."],
  ];
  pts.forEach((p, i) => {
    const x = 0.7 + (i % 2) * 6.05, y = 2.45 + Math.floor(i / 2) * 1.75;
    s.addShape(pres.shapes.ROUNDED_RECTANGLE, { x, y, w: 5.8, h: 1.5, rectRadius: 0.12, fill: { color: "17233A" }, line: { color: "2A3A55", width: 0.75 }, objectName: `takeaway ${i + 1} card` });
    text(s, String(i + 1), { x: x + 0.25, y: y + 0.22, w: 0.5, h: 0.6, fontFace: THEME.headFontFace, fontSize: 30, bold: true, color: C.accent4, objectName: `takeaway ${i + 1} number` });
    text(s, p[0], { x: x + 0.85, y: y + 0.2, w: 4.75, h: 0.4, fontSize: 17, bold: true, color: C.background1, objectName: `takeaway ${i + 1} title` });
    text(s, p[1], { x: x + 0.85, y: y + 0.62, w: 4.75, h: 0.8, fontSize: 13, color: C.accent6, objectName: `takeaway ${i + 1} body` });
  });
  text(s, "Limits: one night, 14 cars; heavy blur and plates with pixel values 0–2 are unrecoverable; our own-data method choices have no separate validation split.",
    { x: 0.7, y: 6.15, w: 11.9, h: 0.5, fontSize: 12, color: C.accent6, objectName: "limits" });
  s.addNotes("[Tien-Ning] So, when does enhancement help? First, only when the artifact is severe enough to hide the plate; then the gain is large, while on normal plates classical enhancement costs a few points. Second, optimize for the reader: training through the recognizer's own loss was the only way to beat doing nothing on CCPD, but that enhancer does not transfer to another reader. Third, blind deconvolution hurts recognition. Fourth, with both artifacts, fix brightness first. Our own data is small, one night and fourteen cars, so read these as trends rather than final numbers. Thank you. (0:45)");
}

(async () => {
  await pres.writeFile({ fileName: OUT });
  await applyTheme(OUT, THEME);
  console.log("wrote", OUT);
})();
