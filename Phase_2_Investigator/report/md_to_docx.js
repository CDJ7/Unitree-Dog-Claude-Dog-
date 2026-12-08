#!/usr/bin/env node
// Convert a project report written in Markdown (FINAL_REPORT.md) into a Word document.
//   node report/md_to_docx.js FINAL_REPORT.md Final_Report.docx      (run from Phase_2_Investigator/)
// Handles what the report uses: #/##/###/#### headings, paragraphs with **bold**, *italic*, `code` and
// [links](url), pipe tables, "- " and "1. " lists (two levels), ``` code blocks, standalone images
// ![alt](path) and their "*Figure N: ...*" captions, and "---" rules (dropped). Images are read from paths
// relative to the Markdown file and sized to the text width.
const fs = require("fs");
const path = require("path");
const {
  Document, Packer, Paragraph, TextRun, ImageRun, Table, TableRow, TableCell, WidthType, ShadingType,
  AlignmentType, LevelFormat, HeadingLevel, ExternalHyperlink, Footer, PageNumber, BorderStyle, TabStopType,
} = require("docx");

const [, , IN = "FINAL_REPORT.md", OUT = "Final_Report.docx"] = process.argv;
const BASE = path.dirname(path.resolve(IN));
const FONT = "Arial";
const MONO = "Consolas";
const TEXT_W = 9360;                 // 6.5 in of text width (US Letter, 1 in margins), DXA
const MAX_PX_W = 624, MAX_PX_H = 700; // images: 6.5 in wide at 96 px/in, at most ~7.3 in tall
const BLUE = "1F4E79", GREY = "595959", HEAD_FILL = "D9E2F3", CODE_FILL = "F2F2F2";

// ------------------------------------------------------------------ image size (PNG / JPEG / GIF headers)
function imageSize(buf) {
  if (buf.readUInt32BE(0) === 0x89504e47) return [buf.readUInt32BE(16), buf.readUInt32BE(20), "png"];
  if (buf.toString("ascii", 0, 3) === "GIF") return [buf.readUInt16LE(6), buf.readUInt16LE(8), "gif"];
  let i = 2;                                           // JPEG: walk the markers to a SOFn
  while (i < buf.length) {
    if (buf[i] !== 0xff) { i++; continue; }
    const m = buf[i + 1];
    if (m >= 0xc0 && m <= 0xcf && m !== 0xc4 && m !== 0xc8 && m !== 0xcc)
      return [buf.readUInt16BE(i + 7), buf.readUInt16BE(i + 5), "jpg"];
    i += 2 + buf.readUInt16BE(i + 2);
  }
  throw new Error("unknown image format");
}

// ------------------------------------------------------------------ inline markdown -> runs
function inline(s, base = {}) {
  const out = [];
  const re = /(\*\*([^*]+?)\*\*)|(`([^`]+)`)|(\[([^\]]+)\]\(([^)]+)\))|(\*([^*\s][^*]*?)\*)|(<br\/?>)/g;
  let last = 0, m;
  const push = (t, o = {}) => { if (t) out.push(new TextRun({ text: t, font: FONT, ...base, ...o })); };
  while ((m = re.exec(s)) !== null) {
    push(s.slice(last, m.index));
    if (m[1]) out.push(...inline(m[2], { ...base, bold: true }));
    else if (m[3]) push(m[4], { font: MONO, size: (base.size || 22) - 2, color: "333333" });
    else if (m[5]) {
      const label = m[6].replace(/`/g, ""), url = m[7];
      if (/^https?:/.test(url))
        out.push(new ExternalHyperlink({ link: url, children: [new TextRun({ text: label, font: FONT, ...base, style: "Hyperlink" })] }));
      else if (url.startsWith("#")) push(label);
      else push(label, { font: m[6].startsWith("`") ? MONO : FONT });
    } else if (m[8]) out.push(...inline(m[9], { ...base, italics: true }));
    else if (m[10]) out.push(new TextRun({ break: 1 }));
    last = re.lastIndex;
  }
  push(s.slice(last));
  return out;
}
const plain = (s) => s.replace(/\*\*|`/g, "").replace(/\[([^\]]+)\]\([^)]+\)/g, "$1");

// ------------------------------------------------------------------ block builders
function para(text, opts = {}) {
  return new Paragraph({ children: inline(text, opts.run || {}), spacing: { after: 120, line: 276 }, ...opts.p });
}

function figure(alt, rel) {
  const file = path.resolve(BASE, rel);
  const buf = fs.readFileSync(file);
  let [w, h, type] = imageSize(buf);
  const k = Math.min(MAX_PX_W / w, MAX_PX_H / h, 1.6);
  return new Paragraph({
    alignment: AlignmentType.CENTER, keepNext: true, spacing: { before: 120, after: 60 },
    children: [new ImageRun({ type, data: buf, transformation: { width: Math.round(w * k), height: Math.round(h * k) },
                              altText: { title: alt || path.basename(rel), description: alt || rel, name: path.basename(rel) } })],
  });
}

function caption(text) {
  return new Paragraph({ alignment: AlignmentType.CENTER, spacing: { after: 240 },
                         children: inline(text, { italics: true, size: 18, color: GREY }) });
}

function table(rows) {
  const cells = rows.map((r) => r.replace(/^\||\|$/g, "").split("|").map((c) => c.trim()));
  const header = cells[0], body = cells.slice(2);
  const n = header.length;
  // column widths from the longest text in each column (square-rooted so wide columns don't starve the rest)
  const len = header.map((_, j) => Math.max(...[header, ...body].map((r) => plain(r[j] || "").length), 3));
  const wts = len.map((l) => Math.sqrt(l));
  const sum = wts.reduce((a, b) => a + b, 0);
  const widths = wts.map((x) => Math.max(700, Math.floor((x / sum) * TEXT_W)));
  const over = widths.reduce((a, b) => a + b, 0) - TEXT_W;
  widths[widths.indexOf(Math.max(...widths))] -= over;
  const border = { style: BorderStyle.SINGLE, size: 4, color: "BFBFBF" };
  const mk = (r, head) => new TableRow({
    tableHeader: head, cantSplit: true,
    children: Array.from({ length: n }, (_, j) => new TableCell({
      width: { size: widths[j], type: WidthType.DXA },
      borders: { top: border, bottom: border, left: border, right: border },
      shading: head ? { fill: HEAD_FILL, type: ShadingType.CLEAR, color: "auto" } : undefined,
      margins: { top: 50, bottom: 50, left: 90, right: 90 },
      children: [new Paragraph({ spacing: { after: 0 }, children: inline(r[j] || "", { size: 18, bold: head || undefined }) })],
    })),
  });
  return new Table({ width: { size: TEXT_W, type: WidthType.DXA }, columnWidths: widths,
                     rows: [mk(header, true), ...body.map((r) => mk(r, false))] });
}

function code(lines) {
  return lines.map((l, i) => new Paragraph({
    shading: { fill: CODE_FILL, type: ShadingType.CLEAR, color: "auto" },
    spacing: { after: i === lines.length - 1 ? 160 : 0, line: 240 },
    children: [new TextRun({ text: l || " ", font: MONO, size: 16 })],
  }));
}

// ------------------------------------------------------------------ parse the document
const lines = fs.readFileSync(IN, "utf8").split(/\r?\n/);
const children = [];
let i = 0, title = null, figures = 0, listInstance = 0, prevNumbered = false;
const isBlock = (l) => /^(#{1,4} |!\[|\||```|- |\* |\d+\. |---\s*$)/.test(l) || /^\s*$/.test(l) || /^\s+- /.test(l);

while (i < lines.length) {
  let l = lines[i];
  if (!/^(\s*)(- |\* |\d+\. )/.test(l) && !/^\s*$/.test(l)) prevNumbered = false;
  if (/^\s*$/.test(l) || /^---\s*$/.test(l)) { i++; continue; }
  let h = l.match(/^(#{1,4}) (.*)$/);
  if (h) {
    const level = h[1].length, txt = h[2];
    if (level === 1 && !title) {
      title = txt;
      children.push(new Paragraph({ heading: HeadingLevel.TITLE, children: [new TextRun({ text: txt, font: FONT })] }));
    } else {
      const H = [null, HeadingLevel.HEADING_1, HeadingLevel.HEADING_1, HeadingLevel.HEADING_2, HeadingLevel.HEADING_3][level];
      children.push(new Paragraph({ heading: H, children: inline(txt) }));
    }
    i++; continue;
  }
  let img = l.match(/^!\[([^\]]*)\]\(([^)]+)\)\s*$/);
  if (img) { children.push(figure(img[1], img[2])); figures++; i++; continue; }
  if (/^\*Figure \d+:/.test(l)) {                       // caption, possibly over several lines
    let t = l; i++;
    while (i < lines.length && !isBlock(lines[i])) t += " " + lines[i++].trim();
    children.push(caption(t.replace(/^\*|\*$/g, "")));
    continue;
  }
  if (l.startsWith("|")) {
    const rows = [];
    while (i < lines.length && lines[i].startsWith("|")) rows.push(lines[i++]);
    children.push(table(rows));
    children.push(new Paragraph({ spacing: { after: 120 }, children: [] }));
    continue;
  }
  if (l.startsWith("```")) {
    const block = []; i++;
    while (i < lines.length && !lines[i].startsWith("```")) block.push(lines[i++]);
    i++;
    children.push(...code(block));
    continue;
  }
  let li = l.match(/^(\s*)(- |\* |\d+\. )(.*)$/);
  if (li) {
    const level = li[1].length >= 2 ? 1 : 0, numbered = /\d/.test(li[2]);
    if (numbered && level === 0 && !prevNumbered) listInstance++;      // each numbered list restarts at 1
    let t = li[3]; i++;
    while (i < lines.length && /^\s{2,}\S/.test(lines[i]) && !/^\s*(- |\* |\d+\. )/.test(lines[i])) t += " " + lines[i++].trim();
    prevNumbered = numbered || level > 0 ? prevNumbered || numbered : false;
    children.push(new Paragraph({ numbering: { reference: numbered ? "numbers" : "bullets", level,
                                               instance: numbered ? listInstance : 0 },
                                  spacing: { after: 60, line: 264 }, children: inline(t) }));
    continue;
  }
  let t = l; i++;                                       // ordinary paragraph: join wrapped lines
  while (i < lines.length && !isBlock(lines[i]) && !/^\*Figure \d+:/.test(lines[i])) t += " " + lines[i++].trim();
  children.push(para(t));
}

const doc = new Document({
  creator: "ENG 6010 final project", title: title || "Report",
  styles: {
    default: { document: { run: { font: FONT, size: 22 } } },
    paragraphStyles: [
      { id: "Title", name: "Title", basedOn: "Normal", next: "Normal",
        run: { font: FONT, size: 44, bold: true, color: BLUE }, paragraph: { spacing: { before: 0, after: 240 } } },
      { id: "Heading1", name: "Heading 1", basedOn: "Normal", next: "Normal", quickFormat: true,
        run: { font: FONT, size: 32, bold: true, color: BLUE },
        paragraph: { spacing: { before: 360, after: 160 }, keepNext: true, outlineLevel: 0,
                     border: { bottom: { style: BorderStyle.SINGLE, size: 6, color: "8EAADB", space: 4 } } } },
      { id: "Heading2", name: "Heading 2", basedOn: "Normal", next: "Normal", quickFormat: true,
        run: { font: FONT, size: 26, bold: true, color: BLUE },
        paragraph: { spacing: { before: 240, after: 120 }, keepNext: true, outlineLevel: 1 } },
      { id: "Heading3", name: "Heading 3", basedOn: "Normal", next: "Normal", quickFormat: true,
        run: { font: FONT, size: 23, bold: true, color: "2F5496" },
        paragraph: { spacing: { before: 200, after: 100 }, keepNext: true, outlineLevel: 2 } },
    ],
  },
  numbering: {
    config: [
      { reference: "bullets", levels: [
        { level: 0, format: LevelFormat.BULLET, text: "•", alignment: AlignmentType.LEFT,
          style: { paragraph: { indent: { left: 540, hanging: 270 } } } },
        { level: 1, format: LevelFormat.BULLET, text: "–", alignment: AlignmentType.LEFT,
          style: { paragraph: { indent: { left: 1000, hanging: 270 } } } }] },
      { reference: "numbers", levels: [
        { level: 0, format: LevelFormat.DECIMAL, text: "%1.", alignment: AlignmentType.LEFT,
          style: { paragraph: { indent: { left: 540, hanging: 300 } } } },
        { level: 1, format: LevelFormat.LOWER_LETTER, text: "%2.", alignment: AlignmentType.LEFT,
          style: { paragraph: { indent: { left: 1000, hanging: 300 } } } }] },
    ],
  },
  sections: [{
    properties: { page: { size: { width: 12240, height: 15840 },
                          margin: { top: 1440, right: 1440, bottom: 1440, left: 1440 } } },
    footers: { default: new Footer({ children: [new Paragraph({
      tabStops: [{ type: TabStopType.RIGHT, position: TEXT_W }],
      children: [new TextRun({ text: "Unitree Go2 crime-scene investigator · ENG 6010 final report", font: FONT, size: 16, color: GREY }),
                 new TextRun({ children: ["\tPage ", PageNumber.CURRENT, " of ", PageNumber.TOTAL_PAGES], font: FONT, size: 16, color: GREY })],
    })] }) },
    children,
  }],
});

Packer.toBuffer(doc).then((b) => { fs.writeFileSync(OUT, b); console.log(`-> ${OUT} (${figures} figures)`); });
