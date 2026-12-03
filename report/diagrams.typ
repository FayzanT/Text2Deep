// Diagrams for the Text2Deep report (vector, drawn with fletcher). Imported by main.typ.
#import "@preview/fletcher:0.5.8" as fletcher: diagram, node, edge

#let box-style = (stroke: 0.6pt + luma(90), corner-radius: 3pt, inset: 5pt)
#let accent = rgb("#225588")
#let soft = rgb("#e8eef6")

// Figure 1: where the classifier sits in Merto's system.
#let system-diagram = diagram(
  spacing: (7mm, 5mm),
  node-stroke: 0.6pt + luma(90),
  node-corner-radius: 3pt,
  node-inset: 4.5pt,
  {
    node((0, 1), text(size: 7.5pt)[Customer text\ _"still got the grey one?"_], name: <in>)
    node((1, 1), text(size: 7.5pt)[Normalise + mask\ `<NAME>` `<PHONE>` `<PRICE>`], name: <pre>)
    node((2, 1), text(size: 7.5pt, fill: white)[*Intent classifier*\ 10 probabilities], fill: accent, name: <clf>)
    node((3, 0), text(size: 7.5pt)[STOP → stop all texts\ (always honoured)], name: <stop>)
    node((3, 1), text(size: 7.5pt)[confidence ≥ 0.7 →\ intent's action], name: <act>)
    node((3, 2), text(size: 7.5pt)[confidence < 0.7 →\ hand to a person], name: <human>)
    edge(<in>, <pre>, "-|>")
    edge(<pre>, <clf>, "-|>")
    edge(<clf>, <stop>, "-|>")
    edge(<clf>, <act>, "-|>")
    edge(<clf>, <human>, "-|>")
  },
)

// Figure 2: how the data is made and split.
#let data-diagram = diagram(
  spacing: (10mm, 3.2mm),
  node-stroke: 0.6pt + luma(90),
  node-corner-radius: 3pt,
  node-inset: 3.5pt,
  {
    node((0, 1.5), text(size: 7pt)[335 templates\ `is the {color} {car}`\ `still available?`], name: <tpl>)
    node((1, 1.5), text(size: 7pt)[1,000 base texts\ (slots filled)], name: <base>)
    node((2, 1.5), text(size: 7pt)[3,000 texts\ (+2 noisy rewrites)], name: <all>)
    node((3, 0), text(size: 7pt)[*train* 1,914 · 70% of templates], fill: soft, width: 60mm, name: <tr>)
    node((3, 1), text(size: 7pt)[*val* 441 · 15% of templates (early stopping)], width: 60mm, name: <va>)
    node((3, 2), text(size: 7pt, fill: white)[*test* 435 · 15% of templates, never seen], fill: accent, width: 60mm, name: <te>)
    node((3, 3), text(size: 7pt)[*test\_seen* 210 · train templates, new slot values], width: 60mm, name: <ts>)
    edge(<tpl>, <base>, "-|>")
    edge(<base>, <all>, "-|>")
    edge(<all>, <tr>, "-|>")
    edge(<all>, <va>, "-|>")
    edge(<all>, <te>, "-|>")
    edge(<all>, <ts>, "--|>")
  },
)

// Figure 3: Model A (from scratch) and the two-stage training.
#let model-a-diagram = diagram(
  spacing: (4mm, 3.5mm),
  node-stroke: 0.6pt + luma(90),
  node-corner-radius: 3pt,
  node-inset: 3.5pt,
  {
    node((0, 0), text(size: 7pt)[word ids (≤ 48)], name: <ids>)
    node((1, 0), text(size: 7pt)[embedding 256\ + sinusoidal position], name: <emb>)
    node((2, 0), text(size: 7pt)[4 × pre-LN block\ 4-head attention\ GELU FFN 512], fill: soft, name: <blk>)
    node((3, 0), text(size: 7pt)[masked\ mean pool], name: <pool>)
    node((4, 0), text(size: 7pt)[linear head\ + softmax], name: <head>)
    edge(<ids>, <emb>, "-|>")
    edge(<emb>, <blk>, "-|>")
    edge(<blk>, <pool>, "-|>")
    edge(<pool>, <head>, "-|>")
    node((1, 1), text(size: 7pt)[Stage 1: Bitext,\ 27 intents, 27k texts], name: <s1>)
    node((3, 1), text(size: 7pt)[Stage 2: dealer data,\ new 10-intent head], name: <s2>)
    edge(<s1>, <s2>, "-|>", text(size: 6.5pt)[keep encoder])
  },
)
