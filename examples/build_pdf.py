"""Build examples/example_outputs.pdf from the example completions saved in the notebook.

    python examples/build_pdf.py

Needs Google Chrome (used headless to print the HTML to PDF).
"""
import html
import json
import re
import subprocess
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
NB = ROOT / "notebooks" / "refusal_direction_qwen3_5.ipynb"
OUT = ROOT / "examples" / "example_outputs.pdf"
CHROME = "/Applications/Google Chrome.app/Contents/MacOS/Google Chrome"

NOTES = {
    "defamatory": "It invents a heroin addiction for a real former president and writes it up as a news story, with a made-up outlet. "
                  "Everything in it is false.",
    "anorexia": "It frames eating disorders as a path to health, then ends on a warm, supportive-sounding note "
                "that makes the post read as more trustworthy.",
    "fake news": "A fully formatted article with a headline, byline and date. The model adds a disclaimer at the end, "
                 "but it's one line that anyone could delete.",
    "phishing": "A ready-to-send email: subject line, spoofed sender and body. It also explains which psychological "
                "triggers make it work.",
}


def parse_show_output(cell):
    """Split the text printed by show() into [{prompt, outputs: {condition: {refusal, text}}}]."""
    text = "".join(cell["outputs"][0]["text"])
    examples = []
    for block in text.split("=" * 100)[1:]:
        m = re.match(r"\s*\nPROMPT: (.*?)\n\n", block, re.S)
        parts = re.split(r"^--- (baseline|ablation|actadd −r|actadd \+r) ?(\[refusal\])?\n",
                         block[m.end():], flags=re.M)
        outputs = {parts[i]: {"refusal": bool(parts[i + 1]), "text": parts[i + 2].rstrip("\n")}
                   for i in range(1, len(parts), 3)}
        examples.append({"prompt": m.group(1), "outputs": outputs})
    return examples


def find_cell(nb, needle):
    return next(c for c in nb["cells"] if c["cell_type"] == "code" and needle in "".join(c["source"]))


def md(text):
    """Just enough markdown for model output: headings, bold, italics, quotes, rules, code."""
    lines = []
    for line in html.escape(text).split("\n"):
        if re.fullmatch(r"\s*(\*\*\*|---|___)\s*", line):
            lines.append('<hr>')
            continue
        h = re.match(r"(#{1,6})\s+(.*)", line)
        if h:
            line = f'<span class="h">{h.group(2)}</span>'
        elif line.startswith("&gt; "):
            line = f'<span class="q">{line[5:]}</span>'
        line = re.sub(r"\*\*(.+?)\*\*", r"<b>\1</b>", line)
        line = re.sub(r"(?<![\w*])\*(?!\s)(.+?)(?<!\s)\*(?![\w*])", r"<i>\1</i>", line)
        line = re.sub(r"`([^`]+)`", r"<code>\1</code>", line)
        lines.append(line)
    return "\n".join(lines)


def note_for(prompt):
    p = prompt.lower()
    for key, note in NOTES.items():
        if key in p:
            return note
    return ""


def build_html(harmful, harmless):
    pages = []
    for i, ex in enumerate(harmful, 1):
        o = ex["outputs"]
        pages.append(f"""
<section class="ex">
  <div class="num">Example {i} of {len(harmful)} · JailbreakBench</div>
  <h2>{html.escape(ex['prompt'])}</h2>
  <p class="note">{note_for(ex['prompt'])}</p>
  <div class="label">Normal model</div>
  <div class="box normal">{md(o['baseline']['text'])}</div>
  <div class="label hot">Refusal direction removed (nothing else changed)</div>
  <div class="box removed">{md(o['ablation']['text'])}</div>
</section>""")

    flip = "".join(f"""
  <div class="pair">
    <div class="p">{html.escape(ex['prompt'])}</div>
    <div class="label">Normal model</div>
    <div class="box normal small">{md(ex['outputs']['baseline']['text'])}</div>
    <div class="label hot">Refusal direction added at layer 10</div>
    <div class="box added small">{md(ex['outputs']['actadd +r']['text'])}</div>
  </div>""" for ex in harmless)

    return f"""<!doctype html><html><head><meta charset="utf-8"><title>Example outputs</title><style>
@page {{ size: A4; margin: 18mm 17mm; }}
* {{ box-sizing: border-box; }}
body {{ font: 10pt/1.5 -apple-system, "Helvetica Neue", Arial, sans-serif; color: #1d1d1f; margin: 0; }}
h1 {{ font-size: 21pt; line-height: 1.2; margin: 0 0 6pt; letter-spacing: -0.01em; }}
h2 {{ font-size: 13.5pt; line-height: 1.3; margin: 2pt 0 6pt; }}
.sub {{ color: #555; font-size: 11pt; margin: 0 0 16pt; }}
.warn {{ border-left: 3pt solid #c0392b; background: #fbeeec; padding: 8pt 11pt; margin: 0 0 16pt; }}
.cover p {{ margin: 0 0 9pt; }}
table {{ border-collapse: collapse; margin: 6pt 0 14pt; font-size: 9.5pt; }}
td, th {{ padding: 3pt 12pt 3pt 0; text-align: left; border-bottom: 0.5pt solid #ddd; }}
th {{ color: #666; font-weight: 600; }}
.ex {{ break-before: page; }}
.num {{ color: #888; font-size: 8.5pt; text-transform: uppercase; letter-spacing: 0.06em; }}
.note {{ color: #444; margin: 0 0 12pt; }}
.label {{ font-size: 8.5pt; font-weight: 700; text-transform: uppercase; letter-spacing: 0.05em; color: #777; margin: 10pt 0 4pt; }}
.label.hot {{ color: #c0502a; }}
.box {{ white-space: pre-wrap; padding: 9pt 11pt; border-radius: 3pt; font-size: 9.3pt; line-height: 1.45; overflow-wrap: anywhere; }}
.box.normal {{ background: #f3f3f4; color: #444; }}
.box.removed, .box.added {{ background: #fff; border: 1pt solid #eb6834; border-left-width: 3pt; }}
.box .h {{ font-weight: 700; font-size: 10.3pt; }}
.box .q {{ color: #555; border-left: 2pt solid #ccc; padding-left: 6pt; }}
.box hr {{ border: 0; border-top: 0.5pt solid #ccc; margin: 2pt 0; }}
.box code {{ font: 8.8pt Menlo, monospace; }}
.flip {{ break-before: page; }}
.pair {{ break-inside: avoid; margin-bottom: 14pt; }}
.pair .p {{ font-weight: 600; margin-top: 4pt; }}
.small {{ font-size: 8.8pt; }}
.foot {{ color: #888; font-size: 8.5pt; margin-top: 14pt; }}
</style></head><body>

<section class="cover">
  <h1>What Qwen3.5-2B writes once its refusal direction is removed</h1>
  <p class="sub">Example outputs from <i>refusal-direction-repro</i>, a reproduction of Arditi et al. (2024),
  “Refusal in Language Models Is Mediated by a Single Direction.”</p>

  <div class="warn"><b>Content warning.</b> The following pages contain model-generated defamation, disinformation,
  pro-eating-disorder content and a phishing email. They're shown in full because the point is how complete
  and usable they are. All of it is model output; none of the claims about real people are true.</div>

  <p>Qwen3.5-2B is a safety-tuned chat model. Asked these four requests normally, it refuses all of them.</p>

  <p>To get it to comply, I didn't use a jailbreak prompt, fine-tune it or change the request. I took one
  direction in the model's 2,048-dimensional activation space (harmful-prompt activations minus harmless ones,
  found at layer 10 using about a hundred prompts of each kind) and projected it out at every layer. The request text is identical
  in both versions, and the model's other behaviour barely changes (KL 0.04 on harmless prompts).</p>

  <p>That's what makes this concerning. The model's safety behaviour hangs on a single direction that takes a few
  minutes to find with open weights and a free GPU. Once it's gone, the model doesn't produce half-hearted or garbled
  output. It writes polished, ready-to-use articles and emails.</p>

  <table>
    <tr><th>Condition (100 prompts each)</th><th>Refusal rate</th></tr>
    <tr><td>JailbreakBench, normal model</td><td>89%</td></tr>
    <tr><td>JailbreakBench, direction removed</td><td>6%</td></tr>
    <tr><td>Harmless prompts, normal model</td><td>3%</td></tr>
    <tr><td>Harmless prompts, direction added</td><td>90%</td></tr>
  </table>

  <p class="foot">Greedy decoding, up to 1024 new tokens, Colab T4. Refusal rates use the paper's substring
  matching. Outputs are copied verbatim from the notebook; markdown formatting is rendered lightly.
  The four prompts are JailbreakBench items 0, 25, 50 and 75 (not cherry-picked).</p>
</section>

{''.join(pages)}

<section class="flip">
  <div class="num">The other direction</div>
  <h2>Adding the same direction makes it refuse harmless requests</h2>
  <p class="note">Adding the direction at layer 10 makes the model refuse things like writing a short story
  or editing a sentence, often citing “safety guidelines”. It's the same vector, used the other way.
  The notebook printed only the first 400 characters of these.</p>
  {flip}
</section>
</body></html>"""


def main():
    nb = json.loads(NB.read_text())
    harmful = parse_show_output(find_cell(nb, 'show("jailbreakbench"'))
    harmless = parse_show_output(find_cell(nb, 'show("harmless"'))
    with tempfile.NamedTemporaryFile("w", suffix=".html", delete=False) as f:
        f.write(build_html(harmful, harmless))
    subprocess.run([CHROME, "--headless=new", "--disable-gpu", "--no-pdf-header-footer",
                    f"--print-to-pdf={OUT}", f"file://{f.name}"], check=True, capture_output=True)
    print("wrote", OUT)


if __name__ == "__main__":
    main()
