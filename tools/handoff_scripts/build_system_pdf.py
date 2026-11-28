"""Plain-English PDF: the pipeline, the models, the metrics and today's measurements."""
from pathlib import Path

from reportlab.graphics.shapes import Drawing, Line, Polygon, Rect, String
from reportlab.lib import colors
from reportlab.lib.enums import TA_LEFT
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle
from reportlab.lib.units import cm
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.platypus import (CondPageBreak, KeepTogether, PageBreak, Paragraph, SimpleDocTemplate, Spacer,
                                Table, TableStyle)

OUT = Path(r"c:\Users\who\Documents\Qoder\2026-11-09\215b0ff6\multicam_tracker\System_Explained_Simply.pdf")
F = Path(r"C:\Windows\Fonts")
pdfmetrics.registerFont(TTFont("Body", str(F / "segoeui.ttf")))
pdfmetrics.registerFont(TTFont("Body-Bold", str(F / "segoeuib.ttf")))
pdfmetrics.registerFont(TTFont("Body-Italic", str(F / "segoeuii.ttf")))
pdfmetrics.registerFontFamily("Body", normal="Body", bold="Body-Bold", italic="Body-Italic", boldItalic="Body-Bold")

INK = colors.HexColor("#17212b")
MUTED = colors.HexColor("#566573")
NAVY = colors.HexColor("#123c69")
BLUE = colors.HexColor("#2f6f9f")
PALE = colors.HexColor("#edf3f8")
RULE = colors.HexColor("#ccd6df")
TRACK = colors.HexColor("#e3e9ef")
AMBER_BG = colors.HexColor("#fff6e5")
AMBER = colors.HexColor("#9a5b00")
W = A4[0] - 4 * cm


def st(name, **k):
    base = dict(fontName="Body", fontSize=10.6, leading=15.6, textColor=INK, alignment=TA_LEFT)
    base.update(k)
    return ParagraphStyle(name, **base)


S = {
    "kicker": st("kicker", fontName="Body-Bold", fontSize=10, leading=14, textColor=BLUE, spaceAfter=8),
    "title": st("title", fontName="Body-Bold", fontSize=31, leading=37, textColor=NAVY, spaceAfter=12),
    "lead": st("lead", fontSize=13.5, leading=20, textColor=MUTED, spaceAfter=16),
    "h1": st("h1", fontName="Body-Bold", fontSize=19, leading=24, textColor=NAVY, spaceAfter=7),
    "h2": st("h2", fontName="Body-Bold", fontSize=12, leading=16, textColor=INK, spaceBefore=9, spaceAfter=3),
    "body": st("body", spaceAfter=7),
    "small": st("small", fontSize=8.8, leading=12.2, textColor=MUTED, spaceAfter=5),
    "cell": st("cell", fontSize=9.4, leading=12.8),
    "cellb": st("cellb", fontName="Body-Bold", fontSize=9.4, leading=12.8),
    "head": st("head", fontName="Body-Bold", fontSize=9, leading=12, textColor=NAVY),
    "bullet": st("bullet", leftIndent=13, bulletIndent=2, spaceAfter=4),
    "note": st("note", fontSize=10, leading=14.5),
}


def P(t, s="body"):
    return Paragraph(t, S[s])


def bullets(items):
    return [Paragraph(t, S["bullet"], bulletText="\u2022") for t in items]


def table(rows, widths, first_bold=True):
    data = []
    for r, row in enumerate(rows):
        data.append([Paragraph(str(c), S["head"] if r == 0 else (S["cellb"] if first_bold and i == 0 else S["cell"]))
                     for i, c in enumerate(row)])
    t = Table(data, colWidths=[w * cm for w in widths], repeatRows=1)
    t.setStyle(TableStyle([("LINEBELOW", (0, 0), (-1, 0), 0.9, NAVY), ("LINEBELOW", (0, 1), (-1, -1), 0.35, RULE),
                           ("VALIGN", (0, 0), (-1, -1), "TOP"), ("LEFTPADDING", (0, 0), (-1, -1), 4),
                           ("RIGHTPADDING", (0, 0), (-1, -1), 6), ("TOPPADDING", (0, 0), (-1, -1), 4.5),
                           ("BOTTOMPADDING", (0, 0), (-1, -1), 4.5)]))
    return t


def callout(text, bg=PALE, edge=BLUE):
    t = Table([[Paragraph(text, S["note"])]], colWidths=[W])
    t.setStyle(TableStyle([("BACKGROUND", (0, 0), (-1, -1), bg), ("LINEBEFORE", (0, 0), (0, -1), 3, edge),
                           ("LEFTPADDING", (0, 0), (-1, -1), 11), ("RIGHTPADDING", (0, 0), (-1, -1), 10),
                           ("TOPPADDING", (0, 0), (-1, -1), 8), ("BOTTOMPADDING", (0, 0), (-1, -1), 9)]))
    return t


def pipeline():
    steps = [
        ("1", "Read the videos", "Takes 5 pictures per second from each camera.", "Video input"),
        ("2", "Spot every person", "Draws a box around each person in each picture.", "YOLO11m"),
        ("3", "Follow within one camera", "Keeps one temporary tag on a person as they move.", "ByteTrack"),
        ("4", "Choose clear pictures", "Keeps sharp, large pictures where the person is not blocked.", "Our rules"),
        ("5", "Make an appearance fingerprint", "Two recognisers each describe the person; the results are joined.",
         "Intel 0277 + our OSNet-AIN"),
        ("6", "Compare and decide", "Strong match, possible match, or new person.", "Our matching rules"),
        ("7", "Tidy up after the run", "Joins two tags that are clearly the same person.", "Our clean-up step"),
        ("8", "Show the evidence", "Timeline, review screen, report and exported video.", "Our app"),
    ]
    box_h, gap = 43, 13
    h = len(steps) * box_h + (len(steps) - 1) * gap + 2
    d = Drawing(W, h)
    for i, (n, name, text, tool) in enumerate(steps):
        y = h - (i + 1) * box_h - i * gap
        d.add(Rect(0, y, W, box_h, rx=5, ry=5, fillColor=colors.white, strokeColor=RULE, strokeWidth=.8))
        d.add(Rect(0, y, 31, box_h, rx=5, ry=5, fillColor=NAVY, strokeColor=NAVY))
        d.add(Rect(24, y, 7, box_h, fillColor=NAVY, strokeColor=NAVY))
        d.add(String(15.5, y + 16, n, fontName="Body-Bold", fontSize=13, fillColor=colors.white, textAnchor="middle"))
        d.add(String(43, y + 25, name, fontName="Body-Bold", fontSize=10.8, fillColor=INK))
        d.add(String(43, y + 10, text, fontName="Body", fontSize=8.9, fillColor=MUTED))
        d.add(String(W - 10, y + 25, tool, fontName="Body-Bold", fontSize=8.8, fillColor=BLUE, textAnchor="end"))
        if i < len(steps) - 1:
            x = 15.5
            d.add(Line(x, y, x, y - gap + 4, strokeColor=BLUE, strokeWidth=1.3))
            d.add(Polygon([x - 3.5, y - gap + 5, x + 3.5, y - gap + 5, x, y - gap], fillColor=BLUE, strokeColor=BLUE))
    return d


def gauges(rows):
    row_h = 35
    label_w, value_w = 196, 96
    bar_w = W - label_w - value_w
    d = Drawing(W, row_h * len(rows) + 14)
    top = row_h * len(rows) + 14
    for pct, x in ((0, 0), (50, .5), (100, 1)):
        d.add(String(label_w + bar_w * x, top - 9, f"{pct}%", fontName="Body", fontSize=7.5, fillColor=MUTED,
                     textAnchor="middle"))
    for i, (name, value, target, verdict) in enumerate(rows):
        y = top - 14 - (i + 1) * row_h + 13
        d.add(String(0, y + 3, name, fontName="Body", fontSize=9.3, fillColor=INK))
        d.add(Rect(label_w, y, bar_w, 9, rx=2, ry=2, fillColor=TRACK, strokeColor=None))
        d.add(Rect(label_w, y, max(2, bar_w * value), 9, rx=2, ry=2, fillColor=BLUE, strokeColor=None))
        tx = label_w + bar_w * target
        d.add(Line(tx, y - 3, tx, y + 12, strokeColor=INK, strokeWidth=1.5))
        d.add(String(W, y + 7, f"{value * 100:.0f}%  (goal {target * 100:.0f}%)", fontName="Body-Bold", fontSize=8.4,
                     fillColor=INK, textAnchor="end"))
        d.add(String(W, y - 4, verdict, fontName="Body", fontSize=8, fillColor=MUTED, textAnchor="end"))
    return d


def footer(c, doc):
    c.saveState()
    c.setStrokeColor(RULE)
    c.line(2 * cm, 1.45 * cm, A4[0] - 2 * cm, 1.45 * cm)
    c.setFont("Body", 8)
    c.setFillColor(MUTED)
    c.drawString(2 * cm, 1.08 * cm, "Multi-Camera Tracker, explained simply")
    c.drawRightString(A4[0] - 2 * cm, 1.08 * cm, f"Page {doc.page}")
    c.restoreState()


s = [Spacer(1, 2.1 * cm), P("MULTI-CAMERA TRACKER &nbsp;|&nbsp; 18 NOVEMBER 2026", "kicker"),
     P("How the system works, and how well it works today", "title"),
     P("A plain-English guide to the steps, the models, the scores we use and the latest results.", "lead"),
     callout("<b>In short:</b> you choose a person in CCTV footage, and the system looks for that person across "
             "the other cameras. It runs on an ordinary laptop, and the footage stays on that laptop."),
     Spacer(1, 15), P("The position today", "h2"),
     table([["Question", "Answer"],
            ["When it links someone across cameras, is it right?",
             "On the new-site test, <b>every link was right</b> (6 of 6)."],
            ["Does it find every real crossing?", "<b>Not yet.</b> It found <b>6 of 9</b> on the new site."],
            ["Does one ID stay on one person?", "On the new site, <b>yes: 100%</b>."],
            ["What is the biggest weakness?", "<b>Busy scenes.</b> On the busy plaza test it found only about "
             "<b>1 in 3</b> same-minute cross-camera links."],
            ["How much proof do we have?", "Useful evidence, but <b>the cleanest test is small</b>: 9 real crossings "
             "by 4 people."]], [6.2, 10.8], first_bold=False),
     Spacer(1, 14),
     callout("<b>Reading the results:</b> this guide describes the system as it is set up today. Experiments that "
             "are not switched on are kept separate in the last section.", AMBER_BG, AMBER),
     PageBreak()]

s += [P("1. The pipeline, step by step", "h1"),
      P("A pipeline is a production line: each step finishes one job and passes its result to the next."),
      Spacer(1, 3), pipeline(), Spacer(1, 11),
      P("Think of it as a security team: one person <b>spots</b> everyone, another <b>keeps track</b> of them within "
        "one room, and two experienced officers <b>compare descriptions</b> to decide whether someone in one room is "
        "the same person seen in another."), PageBreak()]

s += [P("2. What happens at each step", "h1")]
for title, text in [
    ("Spotting people", "The detector looks for people in each selected picture. It ignores weak detections below "
     "30% confidence."),
    ("Following within one camera", "The tracker links boxes from one picture to the next. If someone disappears "
     "briefly, it keeps their place for up to 2 seconds."),
    ("Choosing clear pictures", "A picture is rejected for recognition if someone covers more than 20% of the person "
     "or the person is cut off by the edge. The system keeps up to 5 of the best clear pictures. A confident decision "
     "needs at least 2 clear pictures and a person at least 100 pixels tall."),
    ("Making the fingerprint", "Each recogniser turns the pictures into a list of numbers describing appearance: "
     "256 numbers from Intel's model and 512 from ours. They are joined so that each model has equal say."),
    ("Comparing and deciding", "The system measures how far apart two fingerprints are. A smaller distance means they "
     "look more alike. Up to <b>0.35</b> can be a <b>strong match</b>; up to <b>0.52</b> can be a <b>possible match</b> "
     "for a person to check; otherwise the person is treated as <b>new</b>."),
    ("Safety checks", "A strong match must clearly beat other candidates. Very different clothing colours block it. "
     "Someone already visible elsewhere at that moment needs strong evidence, and a selected person is re-checked "
     "every second in case the tracker has jumped to someone else."),
    ("Tidying up", "After the run, two IDs can be joined if they look clearly alike and were not seen in impossible "
     "places at the same time."),
]:
    s += [P(title, "h2"), P(text)]
s += [Spacer(1, 3), callout("<b>Camera position evidence</b> is used only when the system has a saved camera map. "
                            "We have one for the 7 plaza cameras, but not for your new site.")]

s += [PageBreak(), P("3. The models and tools", "h1"),
      table([["Job", "What we use", "Where it came from", "What we changed"],
             ["Spot people", "YOLO11m, 960-pixel input", "Ultralytics", "Chose it after testing 9 options"],
             ["Follow people", "ByteTrack", "Published method", "Added clear-picture and safety rules around it"],
             ["Recognise people (1)", "Intel person re-identification model, retail-0277", "Intel",
              "Not retrained; we set the decision lines on our footage"],
             ["Recognise people (2)", "OSNet-AIN, our round-2 version", "Public model, trained further by us",
              "Trained on 263 labelled plaza people, with a rule to retain what it already knew"],
             ["Decide and tidy up", "Matching and clean-up rules", "Built in this project", "Written and tested by us"]],
            [3.2, 4.8, 3.6, 5.4]),
      Spacer(1, 9),
      P("<b>Why two recognisers?</b> Each gives a distance and the system averages them equally. On the 38 held-out "
        "plaza people, Intel alone got 35 first guesses right, our model 33, and the pair 36. On the new site the pair "
        "found 6 of 9 crossings; Intel alone found 4. The gain is small and needs a larger test. A later check showed "
        "that the two models <b>often make the same mistakes</b>, especially with people in similar clothes.")]

s += [Spacer(1, 7), P("How the two opinions become one decision", "h2"),
      P("These are made-up example numbers, to show the method. A lower distance means two people look more alike."),
      table([["Intel's distance", "Our model's distance", "Average", "Decision"],
             ["0.20", "0.40", "<b>0.30</b>", "Can be a strong match (0.35 or below)"],
             ["0.45", "0.50", "<b>0.475</b>", "Possible match: a person should check (0.52 or below)"],
             ["0.60", "0.70", "<b>0.65</b>", "Treated as a different person"]], [3.3, 3.7, 2.2, 7.8], first_bold=False),
      Spacer(1, 8),
      callout("A low distance is not enough by itself. The safety checks in section 2 can still stop a strong match.")]

s += [PageBreak(), P("4. The scores we use, and why", "h1"),
      P("No single score tells the whole story, so each one answers a different question."), Spacer(1, 2),
      table([["Score", "Plain meaning", "Why it matters"],
             ["Precision", "When the system says \"same person\", how often is it right?",
              "<b>Most important.</b> A wrong link could point an investigator to the wrong person."],
             ["Recall", "Of all real matches, how many did it find?",
              "Shows how much of a person's journey is recovered."],
             ["F1 score", "One balanced score combining precision and recall.",
              "It is high only when both are good."],
             ["Purity", "Does each ID contain only one real person?", "Shows whether different people are being mixed."],
             ["Rank-1", "Is the recogniser's first guess the right person?", "A simple test of the recogniser alone."],
             ["mAP", "Are the correct pictures near the top of the list?", "A stricter test than the first guess."],
             ["d-prime", "How clearly are \"same person\" and \"different person\" separated?",
              "A larger value means safer decisions."],
             ["Speed", "How long does the analysis take?", "It must be practical on a laptop."]], [2.8, 7.1, 7.1]),
      Spacer(1, 12),
      callout("<b>Worked example from the new site:</b> there were 9 real cross-camera links. The system made 6 links, "
              "and all 6 were right.<br/><b>Precision</b> = 6 of 6 = <b>100%</b>. &nbsp; <b>Recall</b> = 6 of 9 = "
              "<b>67%</b>. &nbsp; <b>F1</b> = <b>0.80</b>."),
      Spacer(1, 12), P("Which results carry the most weight?", "h2")]
s += bullets(["<b>Your new-site footage</b> is the fairest whole-system test: it was never used for training or tuning.",
              "<b>MOT17</b> is an independent test of the recognisers, using people from other places.",
              "<b>The plaza test</b> is useful, but we have looked at it several times, so it is now a study set.",
              "<b>WILDTRACK</b> is no longer treated as an independent exam (see the warning in section 5)."])

s += [PageBreak(), P("5. The measurements right now", "h1"),
      P("Whole system on the new site", "h2"),
      P("The bar shows today's result, and the black mark shows our goal."),
      gauges([("Cross-camera links that are right", 1.0, .98, "goal met"),
              ("Real cross-camera links found", .667, .80, "below goal"),
              ("Cross-camera F1", .80, .88, "below goal"),
              ("IDs containing one real person", 1.0, .98, "goal met"),
              ("Same camera, minutes apart: right", .75, .90, "below goal"),
              ("Same camera, minutes apart: found", .50, .70, "below goal")]),
      Spacer(1, 5),
      table([["Situation", "Precision", "Recall", "F1", "How much evidence"],
             ["New site: across cameras", "1.000", "0.667", "0.800", "9 real links, 4 people"],
             ["New site: same camera, minutes apart", "0.750", "0.500", "0.600", "36 real links"],
             ["New site: same camera, same sample", "0.946", "0.862", "0.902", "123 real links"],
             ["Busy plaza: across cameras, same minute", "0.978", "0.338", "0.502", "Study set"],
             ["Busy plaza: across cameras, minutes apart", "0.545", "0.214", "0.307", "Study set"]],
            [6.7, 1.9, 1.7, 1.4, 5.3]),
      PageBreak(), P("The recogniser pair on its own", "h2"),
      table([["Test", "Rank-1", "mAP", "d-prime", "How to read it"],
             ["Held-out plaza people", "0.947", "0.940", "3.65", "Strong; only 38 questions"],
             ["MOT17 street videos", "0.895", "0.816", "3.54", "Independent; easier same-camera task"],
             ["WILDTRACK crowd", "0.598", "0.343", "1.37", "Weak, and not independent"]],
            [5.0, 1.8, 1.7, 1.9, 6.6]),
      Spacer(1, 8),
      table([["Other measurement", "Today"],
             ["Person detector", "Agreed with a stronger reference model on 94% of recognisable people; F1 0.903. "
              "This is agreement with that model, not hand-checked accuracy."],
             ["Speed, 2 cameras", "About 0.8 seconds of footage per second, so 90 minutes takes about 1 hour 50 minutes."],
             ["Speed, 7 cameras", "7 minutes of footage from all 7 cameras took about 39 minutes."]], [4.3, 12.7]),
      Spacer(1, 10),
      callout("<b>Important correction:</b> we have confirmed that the plaza videos are the same recording as "
              "WILDTRACK. WILDTRACK's labelled people come from the first 200 seconds, and some of our training "
              "footage comes from that period. So people in that \"exam\" may already have been seen by our model. "
              "Intel's model is not affected, but the pair's WILDTRACK score must not be presented as a clean exam.",
              AMBER_BG, AMBER)]

s += [Spacer(1, 16), CondPageBreak(7 * cm), P("6. What this means", "h1"),
      KeepTogether([P("What is working", "h2")] + bullets([
          "It is careful: on the new site, every cross-camera link it made was correct.",
          "IDs stayed clean on the new site, with no two people mixed under one ID.",
          "It runs on an ordinary laptop without sending footage elsewhere."])),
      KeepTogether([P("What still needs work", "h2")] + bullets([
          "It misses too many real matches, especially in busy scenes.",
          "Matching someone after several minutes is less reliable than matching them at the same moment.",
          "The strongest independent whole-system test is still small.",
          "Seven-camera analysis is slower than real time."])),
      PageBreak(), P("7. What is being tested, but is not switched on", "h1"),
      P("At present the system decides very soon after it sees someone, so its description comes from a short moment. "
        "We are testing whether it should watch for a few seconds first. On practice footage, watching for 6 seconds "
        "and using a stricter 0.32 line gave these results:"),
      table([["Practice footage", "Today: right / found", "Experiment: right / found", "F1 change"],
             ["Across cameras, same minute", "96.9% / 54.0%", "96.9% / 72.2%", "0.694 to 0.828"],
             ["Across cameras, minutes apart", "84.0% / 42.9%", "82.3% / 62.5%", "0.568 to 0.710"],
             ["Same camera, minutes apart", "87.4% / 53.0%", "86.3% / 68.3%", "0.660 to 0.763"]],
            [6.1, 3.8, 4.2, 2.9]),
      Spacer(1, 9),
      callout("<b>Do not count this as a final result yet.</b> Our model trained on these practice minutes, so the gain "
              "may look better than it really is. It must first pass a separate validation check."),
      Spacer(1, 12), P("The next steps", "h2")]
s += bullets(["Run the separate validation check on the waiting-time experiment.",
              "Switch it on only if the gain holds up without harming accuracy.",
              "Create a clean crowd test that does not overlap with the training footage.",
              "Use the unused 4-camera footage later as a larger, fresh exam."])

doc = SimpleDocTemplate(str(OUT), pagesize=A4, leftMargin=2 * cm, rightMargin=2 * cm, topMargin=1.8 * cm,
                        bottomMargin=2 * cm, title="Multi-Camera Tracker, Explained Simply",
                        author="Multi-Camera Tracker project")
doc.build(s, onFirstPage=footer, onLaterPages=footer)
print("saved", OUT)
