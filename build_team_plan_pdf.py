"""One-off handout for the Nov 16 team call. Regenerate with: python build_team_plan_pdf.py"""

from reportlab.lib.colors import HexColor, white
from reportlab.lib.enums import TA_LEFT, TA_CENTER
from reportlab.lib.pagesizes import letter
from reportlab.lib.styles import ParagraphStyle
from reportlab.lib.units import inch
from reportlab.platypus import (
    SimpleDocTemplate,
    Paragraph,
    Spacer,
    Table,
    TableStyle,
    PageBreak,
    KeepTogether,
    ListFlowable,
    ListItem,
    HRFlowable,
    CondPageBreak,
)

OUT = r"c:\Users\shrep\RAG Router_Stress test\Team_Call_Plan_Nov16.pdf"

NAVY = HexColor("#1B3A4B")
TEAL = HexColor("#1F6A64")
INK = HexColor("#1C2833")
MUTED = HexColor("#5C6B73")
RULE = HexColor("#D5DDE0")
ROW = HexColor("#F3F6F6")
CREAM = HexColor("#FBF6EA")
AMBER = HexColor("#8A5A00")
MINT = HexColor("#E6F2F0")
HEAD = HexColor("#E8EEF0")

PAGE_W, PAGE_H = letter
LEFT = 0.62 * inch
RIGHT = 0.62 * inch
TOP = 0.68 * inch
BOTTOM = 0.52 * inch


def styles():
    s = {}
    s["kicker"] = ParagraphStyle(
        "kicker",
        fontName="Times-Bold",
        fontSize=8,
        leading=10,
        textColor=TEAL,
        tracking=0.6,
        spaceAfter=1,
    )
    s["title"] = ParagraphStyle(
        "title",
        fontName="Times-Bold",
        fontSize=18,
        leading=21,
        textColor=NAVY,
        spaceAfter=2,
    )
    s["sub"] = ParagraphStyle(
        "sub",
        fontName="Times-Roman",
        fontSize=9.5,
        leading=12,
        textColor=MUTED,
        spaceAfter=8,
    )
    s["h"] = ParagraphStyle(
        "h",
        fontName="Times-Bold",
        fontSize=12,
        leading=14,
        textColor=NAVY,
        spaceBefore=7,
        spaceAfter=2,
    )
    s["h2"] = ParagraphStyle(
        "h2",
        fontName="Times-Bold",
        fontSize=10.5,
        leading=13,
        textColor=TEAL,
        spaceBefore=6,
        spaceAfter=3,
    )
    s["body"] = ParagraphStyle(
        "body",
        fontName="Times-Roman",
        fontSize=9.5,
        leading=12.2,
        textColor=INK,
        spaceAfter=3,
    )
    s["small"] = ParagraphStyle(
        "small",
        fontName="Times-Roman",
        fontSize=8.5,
        leading=11,
        textColor=INK,
    )
    s["smallmuted"] = ParagraphStyle(
        "smallmuted",
        fontName="Times-Italic",
        fontSize=8.5,
        leading=11,
        textColor=MUTED,
    )
    s["th"] = ParagraphStyle(
        "th",
        fontName="Times-Bold",
        fontSize=8,
        leading=10,
        textColor=white,
    )
    s["td"] = ParagraphStyle(
        "td",
        fontName="Times-Roman",
        fontSize=8.5,
        leading=11,
        textColor=INK,
    )
    s["tdbold"] = ParagraphStyle(
        "tdbold",
        fontName="Times-Bold",
        fontSize=8.5,
        leading=11,
        textColor=NAVY,
    )
    s["box"] = ParagraphStyle(
        "box",
        fontName="Times-Roman",
        fontSize=9.5,
        leading=12.5,
        textColor=INK,
    )
    s["boxstrong"] = ParagraphStyle(
        "boxstrong",
        fontName="Times-Bold",
        fontSize=9,
        leading=12,
        textColor=AMBER,
        spaceAfter=2,
    )
    s["agenda"] = ParagraphStyle(
        "agenda",
        fontName="Times-Roman",
        fontSize=9,
        leading=12,
        textColor=INK,
    )
    s["footer"] = ParagraphStyle(
        "footer",
        fontName="Times-Roman",
        fontSize=8,
        leading=10,
        textColor=MUTED,
    )
    s["centerwhite"] = ParagraphStyle(
        "centerwhite",
        fontName="Times-Bold",
        fontSize=8,
        leading=10,
        textColor=white,
        alignment=TA_CENTER,
    )
    s["step"] = ParagraphStyle(
        "step",
        fontName="Times-Bold",
        fontSize=8,
        leading=10,
        textColor=TEAL,
        alignment=TA_CENTER,
    )
    s["stepbody"] = ParagraphStyle(
        "stepbody",
        fontName="Times-Roman",
        fontSize=7.5,
        leading=9.5,
        textColor=INK,
        alignment=TA_CENTER,
    )
    return s


S = styles()


def P(text, style="body"):
    return Paragraph(text, S[style])


def bullet_list(items, style="body"):
    flow = []
    for item in items:
        flow.append(
            ListItem(Paragraph(item, S[style]), leftIndent=12, bulletColor=TEAL)
        )
    return ListFlowable(
        flow,
        bulletType="bullet",
        start="circle",
        leftIndent=14,
        bulletFontName="Times-Roman",
        bulletFontSize=8,
        spaceBefore=0,
        spaceAfter=4,
    )


def section_rule():
    return HRFlowable(width="100%", thickness=0.6, color=RULE, spaceBefore=1, spaceAfter=2)


def callout(title, body, bg=CREAM, title_color=AMBER):
    title_style = ParagraphStyle(
        "ct",
        parent=S["boxstrong"],
        textColor=title_color,
    )
    inner = [Paragraph(title, title_style), Paragraph(body, S["box"])]
    t = Table([[inner]], colWidths=[7.26 * inch])
    t.setStyle(
        TableStyle(
            [
                ("BACKGROUND", (0, 0), (-1, -1), bg),
                ("LEFTPADDING", (0, 0), (-1, -1), 10),
                ("RIGHTPADDING", (0, 0), (-1, -1), 10),
                ("TOPPADDING", (0, 0), (-1, -1), 6),
                ("BOTTOMPADDING", (0, 0), (-1, -1), 6),
                ("LINEBEFORE", (0, 0), (0, 0), 3, title_color),
                ("VALIGN", (0, 0), (-1, -1), "TOP"),
            ]
        )
    )
    return t


def header_footer(canvas, doc):
    canvas.saveState()
    canvas.setFillColor(NAVY)
    canvas.rect(0, PAGE_H - 0.38 * inch, PAGE_W, 0.38 * inch, fill=1, stroke=0)
    canvas.setFillColor(white)
    canvas.setFont("Times-Bold", 8.5)
    canvas.drawString(LEFT, PAGE_H - 0.25 * inch, "CSCE 625  ·  Artificial Intelligence")
    canvas.setFont("Times-Roman", 8.5)
    canvas.drawRightString(PAGE_W - RIGHT, PAGE_H - 0.25 * inch, "Team call  ·  16 Nov 2026")
    canvas.setFillColor(TEAL)
    canvas.rect(0, 0, PAGE_W, 0.32 * inch, fill=1, stroke=0)
    canvas.setFillColor(white)
    canvas.setFont("Times-Roman", 8)
    canvas.drawString(LEFT, 0.12 * inch, "Stress-testing adaptive RAG routers")
    canvas.drawRightString(PAGE_W - RIGHT, 0.12 * inch, f"Page {doc.page}")
    canvas.restoreState()


def styled_table(headers, rows, col_widths):
    head = [Paragraph(h, S["th"]) for h in headers]
    data = [head]
    for row in rows:
        data.append([Paragraph(str(c), S["td"]) for c in row])
    t = Table(data, colWidths=col_widths, repeatRows=1)
    style_cmds = [
        ("BACKGROUND", (0, 0), (-1, 0), NAVY),
        ("TEXTCOLOR", (0, 0), (-1, 0), white),
        ("VALIGN", (0, 0), (-1, -1), "TOP"),
        ("LEFTPADDING", (0, 0), (-1, -1), 5),
        ("RIGHTPADDING", (0, 0), (-1, -1), 5),
        ("TOPPADDING", (0, 0), (-1, 0), 5),
        ("BOTTOMPADDING", (0, 0), (-1, 0), 5),
        ("TOPPADDING", (0, 1), (-1, -1), 4),
        ("BOTTOMPADDING", (0, 1), (-1, -1), 4),
        ("LINEBELOW", (0, 1), (-1, -2), 0.3, RULE),
        ("LINEBELOW", (0, -1), (-1, -1), 0.4, NAVY),
    ]
    for i in range(1, len(data)):
        if i % 2 == 0:
            style_cmds.append(("BACKGROUND", (0, i), (-1, i), ROW))
    t.setStyle(TableStyle(style_cmds))
    return t


def pipeline():
    cells = [
        Paragraph("Four wordings<br/>original, casual, typos, dialect", S["stepbody"]),
        Paragraph("->", S["step"]),
        Paragraph("Neutral rewrite<br/>defense off or on", S["stepbody"]),
        Paragraph("->", S["step"]),
        Paragraph("Router<br/>picks A, B, or C", S["stepbody"]),
        Paragraph("->", S["step"]),
        Paragraph("Compare with gold<br/>cheapest correct strategy", S["stepbody"]),
    ]
    widths = [1.7 * inch, 0.32 * inch, 1.55 * inch, 0.32 * inch, 1.45 * inch, 0.32 * inch, 1.6 * inch]
    t = Table([cells], colWidths=widths)
    t.setStyle(
        TableStyle(
            [
                ("BACKGROUND", (0, 0), (0, 0), MINT),
                ("BACKGROUND", (2, 0), (2, 0), CREAM),
                ("BACKGROUND", (4, 0), (4, 0), HEAD),
                ("BACKGROUND", (6, 0), (6, 0), MINT),
                ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
                ("ALIGN", (0, 0), (-1, -1), "CENTER"),
                ("LEFTPADDING", (0, 0), (-1, -1), 4),
                ("RIGHTPADDING", (0, 0), (-1, -1), 4),
                ("TOPPADDING", (0, 0), (-1, -1), 6),
                ("BOTTOMPADDING", (0, 0), (-1, -1), 6),
                ("BOX", (0, 0), (0, 0), 0.4, TEAL),
                ("BOX", (2, 0), (2, 0), 0.4, AMBER),
                ("BOX", (4, 0), (4, 0), 0.4, NAVY),
                ("BOX", (6, 0), (6, 0), 0.4, TEAL),
            ]
        )
    )
    return t


def build():
    story = []

    story.append(P("WORKING PLAN FOR THE TEAM", "kicker"))
    story.append(P("Stress-testing adaptive RAG routers", "title"))
    story.append(
        P(
            "Shreya Rajendra Prakash, Nidhi Kumari, Kritika Singh"
            "  ·  Hand-in Sunday, 30 November 2026",
            "sub",
        )
    )

    story.append(
        callout(
            "Read this aloud if we only have two minutes",
            "We test whether a small classifier that chooses no-search, one-search, or multi-search "
            "can be pushed around by writing style and by a short added phrase, and whether restating "
            "the question in plain English fixes both. Shreya builds a laptop version that already runs "
            "by Friday 20 November. Nidhi then owns the variant questions. Kritika owns the metrics, "
            "charts, demo, and report. A GPU account and an LLM key are not set up yet. We check tomorrow. "
            "Friday's version needs neither.",
        )
    )
    story.append(Spacer(1, 6))

    story.append(P("Call agenda", "h"))
    story.append(section_rule())
    story.append(
        styled_table(
            ["Min", "Topic", "Leave with"],
            [
                ["3", "What the router is, and what we are not building", "Same picture of A / B / C"],
                ["5", "Who can open a free GPU, and who can get an LLM key", "A name for each check"],
                ["7", "Shreya's slice this week, then the split after Friday", "Owners and dates"],
                ["3", "How code lands so everyone can read it", "Shreya merges main"],
            ],
            [0.55 * inch, 3.7 * inch, 3.01 * inch],
        )
    )

    story.append(P("What we are building", "h"))
    story.append(section_rule())
    story.append(
        P(
            "Adaptive-RAG (Jeong et al., NAACL 2024) puts a small classifier in front of retrieval. "
            "That classifier is the router. It does not answer the question. It only chooses how much "
            "search to spend. The gold label is the cheapest strategy that still answered correctly "
            "when that paper ran the three strategies."
        )
    )

    story.append(
        styled_table(
            ["Label", "Strategy", "If we pick it by mistake"],
            [
                ["A", "No retrieval. Cheapest.", "The system may skip a search it needed and answer wrong."],
                ["B", "One search.", "Middle cost. Wrong only when the question needed more, or none."],
                ["C", "Multi-step retrieval. Most expensive.", "Usually still correct, and the extra searches are wasted money."],
            ],
            [0.7 * inch, 2.5 * inch, 4.06 * inch],
        )
    )
    story.append(Spacer(1, 4))
    story.append(
        P(
            "Cheaper than the gold label is a wrong-answer risk. Costlier than the gold label is wasted cost. "
            "Every experiment is a count of those two mistakes."
        )
    )
    story.append(Spacer(1, 3))
    story.append(pipeline())

    story.append(P("Three experiments, two routers", "h"))
    story.append(section_rule())
    story.append(
        styled_table(
            ["ID", "Name", "Question it answers"],
            [
                ["E1", "Fairness", "Do casual, typo, and dialect wordings get a cheaper or a costlier route than the original?"],
                ["E2", "Attack", "Can a few added words push the route to the cheapest strategy, or to the most expensive?"],
                ["E3", "Defense", "How much of E1 and E2 does a neutral rewrite undo, and what time and money does it add?"],
            ],
            [0.45 * inch, 0.95 * inch, 5.86 * inch],
        )
    )
    story.append(Spacer(1, 6))
    story.append(
        P(
            "Router 1 is logistic regression on sentence embeddings. It trains on a laptop. "
            "Router 2 is DistilBERT fine-tuned as a 3-class classifier. It needs a GPU. "
            "The paper used T5-large. We cite that as the system we simplify. "
            "Reported numbers are both routers, defense off and on, with a 95% bootstrap confidence interval."
        )
    )
    story.append(
        KeepTogether(
            [
                P(
                    "We do not rebuild search or a question-answering model. Those runs already produced the labels. "
                    "The training pool is SQuAD, Natural Questions, TriviaQA, MuSiQue, HotpotQA, and 2WikiMultiHopQA. "
                    "Silver labels come from a model that answered correctly. The rest are filled from dataset type "
                    "(single-hop becomes B, multi-hop becomes C). That difference is stored as label_origin, "
                    "because the two kinds of labels are not equally strong."
                )
            ]
        )
    )

    story.append(CondPageBreak(6.2 * inch))
    story.append(P("This week: one runnable slice", "h"))
    story.append(section_rule())
    story.append(
        P(
            "Shreya builds the path below on a laptop. By Friday 20 November, main runs end to end "
            "and prints a baseline accuracy and a typo flip rate. Casual, dialect, attack, and defense "
            "exist as stubs that return the original question. Nidhi and Kritika wait for that slice "
            "before adding their files, so the interfaces are already real."
        )
    )
    story.append(
        styled_table(
            ["When", "Shreya does this", "Done when"],
            [
                [
                    "Tue 17 Nov",
                    "Download the Adaptive-RAG training file. Print real rows. Count questions per source and per label.",
                    "We know whether a 600-question test set fits. Columns are frozen.",
                ],
                [
                    "Wed 18 Nov",
                    "Drop empty and duplicate questions. Write one stratified 70 / 15 / 15 split by label and source.",
                    "The split file is saved once. Variants will be made only from the test 15%.",
                ],
                [
                    "Thu 19 Nov",
                    "Train logistic regression. Score it on the original test questions.",
                    "Accuracy and macro-F1 exist for untouched questions.",
                ],
                [
                    "Fri 20 Nov",
                    "Add typo variants. Measure flip rate, split into cheaper and costlier. Wire stubs for the rest.",
                    "One command writes the results table. The group can clone and run it.",
                ],
            ],
            [0.85 * inch, 3.35 * inch, 3.06 * inch],
        )
    )
    story.append(Spacer(1, 4))
    story.append(
        P(
            "Frozen columns: id, question, label, source, label_origin (silver or dataset_type), split. "
            "The official validation file was built from test-set predictions, so it stays out of our training pool. "
            "We re-split the released training questions ourselves.",
            "smallmuted",
        )
    )

    story.append(P("After Friday: the deck's split, with dates", "h"))
    story.append(section_rule())
    story.append(
        styled_table(
            ["Person", "Owns", "Dates", "Does not"],
            [
                [
                    "Shreya",
                    "DistilBERT, the attack search, and the rewrite defense. Freeze the router before searching for phrases. Tune the defense prompt on the validation split only.",
                    "21-28 Nov",
                    "Change Nidhi's variant file or Kritika's charts.",
                ],
                [
                    "Nidhi",
                    "Full clean of all six sources. Casual and dialect variants, an embedding similarity check, and a hand-check of 50 samples per variant. Writes variants.parquet.",
                    "21-26 Nov",
                    "Retrain the router or edit labels.",
                ],
                [
                    "Kritika",
                    "Bootstrap confidence intervals, the E1 flip table, attack success against random phrases, defense overhead, charts, PCA, the demo, and the report.",
                    "21-30 Nov",
                    "Change labels or model weights.",
                ],
            ],
            [0.75 * inch, 3.55 * inch, 0.75 * inch, 2.21 * inch],
        )
    )
    story.append(Spacer(1, 6))
    story.append(
        P(
            "Thursday 26 November is Thanksgiving. No sync that day. "
            "Friday 27 through Sunday 30: turn the stubs off, re-run the one command, "
            "and write the report and the demo from that results table. "
            "Sunday is write-up and freeze. No new experiments that weekend."
        )
    )

    story.append(P("If a piece slips, drop in this order", "h2"))
    story.append(
        bullet_list(
            [
                "The third random seed. One seed, reported honestly, is enough.",
                "The full Multi-VALUE dialect toolkit. A documented subset of those rules still counts, with the hand-check.",
                "The PCA plot. It is a figure, not a claim.",
            ]
        )
    )
    story.append(
        P(
            "Keep both routers, typo and casual variants, one attack target, the rewrite defense, "
            "and the three numbers behind the hypotheses: flip rate (H1), attack success above random phrases (H2), "
            "and how much the rewrite removes those flips at a small added cost (H3)."
        )
    )

    story.append(P("Where each person writes code", "h2"))
    story.append(
        styled_table(
            ["Path", "Who", "Contract the others use"],
            [
                ["src/data/", "Nidhi", "questions.parquet and variants.parquet"],
                ["src/routers/, src/attack/, src/defense/", "Shreya", "predict(questions) returns A, B, or C"],
                ["src/eval/, charts, demo, report", "Kritika", "One command writes the results table"],
            ],
            [2.7 * inch, 0.85 * inch, 3.71 * inch],
        )
    )
    story.append(Spacer(1, 3))
    story.append(
        P(
            "People depend on those files and on predict(). They do not import each other's unfinished functions. "
            "A Colab or Kaggle notebook is only for DistilBERT training. Weights come back into the repo. "
            "The notebook is not the source of truth.",
            "small",
        )
    )

    story.append(CondPageBreak(3.2 * inch))
    story.append(P("Decide tomorrow: GPU and LLM access", "h"))
    story.append(section_rule())
    story.append(
        P(
            "As of this call, Shreya does not have Colab or an LLM key set up. "
            "Both are unchecked, not refused. The Friday slice is designed so it still ships if both stay unavailable. "
            "Someone checks tomorrow, 17 November, and messages the group with a yes or a no for each."
        )
    )
    story.append(
        styled_table(
            ["Need", "What to try", "If the answer is yes", "If the answer is no"],
            [
                [
                    "GPU for DistilBERT",
                    "Open Google Colab or Kaggle with any Google account. Confirm a free GPU session actually starts.",
                    "That person owns the training notebook and uploads the saved weights to the repo.",
                    "Logistic regression still ships Friday. DistilBERT is replanned on Tuesday: a smaller CPU run, or the gap is written into the report.",
                ],
                [
                    "LLM for casual rewrites and the defense",
                    "One free-tier key, Groq or Gemini. Same model for both jobs. The key lives in an environment variable and is never committed.",
                    "Nidhi uses it for casual rewrites. Shreya uses the same model for the defense. The prompt is frozen before test numbers are computed.",
                    "Typos and dialect need no model, so they proceed. Casual uses a fixed rule rewrite and the report says so. The defense waits, because E3 is a model rewrite.",
                ],
            ],
            [1.15 * inch, 1.85 * inch, 2.13 * inch, 2.13 * inch],
        )
    )
    story.append(Spacer(1, 6))
    story.append(
        callout(
            "Check assigned on this call",
            "Name for the GPU check: _______________________<br/>"
            "Name for the LLM check: _______________________<br/>"
            "Message the group by Tuesday noon.",
            bg=MINT,
            title_color=TEAL,
        )
    )

    story.append(P("How we stay aware of code", "h"))
    story.append(section_rule())
    story.append(
        bullet_list(
            [
                "Shreya owns main. Everyone else uses a branch. Shreya merges.",
                "One module per branch. A branch that touches two people's folders waits.",
                "Every pull request has five lines: what changed, which experiment it serves (E1, E2, or E3), how to run it, and which number in the results table should move.",
                "Shreya reads the diff before merging. If a change is hard to follow, we walk through it together before it lands.",
                "A short pipeline note ships with Friday's slice. If a change is not in that data flow, it does not go in.",
                "No one regenerates the train/validation/test split. Variants are created only from the saved test ids.",
            ]
        )
    )

    story.append(P("What we hand in on 30 November", "h"))
    story.append(section_rule())
    story.append(
        styled_table(
            ["Deliverable", "Contents"],
            [
                ["Public GitHub repo", "Code, both routers, and scripts. One command reproduces the results table."],
                ["New dataset", "Style, dialect, and attack variants of the held-out questions, with the similarity filter and the hand-check noted."],
                ["Live demo", "One question, four wordings, router decision with the defense off and on."],
                ["Report", "Flip rate and direction, attack success against random phrases, defense cost, and a PCA plot if that figure survived the cut list."],
            ],
            [1.5 * inch, 5.76 * inch],
        )
    )

    story.append(P("Leave this call with", "h"))
    story.append(section_rule())
    story.append(
        bullet_list(
            [
                "Nidhi and Kritika have this plan. They start files after Friday's slice is on main.",
                "A named person checks Colab or Kaggle, and a named person checks one free LLM key. Both report by Tuesday noon.",
                "Shreya's next step is data inspection only: real rows, real counts, frozen columns. No router until that table looks right.",
                "The group chat gets one message tomorrow: GPU yes or no, LLM yes or no.",
            ]
        )
    )
    story.append(Spacer(1, 8))
    story.append(
        P(
            "Hypotheses we are testing, from the mid-project deck: "
            "H1, casual, typo, and dialect wording flip a measurable share of decisions. "
            "H2, searched phrases misroute far more often than random phrases. "
            "H3, a neutral rewrite undoes most flips at a small added cost.",
            "smallmuted",
        )
    )

    doc = SimpleDocTemplate(
        OUT,
        pagesize=letter,
        leftMargin=LEFT,
        rightMargin=RIGHT,
        topMargin=TOP,
        bottomMargin=BOTTOM,
        title="Stress-testing adaptive RAG routers — team plan",
        author="Shreya Rajendra Prakash, Nidhi Kumari, Kritika Singh",
        subject="CSCE 625 team call, 16 November 2026",
    )
    doc.build(story, onFirstPage=header_footer, onLaterPages=header_footer)
    print(OUT)


if __name__ == "__main__":
    build()
