"""Question-answering eval set over the 4-page digest (one fictional document per page).

Each answerable question has its gold page and answer strings (any one must appear in
the answer). "paraphrase" questions share few words with the text, to test retrieval
by meaning rather than keywords. Unanswerable questions must be declined.
"""
from __future__ import annotations

from pdfsum.document import Document

from .corpus import DOCUMENTS

DIGEST_IDS = ["bikeshare_report", "clinic_memo", "sleep_study", "refund_policy"]


def digest_document() -> Document:
    return Document.from_texts("city_digest", [f"{DOCUMENTS[d]['title']}\n\n{DOCUMENTS[d]['body']}"
                                               for d in DIGEST_IDS])


# (question, gold page, any-of answer strings, paraphrase?)
ANSWERABLE = [
    ("How many trips did riders take in 2024?", 1, ["410,000"], False),
    ("How many stations did the network have at the end of 2024?", 1, ["120"], False),
    ("What share of rides were on bikes with motor assistance?", 1, ["35 percent", "35%"], True),
    ("How much does the Access Pass cost per year?", 1, ["5 dollars", "$5"], False),
    ("Which company sponsors the bike share?", 1, ["Harbor Credit Union"], False),
    ("How much did reported incidents fall?", 1, ["18 percent", "18%"], False),
    ("Where will the new stations be built next year?", 1, ["eastern"], False),
    ("What portion of running expenses did the scheme pay for itself?", 1, ["78 percent", "78%"], True),
    ("When does the online appointment system start?", 2, ["1 September", "September 1"], False),
    ("How long did patients wait for a routine appointment last quarter?", 2, ["23 days"], False),
    ("What is the clinic's target average waiting time?", 2, ["10 days"], False),
    ("On which dates are the staff training sessions?", 2, ["20 August", "27 August"], False),
    ("Who should staff contact with questions?", 2, ["Dana Whitfield"], False),
    ("How are emergency bookings for the same day made?", 2, ["phone"], True),
    ("What hours is the phone line open?", 2, ["8 am", "6 pm"], False),
    ("How many students took part in the study?", 3, ["312"], False),
    ("How much higher did students who slept at least seven hours score?", 3, ["9 percent", "9%"], False),
    ("What devices measured how long participants rested?", 3, ["tracker", "wrist"], True),
    ("How much less did heavy coffee drinkers sleep?", 3, ["40 minutes"], True),
    ("Before what time should exams not be scheduled?", 3, ["9 am"], False),
    ("Why can the research not show that sleep causes better grades?", 3, ["observational"], True),
    ("How many days do customers have to return an item?", 4, ["30 days"], False),
    ("Can I get my money back for an audiobook I already streamed?", 4, ["cannot", "not", "no"], False),
    ("How much is deducted for return postage?", 4, ["4.95"], True),
    ("How long does it take to process a refund?", 4, ["5 to 7 business days", "5-7"], False),
    ("Are gift cards refundable?", 4, ["not refundable", "no"], False),
]

UNANSWERABLE = [
    "Who is the chief executive of Riverton Bike Share?",
    "What is the clinic's telephone number?",
    "How much did the sleep study cost to run?",
    "Does Bluefern Books ship internationally?",
    "How many trips did riders make in 2021?",
    "Which hospital is Northside Health Clinic affiliated with?",
]
